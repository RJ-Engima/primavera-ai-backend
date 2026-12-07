from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet, InvalidToken
from fastapi import Request
from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import UserP6SessionRecord
from app.db.session import SessionLocal
from app.services.execution import (
    ExecutionRuntimeError,
    ExecutionSecurityError,
    _resolve_live_base_url,
    perform_p6_login_handshake,
)

SESSION_COOKIE_NAME = "primavera_session"
MOCK_GUEST_COOKIE_NAME = "primavera_mock_guest"
SESSION_TTL_HOURS = 8
SESSION_KEY_FILE = Path(__file__).resolve().parents[2] / ".session_key"


@dataclass(slots=True)
class UserP6Session:
    session_id: str
    username: str
    database_name: str
    base_url: str
    cookies: dict[str, str]
    auth_token: str = ""  # Optional RAM-only token; never persisted to DB/disk/logs
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    expires_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc) + timedelta(hours=SESSION_TTL_HOURS)
    )
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


_USER_SESSIONS: dict[str, UserP6Session] = {}
_CACHED_FERNET: Fernet | None = None


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _hash_session_id(session_id: str) -> str:
    return hashlib.sha256(session_id.encode("utf-8")).hexdigest()


def _load_or_create_fernet() -> Fernet:
    global _CACHED_FERNET
    if _CACHED_FERNET is not None:
        return _CACHED_FERNET

    settings = get_settings()
    secret = settings.session_secret_key.strip()
    if secret:
        digest = hashlib.sha256(secret.encode("utf-8")).digest()
        key_bytes = base64.urlsafe_b64encode(digest)
    else:
        if SESSION_KEY_FILE.exists():
            key_bytes = SESSION_KEY_FILE.read_text(encoding="utf-8").strip().encode("ascii")
        else:
            key_bytes = Fernet.generate_key()
            SESSION_KEY_FILE.write_bytes(key_bytes)
            try:
                os.chmod(SESSION_KEY_FILE, 0o600)
            except OSError:
                pass
    _CACHED_FERNET = Fernet(key_bytes)
    return _CACHED_FERNET


def _encrypt_cookies(cookies: dict[str, str]) -> str:
    payload = json.dumps(cookies).encode("utf-8")
    return _load_or_create_fernet().encrypt(payload).decode("ascii")


def _decrypt_cookies(token_str: str) -> dict[str, str] | None:
    try:
        raw = _load_or_create_fernet().decrypt(token_str.encode("ascii"))
        parsed = json.loads(raw.decode("utf-8"))
        if isinstance(parsed, dict):
            return {str(k): str(v) for k, v in parsed.items()}
    except (InvalidToken, ValueError, TypeError):
        return None
    return None


def encode_p6_basic_auth_token(username: str, password: str) -> str:
    raw = f"{username.strip()}:{password}".encode("utf-8")
    return base64.b64encode(raw).decode("ascii")


def _prune_expired_sessions(db: Session | None = None) -> None:
    now = _utcnow()
    expired = [sid for sid, sess in _USER_SESSIONS.items() if sess.expires_at <= now]
    for sid in expired:
        _USER_SESSIONS.pop(sid, None)
    if db is not None:
        db.execute(delete(UserP6SessionRecord).where(UserP6SessionRecord.expires_at <= now))
        db.commit()


def _load_session_from_db(session_id: str, db: Session | None = None) -> UserP6Session | None:
    sess_hash = _hash_session_id(session_id)
    owns_db = db is None
    session_db = db or SessionLocal()
    try:
        rec = session_db.get(UserP6SessionRecord, sess_hash)
        if rec is None:
            return None
        expires_at = rec.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if expires_at <= _utcnow():
            session_db.delete(rec)
            session_db.commit()
            return None
        cookies = _decrypt_cookies(rec.encrypted_cookies)
        if not cookies:
            session_db.delete(rec)
            session_db.commit()
            return None
        created_at = rec.created_at
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        restored = UserP6Session(
            session_id=session_id,
            username=rec.username,
            database_name=rec.database_name,
            base_url=rec.base_url,
            cookies=cookies,
            auth_token="",
            created_at=created_at,
            expires_at=expires_at,
        )
        _USER_SESSIONS[session_id] = restored
        return restored
    finally:
        if owns_db:
            session_db.close()


def get_user_session(session_id: str | None, db: Session | None = None) -> UserP6Session | None:
    if not session_id:
        return None
    _prune_expired_sessions()
    sess = _USER_SESSIONS.get(session_id)
    if sess is not None:
        if sess.expires_at <= _utcnow():
            _USER_SESSIONS.pop(session_id, None)
        else:
            return sess
    return _load_session_from_db(session_id, db=db)


def revoke_user_session(session_id: str | None, db: Session | None = None) -> None:
    if not session_id:
        return
    _USER_SESSIONS.pop(session_id, None)
    sess_hash = _hash_session_id(session_id)
    owns_db = db is None
    session_db = db or SessionLocal()
    try:
        rec = session_db.get(UserP6SessionRecord, sess_hash)
        if rec is not None:
            session_db.delete(rec)
            session_db.commit()
    finally:
        if owns_db:
            session_db.close()


def clear_test_user_sessions(username: str, db: Session | None = None) -> None:
    """Remove only sessions belonging to a specific test username (never touches real user sessions)."""
    sids = [sid for sid, sess in _USER_SESSIONS.items() if sess.username == username]
    for sid in sids:
        _USER_SESSIONS.pop(sid, None)
    owns_db = db is None
    session_db = db or SessionLocal()
    try:
        session_db.execute(
            delete(UserP6SessionRecord).where(UserP6SessionRecord.username == username)
        )
        session_db.commit()
    finally:
        if owns_db:
            session_db.close()


async def authenticate_p6_user(
    db: Session,
    *,
    username: str,
    password: str,
    database_name: str | None = None,
) -> UserP6Session:
    """Authenticate credentials against P6 POST /login and persist an encrypted server session."""
    settings = get_settings()
    clean_user = username.strip()
    if not clean_user or not password:
        raise ExecutionSecurityError("Primavera P6 username and password are required.")
    if not settings.p6_base_url.strip():
        raise ExecutionSecurityError("P6_BASE_URL is not configured on the server.")

    base_url = _resolve_live_base_url(
        settings.p6_base_url,
        db=db,
        system_name=settings.default_system_name,
    )
    resolved_db = (database_name if database_name is not None else settings.p6_database_name).strip()
    auth_token = encode_p6_basic_auth_token(clean_user, password)

    cookies = await perform_p6_login_handshake(
        base_url=base_url,
        auth_token=auth_token,
        database_name=resolved_db,
    )

    now = _utcnow()
    expires_at = now + timedelta(hours=SESSION_TTL_HOURS)
    session_id = secrets.token_urlsafe(32)
    session = UserP6Session(
        session_id=session_id,
        username=clean_user,
        database_name=resolved_db,
        base_url=base_url,
        cookies=cookies,
        auth_token=auth_token,
        created_at=now,
        expires_at=expires_at,
    )

    _prune_expired_sessions(db=db)
    db.add(
        UserP6SessionRecord(
            session_hash=_hash_session_id(session_id),
            username=clean_user,
            database_name=resolved_db,
            base_url=base_url,
            encrypted_cookies=_encrypt_cookies(cookies),
            created_at=now,
            expires_at=expires_at,
        )
    )
    db.commit()
    _USER_SESSIONS[session_id] = session
    return session


async def refresh_user_session(
    session: UserP6Session,
    db: Session | None = None,
) -> dict[str, str]:
    """Re-establish P6 JSESSIONID cookies for an active user session when P6 returns 401/403."""
    async with session.lock:
        token = session.auth_token
        if not token:
            settings = get_settings()
            if (
                settings.p6_username.strip().lower() == session.username.strip().lower()
                and settings.p6_password.strip()
            ):
                token = encode_p6_basic_auth_token(settings.p6_username, settings.p6_password)
                session.auth_token = token
        if not token:
            revoke_user_session(session.session_id, db=db)
            raise ExecutionSecurityError(
                "Your Primavera P6 session expired after a server restart. Please sign in again."
            )
        try:
            cookies = await perform_p6_login_handshake(
                base_url=session.base_url,
                auth_token=token,
                database_name=session.database_name,
            )
        except (ExecutionSecurityError, ExecutionRuntimeError):
            revoke_user_session(session.session_id, db=db)
            raise
        new_expiry = _utcnow() + timedelta(hours=SESSION_TTL_HOURS)
        session.cookies = cookies
        session.expires_at = new_expiry

        owns_db = db is None
        session_db = db or SessionLocal()
        try:
            rec = session_db.get(UserP6SessionRecord, _hash_session_id(session.session_id))
            if rec is not None:
                rec.encrypted_cookies = _encrypt_cookies(cookies)
                rec.expires_at = new_expiry
                session_db.commit()
        finally:
            if owns_db:
                session_db.close()
        return dict(cookies)


def resolve_request_auth(
    request: Request,
    db: Session | None = None,
) -> tuple[UserP6Session | None, bool, bool]:
    """Return (user_session, is_mock_guest, allow_env_fallback) for a FastAPI request."""
    raw_sid = request.cookies.get(SESSION_COOKIE_NAME)
    session = get_user_session(raw_sid, db=db)
    is_mock_guest = bool(request.cookies.get(MOCK_GUEST_COOKIE_NAME))

    if session is not None:
        return session, False, True
    if is_mock_guest or raw_sid:
        return None, is_mock_guest, False
    return None, False, True


def build_auth_status_payload(
    session: UserP6Session | None,
    *,
    is_mock_guest: bool = False,
) -> dict[str, Any]:
    """Build public session metadata (never includes passwords, tokens, or raw cookies)."""
    settings = get_settings()
    p6_url_configured = bool(settings.p6_base_url.strip())
    return {
        "authenticated": session is not None,
        "mode": "p6_user" if session is not None else ("mock_guest" if is_mock_guest else "unauthenticated"),
        "username": session.username if session is not None else None,
        "database_name": session.database_name if session is not None else None,
        "expires_at": session.expires_at.isoformat() if session is not None else None,
        "p6_base_url_configured": p6_url_configured,
        "live_p6_enabled": settings.p6_live_enabled,
        "live_p6_login_available": bool(settings.p6_live_enabled and p6_url_configured),
        "default_database_name": settings.p6_database_name.strip() or None,
    }
