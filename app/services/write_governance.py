from __future__ import annotations

import hmac
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode
import uuid

import httpx
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import ApiExecutionLog, ApiOperation
from app.services.audit_hash import canonical_json_str, get_audit_hasher, sha256_hex
from app.services.auth import UserP6Session, refresh_user_session
from app.services.execution import (
    ExecutionRuntimeError,
    ExecutionSecurityError,
    _build_live_auth_headers,
    _extract_http_error_detail,
    _p6_session_manager,
    _parse_live_response_body,
    _resolve_live_base_url,
    _sanitize_error_text,
    _truncate_preview,
    _validate_live_base_url,
    build_execution_response_summary,
    execute_registered_operation,
)
from app.services.registry import get_operation_by_id, list_operations
from app.services.validation import CONTROLLED_WRITE_METHODS, validate_operation_and_args

TTL_SECONDS = 15 * 60
MAX_GRANTS = 200


class ConfirmationTokenError(ValueError):
    """Raised when a write apply request fails token, owner, confirmation_text, or TOCTOU checks."""


class WritePolicyError(PermissionError):
    """Raised when controlled writes are disabled or an operation is blocked."""


@dataclass(slots=True)
class WriteGrant:
    token: str
    operation_id: str
    system_name: str
    params_digest: str
    plan_digest: str
    state_digest: str
    owner_key: str
    destructive: bool
    confirmation_text: str | None
    preflight_op_id: str | None
    preflight_query: dict[str, Any]
    expires_at: float


class WriteGovernanceStore:
    """In-process single-use confirmation token store with TTL and LRU-style eviction."""

    def __init__(self, ttl_seconds: float = TTL_SECONDS) -> None:
        self.ttl_seconds = ttl_seconds
        self._grants: dict[str, WriteGrant] = {}
        self._lock = threading.Lock()

    def _purge(self, now: float) -> None:
        expired = [k for k, g in self._grants.items() if g.expires_at <= now]
        for k in expired:
            del self._grants[k]
        while len(self._grants) >= MAX_GRANTS:
            oldest = min(self._grants, key=lambda k: self._grants[k].expires_at)
            del self._grants[oldest]

    def issue(
        self,
        *,
        operation_id: str,
        system_name: str,
        params_digest: str,
        plan_digest: str,
        state_digest: str,
        owner_key: str,
        destructive: bool,
        preflight_op_id: str | None = None,
        preflight_query: dict[str, Any] | None = None,
    ) -> WriteGrant:
        token = "p6w_" + secrets.token_urlsafe(18)
        confirm_text = (
            f"CONFIRM DELETE {operation_id} {plan_digest[:8]}" if destructive else None
        )
        grant = WriteGrant(
            token=token,
            operation_id=operation_id,
            system_name=system_name,
            params_digest=params_digest,
            plan_digest=plan_digest,
            state_digest=state_digest,
            owner_key=owner_key,
            destructive=destructive,
            confirmation_text=confirm_text,
            preflight_op_id=preflight_op_id,
            preflight_query=preflight_query or {},
            expires_at=time.monotonic() + self.ttl_seconds,
        )
        with self._lock:
            self._purge(time.monotonic())
            self._grants[token] = grant
        return grant

    def verify(
        self,
        *,
        token: str | None,
        operation_id: str,
        system_name: str,
        params_digest: str,
        owner_key: str,
        confirmation_text: str | None = None,
    ) -> WriteGrant:
        if not token:
            raise ConfirmationTokenError(
                f"confirmation_token is required to apply {operation_id}. Run with dry_run=true first."
            )
        with self._lock:
            grant = self._grants.get(token)
            if grant is not None and grant.expires_at <= time.monotonic():
                del self._grants[token]
                raise ConfirmationTokenError("confirmation_token has expired; run dry_run=true again.")
        if grant is None:
            raise ConfirmationTokenError("Unknown or already consumed confirmation_token.")
        if not hmac.compare_digest(grant.owner_key.encode("utf-8"), owner_key.encode("utf-8")):
            raise ConfirmationTokenError("confirmation_token belongs to another owner/session.")
        if grant.system_name != system_name or grant.operation_id != operation_id:
            raise ConfirmationTokenError(
                f"confirmation_token was issued for {grant.operation_id}, not {operation_id}."
            )
        if not hmac.compare_digest(grant.params_digest.encode("utf-8"), params_digest.encode("utf-8")):
            raise ConfirmationTokenError(
                "Arguments differ from the dry-run plan bound to this confirmation_token; run dry_run=true again."
            )
        if grant.destructive and grant.confirmation_text:
            given = (confirmation_text or "").strip()
            if not hmac.compare_digest(
                given.encode("utf-8"), grant.confirmation_text.encode("utf-8")
            ):
                raise ConfirmationTokenError(
                    f"Destructive operation requires exact confirmation_text: '{grant.confirmation_text}'."
                )
        return grant

    def consume(self, token: str) -> None:
        with self._lock:
            self._grants.pop(token, None)

    def __len__(self) -> int:
        return len(self._grants)


_GLOBAL_WRITE_STORE = WriteGovernanceStore()


def get_write_store() -> WriteGovernanceStore:
    return _GLOBAL_WRITE_STORE


def _is_destructive(op: ApiOperation) -> bool:
    method = (op.http_method or "").upper()
    path_low = (op.endpoint_path or "").lower()
    op_low = (op.operation_id or "").lower()
    return method == "DELETE" or "delete" in op_low or "/delete" in path_low


def find_sibling_get_operation(
    db: Session,
    *,
    write_op: ApiOperation,
    system_name: str,
) -> ApiOperation | None:
    """Resolve a safe GET sibling sharing the write operation's resource root for TOCTOU checks."""
    resource_seg = "/" + (write_op.endpoint_path or "").strip("/").split("/")[0].lower()
    ops, _ = list_operations(db, system_name=system_name, http_method="GET", limit=800)
    exact = [o for o in ops if (o.endpoint_path or "").lower() == resource_seg]
    if exact:
        return exact[0]
    prefix = [o for o in ops if (o.endpoint_path or "").lower().startswith(resource_seg)]
    return prefix[0] if prefix else None


def _derive_preflight_query(
    preflight_op: ApiOperation | None,
    body: Any,
    query_params: dict[str, Any] | None,
) -> dict[str, Any]:
    if preflight_op is None:
        return {}
    declared = {str(p.get("name")) for p in (preflight_op.parameters or []) if p.get("name")}
    out: dict[str, Any] = {}
    if "Fields" in declared:
        out["Fields"] = "ObjectId,Id,Name"
    sample = body[0] if isinstance(body, list) and body else body
    if isinstance(sample, dict):
        if "ObjectId" in sample and "Filter" in declared:
            out["Filter"] = f"ObjectId :eq: {sample['ObjectId']}"
        elif "Id" in sample and "Filter" in declared:
            out["Filter"] = f"Id :eq: '{sample['Id']}'"
    if "Filter" not in out and query_params and "Filter" in query_params and "Filter" in declared:
        out["Filter"] = query_params["Filter"]
    return out


async def _snapshot_state(
    db: Session,
    *,
    op: ApiOperation | None,
    query_params: dict[str, Any],
    system_name: str,
    requested_mode: str | None,
    user_session: UserP6Session | None,
    allow_env_fallback: bool,
) -> tuple[str, Any]:
    if op is None:
        return sha256_hex("no_preflight_state"), None
    res = await execute_registered_operation(
        db,
        operation_id=op.operation_id,
        system_name=system_name,
        path_params={},
        query_params=query_params,
        requested_mode=requested_mode,
        user_session=user_session,
        allow_env_fallback=allow_env_fallback,
    )
    return sha256_hex(res.response_data), res.response_data


async def _execute_live_write(
    db: Session,
    operation: ApiOperation,
    *,
    resolved_path: str,
    query_params: dict[str, Any],
    request_body: Any,
    user_session: UserP6Session | None,
) -> tuple[int, Any]:
    settings = get_settings()
    base_url = (
        user_session.base_url
        if user_session is not None
        else _resolve_live_base_url(
            settings.p6_base_url, db=db, system_name=operation.system_name
        )
    )
    _validate_live_base_url(base_url)
    query_str = urlencode(query_params) if query_params else ""
    rel = f"{resolved_path}?{query_str}" if query_str else resolved_path
    target_url = f"{base_url.rstrip('/')}{rel}"
    if user_session is not None:
        headers, basic_auth = {"Accept": "application/json", "Content-Type": "application/json"}, None
    else:
        headers, basic_auth = _build_live_auth_headers(operation)
        headers["Content-Type"] = "application/json"
    cookies: dict[str, str] = dict(user_session.cookies) if user_session is not None else {}

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(settings.http_timeout_seconds),
        follow_redirects=False,
        auth=basic_auth,
        verify=settings.p6_verify_ssl,
    ) as client:
        if user_session is None and settings.p6_auth_type == "session_cookie":
            cookies = await _p6_session_manager.get_cookies(base_url)
        resp = await client.request(
            operation.http_method.upper(),
            target_url,
            headers=headers,
            cookies=cookies,
            json=request_body,
        )
        if resp.status_code in (401, 403):
            if user_session is not None:
                cookies = await refresh_user_session(user_session, db=db)
            elif settings.p6_auth_type == "session_cookie":
                cookies = await _p6_session_manager.get_cookies(base_url, force_refresh=True)
            resp = await client.request(
                operation.http_method.upper(),
                target_url,
                headers=headers,
                cookies=cookies,
                json=request_body,
            )
        if resp.is_error:
            detail = _extract_http_error_detail(resp)
            raise ExecutionRuntimeError(
                f"Live write HTTP {resp.status_code} on {resolved_path}: {detail}"
            )
        return resp.status_code, _parse_live_response_body(resp, resolved_path)


async def propose_or_apply_write(
    db: Session,
    *,
    operation_id: str,
    system_name: str = "primavera_p6",
    path_params: dict[str, Any] | None = None,
    query_params: dict[str, Any] | None = None,
    body: Any = None,
    dry_run: bool = True,
    confirmation_token: str | None = None,
    confirmation_text: str | None = None,
    owner_key: str = "local_default",
    preflight_operation_id: str | None = None,
    requested_mode: str | None = None,
    conversation_id: uuid.UUID | None = None,
    user_session: UserP6Session | None = None,
    allow_env_fallback: bool = True,
    store: WriteGovernanceStore | None = None,
    allow_writes_override: bool | None = None,
) -> dict[str, Any]:
    """Two-step TOCTOU-safe confirmation gate for registered mutating OpenAPI operations."""
    settings = get_settings()
    writes_enabled = (
        allow_writes_override if allow_writes_override is not None else settings.p6_allow_writes
    )
    active_store = store or _GLOBAL_WRITE_STORE

    op = get_operation_by_id(db, operation_id=operation_id, system_name=system_name)
    if op is None:
        raise ExecutionSecurityError(
            f"Operation '{operation_id}' is not registered in system '{system_name}'."
        )
    if (op.http_method or "").upper() not in CONTROLLED_WRITE_METHODS:
        raise WritePolicyError(
            f"Operation '{operation_id}' uses {op.http_method}; only {sorted(CONTROLLED_WRITE_METHODS)} require write governance."
        )

    validated = validate_operation_and_args(
        op,
        path_params=path_params,
        query_params=query_params,
        body=body,
        allow_write_methods=True,
    )
    canonical_args = {
        "operation_id": operation_id,
        "path_params": validated.path_params,
        "query_params": validated.query_params,
        "body": validated.request_body,
    }
    params_digest = sha256_hex(canonical_args)
    destructive = _is_destructive(op)

    preflight_op = (
        get_operation_by_id(db, operation_id=preflight_operation_id, system_name=system_name)
        if preflight_operation_id
        else find_sibling_get_operation(db, write_op=op, system_name=system_name)
    )
    preflight_query = _derive_preflight_query(
        preflight_op, validated.request_body, validated.query_params
    )

    if dry_run:
        state_digest, snapshot = await _snapshot_state(
            db,
            op=preflight_op,
            query_params=preflight_query,
            system_name=system_name,
            requested_mode=requested_mode,
            user_session=user_session,
            allow_env_fallback=allow_env_fallback,
        )
        would_do = [
            f"{op.http_method.upper()} {validated.resolved_path}",
            f"Preflight source: {preflight_op.operation_id if preflight_op else 'none'}",
            f"State digest: {state_digest[:12]}",
            f"Args hash (HMAC): {get_audit_hasher().fingerprint(canonical_args)}",
        ]
        plan_digest = sha256_hex("\n".join(would_do))
        grant = active_store.issue(
            operation_id=operation_id,
            system_name=system_name,
            params_digest=params_digest,
            plan_digest=plan_digest,
            state_digest=state_digest,
            owner_key=owner_key,
            destructive=destructive,
            preflight_op_id=preflight_op.operation_id if preflight_op else None,
            preflight_query=preflight_query,
        )
        return {
            "status": "dry_run_ready",
            "writes_enabled": writes_enabled,
            "operation_id": op.operation_id,
            "http_method": op.http_method,
            "resolved_path": validated.resolved_path,
            "destructive": destructive,
            "would_do": would_do,
            "plan_digest": plan_digest[:16],
            "state_digest": state_digest[:16],
            "preflight_record_count": len(snapshot) if isinstance(snapshot, list) else (1 if snapshot else 0),
            "confirmation_token": grant.token,
            **({"confirmation_text": grant.confirmation_text} if grant.confirmation_text else {}),
            "expires_in_seconds": int(active_store.ttl_seconds),
        }

    # Apply stage (dry_run=False)
    if not writes_enabled:
        raise WritePolicyError(
            "Controlled writes are disabled by configuration (P6_ALLOW_WRITES=false)."
        )

    grant = active_store.verify(
        token=confirmation_token,
        operation_id=operation_id,
        system_name=system_name,
        params_digest=params_digest,
        owner_key=owner_key,
        confirmation_text=confirmation_text,
    )

    try:
        recheck_op = (
            get_operation_by_id(db, operation_id=grant.preflight_op_id, system_name=system_name)
            if grant.preflight_op_id
            else None
        )
        current_state_digest, _ = await _snapshot_state(
            db,
            op=recheck_op,
            query_params=grant.preflight_query,
            system_name=system_name,
            requested_mode=requested_mode,
            user_session=user_session,
            allow_env_fallback=allow_env_fallback,
        )
        if not hmac.compare_digest(
            current_state_digest.encode("utf-8"), grant.state_digest.encode("utf-8")
        ):
            raise ConfirmationTokenError(
                "TOCTOU guard aborted write: upstream state changed between dry_run preview and apply. Re-run dry_run=true."
            )
    finally:
        # Single-use token is always consumed once an apply attempt passes structural verification
        active_store.consume(grant.token)

    effective_mode = (requested_mode or settings.execution_mode or "mock").lower()
    start_ns = time.perf_counter_ns()
    is_sim = effective_mode != "live"

    if is_sim:
        status_code = 200
        response_data: Any = {
            "simulated_write": True,
            "operation_id": op.operation_id,
            "http_method": op.http_method,
            "resolved_path": validated.resolved_path,
            "applied": True,
        }
    else:
        status_code, response_data = await _execute_live_write(
            db,
            op,
            resolved_path=validated.resolved_path,
            query_params=validated.query_params,
            request_body=validated.request_body,
            user_session=user_session,
        )

    duration_ms = max(1, (time.perf_counter_ns() - start_ns) // 1_000_000)
    hmac_fp = get_audit_hasher().fingerprint(canonical_args)

    # Privacy-safe HMAC audit entry: store keyed fingerprint rather than raw sensitive payload
    db.add(
        ApiExecutionLog(
            id=uuid.uuid4(),
            conversation_id=conversation_id,
            operation_pk=op.id,
            system_name=op.system_name,
            operation_id=op.operation_id,
            http_method=op.http_method,
            endpoint_path=validated.resolved_path,
            execution_mode="mock" if is_sim else "live",
            request_params={"hmac_fingerprint": hmac_fp, "write_governed": True},
            status_code=status_code,
            duration_ms=duration_ms,
            is_simulated=is_sim,
            success=True,
            response_preview=_truncate_preview(response_data),
            response_summary=build_execution_response_summary(response_data),
        )
    )
    db.commit()

    return {
        "status": "applied",
        "operation_id": op.operation_id,
        "http_method": op.http_method,
        "resolved_path": validated.resolved_path,
        "execution_mode": "mock" if is_sim else "live",
        "is_simulated": is_sim,
        "status_code": status_code,
        "duration_ms": duration_ms,
        "hmac_fingerprint": hmac_fp,
        "response_data": response_data,
    }
