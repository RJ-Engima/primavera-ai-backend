from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.services.auth import (
    MOCK_GUEST_COOKIE_NAME,
    SESSION_COOKIE_NAME,
    SESSION_TTL_HOURS,
    authenticate_p6_user,
    build_auth_status_payload,
    resolve_request_auth,
    revoke_user_session,
)
from app.services.execution import ExecutionRuntimeError, ExecutionSecurityError

router = APIRouter(prefix="/api/auth", tags=["auth"])


class P6LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=160)
    password: str = Field(..., min_length=1, max_length=512)
    database_name: str | None = Field(default=None, max_length=120)


@router.get("/session")
def get_auth_session(request: Request, db: Session = Depends(get_db)) -> dict[str, Any]:
    session, is_mock_guest, _ = resolve_request_auth(request, db=db)
    return build_auth_status_payload(session, is_mock_guest=is_mock_guest)


@router.post("/login")
async def login_with_primavera_p6(
    payload: P6LoginRequest,
    response: Response,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        session = await authenticate_p6_user(
            db,
            username=payload.username,
            password=payload.password,
            database_name=payload.database_name,
        )
    except ExecutionSecurityError as exc:
        msg = str(exc)
        code = (
            status.HTTP_401_UNAUTHORIZED
            if "invalid" in msg.lower()
            else status.HTTP_400_BAD_REQUEST
        )
        raise HTTPException(status_code=code, detail=msg) from exc
    except ExecutionRuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=session.session_id,
        max_age=SESSION_TTL_HOURS * 3600,
        httponly=True,
        samesite="lax",
        path="/",
    )
    response.delete_cookie(key=MOCK_GUEST_COOKIE_NAME, path="/")
    return build_auth_status_payload(session, is_mock_guest=False)


@router.post("/mock-guest")
def enter_mock_guest_mode(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    raw_sid = request.cookies.get(SESSION_COOKIE_NAME)
    revoke_user_session(raw_sid, db=db)
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    response.set_cookie(
        key=MOCK_GUEST_COOKIE_NAME,
        value="1",
        max_age=SESSION_TTL_HOURS * 3600,
        httponly=True,
        samesite="lax",
        path="/",
    )
    return build_auth_status_payload(None, is_mock_guest=True)


@router.post("/logout")
def logout_primavera_p6(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    raw_sid = request.cookies.get(SESSION_COOKIE_NAME)
    revoke_user_session(raw_sid, db=db)
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    response.delete_cookie(key=MOCK_GUEST_COOKIE_NAME, path="/")
    return {"ok": True, **build_auth_status_payload(None, is_mock_guest=False)}
