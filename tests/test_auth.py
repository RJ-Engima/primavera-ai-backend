from __future__ import annotations

import base64

import httpx
from fastapi.testclient import TestClient

from app.main import app
from app.services import auth as auth_service
from app.services import execution as execution_service
from app.services.registry import get_operation_by_id
from app.db.session import SessionLocal


def test_p6_login_session_and_mock_guest_isolation(monkeypatch) -> None:
    test_username = "__pytest_alice__"
    auth_service.clear_test_user_sessions(test_username)
    monkeypatch.setattr(execution_service.get_settings(), "p6_live_enabled", True)
    monkeypatch.setattr(
        execution_service.get_settings(),
        "p6_base_url",
        "http://192.168.43.164:8206/p6ws/restapi",
    )
    monkeypatch.setattr(execution_service.get_settings(), "p6_database_name", "orcl")

    seen_headers: list[dict[str, str]] = []

    class FakeLoginClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, params=None, headers=None):
            seen_headers.append({"url": url, "params": params, **(headers or {})})
            req = httpx.Request("POST", url)
            expected = base64.b64encode(b"__pytest_alice__:p6pass").decode("ascii")
            if (headers or {}).get("authToken") != expected:
                return httpx.Response(401, json={"message": "Invalid credentials"}, request=req)
            return httpx.Response(
                200,
                text="Login successful",
                headers={"Set-Cookie": "JSESSIONID=alice_cookie_123; Path=/; HttpOnly"},
                request=req,
            )

    monkeypatch.setattr(execution_service.httpx, "AsyncClient", FakeLoginClient)

    client = TestClient(app)

    # 1. Invalid credentials return 401
    bad_resp = client.post(
        "/api/auth/login",
        json={"username": test_username, "password": "wrong", "database_name": "orcl"},
    )
    assert bad_resp.status_code == 401
    assert "Invalid" in bad_resp.json()["detail"]

    # 2. Valid P6 login sets HttpOnly cookie & exposes only safe public metadata
    ok_resp = client.post(
        "/api/auth/login",
        json={"username": test_username, "password": "p6pass", "database_name": "orcl"},
    )
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert body["authenticated"] is True
    assert body["mode"] == "p6_user"
    assert body["username"] == test_username
    assert body["database_name"] == "orcl"
    assert "auth_token" not in body
    assert "password" not in body
    assert "alice_cookie_123" not in ok_resp.text
    assert auth_service.SESSION_COOKIE_NAME in ok_resp.cookies

    status_resp = client.get("/api/settings/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["user_authenticated"] is True
    assert status_resp.json()["auth_username"] == test_username
    assert status_resp.json()["live_p6_ready"] is True

    # 2b. Simulate full server restart by clearing in-memory cache (DB encrypted session persists)
    auth_service._USER_SESSIONS.clear()
    restarted_sess = client.get("/api/auth/session")
    assert restarted_sess.status_code == 200
    assert restarted_sess.json()["authenticated"] is True
    assert restarted_sess.json()["username"] == test_username
    assert restarted_sess.json()["database_name"] == "orcl"
    restarted_status = client.get("/api/settings/status")
    assert restarted_status.status_code == 200
    assert restarted_status.json()["user_authenticated"] is True
    assert restarted_status.json()["live_p6_ready"] is True

    # 3. Switching to mock guest blocks live execution while keeping mock mode available
    guest_resp = client.post("/api/auth/mock-guest")
    assert guest_resp.status_code == 200
    assert guest_resp.json()["authenticated"] is False
    assert guest_resp.json()["mode"] == "mock_guest"

    guest_status = client.get("/api/settings/status")
    assert guest_status.status_code == 200
    assert guest_status.json()["live_p6_ready"] is False
    assert guest_status.json()["execution_mode"] == "mock"

    with SessionLocal() as db:
        op = get_operation_by_id(db, operation_id="getProjects", system_name="primavera_p6") or get_operation_by_id(
            db, operation_id="getProject", system_name="primavera_p6"
        )
    if op is not None:
        blocked_live = client.post(
            "/api/execution/execute",
            json={
                "operation_id": op.operation_id,
                "system_name": "primavera_p6",
                "query_params": {"Fields": "ObjectId,Name"},
                "execution_mode": "live",
            },
        )
        assert blocked_live.status_code == 400
        assert "signing in" in blocked_live.json()["detail"].lower()

    # 4. Logout clears session & guest cookies cleanly
    logout_resp = client.post("/api/auth/logout")
    assert logout_resp.status_code == 200
    assert logout_resp.json()["mode"] == "unauthenticated"
    auth_service.clear_test_user_sessions(test_username)


def test_clear_test_sessions_preserves_other_users_and_restart_refresh(monkeypatch) -> None:
    test_user = "__pytest_preserver__"
    other_user = "__pytest_other_user__"
    auth_service.clear_test_user_sessions(test_user)
    auth_service.clear_test_user_sessions(other_user)

    with SessionLocal() as db:
        from datetime import datetime, timedelta, timezone
        from app.db.models import UserP6SessionRecord

        now = datetime.now(timezone.utc)
        db.add(
            UserP6SessionRecord(
                session_hash=auth_service._hash_session_id("other-sid-123"),
                username=other_user,
                database_name="orcl",
                base_url="http://192.168.43.164:8206/p6ws/restapi",
                encrypted_cookies=auth_service._encrypt_cookies({"JSESSIONID": "keep_me"}),
                created_at=now,
                expires_at=now + timedelta(hours=8),
            )
        )
        db.commit()

    try:
        auth_service.clear_test_user_sessions(test_user)
        restored = auth_service.get_user_session("other-sid-123")
        assert restored is not None
        assert restored.username == other_user
        assert restored.cookies == {"JSESSIONID": "keep_me"}
    finally:
        auth_service.clear_test_user_sessions(test_user)
        auth_service.clear_test_user_sessions(other_user)
