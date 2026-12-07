from __future__ import annotations

import asyncio
import base64
import hashlib
import html
import ipaddress
import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode, urlparse

if TYPE_CHECKING:
    from app.services.auth import UserP6Session

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import ApiExecutionLog, ApiOperation, ApiSource
from app.services.registry import get_operation_by_id
from app.services.validation import ValidatedPlan, validate_operation_and_args


class ExecutionSecurityError(RuntimeError):
    """Raised when an execution violates SSRF, allowlist, or mode safeguards."""


class ExecutionRuntimeError(RuntimeError):
    """Raised when a live HTTP call fails or exceeds safety limits."""


@dataclass(slots=True)
class ExecutionResult:
    execution_id: uuid.UUID
    system_name: str
    operation_id: str
    http_method: str
    endpoint_path: str
    resolved_path: str
    request_url_preview: str
    query_params: dict[str, Any]
    path_params: dict[str, Any]
    execution_mode: str
    is_simulated: bool
    status_code: int
    duration_ms: int
    response_data: Any
    notice: str | None = None


def _sample_value_for_schema(name: str, schema: dict[str, Any], idx: int) -> Any:
    if "example" in schema and schema["example"] is not None:
        return schema["example"]
    enum_vals = schema.get("enum")
    if isinstance(enum_vals, list) and enum_vals:
        return enum_vals[idx % len(enum_vals)]

    prop_type = schema.get("type", "string")
    fmt = schema.get("format", "")
    lower = name.lower()

    if prop_type == "integer":
        if "objectid" in lower:
            return 1001 + idx
        return 10 + idx
    if prop_type == "number":
        return round(25.5 + idx * 12.25, 2)
    if prop_type == "boolean":
        return idx % 2 == 0
    if prop_type == "array":
        items = schema.get("items") if isinstance(schema.get("items"), dict) else {"type": "string"}
        return [_sample_value_for_schema(name, items, idx)]
    if prop_type == "object":
        props = schema.get("properties")
        if isinstance(props, dict):
            return {
                k: _sample_value_for_schema(k, v, idx)
                for k, v in list(props.items())[:8]
                if isinstance(v, dict)
            }
        return {}

    # String heuristics from field name/format (strictly simulated sample values)
    if fmt in ("date-time", "datetime") or "date" in lower:
        return f"2026-0{(idx % 8) + 1}-15T09:00:00Z"
    if lower == "id":
        return f"SIM-{100 + idx}"
    if "name" in lower:
        return f"Simulated {name} {idx + 1}"
    if "status" in lower:
        return ["Active", "Planned", "Completed"][idx % 3]
    if "type" in lower:
        return ["Standard", "Milestone", "Summary"][idx % 3]
    if "description" in lower:
        return f"Simulated sample {name} record #{idx + 1}"
    return f"sample_{name}_{idx + 1}"


def _build_schema_mock_response(
    operation: ApiOperation,
    validated: ValidatedPlan,
) -> Any:
    """Build realistic, explicitly simulated mock data strictly derived from response_schema."""
    schema = operation.response_schema or {}
    requested_fields: list[str] = []
    if isinstance(validated.query_params.get("Fields"), str):
        requested_fields = [
            f.strip()
            for f in validated.query_params["Fields"].split(",")
            if f.strip()
        ]

    # Scalar / simple schema (e.g., getFieldLength returns integer)
    if schema.get("type") in ("integer", "number", "string", "boolean"):
        return {
            "simulated": True,
            "value": _sample_value_for_schema(operation.operation_id, schema, 0),
        }

    # Array of objects (most P6 GET list endpoints)
    item_schema = None
    is_array = schema.get("type") == "array"
    if is_array and isinstance(schema.get("items"), dict):
        item_schema = schema["items"]
    elif schema.get("type") == "object" and isinstance(schema.get("properties"), dict):
        item_schema = schema

    # Some P6 endpoints wrap items or return array of strings (e.g., /fields endpoints)
    if is_array and isinstance(item_schema, dict) and item_schema.get("type") == "string":
        return ["ObjectId", "Id", "Name", "Status", "StartDate", "FinishDate", "LastUpdateDate"]

    if isinstance(item_schema, dict) and isinstance(item_schema.get("properties"), dict):
        props = item_schema["properties"]
        if requested_fields:
            selected_keys = [k for k in requested_fields if k in props]
            if not selected_keys:
                selected_keys = requested_fields
        else:
            selected_keys = list(props.keys())[:8]

        def make_record(idx: int) -> dict[str, Any]:
            rec: dict[str, Any] = {}
            for key in selected_keys:
                prop_schema = props.get(key) if isinstance(props.get(key), dict) else {"type": "string"}
                rec[key] = _sample_value_for_schema(key, prop_schema, idx)
            return rec

        if is_array:
            return [make_record(0), make_record(1), make_record(2)]
        return make_record(0)

    return {
        "simulated": True,
        "operation_id": operation.operation_id,
        "message": "Simulated response (response schema had no structured properties).",
    }


def _validate_live_base_url(base_url: str) -> str:
    parsed = urlparse(base_url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ExecutionSecurityError("Configured P6_BASE_URL must be a valid http(s) URL.")
    if "docs.oracle.com" in parsed.hostname.lower():
        raise ExecutionSecurityError(
            "Oracle documentation URL cannot be used as a live P6 API server."
        )
    # Block link-local / cloud metadata addresses even if misconfigured
    try:
        ip = ipaddress.ip_address(parsed.hostname)
        if ip.is_link_local or ip.is_unspecified or ip.is_multicast:
            raise ExecutionSecurityError("P6_BASE_URL resolves to a disallowed IP range.")
    except ValueError:
        pass
    return base_url.rstrip("/")


_LOGIN_FAILURE_COUNTS: dict[tuple[str, str], int] = {}
_LOCK_AFTER = 5


def _sanitize_error_text(text: str, *, secrets_to_mask: list[str] | None = None) -> str:
    """Strip HTML/Java stack traces, collapse whitespace, and scrub any secrets."""
    clean = html.unescape((text or "").strip())
    if "<" in clean and ">" in clean:
        clean = re.sub(r"<[^>]+>", " ", clean)
        clean = html.unescape(clean)
    clean = re.split(r"(?i)\bstack\s*trace\b", clean)[0]
    clean = " ".join(clean.split())
    for sec in secrets_to_mask or ():
        if sec and len(sec) >= 4:
            clean = clean.replace(sec, "***")
    return clean[:400]


async def perform_p6_login_handshake(
    *,
    base_url: str,
    auth_token: str,
    database_name: str = "",
) -> dict[str, str]:
    """Authenticate against Oracle P6 POST /login and return session cookies (e.g. JSESSIONID)."""
    settings = get_settings()
    login_path = "/" + settings.p6_login_path.strip().lstrip("/")
    login_url = f"{base_url}{login_path}"
    db_name = database_name.strip()
    params = {"DatabaseName": db_name} if db_name else None
    headers = {
        "Accept": "*/*",
        "authToken": auth_token,
    }
    fail_key = (
        base_url.rstrip("/"),
        hashlib.sha256(auth_token.encode("utf-8")).hexdigest()[:16],
    )

    timeout = httpx.Timeout(settings.http_timeout_seconds)
    try:
        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=False,
            verify=settings.p6_verify_ssl,
        ) as client:
            resp = await client.post(login_url, params=params, headers=headers)
            if resp.status_code in (401, 403):
                _LOGIN_FAILURE_COUNTS[fail_key] = _LOGIN_FAILURE_COUNTS.get(fail_key, 0) + 1
                fails = _LOGIN_FAILURE_COUNTS[fail_key]
                detail = _extract_http_error_detail(resp, secrets_to_mask=[auth_token])
                lock_warn = (
                    f" ({fails} failed sign-ins — P6 locks accounts after {_LOCK_AFTER} consecutive failures.)"
                    if fails >= 3
                    else ""
                )
                raise ExecutionSecurityError(
                    f"Invalid Primavera P6 username, password, or database name ({detail}).{lock_warn}"
                )
            if resp.is_error:
                detail = _extract_http_error_detail(resp, secrets_to_mask=[auth_token])
                if resp.status_code >= 500 and "request failed" in detail.lower():
                    raise ExecutionSecurityError(
                        f"P6 login returned HTTP {resp.status_code} ({detail}). "
                        f"Note: P6 EPPM locks accounts after {_LOCK_AFTER} failed sign-ins and then returns HTTP 500 'Request failed' even for valid credentials — verify account lock status before retrying."
                    )
                raise ExecutionRuntimeError(
                    f"P6 login handshake failed ({resp.status_code} {resp.reason_phrase}): {detail}"
                )
            cookies = dict(resp.cookies.items())
    except (ExecutionSecurityError, ExecutionRuntimeError):
        raise
    except httpx.HTTPError as exc:
        reason = _sanitize_error_text(
            str(exc) or type(exc).__name__, secrets_to_mask=[auth_token]
        ) or type(exc).__name__
        raise ExecutionRuntimeError(f"P6 login handshake failed: {reason}") from exc

    if not cookies:
        raise ExecutionRuntimeError(
            "P6 login succeeded without returning a session cookie (e.g., JSESSIONID)."
        )
    _LOGIN_FAILURE_COUNTS.pop(fail_key, None)
    return cookies


class _P6SessionManager:
    """In-memory server-side JSESSIONID cookie store for fallback .env P6 Web Services session auth."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._cookies: dict[str, str] = {}
        self._cache_key: tuple[str, str] | None = None

    def invalidate(self) -> None:
        self._cookies = {}
        self._cache_key = None

    async def get_cookies(self, base_url: str, *, force_refresh: bool = False) -> dict[str, str]:
        settings = get_settings()
        db_name = settings.p6_database_name.strip()
        key = (base_url, db_name)
        async with self._lock:
            if not force_refresh and self._cookies and self._cache_key == key:
                return dict(self._cookies)

            token = _resolve_p6_auth_token()
            try:
                cookies = await perform_p6_login_handshake(
                    base_url=base_url,
                    auth_token=token,
                    database_name=db_name,
                )
            except (ExecutionSecurityError, ExecutionRuntimeError):
                self.invalidate()
                raise

            self._cookies = cookies
            self._cache_key = key
            return dict(cookies)


_p6_session_manager = _P6SessionManager()


def _resolve_p6_auth_token() -> str:
    settings = get_settings()
    if settings.p6_auth_token.strip():
        return settings.p6_auth_token.strip()
    if settings.p6_username.strip() and settings.p6_password.strip():
        raw = f"{settings.p6_username.strip()}:{settings.p6_password}".encode("utf-8")
        return base64.b64encode(raw).decode("ascii")
    raise ExecutionSecurityError(
        "P6_AUTH_TOKEN or P6_USERNAME + P6_PASSWORD must be configured for session_cookie auth."
    )


def _resolve_live_base_url(
    base_url: str,
    *,
    db: Session | None = None,
    system_name: str | None = None,
) -> str:
    cleaned = _validate_live_base_url(base_url)
    for suffix in ("/openapi.json", "/swagger.json"):
        if cleaned.lower().endswith(suffix):
            cleaned = cleaned[: -len(suffix)].rstrip("/")

    parsed = urlparse(cleaned)
    if parsed.path in ("", "/") and db is not None:
        stmt = select(ApiSource).where(
            ApiSource.is_active.is_(True),
            ApiSource.source_url.is_not(None),
        )
        if system_name:
            stmt = stmt.where(ApiSource.system_name == system_name)
        for src in db.scalars(stmt.order_by(ApiSource.updated_at.desc())):
            if not src.source_url:
                continue
            src_parsed = urlparse(src.source_url.strip())
            if (
                src_parsed.scheme == parsed.scheme
                and src_parsed.netloc == parsed.netloc
                and src_parsed.path
            ):
                src_path = src_parsed.path.rstrip("/")
                for suffix in ("/openapi.json", "/swagger.json"):
                    if src_path.lower().endswith(suffix):
                        src_path = src_path[: -len(suffix)].rstrip("/")
                if src_path:
                    return f"{parsed.scheme}://{parsed.netloc}{src_path}"
    return cleaned


async def test_p6_session_connection(
    db: Session | None = None,
    *,
    user_session: UserP6Session | None = None,
    allow_env_fallback: bool = True,
) -> dict[str, Any]:
    """Perform a server-side P6 login check without returning secrets or cookie values."""
    settings = get_settings()
    if not settings.p6_base_url.strip():
        raise ExecutionSecurityError("P6_BASE_URL is not configured.")

    if user_session is not None:
        from app.services.auth import refresh_user_session

        cookies = await refresh_user_session(user_session, db=db)
        return {
            "ok": True,
            "auth_type": "session_cookie",
            "username": user_session.username,
            "database_name": user_session.database_name,
            "message": f"Authenticated with Primavera P6 as '{user_session.username}' and refreshed session cookie.",
            "cookie_names": sorted(cookies.keys()),
        }

    if not allow_env_fallback:
        raise ExecutionSecurityError(
            "Sign in with your Primavera P6 account first to test Live P6 connectivity."
        )

    base_url = _resolve_live_base_url(
        settings.p6_base_url,
        db=db,
        system_name=settings.default_system_name,
    )

    if settings.p6_auth_type != "session_cookie":
        return {
            "ok": settings.live_p6_ready,
            "auth_type": settings.p6_auth_type,
            "message": f"Configured for '{settings.p6_auth_type}' auth.",
            "cookie_names": [],
        }

    cookies = await _p6_session_manager.get_cookies(base_url, force_refresh=True)
    return {
        "ok": True,
        "auth_type": "session_cookie",
        "message": "Authenticated with Primavera P6 and established session cookie.",
        "cookie_names": sorted(cookies.keys()),
    }


def _build_live_auth_headers(operation: ApiOperation) -> tuple[dict[str, str], httpx.BasicAuth | None]:
    settings = get_settings()
    headers: dict[str, str] = {"Accept": "application/json"}
    basic_auth: httpx.BasicAuth | None = None

    auth_header_names = [
        str(h.get("name"))
        for h in (operation.security or {}).get("auth_headers", [])
        if h.get("name")
    ]

    if settings.p6_auth_type == "bearer":
        token = settings.p6_bearer_token.strip()
        if not token:
            raise ExecutionSecurityError("P6_BEARER_TOKEN is not configured.")
        # Match the spec's header name (e.g. AuthToken on P6WS or Authorization Bearer)
        if any(h.lower() == "authtoken" for h in auth_header_names):
            headers["AuthToken"] = token
        else:
            headers["Authorization"] = token if token.lower().startswith("bearer ") else f"Bearer {token}"
    elif settings.p6_auth_type == "basic":
        if not settings.p6_username or not settings.p6_password:
            raise ExecutionSecurityError("P6_USERNAME and P6_PASSWORD are required for basic auth.")
        basic_auth = httpx.BasicAuth(settings.p6_username, settings.p6_password)

    return headers, basic_auth


_ORDER_BY_DISALLOWED_RE = re.compile(
    r"Field\s+([A-Za-z0-9_]+)\s+is\s+not\s+allowed\s+in\s+an\s+order\s+by\s+clause",
    flags=re.IGNORECASE,
)
_FILTER_DISALLOWED_RE = re.compile(
    r"Field\s+([A-Za-z0-9_]+)\s+is\s+not\s+allowed\s+in\s+a\s+where\s+clause",
    flags=re.IGNORECASE,
)
_FIELD_UNKNOWN_RE = re.compile(
    r"(?:Invalid|Unknown)\s+(?:field|property)\s+['\"]?([A-Za-z0-9_]+)['\"]?|"
    r"Field\s+['\"]?([A-Za-z0-9_]+)['\"]?\s+(?:does not exist|is invalid|not found)",
    flags=re.IGNORECASE,
)


def _record_learned_constraints(
    db: Session,
    *,
    operation: ApiOperation,
    error_msg: str,
) -> None:
    """Persist runtime API field constraints (e.g. P6 WHERE/ORDER BY/field rejections) onto ApiOperation."""
    if not error_msg:
        return
    order_fields = _ORDER_BY_DISALLOWED_RE.findall(error_msg)
    filter_fields = _FILTER_DISALLOWED_RE.findall(error_msg)
    bad_fields = [m[0] or m[1] for m in _FIELD_UNKNOWN_RE.findall(error_msg) if (m[0] or m[1])]
    if not order_fields and not filter_fields and not bad_fields:
        return

    current = dict(operation.learned_fields or {})
    existing_ob = list(current.get("disallowed_order_by") or [])
    existing_fl = list(current.get("disallowed_filter") or [])
    existing_bf = list(current.get("disallowed_fields") or [])
    merged_ob = list(dict.fromkeys([*existing_ob, *order_fields]))[:60]
    merged_fl = list(dict.fromkeys([*existing_fl, *filter_fields]))[:60]
    merged_bf = list(dict.fromkeys([*existing_bf, *bad_fields]))[:60]
    if merged_ob == existing_ob and merged_fl == existing_fl and merged_bf == existing_bf:
        return

    current["disallowed_order_by"] = merged_ob
    current["disallowed_filter"] = merged_fl
    if merged_bf:
        current["disallowed_fields"] = merged_bf
    current["constraints_updated_at"] = datetime.now(timezone.utc).isoformat()
    operation.learned_fields = current
    db.add(operation)


def _record_learned_fields(
    db: Session,
    *,
    operation: ApiOperation,
    resolved_path: str,
    response_data: Any,
) -> None:
    """Persist verified field names learned from live `/fields` or entity responses."""
    now_iso = datetime.now(timezone.utc).isoformat()
    clean_path = resolved_path.rstrip("/")

    if clean_path.lower().endswith("/fields") and isinstance(response_data, dict):
        raw_fields = response_data.get("fields")
        if isinstance(raw_fields, list) and raw_fields:
            field_list = [str(f).strip() for f in raw_fields if str(f).strip()][:160]
            parent_path = clean_path.rsplit("/", 1)[0] or "/"
            siblings = list(
                db.scalars(
                    select(ApiOperation).where(
                        ApiOperation.system_name == operation.system_name,
                        ApiOperation.endpoint_path == parent_path,
                    )
                )
            )
            payload = {
                "fields": field_list,
                "field_count": len(field_list),
                "source": clean_path,
                "learned_at": now_iso,
            }
            for sib in siblings:
                current_sib = dict(sib.learned_fields or {})
                current_sib.update(payload)
                sib.learned_fields = current_sib
                db.add(sib)
            return

    sample_obj: dict[str, Any] | None = None
    if isinstance(response_data, list) and response_data and isinstance(response_data[0], dict):
        sample_obj = response_data[0]
    elif isinstance(response_data, dict) and "fields" not in response_data:
        sample_obj = response_data

    if sample_obj:
        observed_keys = [str(k).strip() for k in sample_obj.keys() if str(k).strip()]
        if not observed_keys:
            return
        current_op = dict(operation.learned_fields or {})
        existing = list(current_op.get("fields") or [])
        merged = list(dict.fromkeys([*existing, *observed_keys]))[:160]
        if merged != existing:
            current_op.update(
                {
                    "fields": merged,
                    "field_count": len(merged),
                    "source": clean_path,
                    "learned_at": now_iso,
                }
            )
            operation.learned_fields = current_op
            db.add(operation)


def _extract_http_error_detail(
    resp: httpx.Response,
    *,
    secrets_to_mask: list[str] | None = None,
) -> str:
    """Extract concise, sanitized error detail (handles JSON, HTML error pages, and Java stack traces)."""
    raw = (resp.text or "").strip()
    if not raw:
        return "Empty error body from target API."
    try:
        parsed = resp.json()
        if isinstance(parsed, dict):
            msg = parsed.get("message") or parsed.get("error") or parsed.get("detail")
            if msg:
                return _sanitize_error_text(str(msg), secrets_to_mask=secrets_to_mask)
    except ValueError:
        pass
    return _sanitize_error_text(raw, secrets_to_mask=secrets_to_mask) or "Error response from target API."


def _parse_live_response_body(resp: httpx.Response, endpoint_path: str) -> Any:
    """Parse P6 live response cleanly (JSON, dict-wrapped lists, empty bodies, and /fields CSV)."""
    raw_text = resp.text.strip()
    if not raw_text:
        return [] if "fields" not in endpoint_path.lower() else {"fields": []}
    try:
        parsed = resp.json()
        if (
            isinstance(parsed, dict)
            and not any(k in parsed for k in ("ObjectId", "Id", "fields"))
        ):
            wrapped_list = next((v for v in parsed.values() if isinstance(v, list)), None)
            if wrapped_list is not None:
                return wrapped_list
        return parsed
    except ValueError:
        if endpoint_path.rstrip("/").lower().endswith("/fields") or (
            "," in raw_text and not raw_text.startswith(("{", "[", "<"))
        ):
            items = [item.strip() for item in raw_text.split(",") if item.strip()]
            return {"fields": items, "count": len(items)}
        return {"raw_text": raw_text[:8000]}


def _truncate_preview(data: Any) -> Any:
    if isinstance(data, list):
        return data[:10]
    return data


_HIGH_SIGNAL_ENTITY_KEYS = (
    "ObjectId",
    "Id",
    "Name",
    "Title",
    "Status",
    "Type",
    "ProjectObjectId",
    "ProjectId",
    "WBSObjectId",
    "ParentObjectId",
    "CalendarObjectId",
    "ActivityObjectId",
    "StartDate",
    "FinishDate",
    "Milestone",
)


def build_execution_response_summary(data: Any) -> dict[str, Any]:
    """Extract compact, queryable entity metadata from API responses for follow-up turns."""
    if isinstance(data, list):
        records: list[dict[str, Any]] = []
        all_fields: list[str] = []
        for item in data[:25]:
            if isinstance(item, dict):
                if not all_fields:
                    all_fields = list(item.keys())[:20]
                projected: dict[str, Any] = {}
                for key in _HIGH_SIGNAL_ENTITY_KEYS:
                    if key in item and item[key] is not None:
                        projected[key] = item[key]
                if len(projected) < 3:
                    for key, val in item.items():
                        if key not in projected and isinstance(val, (str, int, float, bool)):
                            projected[key] = val[:100] if isinstance(val, str) and len(val) > 100 else val
                            if len(projected) >= 4:
                                break
                if projected:
                    records.append(projected)
        return {
            "kind": "list",
            "record_count": len(data),
            "fields": all_fields,
            "sample_entities": records,
        }

    if isinstance(data, dict):
        if isinstance(data.get("fields"), list):
            field_names = [str(f) for f in data["fields"][:80]]
            return {
                "kind": "fields_list",
                "record_count": len(data["fields"]),
                "fields": field_names,
                "sample_entities": [],
            }
        projected_obj = {
            k: v
            for k, v in list(data.items())[:15]
            if isinstance(v, (str, int, float, bool))
        }
        return {
            "kind": "object",
            "record_count": 1,
            "fields": list(data.keys())[:20],
            "sample_entities": [projected_obj] if projected_obj else [],
        }

    return {"kind": "scalar", "record_count": 1, "value": str(data)[:200]}


async def execute_registered_operation(
    db: Session,
    *,
    operation_id: str,
    system_name: str = "primavera_p6",
    path_params: dict[str, Any] | None = None,
    query_params: dict[str, Any] | None = None,
    conversation_id: uuid.UUID | None = None,
    requested_mode: str | None = None,
    user_session: UserP6Session | None = None,
    allow_env_fallback: bool = True,
) -> ExecutionResult:
    """Validate and execute a registered GET operation in Mock (default) or Live mode, with audit logging."""
    settings = get_settings()
    operation = get_operation_by_id(db, operation_id=operation_id, system_name=system_name)
    if operation is None:
        raise ExecutionSecurityError(
            f"Operation '{operation_id}' is not registered in system '{system_name}'."
        )

    validated = validate_operation_and_args(
        operation,
        path_params=path_params,
        query_params=query_params,
    )

    default_mode = (
        "live"
        if (user_session is not None and settings.p6_live_enabled and settings.p6_base_url.strip())
        else ("mock" if not allow_env_fallback else settings.default_execution_mode)
    )
    mode = (requested_mode or default_mode).lower()
    live_allowed = bool(
        settings.p6_live_enabled
        and settings.p6_base_url.strip()
        and (user_session is not None or (allow_env_fallback and settings.live_p6_ready))
    )
    if mode == "live" and not live_allowed:
        if user_session is None and not allow_env_fallback:
            raise ExecutionSecurityError(
                "Live P6 execution requires signing in with your Primavera P6 account."
            )
        raise ExecutionSecurityError(
            "Live P6 execution is disabled until P6_LIVE_ENABLED=true, P6_BASE_URL, and credentials are configured."
        )
    if mode not in ("mock", "live"):
        mode = "mock"

    query_str = urlencode(validated.query_params) if validated.query_params else ""
    rel_url = f"{validated.resolved_path}?{query_str}" if query_str else validated.resolved_path

    start_ns = time.perf_counter_ns()
    log_id = uuid.uuid4()

    if mode == "mock":
        mock_payload = _build_schema_mock_response(operation, validated)
        duration_ms = max(1, (time.perf_counter_ns() - start_ns) // 1_000_000)

        log_entry = ApiExecutionLog(
            id=log_id,
            conversation_id=conversation_id,
            operation_pk=operation.id,
            system_name=operation.system_name,
            operation_id=operation.operation_id,
            http_method=operation.http_method,
            endpoint_path=validated.resolved_path,
            execution_mode="mock",
            request_params={"path": validated.path_params, "query": validated.query_params},
            status_code=200,
            duration_ms=duration_ms,
            is_simulated=True,
            success=True,
            response_preview=_truncate_preview(mock_payload),
            response_summary=build_execution_response_summary(mock_payload),
        )
        db.add(log_entry)
        db.commit()

        return ExecutionResult(
            execution_id=log_id,
            system_name=operation.system_name,
            operation_id=operation.operation_id,
            http_method=operation.http_method,
            endpoint_path=operation.endpoint_path,
            resolved_path=validated.resolved_path,
            request_url_preview=f"mock://{operation.system_name}{rel_url}",
            query_params=validated.query_params,
            path_params=validated.path_params,
            execution_mode="mock",
            is_simulated=True,
            status_code=200,
            duration_ms=duration_ms,
            response_data=mock_payload,
            notice="Simulated mock response generated from the OpenAPI schema (not retrieved from live Oracle P6).",
        )

    # Live execution mode (GET only, server-side base URL & auth, strict timeouts/size cap)
    base_url = (
        user_session.base_url
        if user_session is not None
        else _resolve_live_base_url(
            settings.p6_base_url,
            db=db,
            system_name=operation.system_name,
        )
    )
    target_url = f"{base_url}{validated.resolved_path}"
    if user_session is not None:
        headers, basic_auth = {"Accept": "application/json"}, None
    else:
        headers, basic_auth = _build_live_auth_headers(operation)

    status_code: int | None = None
    error_msg: str | None = None
    response_data: Any = None
    try:
        timeout = httpx.Timeout(settings.http_timeout_seconds)
        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=False,
            auth=basic_auth,
            verify=settings.p6_verify_ssl,
        ) as client:
            if user_session is not None:
                from app.services.auth import refresh_user_session

                cookies = dict(user_session.cookies)
                resp = await client.get(
                    target_url,
                    params=validated.query_params,
                    headers=headers,
                    cookies=cookies,
                )
                if resp.status_code in (401, 403):
                    cookies = await refresh_user_session(user_session, db=db)
                    resp = await client.get(
                        target_url,
                        params=validated.query_params,
                        headers=headers,
                        cookies=cookies,
                    )
            elif settings.p6_auth_type == "session_cookie":
                cookies = await _p6_session_manager.get_cookies(base_url)
                resp = await client.get(
                    target_url,
                    params=validated.query_params,
                    headers=headers,
                    cookies=cookies,
                )
                if resp.status_code in (401, 403):
                    cookies = await _p6_session_manager.get_cookies(base_url, force_refresh=True)
                    resp = await client.get(
                        target_url,
                        params=validated.query_params,
                        headers=headers,
                        cookies=cookies,
                    )
            else:
                resp = await client.get(
                    target_url,
                    params=validated.query_params,
                    headers=headers,
                )
            status_code = resp.status_code
            if len(resp.content) > settings.max_response_bytes:
                raise ExecutionRuntimeError(
                    f"Live API response exceeded maximum allowed size ({settings.max_response_bytes} bytes)."
                )
            if resp.is_error:
                detail = _extract_http_error_detail(resp)
                raise ExecutionRuntimeError(
                    f"HTTP {resp.status_code} {resp.reason_phrase} on {validated.resolved_path}: {detail}"
                )
            response_data = _parse_live_response_body(resp, validated.resolved_path)
    except (httpx.HTTPError, ValueError, ExecutionRuntimeError) as exc:
        error_msg = _sanitize_error_text(str(exc) or type(exc).__name__) or type(exc).__name__
        duration_ms = max(1, (time.perf_counter_ns() - start_ns) // 1_000_000)
        _record_learned_constraints(db, operation=operation, error_msg=error_msg)
        db.add(
            ApiExecutionLog(
                id=log_id,
                conversation_id=conversation_id,
                operation_pk=operation.id,
                system_name=operation.system_name,
                operation_id=operation.operation_id,
                http_method=operation.http_method,
                endpoint_path=validated.resolved_path,
                execution_mode="live",
                request_params={"path": validated.path_params, "query": validated.query_params},
                status_code=status_code,
                duration_ms=duration_ms,
                is_simulated=False,
                success=False,
                error_message=error_msg,
            )
        )
        db.commit()
        raise ExecutionRuntimeError(f"Live P6 request failed: {error_msg}") from exc

    duration_ms = max(1, (time.perf_counter_ns() - start_ns) // 1_000_000)
    _record_learned_fields(
        db,
        operation=operation,
        resolved_path=validated.resolved_path,
        response_data=response_data,
    )
    db.add(
        ApiExecutionLog(
            id=log_id,
            conversation_id=conversation_id,
            operation_pk=operation.id,
            system_name=operation.system_name,
            operation_id=operation.operation_id,
            http_method=operation.http_method,
            endpoint_path=validated.resolved_path,
            execution_mode="live",
            request_params={"path": validated.path_params, "query": validated.query_params},
            status_code=status_code,
            duration_ms=duration_ms,
            is_simulated=False,
            success=True,
            response_preview=_truncate_preview(response_data),
            response_summary=build_execution_response_summary(response_data),
        )
    )
    db.commit()

    return ExecutionResult(
        execution_id=log_id,
        system_name=operation.system_name,
        operation_id=operation.operation_id,
        http_method=operation.http_method,
        endpoint_path=operation.endpoint_path,
        resolved_path=validated.resolved_path,
        request_url_preview=f"{base_url}{rel_url}",
        query_params=validated.query_params,
        path_params=validated.path_params,
        execution_mode="live",
        is_simulated=False,
        status_code=status_code or 200,
        duration_ms=duration_ms,
        response_data=response_data,
        notice="Live data retrieved from configured Oracle Primavera P6 server.",
    )
