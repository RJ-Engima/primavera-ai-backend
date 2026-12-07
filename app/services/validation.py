from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

import jsonschema

from app.db.models import ApiOperation
from app.services.openapi_parser import SENSITIVE_HEADER_NAMES

ALLOWED_HTTP_METHODS = {"GET"}
CONTROLLED_WRITE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


class ValidationError(ValueError):
    """Raised when LLM-proposed operation or parameters fail deterministic OpenAPI validation."""


@dataclass(slots=True)
class ValidatedPlan:
    operation: ApiOperation
    path_params: dict[str, Any]
    query_params: dict[str, Any]
    resolved_path: str
    request_body: Any = None
    warnings: list[str] = field(default_factory=list)


def _coerce_param_value(raw_val: Any, schema: dict[str, Any]) -> Any:
    target_type = schema.get("type")
    if raw_val is None:
        return None
    if target_type == "integer":
        if isinstance(raw_val, bool):
            raise ValidationError("Expected integer, got boolean.")
        if isinstance(raw_val, int):
            return raw_val
        if isinstance(raw_val, str) and re.fullmatch(r"-?\d+", raw_val.strip()):
            return int(raw_val.strip())
        raise ValidationError(f"Expected integer, got {raw_val!r}.")
    if target_type == "number":
        if isinstance(raw_val, bool):
            raise ValidationError("Expected number, got boolean.")
        if isinstance(raw_val, (int, float)):
            return float(raw_val)
        if isinstance(raw_val, str):
            try:
                return float(raw_val.strip())
            except ValueError as exc:
                raise ValidationError(f"Expected number, got {raw_val!r}.") from exc
        raise ValidationError(f"Expected number, got {raw_val!r}.")
    if target_type == "boolean":
        if isinstance(raw_val, bool):
            return raw_val
        if isinstance(raw_val, str):
            lowered = raw_val.strip().lower()
            if lowered in ("true", "1", "yes"):
                return True
            if lowered in ("false", "0", "no"):
                return False
        raise ValidationError(f"Expected boolean, got {raw_val!r}.")
    if target_type == "string":
        if isinstance(raw_val, (dict, list)):
            raise ValidationError("Expected string, got structured object/array.")
        return str(raw_val)
    return raw_val


def _response_item_properties(operation: ApiOperation) -> dict[str, dict[str, Any]]:
    schema = operation.response_schema or {}
    item_schema = None
    if schema.get("type") == "array" and isinstance(schema.get("items"), dict):
        item_schema = schema["items"]
    elif schema.get("type") == "object":
        item_schema = schema
    props = item_schema.get("properties") if isinstance(item_schema, dict) else None
    if not isinstance(props, dict):
        return {}
    return {str(k): v for k, v in props.items() if isinstance(v, dict)}


def _close_field_suggestions(unknown: list[str], valid_keys: list[str]) -> str:
    """Return concise 'Did you mean: ...' hints using difflib for LLM self-correction."""
    hints: list[str] = []
    seen: set[str] = set()
    for name in unknown[:3]:
        matches = difflib.get_close_matches(name, valid_keys, n=3, cutoff=0.45)
        for m in matches:
            if m not in seen:
                hints.append(m)
                seen.add(m)
    return f" Did you mean: {', '.join(hints[:5])}?" if hints else ""


_ISO_QUOTED_FILTER_DT_RE = re.compile(
    r"'(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}(?::\d{2})?)(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?'",
    flags=re.IGNORECASE,
)


def _split_csv_respecting_quotes(text: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    for ch in text:
        if ch == "'":
            in_quotes = not in_quotes
            buf.append(ch)
        elif ch == "," and not in_quotes:
            item = "".join(buf).strip()
            if item:
                parts.append(item)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


_IN_FILTER_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*)\s*:in:\s*(?:\(([^)]+)\)|((?:'[^']*'|[^:\s(),]+)(?:\s*,\s*(?:'[^']*'|[^:\s(),]+))*))",
    flags=re.IGNORECASE,
)

_COMPARISON_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*)\s*:(eq|ne|gt|lt|gte|lte):\s*('[^']*'|[^\s()]+)",
    flags=re.IGNORECASE,
)


_TRIVIAL_NOT_EMPTY_FILTER_RE = re.compile(
    r"^\(?\s*[A-Za-z_][A-Za-z0-9_]*\s*:ne:\s*''\s*\)?$",
    flags=re.IGNORECASE,
)
_EMPTY_STRING_FILTER_RE = re.compile(
    r":(?:eq|ne|gt|lt|gte|lte|like):\s*''",
    flags=re.IGNORECASE,
)


def _normalize_and_validate_filter(
    filter_expr: str,
    *,
    props: dict[str, dict[str, Any]],
    filter_spec: dict[str, Any],
    warnings: list[str],
) -> str:
    expr = filter_expr.strip()
    if _TRIVIAL_NOT_EMPTY_FILTER_RE.match(expr):
        warnings.append(
            "Removed unnecessary empty-string ':ne: ''' Filter to list all rows cleanly (P6 rejects '' literals with HTTP 500)."
        )
        return ""
    if _EMPTY_STRING_FILTER_RE.search(expr):
        raise ValidationError(
            "Primavera P6 rejects empty string literals ('') in Filter with HTTP 500. "
            "Omit Filter to list all rows, or filter using a non-empty value."
        )
    if _ISO_QUOTED_FILTER_DT_RE.search(expr):
        def _clean_iso_dt(match: re.Match[str]) -> str:
            t_part = match.group(2)
            if len(t_part) == 5:
                t_part = f"{t_part}:00"
            return f"'{match.group(1)} {t_part}'"

        expr = _ISO_QUOTED_FILTER_DT_RE.sub(_clean_iso_dt, expr)
        warnings.append("Normalized ISO 'T'/timezone date literal in Filter to P6 format 'YYYY-MM-DD HH:MM:SS'.")
    desc = str(filter_spec.get("description") or "")
    supports_or = ":or:" in desc.lower() or ":eq:" in desc.lower()

    # Rewrite non-standard `:in:` clauses (which P6 rejects with HTTP 500) into parenthesized `:or:` clauses
    if supports_or and ":in:" in expr.lower():
        def _replace_in(match: re.Match[str]) -> str:
            field_name = match.group(1)
            raw_list = match.group(2) if match.group(2) is not None else match.group(3)
            items = _split_csv_respecting_quotes(raw_list or "")
            if not items:
                return match.group(0)
            if len(items) == 1:
                return f"{field_name} :eq: {items[0]}"
            joined = " :or: ".join(f"{field_name} :eq: {item}" for item in items)
            return f"({joined})"

        rewritten = _IN_FILTER_RE.sub(_replace_in, expr)
        if rewritten != expr:
            warnings.append(f"Normalized unsupported ':in:' filter syntax to ':or:': {rewritten}")
            expr = rewritten

    # Strip stray leading/trailing/duplicate boolean operators such as `(:or: A :or: B)` emitted by smaller models
    if supports_or:
        cleaned = re.sub(r"\(\s*:(?:or|and):\s*", "(", expr, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*:(?:or|and):\s*\)", ")", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"^\s*:(?:or|and):\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(
            r":(?:or|and):\s*:(or|and):",
            lambda m: f":{m.group(1).lower()}:",
            cleaned,
            flags=re.IGNORECASE,
        )
        if cleaned != expr:
            warnings.append(f"Cleaned malformed logical operator placement in Filter: {cleaned}")
            expr = cleaned

    if not props:
        return expr

    case_map = {k.lower(): k for k in props}
    for match in _COMPARISON_RE.finditer(expr):
        raw_field, op_tok, raw_val = match.group(1), match.group(2).lower(), match.group(3).strip()
        canonical = case_map.get(raw_field.lower())
        if canonical is None:
            valid_keys = list(props.keys())
            suggest = _close_field_suggestions([raw_field], valid_keys)
            sample = ", ".join(valid_keys[:15])
            raise ValidationError(
                f"Unknown Filter field '{raw_field}' for {filter_spec.get('name', 'Filter')}.{suggest} "
                f"Valid response fields include: {sample}"
            )
        if canonical != raw_field:
            expr = re.sub(rf"\b{re.escape(raw_field)}\b", canonical, expr)

        expected_type = str(props[canonical].get("type") or "string").lower()
        is_quoted = len(raw_val) >= 2 and raw_val.startswith("'") and raw_val.endswith("'")
        unquoted = raw_val[1:-1] if is_quoted else raw_val

        if expected_type in ("integer", "number"):
            num_ok = bool(re.fullmatch(r"-?\d+(?:\.\d+)?", unquoted))
            if is_quoted or not num_ok:
                alt = "ProjectId" if canonical == "ProjectObjectId" and "ProjectId" in props else None
                alt_hint = (
                    f" Use '{alt}' for string project codes (e.g. ProjectId :eq: '{unquoted}'), or look up the numeric ObjectId first."
                    if alt
                    else f" Look up the numeric {canonical} first or use a string ID field."
                )
                raise ValidationError(
                    f"Filter field '{canonical}' expects an unquoted {expected_type}, got {raw_val}.{alt_hint}"
                )
        elif expected_type == "string":
            if not is_quoted and re.fullmatch(r"-?\d+", unquoted):
                alt = "ProjectObjectId" if canonical == "ProjectId" and "ProjectObjectId" in props else (
                    "ObjectId" if canonical == "Id" and "ObjectId" in props else None
                )
                alt_hint = (
                    f" For numeric ObjectId filtering, use '{alt} :{op_tok}: {unquoted}' instead."
                    if alt
                    else f" Quote string literals like '{unquoted}'."
                )
                raise ValidationError(
                    f"Filter field '{canonical}' is a string code, got unquoted integer {unquoted}.{alt_hint}"
                )

    return expr


def validate_operation_and_args(
    operation: ApiOperation,
    *,
    path_params: dict[str, Any] | None = None,
    query_params: dict[str, Any] | None = None,
    body: Any = None,
    allow_write_methods: bool = False,
) -> ValidatedPlan:
    """Deterministically validate selected operation and arguments against its OpenAPI definition."""
    method = operation.http_method.upper()
    permitted = (ALLOWED_HTTP_METHODS | CONTROLLED_WRITE_METHODS) if allow_write_methods else ALLOWED_HTTP_METHODS
    if method not in permitted:
        raise ValidationError(
            f"HTTP method '{operation.http_method}' is blocked by security policy; only GET operations are currently allowed."
        )

    raw_path_params = path_params or {}
    raw_query_params = query_params or {}
    if not isinstance(raw_path_params, dict) or not isinstance(raw_query_params, dict):
        raise ValidationError("Parameters must be JSON objects.")

    declared_path: dict[str, dict[str, Any]] = {}
    declared_query: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []

    for param in operation.parameters or []:
        name = str(param.get("name") or "")
        location = str(param.get("in") or "").lower()
        if not name or name.lower() in SENSITIVE_HEADER_NAMES:
            continue
        if location == "path":
            declared_path[name] = param
        elif location == "query":
            declared_query[name] = param

    # Reject hallucinated / undeclared parameters
    unknown_path = set(raw_path_params.keys()) - set(declared_path.keys())
    if unknown_path:
        raise ValidationError(
            f"Unknown path parameter(s) for {operation.operation_id}: {sorted(unknown_path)}"
        )

    unknown_query = set(raw_query_params.keys()) - set(declared_query.keys())
    if unknown_query:
        raise ValidationError(
            f"Unknown query parameter(s) for {operation.operation_id}: {sorted(unknown_query)}"
        )

    validated_path: dict[str, Any] = {}
    for name, spec in declared_path.items():
        if name not in raw_path_params or raw_path_params[name] in (None, ""):
            raise ValidationError(f"Missing required path parameter '{name}'.")
        schema = spec.get("schema") or {"type": "string"}
        coerced = _coerce_param_value(raw_path_params[name], schema)
        try:
            jsonschema.validate(instance=coerced, schema=schema)
        except jsonschema.ValidationError as exc:
            raise ValidationError(f"Invalid path parameter '{name}': {exc.message}") from exc

        str_val = str(coerced)
        if "/" in str_val or ".." in str_val or "?" in str_val or "#" in str_val:
            raise ValidationError(
                f"Unsafe characters detected in path parameter '{name}'."
            )
        validated_path[name] = coerced

    validated_query: dict[str, Any] = {}
    for name, spec in declared_query.items():
        val = raw_query_params.get(name)
        is_required = bool(spec.get("required", False))
        if val is None or val == "" or val == []:
            if is_required:
                raise ValidationError(f"Missing required query parameter '{name}'.")
            continue
        schema = spec.get("schema") or {"type": "string"}
        if name == "Fields" and schema.get("type") == "string" and isinstance(val, list):
            if all(isinstance(item, (str, int, float)) for item in val):
                val = ",".join(str(item).strip() for item in val if str(item).strip())
                warnings.append("Normalized 'Fields' array parameter into comma-separated string.")
        try:
            coerced = _coerce_param_value(val, schema)
        except ValidationError as exc:
            raise ValidationError(f"Invalid query parameter '{name}': {exc}") from exc
        try:
            jsonschema.validate(instance=coerced, schema=schema)
        except jsonschema.ValidationError as exc:
            raise ValidationError(f"Invalid query parameter '{name}': {exc.message}") from exc
        validated_query[name] = coerced

    props = _response_item_properties(operation)
    learned = getattr(operation, "learned_fields", None) or {}
    disallowed_fields: set[str] = set()
    if isinstance(learned, dict):
        disallowed_fields = {
            str(f).strip().lower()
            for f in (learned.get("disallowed_fields") or [])
            if str(f).strip()
        }
        if disallowed_fields and props:
            props = {k: v for k, v in props.items() if k.lower() not in disallowed_fields}
        # Merge server-verified /fields keys when fetched live from `/<entity>/fields`
        learned_src = str(learned.get("source") or "").lower()
        learned_names = [str(f).strip() for f in (learned.get("fields") or []) if str(f).strip()]
        if learned_src.endswith("/fields") and learned_names:
            merged_props = dict(props)
            for fname in learned_names:
                if fname.lower() not in disallowed_fields and fname not in merged_props:
                    merged_props[fname] = {}
            props = merged_props

    if "Fields" in validated_query and props:
        case_map = {k.lower(): k for k in props}
        requested_fields = [f.strip() for f in str(validated_query["Fields"]).split(",") if f.strip()]
        normalized_fields: list[str] = []
        unknown_fields: list[str] = []
        for f in requested_fields:
            canonical = case_map.get(f.lower())
            if canonical is None:
                unknown_fields.append(f)
            else:
                normalized_fields.append(canonical)
        if unknown_fields:
            valid_keys = list(props.keys())
            suggest = _close_field_suggestions(unknown_fields, valid_keys)
            sample = ", ".join(valid_keys[:18])
            raise ValidationError(
                f"Unknown Fields {unknown_fields} for {operation.operation_id}.{suggest} Valid fields include: {sample}"
            )
        if normalized_fields:
            validated_query["Fields"] = ",".join(normalized_fields)

    if "Filter" in validated_query:
        normalized_filter = _normalize_and_validate_filter(
            str(validated_query["Filter"]),
            props=props,
            filter_spec=declared_query["Filter"],
            warnings=warnings,
        )
        if normalized_filter:
            validated_query["Filter"] = normalized_filter
        else:
            validated_query.pop("Filter", None)

    if isinstance(learned, dict):
        disallowed_ob = [str(f) for f in (learned.get("disallowed_order_by") or []) if str(f).strip()]
        disallowed_fl = [str(f) for f in (learned.get("disallowed_filter") or []) if str(f).strip()]
        if "OrderBy" in validated_query and disallowed_ob:
            ob_expr = str(validated_query["OrderBy"])
            blocked_ob = [f for f in disallowed_ob if re.search(rf"\b{re.escape(f)}\b", ob_expr, flags=re.IGNORECASE)]
            if blocked_ob:
                validated_query.pop("OrderBy", None)
                warnings.append(
                    f"Omitted OrderBy '{ob_expr}' because P6 does not allow {blocked_ob} in an order by clause; backend ranks rows numerically."
                )
        if "Filter" in validated_query and disallowed_fl:
            fl_expr = str(validated_query["Filter"])
            blocked_fl = [f for f in disallowed_fl if re.search(rf"\b{re.escape(f)}\b", fl_expr, flags=re.IGNORECASE)]
            if blocked_fl:
                raise ValidationError(
                    f"P6 does not allow field(s) {blocked_fl} in a Filter/where clause (learned runtime constraint). "
                    "Omit Filter or filter on an indexed column instead."
                )

    # Resolve path template cleanly
    resolved_path = operation.endpoint_path
    for name, val in validated_path.items():
        placeholder = f"{{{name}}}"
        if placeholder not in resolved_path:
            raise ValidationError(
                f"Path placeholder {placeholder} not found in '{operation.endpoint_path}'."
            )
        resolved_path = resolved_path.replace(placeholder, quote(str(val), safe=""))

    # Verify no unresolved template placeholders remain
    leftover = re.findall(r"\{([^}]+)\}", resolved_path)
    if leftover:
        raise ValidationError(f"Unresolved path parameter(s): {leftover}")

    validated_body: Any = None
    if allow_write_methods and operation.request_schema:
        if body is None and method in {"POST", "PUT", "PATCH"}:
            raise ValidationError(
                f"Operation '{operation.operation_id}' requires a request body matching its OpenAPI request schema."
            )
        if body is not None:
            try:
                jsonschema.validate(instance=body, schema=operation.request_schema)
            except jsonschema.ValidationError as exc:
                raise ValidationError(f"Invalid request body: {exc.message}") from exc
            validated_body = body
    elif body is not None:
        validated_body = body

    return ValidatedPlan(
        operation=operation,
        path_params=validated_path,
        query_params=validated_query,
        resolved_path=resolved_path,
        request_body=validated_body,
        warnings=warnings,
    )
