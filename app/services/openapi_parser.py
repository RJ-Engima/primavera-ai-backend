from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any

HTTP_METHODS = {"get", "post", "put", "delete", "patch", "options", "head"}
SENSITIVE_HEADER_NAMES = {
    "authorization",
    "proxy-authorization",
    "authtoken",
    "auth-token",
    "x-api-key",
    "api-key",
    "x-auth-token",
    "username",
    "password",
}


class OpenAPIParseError(ValueError):
    """Raised when an uploaded or fetched specification cannot be parsed as OpenAPI."""


@dataclass(slots=True)
class ParsedOperation:
    operation_id: str
    http_method: str
    endpoint_path: str
    summary: str | None
    description: str | None
    parameters: list[dict[str, Any]]
    request_schema: dict[str, Any] | None
    response_schema: dict[str, Any] | None
    security: dict[str, Any]
    tags: list[str]
    raw_definition: dict[str, Any]


@dataclass(slots=True)
class ParsedSpec:
    title: str
    version: str
    openapi_version: str
    normalized_spec: dict[str, Any]
    operations: list[ParsedOperation]


def _resolve_json_pointer(root: dict[str, Any], ref: str) -> Any:
    if not ref.startswith("#/"):
        return None
    parts = ref[2:].split("/")
    current: Any = root
    for raw_part in parts:
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current


def resolve_refs(
    node: Any,
    root: dict[str, Any],
    *,
    _seen: frozenset[str] = frozenset(),
    _depth: int = 0,
) -> Any:
    """Recursively resolve local JSON Pointer ($ref) references with cycle protection."""
    if _depth > 12:
        return node

    if isinstance(node, list):
        return [resolve_refs(item, root, _seen=_seen, _depth=_depth + 1) for item in node]

    if not isinstance(node, dict):
        return node

    ref = node.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/"):
        if ref in _seen:
            return {"$ref": ref, "_circular": True}
        target = _resolve_json_pointer(root, ref)
        if target is None:
            return node
        resolved = resolve_refs(
            copy.deepcopy(target),
            root,
            _seen=_seen | {ref},
            _depth=_depth + 1,
        )
        # Preserve sibling metadata (description, example, etc.) if target is a dict.
        if isinstance(resolved, dict):
            siblings = {
                k: resolve_refs(v, root, _seen=_seen | {ref}, _depth=_depth + 1)
                for k, v in node.items()
                if k != "$ref"
            }
            if siblings:
                return {**resolved, **siblings}
        return resolved

    return {
        k: resolve_refs(v, root, _seen=_seen, _depth=_depth + 1)
        for k, v in node.items()
    }


def _slugify_path(path: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", path.strip("/")).strip("_")
    return cleaned or "root"


def slim_json_schema(schema: Any) -> Any:
    """Trim redundant 'title' metadata, default:null, and nullable anyOf/oneOf wrappers from JSON Schema."""
    if isinstance(schema, list):
        return [slim_json_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema

    node: dict[str, Any] = {}
    for k, v in schema.items():
        if k == "title" and isinstance(v, str):
            continue
        if k == "default" and v is None:
            continue
        if k == "properties" and isinstance(v, dict):
            node["properties"] = {
                str(prop_name): slim_json_schema(prop_schema)
                for prop_name, prop_schema in v.items()
            }
        else:
            node[k] = slim_json_schema(v)

    for union_key in ("anyOf", "oneOf"):
        variants = node.get(union_key)
        if isinstance(variants, list) and len(variants) == 2:
            non_null = [
                v for v in variants if not (isinstance(v, dict) and v.get("type") == "null" and len(v) == 1)
            ]
            if len(non_null) == 1 and isinstance(non_null[0], dict):
                merged = dict(non_null[0])
                node.pop(union_key, None)
                for outer_k, outer_v in node.items():
                    merged.setdefault(outer_k, outer_v)
                return merged
    return node


def _extract_media_schema(content: dict[str, Any] | None, root: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(content, dict) or not content:
        return None
    media = (
        content.get("application/json")
        or content.get("*/*")
        or next(iter(content.values()), None)
    )
    if not isinstance(media, dict):
        return None
    schema = media.get("schema")
    if not isinstance(schema, dict):
        return None
    return resolve_refs(schema, root)


def _extract_response_schema(responses: dict[str, Any] | None, root: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(responses, dict) or not responses:
        return None
    for code in ("200", "201", "202", "2XX", "default"):
        if code in responses and isinstance(responses[code], dict):
            resp_obj = resolve_refs(responses[code], root)
            if isinstance(resp_obj, dict):
                schema = _extract_media_schema(resp_obj.get("content"), root)
                if schema is not None:
                    return schema
    return None


def parse_openapi_spec(raw_spec: dict[str, Any]) -> ParsedSpec:
    """Parse an OpenAPI 3.x spec into structured operations, resolving local $refs."""
    if not isinstance(raw_spec, dict):
        raise OpenAPIParseError("Specification root must be a JSON object.")

    openapi_raw = raw_spec.get("openapi")
    if not isinstance(openapi_raw, str):
        if "swagger" in raw_spec:
            raise OpenAPIParseError(
                f"Swagger {raw_spec.get('swagger')} detected; please convert to OpenAPI 3.x."
            )
        raise OpenAPIParseError("Missing 'openapi' version field in specification.")

    if not openapi_raw.startswith("3."):
        raise OpenAPIParseError(f"Unsupported OpenAPI version '{openapi_raw}'. Expected 3.x.")

    paths = raw_spec.get("paths")
    if not isinstance(paths, dict) or not paths:
        raise OpenAPIParseError("Specification contains no 'paths' definitions.")

    normalized = copy.deepcopy(raw_spec)
    # Oracle P6 declares "openapi": "3.0" instead of "3.0.0"
    if openapi_raw == "3.0":
        normalized["openapi"] = "3.0.0"

    info = raw_spec.get("info") if isinstance(raw_spec.get("info"), dict) else {}
    title = str(info.get("title") or "Untitled API")
    version = str(info.get("version") or "1.0.0")
    top_security = raw_spec.get("security") or []
    security_schemes = (
        raw_spec.get("components", {}).get("securitySchemes", {})
        if isinstance(raw_spec.get("components"), dict)
        else {}
    )

    operations: list[ParsedOperation] = []
    seen_operation_ids: set[str] = set()

    for endpoint_path, path_item in paths.items():
        if not isinstance(path_item, dict):
            continue

        path_params_raw = path_item.get("parameters") or []
        for method_key, op_obj in path_item.items():
            method_lower = method_key.lower()
            if method_lower not in HTTP_METHODS or not isinstance(op_obj, dict):
                continue

            http_method = method_lower.upper()
            raw_op_id = op_obj.get("operationId")
            if isinstance(raw_op_id, str) and raw_op_id.strip():
                base_op_id = raw_op_id.strip()
            else:
                base_op_id = f"{method_lower}_{_slugify_path(endpoint_path)}"

            op_id = base_op_id
            if op_id in seen_operation_ids:
                op_id = f"{base_op_id}__{method_lower}_{_slugify_path(endpoint_path)}"
            counter = 2
            while op_id in seen_operation_ids:
                op_id = f"{base_op_id}__{counter}"
                counter += 1
            seen_operation_ids.add(op_id)

            # Merge path-level and operation-level parameters; operation overrides path.
            merged_params: dict[tuple[str, str], dict[str, Any]] = {}
            for p in [*path_params_raw, *(op_obj.get("parameters") or [])]:
                resolved_p = resolve_refs(p, raw_spec)
                if not isinstance(resolved_p, dict):
                    continue
                p_name = str(resolved_p.get("name") or "")
                p_in = str(resolved_p.get("in") or "")
                if p_name and p_in:
                    merged_params[(p_name, p_in)] = resolved_p

            clean_params: list[dict[str, Any]] = []
            auth_headers: list[dict[str, Any]] = []
            for (_, p_in), param in merged_params.items():
                p_name = str(param.get("name", ""))
                if p_in.lower() == "header" and p_name.lower() in SENSITIVE_HEADER_NAMES:
                    auth_headers.append(
                        {
                            "name": p_name,
                            "in": "header",
                            "description": param.get("description"),
                            "required": bool(param.get("required", False)),
                        }
                    )
                    continue
                clean_params.append(
                    {
                        "name": p_name,
                        "in": p_in,
                        "required": bool(param.get("required", False)) or p_in == "path",
                        "description": param.get("description"),
                        "schema": slim_json_schema(param.get("schema") or {"type": "string"}),
                        "example": param.get("example"),
                    }
                )

            request_schema = None
            if isinstance(op_obj.get("requestBody"), dict):
                rb = resolve_refs(op_obj["requestBody"], raw_spec)
                if isinstance(rb, dict):
                    request_schema = slim_json_schema(
                        _extract_media_schema(rb.get("content"), raw_spec)
                    )

            response_schema = slim_json_schema(
                _extract_response_schema(op_obj.get("responses"), raw_spec)
            )

            op_security = op_obj.get("security") if "security" in op_obj else top_security
            security_meta = {
                "requirements": op_security or [],
                "schemes": list(security_schemes.keys()) if isinstance(security_schemes, dict) else [],
                "auth_headers": auth_headers,
            }

            tags = [str(t) for t in (op_obj.get("tags") or []) if t is not None]
            raw_def = copy.deepcopy(op_obj)
            if raw_op_id and op_id != raw_op_id:
                raw_def["_originalOperationId"] = raw_op_id

            operations.append(
                ParsedOperation(
                    operation_id=op_id,
                    http_method=http_method,
                    endpoint_path=endpoint_path,
                    summary=op_obj.get("summary"),
                    description=op_obj.get("description"),
                    parameters=clean_params,
                    request_schema=request_schema,
                    response_schema=response_schema,
                    security=security_meta,
                    tags=tags,
                    raw_definition=raw_def,
                )
            )

    return ParsedSpec(
        title=title,
        version=version,
        openapi_version=normalized["openapi"],
        normalized_spec=normalized,
        operations=operations,
    )


def _expand_identifier_tokens(value: str) -> str:
    """Split camelCase, acronym-to-Word, and slash/underscore identifiers."""
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", value)
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", spaced)
    spaced = re.sub(r"[/_\-{}.]+", " ", spaced)
    return " ".join(spaced.split())


def _extract_response_schema_field_terms(response_schema: dict[str, Any] | None) -> list[str]:
    if not isinstance(response_schema, dict):
        return []
    item_schema = None
    if response_schema.get("type") == "array" and isinstance(response_schema.get("items"), dict):
        item_schema = response_schema["items"]
    elif response_schema.get("type") == "object":
        item_schema = response_schema
    props = item_schema.get("properties") if isinstance(item_schema, dict) else None
    if not isinstance(props, dict) or not props:
        return []

    priority_keywords = (
        "cost", "budget", "estimate", "completion", "duration", "unit", "expense",
        "resource", "risk", "issue", "wbs", "milestone", "baseline", "variance",
        "percent", "start", "finish", "status", "type", "project", "activity",
        "objectid", "id", "name",
    )
    keys = [str(k) for k in props.keys()]
    prioritized = [
        k for k in keys if any(tok in k.lower() for tok in priority_keywords)
    ]
    remainder = [k for k in keys if k not in prioritized]
    selected = (prioritized + remainder)[:45]
    return [f"{k} ({_expand_identifier_tokens(k)})" for k in selected]


def build_operation_search_text(
    *,
    system_name: str,
    operation_id: str,
    http_method: str,
    endpoint_path: str,
    summary: str | None,
    description: str | None,
    tags: list[str],
    parameters: list[dict[str, Any]],
    response_schema: dict[str, Any] | None = None,
) -> str:
    """Build curated documentation text for FTS & semantic embeddings (no credentials/responses)."""
    param_lines = []
    for p in parameters:
        desc = (p.get("description") or "").strip()
        p_str = f"{p.get('name')} ({p.get('in')}, required={p.get('required', False)})"
        if desc:
            p_str += f": {desc}"
        param_lines.append(p_str)

    expanded_op = _expand_identifier_tokens(operation_id)
    expanded_path = _expand_identifier_tokens(endpoint_path)
    parts = [
        f"System: {system_name}",
        f"Operation ID: {operation_id} ({expanded_op})",
        f"HTTP Method: {http_method}",
        f"Endpoint Path: {endpoint_path} ({expanded_path})",
    ]
    if tags:
        expanded_tags = [_expand_identifier_tokens(t) for t in tags]
        parts.append(f"Tags: {', '.join(tags)} ({', '.join(expanded_tags)})")
    if summary:
        exp_sum = _expand_identifier_tokens(summary)
        parts.append(f"Summary: {summary} ({exp_sum})" if exp_sum.lower() != summary.lower() else f"Summary: {summary}")
    if description:
        exp_desc = _expand_identifier_tokens(description)
        parts.append(f"Description: {description} ({exp_desc})" if exp_desc.lower() != description.lower() else f"Description: {description}")
    if param_lines:
        parts.append("Parameters: " + "; ".join(param_lines))
    schema_terms = _extract_response_schema_field_terms(response_schema)
    if schema_terms:
        parts.append("Response Fields: " + ", ".join(schema_terms))
    return "\n".join(parts)
