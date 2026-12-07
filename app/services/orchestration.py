from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from app.services.auth import UserP6Session

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import ApiEmbedding, ApiOperation, Conversation, LlmCallLog, Message
from app.services.ai_provider import (
    AIProviderError,
    AIRateLimitError,
    OperationSelectionDecision,
    PlannerCallResult,
    select_operation_with_llm,
    stream_text_response,
)
from app.services.analytics import compute_turn_analytics
from app.services.context_manager import (
    build_context_bundle,
    estimate_messages_tokens,
    estimate_tokens,
    update_rolling_summary,
)
from app.services.embeddings import sync_operation_embeddings
from app.services.execution import (
    ExecutionRuntimeError,
    ExecutionSecurityError,
    build_execution_response_summary,
    execute_registered_operation,
)
from app.services.playbooks import resolve_playbook_for_query
from app.services.registry import get_operation_by_id
from app.services.retrieval import (
    RetrievedOperation,
    expand_business_query,
    search_operations,
    search_operations_multi,
)
from app.services.routing import classify_request_difficulty, route_ai_target
from app.services.validation import ValidationError, validate_operation_and_args

logger = logging.getLogger("primavera_ai.orchestration")

MAX_TOOL_STEPS = 6
MAX_SELF_CORRECTIONS = 3
MAX_DISCOVERY_CALLS = 2


def _sse_event(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


_PRIORITY_FIELD_ORDER = (
    "ObjectId",
    "Id",
    "Name",
    "Title",
    "Type",
    "Status",
    "ProjectId",
    "ProjectObjectId",
    "WBSObjectId",
    "WBSCode",
    "WBSName",
    "ActivityId",
    "ActivityObjectId",
    "ParentObjectId",
    "CalendarObjectId",
    "StartDate",
    "FinishDate",
    "PlannedStartDate",
    "PlannedFinishDate",
    "ActualStartDate",
    "ActualFinishDate",
    "PercentComplete",
    "Description",
)


_SHORT_TYPE_MAP = {
    "integer": "int",
    "number": "num",
    "string": "str",
    "boolean": "bool",
    "array": "arr",
    "object": "obj",
}


def _metric_field_rank(field_name: str) -> tuple[int, int, str]:
    lower = field_name.lower()
    if "flag" in lower or "default" in lower or "type" in lower:
        tier = 3
    elif lower.startswith("summary") or any(
        tok in lower
        for tok in (
            "budget",
            "totalcost",
            "plannedcost",
            "actualcost",
            "activitycount",
            "plannedduration",
            "atcompletion",
            "percentcomplete",
        )
    ):
        tier = 0
    elif any(
        tok in lower for tok in ("cost", "duration", "units", "count", "date", "variance")
    ):
        tier = 1
    else:
        tier = 2
    return (tier, len(field_name), field_name)


def _extract_response_field_info(
    operation: ApiOperation,
    *,
    query_hint: str = "",
    max_fields: int = 24,
) -> tuple[list[str], dict[str, str]]:
    schema = operation.response_schema or {}
    item_schema = None
    if schema.get("type") == "array" and isinstance(schema.get("items"), dict):
        item_schema = schema["items"]
    elif schema.get("type") == "object":
        item_schema = schema
    props = item_schema.get("properties") if isinstance(item_schema, dict) else None
    props_dict: dict[str, Any] = dict(props) if isinstance(props, dict) else {}

    learned_list = [
        str(k)
        for k in ((operation.learned_fields or {}).get("fields") or [])
        if str(k).strip()
    ]
    all_keys = list(dict.fromkeys([*props_dict.keys(), *learned_list]))
    if not all_keys:
        return [], {}

    all_priority = [k for k in _PRIORITY_FIELD_ORDER if k in all_keys]
    priority = all_priority[:10]
    hint_tokens = {
        tok
        for tok in query_hint.lower().replace(",", " ").split()
        if len(tok) >= 3
    }
    query_matched = [
        k
        for k in all_keys
        if k not in priority and hint_tokens and any(tok in k.lower() for tok in hint_tokens)
    ]
    query_matched.sort(key=_metric_field_rank)
    query_matched = query_matched[:12]
    seen = set(priority) | set(query_matched)
    rest = [k for k in all_keys if k not in seen]
    ordered = (priority + query_matched + rest)[:max_fields]

    field_types: dict[str, str] = {}
    for k in ordered:
        spec = props_dict.get(k)
        if isinstance(spec, dict) and spec.get("type"):
            field_types[k] = str(spec["type"])
    return ordered, field_types


def _build_analytical_highlights(response_data: Any) -> dict[str, Any] | None:
    """Compute exact numeric top-ranked records across all returned rows so large lists aren't skewed by truncation."""
    if not isinstance(response_data, list) or len(response_data) <= 1:
        return None
    dict_rows = [r for r in response_data if isinstance(r, dict)]
    if len(dict_rows) <= 1:
        return None

    id_keys = ("Id", "Name", "ProjectId", "ActivityId", "WBSCode", "ObjectId")
    numeric_cols: list[str] = []
    for k in dict_rows[0].keys():
        kl = k.lower()
        if kl.endswith("objectid") or kl in ("objectid", "parentobjectid"):
            continue
        if any(
            isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)
            for r in dict_rows[:20]
        ):
            numeric_cols.append(k)
        if len(numeric_cols) >= 6:
            break

    if not numeric_cols:
        return None

    highlights: dict[str, Any] = {}
    for col in numeric_cols:
        vals: list[tuple[float, dict[str, Any]]] = []
        for row in dict_rows:
            v = row.get(col)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                vals.append((float(v), row))
        if not vals:
            continue
        vals.sort(key=lambda pair: pair[0], reverse=True)
        top_entries = []
        for num, row in vals[:3]:
            label = {ik: row[ik] for ik in id_keys if ik in row and row[ik] not in (None, "")}
            label[col] = num if not float(num).is_integer() else int(num)
            top_entries.append(label)
        highlights[col] = {
            "top": top_entries,
            "total": round(sum(v for v, _ in vals), 2),
        }
    return highlights or None


def _compact_param_signature(parameters: list[dict[str, Any]]) -> str:
    tokens: list[str] = []
    for p in parameters or []:
        name = str(p.get("name") or "")
        if not name:
            continue
        suffix = "*" if bool(p.get("required", False)) else "?"
        loc = f"@{p.get('in')}" if p.get("in") == "path" else ""
        tokens.append(f"{name}{loc}{suffix}")
    return ",".join(tokens)


def _format_candidates_for_llm(
    candidates: list[RetrievedOperation],
    *,
    query_hint: str = "",
    hydrate_limit: int = 4,
    extra_hydrate_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Tiered progressive hydration: rich compact typed specs for top hits, 1-line stubs for tail."""
    formatted: list[dict[str, Any]] = []
    hydrate_set = extra_hydrate_ids or set()
    for idx, hit in enumerate(candidates[:10]):
        op = hit.operation
        should_hydrate = idx < hydrate_limit or op.operation_id in hydrate_set
        if not should_hydrate:
            formatted.append(
                {
                    "operation_id": op.operation_id,
                    "method": op.http_method,
                    "path": op.endpoint_path,
                    **({"summary": op.summary[:72]} if op.summary else {}),
                    "_stub": True,
                }
            )
            continue

        response_fields, field_types = _extract_response_field_info(op, query_hint=query_hint)
        typed_fields = [
            f"{k}:{_SHORT_TYPE_MAP.get(field_types[k], field_types[k])}"
            if k in field_types
            else k
            for k in response_fields
        ]
        param_sig = _compact_param_signature(op.parameters or [])
        entry: dict[str, Any] = {
            "operation_id": op.operation_id,
            "method": op.http_method,
            "path": op.endpoint_path,
        }
        if op.summary:
            entry["summary"] = op.summary[:90]
        if param_sig:
            entry["params"] = param_sig
        if typed_fields:
            entry["fields"] = ",".join(typed_fields)
        if op.learned_fields:
            entry["learned_schema"] = True
            no_ob = list(op.learned_fields.get("disallowed_order_by") or [])[:15]
            no_fl = list(op.learned_fields.get("disallowed_filter") or [])[:15]
            if no_ob or no_fl:
                constraints: dict[str, list[str]] = {}
                if no_ob:
                    constraints["no_order_by"] = no_ob
                if no_fl:
                    constraints["no_filter"] = no_fl
                entry["constraints"] = constraints
        formatted.append(entry)
    return formatted


def _shape_brief_data(data: Any) -> Any:
    """Strip null/empty attributes from dicts for concise LLM explanations (UI card retains full JSON)."""
    if isinstance(data, list):
        return [_shape_brief_data(item) for item in data]
    if isinstance(data, dict):
        cleaned: dict[str, Any] = {}
        for k, v in data.items():
            if v is None or v == "":
                continue
            cleaned[k] = _shape_brief_data(v) if isinstance(v, (dict, list)) else v
        return cleaned
    return data


def _fit_explain_payload(payload: dict[str, Any], max_chars: int = 7000) -> str:
    """Binary-search list rows inside explain_payload so serialized JSON always fits intact under budget."""
    serialized = json.dumps(payload, separators=(",", ":"), default=str)
    if len(serialized) <= max_chars:
        return serialized

    fitted = json.loads(serialized)
    steps = fitted.get("steps") or []
    list_indices = [
        idx
        for idx, s in enumerate(steps)
        if isinstance(s.get("response_data"), list) and len(s["response_data"]) > 1
    ]
    if list_indices:
        # Target step with the largest row count first, binary-searching prefix rows[:k]
        target_idx = max(list_indices, key=lambda i: len(steps[i]["response_data"]))
        orig_rows = list(steps[target_idx]["response_data"])
        total_n = int(steps[target_idx].get("total_records") or len(orig_rows))

        def _render_with_k(k: int) -> str:
            steps[target_idx]["response_data"] = orig_rows[:k]
            steps[target_idx]["returned_records"] = k
            if k < total_n:
                steps[target_idx]["note"] = (
                    f"Showing {k} of {total_n} rows to fit explainer context budget; analytical_highlights cover all {total_n} rows."
                )
            else:
                steps[target_idx].pop("note", None)
            return json.dumps(fitted, separators=(",", ":"), default=str)

        lo, hi = 1, len(orig_rows)
        best_k = 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if len(_render_with_k(mid)) <= max_chars:
                best_k = mid
                lo = mid + 1
            else:
                hi = mid - 1
        serialized = _render_with_k(best_k)
        if len(serialized) <= max_chars:
            return serialized

    # Fallback: trim failed_attempts or individual long step payloads cleanly while preserving valid JSON
    if fitted.get("failed_attempts"):
        fitted["failed_attempts"] = fitted["failed_attempts"][-2:]
        serialized = json.dumps(fitted, separators=(",", ":"), default=str)
        if len(serialized) <= max_chars:
            return serialized

    for step in steps:
        if isinstance(step.get("response_data"), list) and len(step["response_data"]) > 3:
            total_n = int(step.get("total_records") or len(step["response_data"]))
            step["response_data"] = step["response_data"][:3]
            step["returned_records"] = 3
            step["note"] = f"Showing 3 of {total_n} rows; see analytical_highlights for full dataset stats."
    serialized = json.dumps(fitted, separators=(",", ":"), default=str)
    if len(serialized) <= max_chars:
        return serialized

    # Final safe shrink if single record/string is oversized: truncate scalar strings inside steps, keeping valid JSON
    for step in steps:
        if isinstance(step.get("response_data"), dict):
            step["response_data"] = {
                k: (v[:200] + "..." if isinstance(v, str) and len(v) > 200 else v)
                for k, v in list(step["response_data"].items())[:25]
            }
    return json.dumps(fitted, separators=(",", ":"), default=str)[:max_chars]


def _finalize_context_trace(
    workflow_meta: dict[str, Any],
    *,
    decision_trace: list[dict[str, Any]],
    explainer_trace: dict[str, Any] | None,
    model_context_window: int,
    sys_prompt_tokens: int,
    candidates_tokens: int,
) -> None:
    """Populate full turn prompt & window metrics alongside conversation memory counters."""
    ctx = dict(workflow_meta.get("context_trace") or {})
    planner_in = sum(int(d.get("estimated_input_tokens") or 0) for d in decision_trace)
    planner_out = sum(int(d.get("estimated_output_tokens") or 0) for d in decision_trace)
    expl_in = int((explainer_trace or {}).get("estimated_input_tokens") or 0)
    expl_out = int((explainer_trace or {}).get("estimated_output_tokens") or 0)
    peak_prompt = max(
        [int(d.get("estimated_input_tokens") or 0) for d in decision_trace] + ([expl_in] if expl_in > 0 else []),
        default=int(ctx.get("estimated_tokens") or 0),
    )
    ctx.update(
        {
            "model_context_window": model_context_window,
            "peak_prompt_tokens": peak_prompt,
            "planner_input_tokens": planner_in,
            "planner_output_tokens": planner_out,
            "explainer_input_tokens": expl_in,
            "explainer_output_tokens": expl_out,
            "sys_prompt_tokens": sys_prompt_tokens,
            "candidates_tokens": candidates_tokens,
        }
    )
    workflow_meta["context_trace"] = ctx
    if explainer_trace is not None:
        workflow_meta["explainer_trace"] = explainer_trace


def _get_or_create_conversation(
    db: Session,
    *,
    conversation_id: uuid.UUID | None,
    system_name: str,
    user_message: str,
) -> Conversation:
    if conversation_id is not None:
        conv = db.get(Conversation, conversation_id)
        if conv is not None:
            return conv

    title = user_message.strip()[:72] or "New conversation"
    conv = Conversation(
        id=uuid.uuid4(),
        title=title,
        system_name=system_name,
    )
    db.add(conv)
    db.commit()
    db.refresh(conv)
    return conv


def _record_llm_log(
    db: Session,
    *,
    conversation_id: uuid.UUID,
    provider: str,
    model: str,
    purpose: str,
    message_count: int,
    estimated_input_tokens: int,
    estimated_output_tokens: int,
    summary_version: int,
    tool_calls: list[dict[str, Any]],
    tool_status: str,
    retry_count: int = 0,
    error_message: str | None = None,
    duration_ms: int = 0,
) -> None:
    log_row = LlmCallLog(
        id=uuid.uuid4(),
        conversation_id=conversation_id,
        provider=provider,
        model=model,
        purpose=purpose,
        message_count=message_count,
        estimated_input_tokens=estimated_input_tokens,
        estimated_output_tokens=estimated_output_tokens,
        summary_version=summary_version,
        tool_calls=tool_calls,
        tool_status=tool_status,
        retry_count=retry_count,
        error_message=error_message,
        duration_ms=duration_ms,
    )
    db.add(log_row)
    db.commit()
    logger.info(
        "llm_call conv=%s purpose=%s provider=%s model=%s msgs=%d in_tok=%d out_tok=%d summary_v=%d tool_status=%s retries=%d ms=%d",
        conversation_id,
        purpose,
        provider,
        model,
        message_count,
        estimated_input_tokens,
        estimated_output_tokens,
        summary_version,
        tool_status,
        retry_count,
        duration_ms,
    )


def _retrieve_candidates(
    db: Session,
    *,
    query: str,
    system_name: str,
    extra_queries: list[str] | None = None,
) -> list[RetrievedOperation]:
    queries = [query, *(extra_queries or [])]
    get_candidates = search_operations_multi(
        db,
        queries=queries,
        mode="hybrid",
        system_name=system_name,
        http_method="GET",
        limit=10,
    )
    candidates = get_candidates
    if len(candidates) < 4:
        all_candidates = search_operations_multi(
            db,
            queries=queries,
            mode="hybrid",
            system_name=system_name,
            limit=10,
        )
        seen_ids = {c.operation.id for c in candidates}
        for c in all_candidates:
            if c.operation.id not in seen_ids:
                candidates.append(c)
                seen_ids.add(c.operation.id)

    lowered_q = query.lower()
    asking_field_meta = any(tok in lowered_q for tok in ("field length", "available fields", "list fields", "schema fields"))
    if not asking_field_meta and len(candidates) > 1:
        def _is_utility_meta(hit: RetrievedOperation) -> bool:
            path = hit.operation.endpoint_path.lower()
            return path.endswith("/fields") or "/getfieldlength" in path

        primary = [h for h in candidates if not _is_utility_meta(h)]
        utility = [h for h in candidates if _is_utility_meta(h)]
        if primary:
            candidates = primary + utility
    return candidates


SELECTION_SYSTEM_PROMPT = """You are Primavera AI for Oracle Primavera P6 EPPM REST APIs. Pick the next action from `candidates` (top hits include `params` and `fields` with types `:int`, `:num`, `:str`, `:bool`; `_stub:true` ops can still be selected or expanded with `discover`).

ACTIONS:
- "chat": Greetings, thanks, capability Qs, or memory-only follow-ups (write `conversational_reply`).
- "execute": Run an exact `GET` op from `candidates`. Set `continue_chain:true` only when another sequential GET is needed.
- "discover": Search the registry (`discovery_query`) when `candidates` lack needed cost/resource/child endpoints.
- "done": Finish a multi-step chain after `already_executed_this_turn` has results.
- "clarify": Ask 1 brief question ONLY when mandatory project identity is missing from summary/memory.
- "unsupported": Reject `POST`/`PUT`/`DELETE` or requests absent from OpenAPI.

RULES:
- NEVER invent `operation_id`, paths, params, or field names; check `fields` strictly.
- NEVER re-run the same `operation_id` + `query_params` already in `already_executed_this_turn` or `failed_attempts_this_turn`.
- Always pass required `*` params (e.g., `Fields` as CSV `"ObjectId,Id,Name,..."`). To list/rank all records, OMIT optional `Filter` and `OrderBy` (NEVER emit `Id :ne: ''`; P6 rejects summary/budget fields in `OrderBy` and rows are ranked numerically). For ranking/sizing ("biggest", "longest", "highest"), request quantitative `Summary*`/`Budget`/`Cost`/`Duration`/`ActivityCount` fields from the primary resource rather than scanning huge child endpoints unfiltered.
- Reuse IDs (`ObjectId`, `Id`, `Name`) from `conversation_summary` or `execution_memory`.
- P6 `Filter` syntax (only when `Filter` in `params`): operators `:eq:,:ne:,:gt:,:lt:,:gte:,:lte:,:like:,:and:,:or:`. NEVER `:in:` (use `(A :eq: 'x' :or: A :eq: 'y')`). Quote `:str` (`ProjectId :eq: 'MFG00772'`), unquote `:int` (`ProjectObjectId :eq: 3578`). Distinguish string `Id`/`ProjectId` vs integer `ObjectId`/`ProjectObjectId`. Respect candidate `constraints` (`no_order_by`/`no_filter`).
- Prefer main resource GETs over `/fields` unless needed. On `failed_attempts_this_turn`, change parameters as guided by `recovery_hint` and retry.

Return ONLY valid JSON:
{"intent_summary":str,"action":"chat"|"execute"|"discover"|"done"|"clarify"|"unsupported","selected_operation_id":str|null,"discovery_query":str|null,"path_params":{},"query_params":{},"continue_chain":bool,"clarification_question":str|null,"conversational_reply":str|null,"reason":str}"""


EXPLANATION_SYSTEM_PROMPT = """You are Primavera AI, a concise, accurate Oracle Primavera P6 EPPM assistant.
Format your response cleanly in GitHub-flavored Markdown based ONLY on the actual API execution payload(s) provided.

Rules:
- If `is_simulated` is true, clearly state once at the top that the response uses **simulated mock data** (never claim it came from live Oracle P6). If `is_simulated` is false, present the live Primavera P6 data directly and accurately.
- Summarize key counts, names, IDs, and notable fields clearly. When a user asks a broad question (such as project "estimation", "overview", or "health"), group the returned metrics clearly (e.g., Cost/Budget, Duration/Schedule, Labor/Units) and note which dimensions are shown. When returning 2 or more structured records with multiple fields, render a clean Markdown table (showing up to ~15 rows if the list is large, and noting the total record count).
- When `computed_analytics` is present, cite those pre-computed Python metrics (EVM values, DCMA checks, float buckets, schedule health grade, top rankings, and earliest deadlines) verbatim instead of recalculating sums, averages, or ratios in prose.
- Reference the executed `operation_id` and endpoint path cleanly in inline code.
- Never fabricate fields or values not present in `response_data`.
- End with one short, helpful follow-up suggestion if relevant."""


async def run_chat_orchestration_stream(
    db: Session,
    *,
    message: str,
    conversation_id: uuid.UUID | None = None,
    system_name: str = "primavera_p6",
    requested_mode: str | None = None,
    ai_profile: Literal["auto", "cloud", "local"] = "auto",
    user_session: UserP6Session | None = None,
    allow_env_p6_fallback: bool = True,
) -> AsyncIterator[str]:
    """Execute context reconstruction -> multi-step RAG/LLM tool loop -> validation -> execution -> streaming explanation."""
    settings = get_settings()
    active_profile_mode: Literal["auto", "cloud", "local"] = ai_profile
    initial_target = settings.resolve_ai_target(active_profile_mode)
    conv = _get_or_create_conversation(
        db,
        conversation_id=conversation_id,
        system_name=system_name,
        user_message=message,
    )

    # Reconstruct context BEFORE saving the current user message so current_query isn't duplicated in history
    context_bundle = build_context_bundle(
        db,
        conv=conv,
        current_query=message,
        recent_unit_window=4,
        token_budget=3200,
    )

    user_msg = Message(
        id=uuid.uuid4(),
        conversation_id=conv.id,
        role="user",
        content=message,
        metadata_json={},
    )
    db.add(user_msg)
    db.commit()

    yield _sse_event(
        "conversation",
        {"conversation_id": str(conv.id), "title": conv.title, "system_name": conv.system_name},
    )

    workflow_meta: dict[str, Any] = {
        "intent_summary": None,
        "candidates": [],
        "plan": None,
        "execution": None,
        "tool_steps": [],
        "failed_steps": [],
        "decision_trace": [],
        "validation_warnings": [],
        "context_trace": {
            "summary_version": context_bundle.summary_version,
            "total_stored_messages": context_bundle.total_stored_messages,
            "history_messages_used": len(context_bundle.history_messages),
            "retrieved_older_count": context_bundle.retrieved_older_count,
            "trimmed_units_count": context_bundle.trimmed_units_count,
            "execution_memory_count": len(context_bundle.execution_memory),
            "estimated_tokens": context_bundle.estimated_tokens,
            "summary_tokens": context_bundle.summary_tokens,
            "execution_memory_tokens": context_bundle.execution_memory_tokens,
            "history_tokens": context_bundle.history_tokens,
            "token_budget": context_bundle.token_budget,
            "warnings": context_bundle.warnings,
        },
        "summary_version": context_bundle.summary_version,
        "active_profile": initial_target.profile,
        "fallback_used": False,
        "status": "ok",
    }
    decision_trace: list[dict[str, Any]] = []
    sys_prompt_tokens = estimate_tokens(SELECTION_SYSTEM_PROMPT)
    candidates_tokens = 0

    try:
        # Ensure all operations for this system have pgvector embeddings before retrieval
        missing_emb = db.scalar(
            select(ApiOperation.id)
            .outerjoin(
                ApiEmbedding,
                (ApiEmbedding.operation_pk == ApiOperation.id)
                & (ApiEmbedding.model_name == settings.embedding_model),
            )
            .where(
                ApiOperation.system_name == system_name,
                ApiEmbedding.id.is_(None),
            )
            .limit(1)
        )
        if missing_emb is not None:
            yield _sse_event("stage", {"stage": "retrieving", "label": "Syncing semantic embeddings for API registry..."})
            await asyncio.sleep(0)
            sync_operation_embeddings(db, system_name=system_name)

        # Stage 1: Hybrid Retrieval (with business-concept query expansion)
        yield _sse_event("stage", {"stage": "retrieving", "label": "Searching API registry with hybrid semantic + keyword retrieval..."})
        await asyncio.sleep(0)

        expansions = expand_business_query(message)
        if expansions:
            workflow_meta["expanded_queries"] = expansions
        candidates = _retrieve_candidates(
            db,
            query=message,
            system_name=system_name,
            extra_queries=expansions,
        )
        matched_playbook = resolve_playbook_for_query(
            db,
            query=message,
            system_name=system_name,
            candidates=candidates,
        )
        if matched_playbook is not None:
            for extra_op in matched_playbook.extra_operations:
                if all(c.operation.id != extra_op.id for c in candidates):
                    candidates.append(
                        RetrievedOperation(
                            operation=extra_op,
                            semantic_score=0.82,
                            keyword_score=0.82,
                            hybrid_score=0.82,
                            matched_by=["playbook"],
                        )
                    )
            workflow_meta["playbook"] = {
                "id": matched_playbook.playbook_id,
                "title": matched_playbook.title,
                "steps": [s["op"] for s in matched_playbook.steps],
            }
        candidate_summaries = [
            {
                "id": str(h.operation.id),
                "operation_id": h.operation.operation_id,
                "http_method": h.operation.http_method,
                "endpoint_path": h.operation.endpoint_path,
                "summary": h.operation.summary,
                "semantic_score": h.semantic_score,
                "keyword_score": h.keyword_score,
                "hybrid_score": h.hybrid_score,
            }
            for h in candidates
        ]
        workflow_meta["candidates"] = candidate_summaries
        yield _sse_event("candidates", {"candidates": candidate_summaries})

        if not candidates:
            no_spec_msg = (
                f"No operations are currently registered for system '{system_name}'. "
                "Please ingest an OpenAPI specification in API Documentation first."
            )
            assistant_msg = Message(
                id=uuid.uuid4(),
                conversation_id=conv.id,
                role="assistant",
                content=no_spec_msg,
                metadata_json={**workflow_meta, "status": "empty_registry"},
            )
            db.add(assistant_msg)
            db.commit()
            update_rolling_summary(db, conv)
            yield _sse_event("token", {"delta": no_spec_msg})
            yield _sse_event("done", {"message_id": str(assistant_msg.id), "metadata": assistant_msg.metadata_json})
            return

        # Stage 2-4: Bounded multi-step Planner + Deterministic Validation + Execution Loop
        executed_steps: list[dict[str, Any]] = []
        failed_attempts: list[dict[str, Any]] = []
        all_validation_warnings: list[str] = []
        correction_count = 0
        discovery_count = 0
        working_history = list(context_bundle.history_messages)
        query_hint_text = " ".join([message, *expansions])
        hydrated_op_ids: set[str] = {h.operation.operation_id for h in candidates[:4]}
        if matched_playbook is not None:
            hydrated_op_ids.update(s["op"] for s in matched_playbook.steps if s.get("op"))
        llm_candidates = _format_candidates_for_llm(
            candidates,
            query_hint=query_hint_text,
            hydrate_limit=4,
            extra_hydrate_ids=hydrated_op_ids,
        )
        candidates_tokens = estimate_tokens(
            json.dumps(llm_candidates, separators=(",", ":"), default=str)
        )
        candidates_dirty = True
        workflow_meta["token_optimization"] = {
            "prompt_mode": "tiered_progressive_kv",
            "hydrated_count": sum(1 for c in llm_candidates if not c.get("_stub")),
            "stub_count": sum(1 for c in llm_candidates if c.get("_stub")),
            "cached_input_tokens": 0,
            "token_source": "estimated",
        }
        default_exec_mode = (
            "live"
            if (user_session is not None and settings.p6_live_enabled and settings.p6_base_url.strip())
            else ("mock" if not allow_env_p6_fallback else settings.default_execution_mode)
        )
        exec_mode = (requested_mode or default_exec_mode).lower()

        for step_idx in range(1, MAX_TOOL_STEPS + 1):
            yield _sse_event(
                "stage",
                {
                    "stage": "selecting",
                    "label": (
                        "Evaluating matching API operations..."
                        if step_idx == 1
                        else (
                            f"Refining API parameters after error (retry {correction_count}/{MAX_SELF_CORRECTIONS})..."
                            if failed_attempts and not executed_steps
                            else f"Planning follow-up API step ({step_idx}/{MAX_TOOL_STEPS})..."
                        )
                    ),
                },
            )

            difficulty, route_reason = classify_request_difficulty(
                message,
                step_idx=step_idx,
                has_failures=bool(failed_attempts),
                has_expansions=bool(expansions),
            )
            route_dec = route_ai_target(
                profile=active_profile_mode,
                difficulty=difficulty,
                reason=route_reason,
            )
            workflow_meta["routing"] = {
                "difficulty": route_dec.difficulty,
                "reason": route_dec.reason,
                "profile": route_dec.target.profile,
                "model": route_dec.target.model,
            }

            selection_payload: dict[str, Any] = {
                "user_request": message,
                "step": step_idx,
                "conversation_summary": context_bundle.summary_json,
                "execution_memory": context_bundle.execution_memory,
                "already_executed_this_turn": [
                    {
                        "operation_id": s["execution"]["operation_id"],
                        "query_params": s["execution"]["query_params"],
                        "summary": build_execution_response_summary(s["execution"]["response_data"]),
                    }
                    for s in executed_steps
                ],
                "candidates": (
                    llm_candidates
                    if (step_idx == 1 or candidates_dirty)
                    else [{"operation_id": c["operation_id"], "path": c.get("path")} for c in llm_candidates]
                ),
            }
            if failed_attempts:
                selection_payload["failed_attempts_this_turn"] = failed_attempts
            if matched_playbook is not None and step_idx == 1:
                selection_payload["playbook"] = matched_playbook.prompt_guide
            candidates_dirty = False
            planner_res: PlannerCallResult = await select_operation_with_llm(
                system_prompt=SELECTION_SYSTEM_PROMPT,
                user_prompt=json.dumps(selection_payload, separators=(",", ":"), default=str),
                history_messages=working_history,
                ai_profile=active_profile_mode,
                model_override=(
                    route_dec.target.model if route_dec.target.profile == "local" else None
                ),
            )
            if getattr(planner_res, "cached_input_tokens", 0):
                workflow_meta["token_optimization"]["cached_input_tokens"] += (
                    planner_res.cached_input_tokens
                )
            if getattr(planner_res, "token_source", "estimated") == "provider":
                workflow_meta["token_optimization"]["token_source"] = "provider"
            if planner_res.fallback_used:
                active_profile_mode = "local"
                workflow_meta["active_profile"] = "local"
                workflow_meta["fallback_used"] = True
                yield _sse_event(
                    "stage",
                    {
                        "stage": "selecting",
                        "label": "Third-party limit reached — switched automatically to local AI...",
                    },
                )
            else:
                workflow_meta["active_profile"] = planner_res.profile

            decision: OperationSelectionDecision = planner_res.decision
            workflow_meta["intent_summary"] = decision.intent_summary

            decision_entry: dict[str, Any] = {
                "step": step_idx,
                "action": decision.action,
                "intent_summary": decision.intent_summary,
                "selected_operation_id": decision.selected_operation_id,
                "path_params": decision.path_params,
                "query_params": decision.query_params,
                "continue_chain": decision.continue_chain,
                "reason": decision.reason,
                "clarification_question": decision.clarification_question,
                "conversational_reply": decision.conversational_reply,
                "profile": planner_res.profile,
                "provider": planner_res.provider,
                "model": planner_res.model,
                "fallback_used": planner_res.fallback_used,
                "retry_count": planner_res.retry_count,
                "duration_ms": planner_res.duration_ms,
                "estimated_input_tokens": planner_res.estimated_input_tokens,
                "estimated_output_tokens": planner_res.estimated_output_tokens,
                "cached_input_tokens": getattr(planner_res, "cached_input_tokens", 0),
                "token_source": getattr(planner_res, "token_source", "estimated"),
                "difficulty": route_dec.difficulty,
                "route_reason": route_dec.reason,
                "thinking": planner_res.reasoning_trace,
                "raw_decision_preview": planner_res.raw_output_preview,
                "outcome": "pending",
                "validation_warnings": [],
                "error": None,
            }
            decision_trace.append(decision_entry)
            workflow_meta["decision_trace"] = decision_trace

            if planner_res.fallback_used:
                _record_llm_log(
                    db,
                    conversation_id=conv.id,
                    provider=initial_target.provider,
                    model=initial_target.model,
                    purpose="planner_fallback_trigger",
                    message_count=planner_res.message_count,
                    estimated_input_tokens=planner_res.estimated_input_tokens,
                    estimated_output_tokens=0,
                    summary_version=context_bundle.summary_version,
                    tool_calls=[],
                    tool_status="rate_limited",
                    error_message=planner_res.fallback_reason,
                )

            _record_llm_log(
                db,
                conversation_id=conv.id,
                provider=planner_res.provider,
                model=planner_res.model,
                purpose="planner",
                message_count=planner_res.message_count,
                estimated_input_tokens=planner_res.estimated_input_tokens,
                estimated_output_tokens=planner_res.estimated_output_tokens,
                summary_version=context_bundle.summary_version,
                tool_calls=[
                    {
                        "step": step_idx,
                        "action": decision.action,
                        "operation_id": decision.selected_operation_id,
                        "path_params": decision.path_params,
                        "query_params": decision.query_params,
                        "reason": (decision.reason or "")[:300],
                    }
                ],
                tool_status=decision.action,
                retry_count=planner_res.retry_count,
                duration_ms=planner_res.duration_ms,
            )

            # Done chaining after prior steps
            if decision.action == "done" and executed_steps:
                decision_entry["outcome"] = "done"
                break

            # Mid-turn dynamic registry discovery when planner needs additional endpoints
            if (
                decision.action == "discover"
                and discovery_count < MAX_DISCOVERY_CALLS
                and step_idx < MAX_TOOL_STEPS
            ):
                discovery_count += 1
                disc_q = (decision.discovery_query or decision.intent_summary or message).strip()
                disc_expansions = expand_business_query(disc_q)
                more_hits = _retrieve_candidates(
                    db,
                    query=disc_q,
                    system_name=system_name,
                    extra_queries=disc_expansions,
                )
                existing_ids = {c.operation.id for c in candidates}
                new_hits = [h for h in more_hits if h.operation.id not in existing_ids]
                merged_candidates = [*more_hits, *[c for c in candidates if c.operation.id not in {m.operation.id for m in more_hits}]]
                candidates = merged_candidates[:14]
                hydrated_op_ids.update(h.operation.operation_id for h in more_hits[:4])
                query_hint_text = " ".join([query_hint_text, disc_q, *disc_expansions])
                llm_candidates = _format_candidates_for_llm(
                    candidates,
                    query_hint=query_hint_text,
                    hydrate_limit=4,
                    extra_hydrate_ids=hydrated_op_ids,
                )
                candidates_dirty = True
                candidate_summaries = [
                    {
                        "id": str(h.operation.id),
                        "operation_id": h.operation.operation_id,
                        "http_method": h.operation.http_method,
                        "endpoint_path": h.operation.endpoint_path,
                        "summary": h.operation.summary,
                        "semantic_score": h.semantic_score,
                        "keyword_score": h.keyword_score,
                        "hybrid_score": h.hybrid_score,
                    }
                    for h in candidates
                ]
                workflow_meta["candidates"] = candidate_summaries
                decision_entry["outcome"] = "discovered"
                decision_entry["discovery_query"] = disc_q
                decision_entry["discovered_operations"] = [
                    h.operation.operation_id for h in new_hits[:8]
                ]
                yield _sse_event("candidates", {"candidates": candidate_summaries})
                yield _sse_event(
                    "stage",
                    {
                        "stage": "retrieving",
                        "label": f"Discovered {len(new_hits)} additional operation(s) for '{disc_q}'...",
                    },
                )
                continue

            # Non-executable decision on step 1 (chat / done-from-memory / clarify / unsupported)
            if decision.action != "execute" or not decision.selected_operation_id:
                if executed_steps:
                    decision_entry["outcome"] = "done"
                    break
                decision_entry["outcome"] = decision.action

                has_prior_memory = bool(
                    context_bundle.execution_memory
                    or (context_bundle.summary_json or {}).get("executed_operations")
                )
                should_generate_memory_reply = (
                    decision.action in ("chat", "done")
                    and not (decision.conversational_reply or "").strip()
                    and (decision.action == "done" or has_prior_memory)
                )

                if should_generate_memory_reply:
                    workflow_meta["candidates"] = []
                    workflow_meta["plan"] = {
                        "action": decision.action,
                        "intent_summary": decision.intent_summary,
                        "reason": decision.reason,
                    }
                    yield _sse_event("candidates", {"candidates": []})
                    yield _sse_event("plan", workflow_meta["plan"])
                    yield _sse_event(
                        "stage",
                        {"stage": "summarizing", "label": "Answering from conversation memory..."},
                    )
                    memory_payload = json.dumps(
                        {
                            "user_request": message,
                            "conversation_summary": context_bundle.summary_json,
                            "execution_memory": context_bundle.execution_memory,
                            "planner_note": decision.reason,
                        },
                        indent=2,
                        default=str,
                    )[:12000]
                    explainer_start = time.perf_counter_ns()
                    explainer_target = settings.resolve_ai_target(active_profile_mode)
                    mem_telemetry: dict[str, Any] = {}
                    mem_est_in = estimate_messages_tokens(
                        [
                            {"role": "system", "content": EXPLANATION_SYSTEM_PROMPT},
                            *working_history[-6:],
                            {"role": "user", "content": memory_payload},
                        ]
                    )
                    mem_chunks: list[str] = []
                    async for delta in stream_text_response(
                        system_prompt=EXPLANATION_SYSTEM_PROMPT,
                        user_prompt=memory_payload,
                        history_messages=working_history[-6:],
                        ai_profile=active_profile_mode,
                        telemetry_out=mem_telemetry,
                    ):
                        mem_chunks.append(delta)
                        yield _sse_event("token", {"delta": delta})
                    reply_text = "".join(mem_chunks).strip() or (
                        decision.reason or "Unable to answer from conversation memory."
                    )
                    explainer_ms = max(1, (time.perf_counter_ns() - explainer_start) // 1_000_000)
                    mem_in = int(mem_telemetry.get("input_tokens") or mem_est_in)
                    mem_out = int(mem_telemetry.get("output_tokens") or estimate_tokens(reply_text))
                    _record_llm_log(
                        db,
                        conversation_id=conv.id,
                        provider=explainer_target.provider,
                        model=explainer_target.model,
                        purpose="explainer_memory",
                        message_count=len(working_history[-6:]) + 2,
                        estimated_input_tokens=mem_in,
                        estimated_output_tokens=mem_out,
                        summary_version=context_bundle.summary_version,
                        tool_calls=[],
                        tool_status=decision.action,
                        duration_ms=explainer_ms,
                    )
                    _finalize_context_trace(
                        workflow_meta,
                        decision_trace=decision_trace,
                        explainer_trace={
                            "provider": explainer_target.provider,
                            "model": explainer_target.model,
                            "estimated_input_tokens": mem_in,
                            "estimated_output_tokens": mem_out,
                            "cached_input_tokens": int(mem_telemetry.get("cached_input_tokens") or 0),
                            "token_source": str(mem_telemetry.get("token_source") or "estimated"),
                            "duration_ms": explainer_ms,
                        },
                        model_context_window=(
                            settings.ollama_num_ctx if explainer_target.profile == "local" else 128000
                        ),
                        sys_prompt_tokens=sys_prompt_tokens,
                        candidates_tokens=candidates_tokens,
                    )
                    assistant_msg = Message(
                        id=uuid.uuid4(),
                        conversation_id=conv.id,
                        role="assistant",
                        content=reply_text,
                        metadata_json={**workflow_meta, "status": "ok"},
                    )
                    db.add(assistant_msg)
                    db.commit()
                    update_rolling_summary(db, conv, force=True)
                    yield _sse_event(
                        "done",
                        {"message_id": str(assistant_msg.id), "metadata": assistant_msg.metadata_json},
                    )
                    return

                if decision.action == "chat":
                    reply_text = (
                        decision.conversational_reply
                        or decision.reason
                        or "Hello! I'm **Primavera AI**, your assistant for discovering and querying Oracle Primavera P6 REST APIs. Try asking me to list projects, activities, calendars, milestones, or project documents."
                    )
                    workflow_meta["candidates"] = []
                    workflow_meta["plan"] = {
                        "action": "chat",
                        "intent_summary": decision.intent_summary,
                        "reason": decision.reason,
                    }
                    yield _sse_event("candidates", {"candidates": []})
                    yield _sse_event("plan", workflow_meta["plan"])
                else:
                    reply_text = (
                        decision.clarification_question
                        if decision.action == "clarify" and decision.clarification_question
                        else decision.reason
                        or "I could not identify a matching read-only GET operation in the registered OpenAPI specification."
                    )
                    workflow_meta["plan"] = {
                        "action": decision.action,
                        "intent_summary": decision.intent_summary,
                        "reason": decision.reason,
                    }
                    yield _sse_event("plan", workflow_meta["plan"])

                _finalize_context_trace(
                    workflow_meta,
                    decision_trace=decision_trace,
                    explainer_trace=None,
                    model_context_window=(
                        settings.ollama_num_ctx
                        if workflow_meta.get("active_profile") == "local"
                        else 128000
                    ),
                    sys_prompt_tokens=sys_prompt_tokens,
                    candidates_tokens=candidates_tokens,
                )
                assistant_msg = Message(
                    id=uuid.uuid4(),
                    conversation_id=conv.id,
                    role="assistant",
                    content=reply_text,
                    metadata_json={**workflow_meta, "status": decision.action},
                )
                db.add(assistant_msg)
                db.commit()
                update_rolling_summary(db, conv)
                yield _sse_event("token", {"delta": reply_text})
                yield _sse_event(
                    "done",
                    {"message_id": str(assistant_msg.id), "metadata": assistant_msg.metadata_json},
                )
                return

            # Stage 3: Deterministic Registry & Schema Validation
            yield _sse_event(
                "stage",
                {
                    "stage": "validating",
                    "label": f"Validating {decision.selected_operation_id} against OpenAPI schema...",
                },
            )
            await asyncio.sleep(0)

            can_retry = correction_count < MAX_SELF_CORRECTIONS and step_idx < MAX_TOOL_STEPS
            try:
                selected_op = get_operation_by_id(
                    db, operation_id=decision.selected_operation_id, system_name=system_name
                )
                if selected_op is None:
                    raise ValidationError(
                        f"LLM selected unknown operation_id '{decision.selected_operation_id}' not found in registry."
                    )

                validated = validate_operation_and_args(
                    selected_op,
                    path_params=decision.path_params,
                    query_params=decision.query_params,
                )
                call_sig = (
                    selected_op.operation_id,
                    validated.resolved_path,
                    json.dumps(validated.query_params, sort_keys=True, default=str),
                )
                failed_sigs = {
                    (
                        a["operation_id"],
                        a.get("endpoint_path"),
                        json.dumps(a.get("query_params") or {}, sort_keys=True, default=str),
                    ): a
                    for a in failed_attempts
                }
                if call_sig in failed_sigs:
                    prev_fail = failed_sigs[call_sig]
                    raise ValidationError(
                        f"Repeated identical failed call for {selected_op.operation_id} "
                        f"({prev_fail.get('error', 'previous error')[:160]}). "
                        "Change query_params (omit Filter to list all rows, scope by ProjectObjectId, or use different Fields) or pick another operation."
                    )
            except ValidationError as val_exc:
                err_msg = str(val_exc)
                decision_entry["outcome"] = "validation_error"
                decision_entry["error"] = err_msg[:400]
                workflow_meta["plan"] = {
                    "action": "execute",
                    "operation_id": decision.selected_operation_id,
                    "resolved_path": selected_op.endpoint_path if selected_op else None,
                    "path_params": decision.path_params,
                    "query_params": decision.query_params,
                }
                val_attempt = {
                    "step": step_idx,
                    "operation_id": decision.selected_operation_id,
                    "http_method": selected_op.http_method if selected_op else "GET",
                    "endpoint_path": selected_op.endpoint_path if selected_op else None,
                    "query_params": decision.query_params,
                    "error": err_msg[:400],
                    "error_type": "validation",
                    "will_retry": bool(can_retry),
                    "retry_number": (correction_count + 1) if can_retry else None,
                }
                failed_attempts.append(val_attempt)
                workflow_meta["failed_steps"] = list(failed_attempts)
                failed_call_json = json.dumps(
                    {
                        "operation_id": decision.selected_operation_id,
                        "path_params": decision.path_params,
                        "query_params": decision.query_params,
                    }
                )
                failed_tool_json = json.dumps(
                    {
                        "operation_id": decision.selected_operation_id,
                        "status": "validation_error",
                        "error": err_msg[:400],
                    }
                )
                db.add(
                    Message(
                        id=uuid.uuid4(),
                        conversation_id=conv.id,
                        role="assistant_tool_call",
                        content=failed_call_json,
                        metadata_json={
                            "step": step_idx,
                            "operation_id": decision.selected_operation_id,
                            "status": "validation_error",
                        },
                    )
                )
                db.add(
                    Message(
                        id=uuid.uuid4(),
                        conversation_id=conv.id,
                        role="tool",
                        content=failed_tool_json,
                        metadata_json={
                            "step": step_idx,
                            "operation_id": decision.selected_operation_id,
                            "status": "validation_error",
                        },
                    )
                )
                db.commit()
                yield _sse_event("attempt_error", val_attempt)
                if not can_retry:
                    raise

                if decision.selected_operation_id:
                    hydrated_op_ids.add(decision.selected_operation_id)
                    llm_candidates = _format_candidates_for_llm(
                        candidates,
                        query_hint=query_hint_text,
                        hydrate_limit=4,
                        extra_hydrate_ids=hydrated_op_ids,
                    )
                    candidates_dirty = True

                correction_count += 1
                working_history.append(
                    {"role": "assistant", "type": "tool_call", "content": failed_call_json}
                )
                working_history.append({"role": "tool", "content": failed_tool_json})
                yield _sse_event(
                    "stage",
                    {
                        "stage": "validating",
                        "label": f"Schema validation caught parameter mismatch — self-correcting ({correction_count}/{MAX_SELF_CORRECTIONS})...",
                    },
                )
                continue

            if validated.warnings:
                decision_entry["validation_warnings"] = list(validated.warnings)
                all_validation_warnings.extend(validated.warnings)
                workflow_meta["validation_warnings"] = list(all_validation_warnings)

            call_sig = (
                selected_op.operation_id,
                validated.resolved_path,
                json.dumps(validated.query_params, sort_keys=True, default=str),
            )
            already_ran_sigs = {
                (
                    s["execution"]["operation_id"],
                    s["execution"]["resolved_path"],
                    json.dumps(s["execution"]["query_params"], sort_keys=True, default=str),
                )
                for s in executed_steps
            }
            if call_sig in already_ran_sigs and executed_steps:
                decision_entry["outcome"] = "skipped_duplicate"
                break

            plan_payload = {
                "action": "execute",
                "intent_summary": decision.intent_summary,
                "system_name": selected_op.system_name,
                "operation_id": selected_op.operation_id,
                "http_method": selected_op.http_method,
                "endpoint_path": selected_op.endpoint_path,
                "resolved_path": validated.resolved_path,
                "path_params": validated.path_params,
                "query_params": validated.query_params,
                "validation_warnings": validated.warnings,
                "reason": decision.reason,
            }
            workflow_meta["plan"] = plan_payload
            yield _sse_event("plan", plan_payload)

            # Persist assistant tool_call turn in messages
            tool_call_content = json.dumps(
                {
                    "operation_id": selected_op.operation_id,
                    "http_method": selected_op.http_method,
                    "endpoint_path": validated.resolved_path,
                    "path_params": validated.path_params,
                    "query_params": validated.query_params,
                }
            )
            db.add(
                Message(
                    id=uuid.uuid4(),
                    conversation_id=conv.id,
                    role="assistant_tool_call",
                    content=tool_call_content,
                    metadata_json={"step": step_idx, "operation_id": selected_op.operation_id},
                )
            )
            db.commit()

            # Stage 4: Controlled Execution
            yield _sse_event(
                "stage",
                {
                    "stage": "executing",
                    "label": f"Executing {selected_op.http_method} {validated.resolved_path} ({exec_mode} mode)...",
                },
            )

            try:
                exec_result = await execute_registered_operation(
                    db,
                    operation_id=selected_op.operation_id,
                    system_name=selected_op.system_name,
                    path_params=validated.path_params,
                    query_params=validated.query_params,
                    conversation_id=conv.id,
                    requested_mode=exec_mode,
                    user_session=user_session,
                    allow_env_fallback=allow_env_p6_fallback,
                )
            except ExecutionSecurityError as sec_exc:
                decision_entry["outcome"] = "security_error"
                decision_entry["error"] = str(sec_exc)[:400]
                error_tool_content = json.dumps(
                    {
                        "operation_id": selected_op.operation_id,
                        "endpoint_path": validated.resolved_path,
                        "status": "error",
                        "error": str(sec_exc)[:400],
                    }
                )
                db.add(
                    Message(
                        id=uuid.uuid4(),
                        conversation_id=conv.id,
                        role="tool",
                        content=error_tool_content,
                        metadata_json={
                            "step": step_idx,
                            "operation_id": selected_op.operation_id,
                            "status": "error",
                        },
                    )
                )
                db.commit()
                raise
            except ExecutionRuntimeError as exec_exc:
                err_msg = str(exec_exc)
                lowered_err = err_msg.lower()
                is_connectivity_err = any(
                    tok in lowered_err
                    for tok in (
                        "login handshake failed",
                        "connecttimeout",
                        "connecterror",
                        "readtimeout",
                        "pooltimeout",
                    )
                )
                step_can_retry = bool(can_retry and not is_connectivity_err)
                if is_connectivity_err:
                    recovery_hint = (
                        "Live P6 server could not be reached or login handshake timed out; verify network/VPN/server availability."
                    )
                elif "order by" in lowered_err or (
                    "OrderBy" in validated.query_params and "400" in err_msg
                ):
                    recovery_hint = (
                        "P6 rejected OrderBy (computed/summary fields are often disallowed in OrderBy). "
                        "Omit OrderBy completely and request Id/Name + numeric Summary*/Budget fields — rows are ranked automatically."
                    )
                elif "Filter" in validated.query_params:
                    recovery_hint = (
                        "P6 returned an error while using Filter. If Filter is optional, omit it to list all rows, "
                        "or verify exact field types (unquoted integer ObjectId vs quoted string Id)."
                    )
                elif any(
                    seg in validated.resolved_path.lower()
                    for seg in ("/activity", "/wbs", "/resourceassignment", "/activitystep")
                ):
                    recovery_hint = (
                        "Unfiltered child-resource scans can fail or time out on P6. Fetch parent project(s) first "
                        "(e.g., getProject for ObjectId and Summary* metrics) then filter by ProjectObjectId :eq: <int>."
                    )
                else:
                    recovery_hint = (
                        "Try simplifying Fields to core ID/Name/Summary metrics or discover an alternative operation."
                    )
                decision_entry["outcome"] = "execution_error"
                decision_entry["error"] = err_msg[:400]
                error_tool_content = json.dumps(
                    {
                        "operation_id": selected_op.operation_id,
                        "endpoint_path": validated.resolved_path,
                        "status": "error",
                        "error": err_msg[:400],
                        "recovery_hint": recovery_hint,
                    }
                )
                db.add(
                    Message(
                        id=uuid.uuid4(),
                        conversation_id=conv.id,
                        role="tool",
                        content=error_tool_content,
                        metadata_json={
                            "step": step_idx,
                            "operation_id": selected_op.operation_id,
                            "status": "error",
                        },
                    )
                )
                db.commit()
                exec_attempt = {
                    "step": step_idx,
                    "operation_id": selected_op.operation_id,
                    "http_method": selected_op.http_method,
                    "endpoint_path": validated.resolved_path,
                    "query_params": validated.query_params,
                    "error": err_msg[:400],
                    "recovery_hint": recovery_hint,
                    "error_type": "execution",
                    "will_retry": step_can_retry,
                    "retry_number": (correction_count + 1) if step_can_retry else None,
                }
                failed_attempts.append(exec_attempt)
                workflow_meta["failed_steps"] = list(failed_attempts)
                yield _sse_event("attempt_error", exec_attempt)
                if not step_can_retry:
                    raise

                if decision.selected_operation_id:
                    hydrated_op_ids.add(decision.selected_operation_id)
                    llm_candidates = _format_candidates_for_llm(
                        candidates,
                        query_hint=query_hint_text,
                        hydrate_limit=4,
                        extra_hydrate_ids=hydrated_op_ids,
                    )
                    candidates_dirty = True

                correction_count += 1
                working_history.append(
                    {"role": "assistant", "type": "tool_call", "content": tool_call_content}
                )
                working_history.append({"role": "tool", "content": error_tool_content})
                yield _sse_event(
                    "stage",
                    {
                        "stage": "executing",
                        "label": f"API call failed — retrying with corrected query ({correction_count}/{MAX_SELF_CORRECTIONS})...",
                    },
                )
                continue
            execution_payload = {
                "step": step_idx,
                "execution_id": str(exec_result.execution_id),
                "system_name": exec_result.system_name,
                "operation_id": exec_result.operation_id,
                "http_method": exec_result.http_method,
                "endpoint_path": exec_result.endpoint_path,
                "resolved_path": exec_result.resolved_path,
                "request_url_preview": exec_result.request_url_preview,
                "query_params": exec_result.query_params,
                "path_params": exec_result.path_params,
                "execution_mode": exec_result.execution_mode,
                "is_simulated": exec_result.is_simulated,
                "status_code": exec_result.status_code,
                "duration_ms": exec_result.duration_ms,
                "notice": exec_result.notice,
                "validation_warnings": validated.warnings,
                "response_data": exec_result.response_data,
            }
            decision_entry["outcome"] = "executed"
            decision_entry["status_code"] = exec_result.status_code
            decision_entry["execution_id"] = str(exec_result.execution_id)

            # Persist compact tool result turn in messages
            compact_tool_result = json.dumps(
                {
                    "operation_id": exec_result.operation_id,
                    "status_code": exec_result.status_code,
                    "is_simulated": exec_result.is_simulated,
                    "summary": build_execution_response_summary(exec_result.response_data),
                },
                default=str,
            )
            db.add(
                Message(
                    id=uuid.uuid4(),
                    conversation_id=conv.id,
                    role="tool",
                    content=compact_tool_result,
                    metadata_json={
                        "step": step_idx,
                        "execution_id": str(exec_result.execution_id),
                        "operation_id": exec_result.operation_id,
                    },
                )
            )
            db.commit()

            working_history.append(
                {"role": "assistant", "type": "tool_call", "content": tool_call_content}
            )
            working_history.append({"role": "tool", "content": compact_tool_result})

            executed_steps.append({"plan": plan_payload, "execution": execution_payload})
            workflow_meta["execution"] = execution_payload
            workflow_meta["tool_steps"] = executed_steps
            yield _sse_event("execution", execution_payload)

            if not decision.continue_chain:
                break

        # Refresh rolling summary before or after explanation
        conv = update_rolling_summary(db, conv, force=True)
        workflow_meta["summary_version"] = conv.summary_version

        computed_analytics = compute_turn_analytics(executed_steps)
        explainer_analytics: dict[str, Any] | None = None
        if computed_analytics:
            workflow_meta["computed_analytics"] = computed_analytics
            # Keep compact summary metrics in the LLM prompt; reserve raw slice rows for the React UI
            explainer_analytics = {
                k: v for k, v in computed_analytics.items() if k != "interactive_dataset"
            }

        # Stage 5: Streaming Natural-Language Explanation
        yield _sse_event("stage", {"stage": "summarizing", "label": "Generating explanation..."})
        explain_payload = {
            "user_request": message,
            "conversation_summary": conv.summary_json,
            "steps": [
                {
                    "operation_id": step["execution"]["operation_id"],
                    "http_method": step["execution"]["http_method"],
                    "endpoint_path": step["execution"]["resolved_path"],
                    "query_params": step["execution"]["query_params"],
                    "execution_mode": step["execution"]["execution_mode"],
                    "is_simulated": step["execution"]["is_simulated"],
                    "status_code": step["execution"]["status_code"],
                    "response_data": _shape_brief_data(
                        step["execution"]["response_data"][:60]
                        if isinstance(step["execution"]["response_data"], list)
                        else step["execution"]["response_data"]
                    ),
                    "total_records": (
                        len(step["execution"]["response_data"])
                        if isinstance(step["execution"]["response_data"], list)
                        else 1
                    ),
                    **(
                        {"analytical_highlights": highlights}
                        if (highlights := _build_analytical_highlights(step["execution"]["response_data"]))
                        else {}
                    ),
                }
                for step in executed_steps
            ],
            **({"failed_attempts": failed_attempts} if failed_attempts else {}),
            **({"computed_analytics": explainer_analytics} if explainer_analytics else {}),
            **(
                {"playbook_guidance": matched_playbook.explainer_guide}
                if matched_playbook is not None and matched_playbook.explainer_guide
                else {}
              ),
        }
        explain_prompt = _fit_explain_payload(explain_payload, max_chars=7000)
        explainer_start = time.perf_counter_ns()
        explainer_est_in = estimate_messages_tokens(
            [
                {"role": "system", "content": EXPLANATION_SYSTEM_PROMPT},
                *working_history[-4:],
                {"role": "user", "content": explain_prompt},
            ]
        )

        chunks: list[str] = []
        explainer_telemetry: dict[str, Any] = {}
        explainer_target = settings.resolve_ai_target(active_profile_mode)
        try:
            async for delta in stream_text_response(
                system_prompt=EXPLANATION_SYSTEM_PROMPT,
                user_prompt=explain_prompt,
                history_messages=working_history[-4:],
                ai_profile=active_profile_mode,
                telemetry_out=explainer_telemetry,
            ):
                chunks.append(delta)
                yield _sse_event("token", {"delta": delta})
        except AIRateLimitError as exc:
            if (
                not chunks
                and explainer_target.profile == "cloud"
                and settings.ai_auto_fallback_local
                and settings.local_ai_configured
            ):
                workflow_meta["active_profile"] = "local"
                workflow_meta["fallback_used"] = True
                yield _sse_event(
                    "stage",
                    {
                        "stage": "summarizing",
                        "label": "Third-party limit reached — streaming summary with local AI...",
                    },
                )
                explainer_target = settings.resolve_ai_target("local")
                async for delta in stream_text_response(
                    system_prompt=EXPLANATION_SYSTEM_PROMPT,
                    user_prompt=explain_prompt,
                    history_messages=working_history[-4:],
                    ai_profile="local",
                    telemetry_out=explainer_telemetry,
                ):
                    chunks.append(delta)
                    yield _sse_event("token", {"delta": delta})
                _record_llm_log(
                    db,
                    conversation_id=conv.id,
                    provider=initial_target.provider,
                    model=initial_target.model,
                    purpose="explainer_fallback_trigger",
                    message_count=len(working_history[-6:]) + 2,
                    estimated_input_tokens=explainer_est_in,
                    estimated_output_tokens=0,
                    summary_version=conv.summary_version,
                    tool_calls=[],
                    tool_status="rate_limited",
                    error_message=str(exc)[:300],
                )
            else:
                raise

        full_reply = "".join(chunks).strip() or "Execution completed."
        explainer_ms = max(1, (time.perf_counter_ns() - explainer_start) // 1_000_000)
        final_explainer_in = int(explainer_telemetry.get("input_tokens") or explainer_est_in)
        final_explainer_out = int(
            explainer_telemetry.get("output_tokens") or estimate_tokens(full_reply)
        )

        _record_llm_log(
            db,
            conversation_id=conv.id,
            provider=explainer_target.provider,
            model=explainer_target.model,
            purpose="explainer",
            message_count=len(working_history[-4:]) + 2,
            estimated_input_tokens=final_explainer_in,
            estimated_output_tokens=final_explainer_out,
            summary_version=conv.summary_version,
            tool_calls=[
                {"operation_id": s["execution"]["operation_id"]} for s in executed_steps
            ],
            tool_status="ok",
            duration_ms=explainer_ms,
        )
        _finalize_context_trace(
            workflow_meta,
            decision_trace=decision_trace,
            explainer_trace={
                "provider": explainer_target.provider,
                "model": explainer_target.model,
                "estimated_input_tokens": final_explainer_in,
                "estimated_output_tokens": final_explainer_out,
                "cached_input_tokens": int(explainer_telemetry.get("cached_input_tokens") or 0),
                "token_source": str(explainer_telemetry.get("token_source") or "estimated"),
                "duration_ms": explainer_ms,
            },
            model_context_window=(
                settings.ollama_num_ctx if explainer_target.profile == "local" else 128000
            ),
            sys_prompt_tokens=sys_prompt_tokens,
            candidates_tokens=candidates_tokens,
        )

        assistant_msg = Message(
            id=uuid.uuid4(),
            conversation_id=conv.id,
            role="assistant",
            content=full_reply,
            metadata_json=workflow_meta,
        )
        db.add(assistant_msg)
        db.commit()
        conv = update_rolling_summary(db, conv, force=True)
        workflow_meta["summary_version"] = conv.summary_version
        yield _sse_event(
            "done",
            {"message_id": str(assistant_msg.id), "metadata": workflow_meta},
        )

    except (ValidationError, ExecutionSecurityError, ExecutionRuntimeError, AIProviderError) as exc:
        err_text = str(exc)
        failed_plan = workflow_meta.get("plan") or {}
        failed_op = failed_plan.get("operation_id")
        failed_path = failed_plan.get("resolved_path") or failed_plan.get("endpoint_path")
        workflow_meta["status"] = "error"
        workflow_meta["error"] = err_text
        _finalize_context_trace(
            workflow_meta,
            decision_trace=decision_trace,
            explainer_trace=None,
            model_context_window=(
                settings.ollama_num_ctx
                if workflow_meta.get("active_profile") == "local"
                else 128000
            ),
            sys_prompt_tokens=sys_prompt_tokens,
            candidates_tokens=candidates_tokens,
        )
        _record_llm_log(
            db,
            conversation_id=conv.id,
            provider=initial_target.provider,
            model=initial_target.model,
            purpose="orchestration",
            message_count=len(context_bundle.history_messages) + 1,
            estimated_input_tokens=context_bundle.estimated_tokens,
            estimated_output_tokens=0,
            summary_version=context_bundle.summary_version,
            tool_calls=[{"operation_id": failed_op}] if failed_op else [],
            tool_status="error",
            error_message=err_text[:400],
        )
        op_context = (
            f" during `{failed_op}` (`{failed_path}`)"
            if failed_op and failed_path
            else ""
        )
        assistant_msg = Message(
            id=uuid.uuid4(),
            conversation_id=conv.id,
            role="assistant",
            content=f"Unable to complete request{op_context}: {err_text}",
            metadata_json=workflow_meta,
        )
        db.add(assistant_msg)
        db.commit()
        update_rolling_summary(db, conv, force=True)
        yield _sse_event("error", {"message": err_text, "metadata": workflow_meta})
        yield _sse_event("done", {"message_id": str(assistant_msg.id), "metadata": workflow_meta})
