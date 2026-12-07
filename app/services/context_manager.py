from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import ApiExecutionLog, Conversation, Message

_STOPWORDS = {
    "a", "an", "the", "to", "of", "for", "in", "on", "at", "by", "from", "with",
    "and", "or", "is", "are", "was", "were", "be", "been", "show", "me", "find",
    "get", "list", "all", "my", "please", "can", "you", "i", "that", "this",
}


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        total += 4 + estimate_tokens(str(msg.get("role", ""))) + estimate_tokens(
            str(msg.get("content", ""))
        )
    return total


def _tokenize(text: str) -> set[str]:
    return {
        t
        for t in re.findall(r"[a-zA-Z0-9_]+", text.lower())
        if len(t) > 1 and t not in _STOPWORDS
    }


def _group_message_units(msgs: list[Message]) -> list[list[Message]]:
    """Group messages into atomic units so assistant_tool_call + tool pairs stay together."""
    units: list[list[Message]] = []
    i = 0
    while i < len(msgs):
        current = msgs[i]
        if current.role == "assistant_tool_call":
            unit = [current]
            j = i + 1
            while j < len(msgs) and msgs[j].role in ("assistant_tool_call", "tool"):
                unit.append(msgs[j])
                j += 1
            units.append(unit)
            i = j
        else:
            units.append([current])
            i += 1
    return units


def _message_to_llm_dict(msg: Message) -> dict[str, Any]:
    if msg.role == "assistant_tool_call":
        return {
            "role": "assistant",
            "type": "tool_call",
            "content": msg.content,
        }
    if msg.role == "tool":
        return {
            "role": "tool",
            "content": msg.content,
        }
    return {
        "role": msg.role,
        "content": msg.content,
    }


def update_rolling_summary(db: Session, conv: Conversation, *, force: bool = False) -> Conversation:
    """Update structured rolling summary on Conversation without losing exact IDs or values."""
    msgs = list(
        db.scalars(
            select(Message)
            .where(Message.conversation_id == conv.id)
            .order_by(Message.created_at.asc())
        )
    )
    total_msgs = len(msgs)
    if not force and total_msgs - conv.summarized_message_count < 2:
        return conv

    logs = list(
        db.scalars(
            select(ApiExecutionLog)
            .where(ApiExecutionLog.conversation_id == conv.id)
            .order_by(ApiExecutionLog.created_at.asc())
        )
    )

    active_entities: list[dict[str, Any]] = []
    seen_entity_keys: set[str] = set()
    executed_operations: list[dict[str, Any]] = []

    for log in logs[-12:]:
        summary = log.response_summary or {}
        record_count = summary.get("record_count")
        op_entry: dict[str, Any] = {
            "operation_id": log.operation_id,
            "http_method": log.http_method,
            "endpoint_path": log.endpoint_path,
            "params": log.request_params,
            "status_code": log.status_code,
            "success": log.success,
            "record_count": record_count,
            "is_simulated": log.is_simulated,
            "timestamp": log.created_at.isoformat() if log.created_at else None,
        }
        if not log.success and log.error_message:
            op_entry["error_message"] = log.error_message[:300]
        executed_operations.append(op_entry)
        for ent in summary.get("sample_entities") or []:
            if not isinstance(ent, dict):
                continue
            dedup_id = ent.get("ObjectId") or ent.get("Id") or ent.get("Name")
            dedup_key = f"{log.operation_id}:{dedup_id}"
            if dedup_key in seen_entity_keys:
                continue
            seen_entity_keys.add(dedup_key)
            active_entities.append({"source_operation": log.operation_id, **ent})

    # Keep most recent 25 unique entities so exact IDs stay available in long conversations
    active_entities = active_entities[-25:]

    user_constraints: list[str] = []
    key_topics: list[str] = []
    for m in msgs:
        if m.role == "user":
            text = m.content.strip()
            if text and text not in key_topics:
                key_topics.append(text[:140])
            lowered = text.lower()
            if any(k in lowered for k in ("filter", "only", "fields", "order", "sort", "status", "project")):
                if text[:160] not in user_constraints:
                    user_constraints.append(text[:160])

    new_summary = {
        "active_entities": active_entities,
        "executed_operations": executed_operations[-10:],
        "user_constraints": user_constraints[-6:],
        "recent_topics": key_topics[-6:],
    }

    conv.summary_json = new_summary
    conv.summary_version = (conv.summary_version or 0) + 1
    conv.summarized_message_count = total_msgs
    db.add(conv)
    db.commit()
    db.refresh(conv)
    return conv


def retrieve_relevant_execution_memory(
    db: Session,
    *,
    conversation_id: uuid.UUID,
    query: str,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Retrieve relevant prior API executions (including failures) without dumping huge payloads."""
    logs = list(
        db.scalars(
            select(ApiExecutionLog)
            .where(ApiExecutionLog.conversation_id == conversation_id)
            .order_by(ApiExecutionLog.created_at.desc())
            .limit(15)
        )
    )
    if not logs:
        return []

    query_tokens = _tokenize(query)
    error_query_tokens = {"error", "fail", "failed", "failure", "issue", "why", "wrong", "retry"}
    asking_about_error = bool(query_tokens & error_query_tokens)

    scored: list[tuple[float, ApiExecutionLog]] = []
    for idx, log in enumerate(logs):
        recency_score = max(0.1, 1.0 - idx * 0.08)
        summary = log.response_summary or {}
        haystack = " ".join(
            [
                log.operation_id,
                log.endpoint_path,
                json.dumps(log.request_params or {}, default=str),
                json.dumps(summary.get("sample_entities") or [], default=str),
                log.error_message or "",
            ]
        )
        overlap = len(query_tokens & _tokenize(haystack))
        error_boost = 0.5 if (asking_about_error and not log.success) else 0.0
        score = recency_score + overlap * 0.6 + error_boost
        scored.append((score, log))

    scored.sort(key=lambda pair: pair[0], reverse=True)

    results: list[dict[str, Any]] = []
    for _, log in scored[:limit]:
        summary = log.response_summary or {}
        results.append(
            {
                "operation_id": log.operation_id,
                "endpoint_path": log.endpoint_path,
                "params": log.request_params,
                "success": log.success,
                "status_code": log.status_code,
                "error_message": log.error_message[:400] if log.error_message else None,
                "is_simulated": log.is_simulated,
                "record_count": summary.get("record_count"),
                "fields": summary.get("fields", []),
                "entities": (summary.get("sample_entities") or [])[:12],
                "timestamp": log.created_at.isoformat() if log.created_at else None,
            }
        )
    return results


@dataclass(slots=True)
class ContextBundle:
    conversation_id: uuid.UUID
    summary_version: int
    summary_json: dict[str, Any]
    history_messages: list[dict[str, Any]]
    execution_memory: list[dict[str, Any]]
    estimated_tokens: int
    total_stored_messages: int
    retrieved_older_count: int = 0
    trimmed_units_count: int = 0
    summary_tokens: int = 0
    execution_memory_tokens: int = 0
    history_tokens: int = 0
    token_budget: int = 3200
    warnings: list[str] = field(default_factory=list)


def build_context_bundle(
    db: Session,
    *,
    conv: Conversation,
    current_query: str,
    recent_unit_window: int = 4,
    token_budget: int = 3200,
) -> ContextBundle:
    """Reconstruct ordered, token-budgeted context preserving tool-call integrity."""
    msgs = list(
        db.scalars(
            select(Message)
            .where(Message.conversation_id == conv.id)
            .order_by(Message.created_at.asc())
        )
    )
    units = _group_message_units(msgs)
    summary_json = conv.summary_json or {}
    exec_memory = retrieve_relevant_execution_memory(
        db, conversation_id=conv.id, query=current_query, limit=3
    )

    summary_tokens = estimate_tokens(json.dumps(summary_json, default=str))
    execution_memory_tokens = estimate_tokens(json.dumps(exec_memory, default=str))
    base_tokens = summary_tokens + execution_memory_tokens
    remaining_budget = max(80, token_budget - base_tokens)

    recent_units = units[-recent_unit_window:] if units else []
    older_units = units[:-recent_unit_window] if len(units) > recent_unit_window else []

    # Always preserve the newest turns first (newest -> oldest), keeping tool pairs intact
    selected_recent: list[list[Message]] = []
    used_tokens = 0
    trimmed_units_count = 0
    for unit in reversed(recent_units):
        unit_dicts = [_message_to_llm_dict(m) for m in unit]
        unit_cost = estimate_messages_tokens(unit_dicts)
        if used_tokens + unit_cost <= remaining_budget or not selected_recent:
            selected_recent.append(unit)
            used_tokens += unit_cost
        else:
            trimmed_units_count += 1
    selected_recent.reverse()

    # Retrieve relevant older message units if budget allows
    selected_older: list[list[Message]] = []
    if older_units and used_tokens < remaining_budget:
        query_tokens = _tokenize(current_query)
        scored_older: list[tuple[int, int, list[Message]]] = []
        for idx, unit in enumerate(older_units):
            combined_text = " ".join(m.content for m in unit)
            overlap = len(query_tokens & _tokenize(combined_text))
            if overlap > 0:
                scored_older.append((overlap, idx, unit))
        scored_older.sort(key=lambda item: (item[0], item[1]), reverse=True)

        chosen_indices: list[tuple[int, list[Message]]] = []
        for _, idx, unit in scored_older[:3]:
            unit_dicts = [_message_to_llm_dict(m) for m in unit]
            unit_cost = estimate_messages_tokens(unit_dicts)
            if used_tokens + unit_cost <= remaining_budget:
                chosen_indices.append((idx, unit))
                used_tokens += unit_cost
        chosen_indices.sort(key=lambda pair: pair[0])
        selected_older = [unit for _, unit in chosen_indices]

    final_units = [*selected_older, *selected_recent]
    history_messages = [
        _message_to_llm_dict(m)
        for unit in final_units
        for m in unit
    ]

    warnings: list[str] = []
    if trimmed_units_count > 0:
        warnings.append(
            f"Trimmed {trimmed_units_count} older message unit(s) to stay within {token_budget}-token history budget; preserved in summary."
        )

    return ContextBundle(
        conversation_id=conv.id,
        summary_version=conv.summary_version or 0,
        summary_json=summary_json,
        history_messages=history_messages,
        execution_memory=exec_memory,
        estimated_tokens=base_tokens + used_tokens,
        total_stored_messages=len(msgs),
        retrieved_older_count=len(selected_older),
        trimmed_units_count=trimmed_units_count,
        summary_tokens=summary_tokens,
        execution_memory_tokens=execution_memory_tokens,
        history_tokens=used_tokens,
        token_budget=token_budget,
        warnings=warnings,
    )
