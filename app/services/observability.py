from __future__ import annotations

import uuid
from collections import defaultdict
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import ApiExecutionLog, Conversation, LlmCallLog, Message


def _percentile(values: list[int], pct: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return int(ordered[idx])


def build_metrics_dashboard(
    db: Session,
    *,
    conversation_id: uuid.UUID | None = None,
    limit: int = 30,
) -> dict[str, Any]:
    """Aggregate LLM token/latency metrics, API reliability stats, and turn-level waterfall traces."""
    llm_stmt = select(LlmCallLog).order_by(LlmCallLog.created_at.desc())
    exec_stmt = select(ApiExecutionLog).order_by(ApiExecutionLog.created_at.desc())
    assistant_stmt = (
        select(Message)
        .where(Message.role == "assistant")
        .order_by(Message.created_at.desc())
        .limit(limit)
    )

    if conversation_id is not None:
        llm_stmt = llm_stmt.where(LlmCallLog.conversation_id == conversation_id)
        exec_stmt = exec_stmt.where(ApiExecutionLog.conversation_id == conversation_id)
        assistant_stmt = assistant_stmt.where(Message.conversation_id == conversation_id)

    llm_logs = list(db.scalars(llm_stmt.limit(500)))
    exec_logs = list(db.scalars(exec_stmt.limit(500)))
    assistant_msgs = list(db.scalars(assistant_stmt))

    conv_ids = list({m.conversation_id for m in assistant_msgs})
    convs_by_id: dict[uuid.UUID, Conversation] = {}
    msgs_by_conv: dict[uuid.UUID, list[Message]] = defaultdict(list)
    if conv_ids:
        for c in db.scalars(select(Conversation).where(Conversation.id.in_(conv_ids))):
            convs_by_id[c.id] = c
        for m in db.scalars(
            select(Message)
            .where(Message.conversation_id.in_(conv_ids))
            .order_by(Message.created_at.asc())
        ):
            msgs_by_conv[m.conversation_id].append(m)

    total_in = sum(l.estimated_input_tokens or 0 for l in llm_logs)
    total_out = sum(l.estimated_output_tokens or 0 for l in llm_logs)
    llm_durations = [l.duration_ms for l in llm_logs if (l.duration_ms or 0) > 0]
    fallback_count = sum(
        1 for l in llm_logs if (l.purpose or "").endswith("_fallback_trigger") or l.tool_status == "rate_limited"
    )

    api_success_count = sum(1 for e in exec_logs if e.success)
    api_failure_count = len(exec_logs) - api_success_count
    api_durations = [e.duration_ms for e in exec_logs if (e.duration_ms or 0) > 0]

    # Model breakdown
    by_model: dict[tuple[str, str], dict[str, Any]] = {}
    for l in llm_logs:
        key = (l.provider, l.model)
        bucket = by_model.setdefault(
            key,
            {
                "provider": l.provider,
                "model": l.model,
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "durations": [],
                "fallback_triggers": 0,
            },
        )
        bucket["calls"] += 1
        bucket["input_tokens"] += l.estimated_input_tokens or 0
        bucket["output_tokens"] += l.estimated_output_tokens or 0
        if (l.duration_ms or 0) > 0:
            bucket["durations"].append(l.duration_ms)
        if (l.purpose or "").endswith("_fallback_trigger"):
            bucket["fallback_triggers"] += 1

    model_breakdown = [
        {
            "provider": b["provider"],
            "model": b["model"],
            "calls": b["calls"],
            "input_tokens": b["input_tokens"],
            "output_tokens": b["output_tokens"],
            "total_tokens": b["input_tokens"] + b["output_tokens"],
            "avg_latency_ms": (
                round(sum(b["durations"]) / len(b["durations"])) if b["durations"] else 0
            ),
            "fallback_triggers": b["fallback_triggers"],
        }
        for b in sorted(by_model.values(), key=lambda x: x["calls"], reverse=True)
    ]

    # Endpoint operation breakdown
    by_op: dict[str, dict[str, Any]] = {}
    for e in exec_logs:
        bucket = by_op.setdefault(
            e.operation_id,
            {
                "operation_id": e.operation_id,
                "http_method": e.http_method,
                "endpoint_path": e.endpoint_path,
                "calls": 0,
                "success_count": 0,
                "failure_count": 0,
                "durations": [],
            },
        )
        bucket["calls"] += 1
        if e.success:
            bucket["success_count"] += 1
        else:
            bucket["failure_count"] += 1
        if (e.duration_ms or 0) > 0:
            bucket["durations"].append(e.duration_ms)

    operation_breakdown = [
        {
            "operation_id": b["operation_id"],
            "http_method": b["http_method"],
            "endpoint_path": b["endpoint_path"],
            "calls": b["calls"],
            "success_count": b["success_count"],
            "failure_count": b["failure_count"],
            "avg_latency_ms": (
                round(sum(b["durations"]) / len(b["durations"])) if b["durations"] else 0
            ),
        }
        for b in sorted(by_op.values(), key=lambda x: x["calls"], reverse=True)[:12]
    ]

    # Turn-by-turn traces paired with user prompts & context metrics
    settings = get_settings()
    turns: list[dict[str, Any]] = []
    context_tokens_list: list[int] = []
    context_window_list: list[int] = []
    memory_tokens_list: list[int] = []
    context_pct_list: list[float] = []
    self_correction_count = 0

    for am in assistant_msgs:
        meta = am.metadata_json or {}
        conv_msgs = msgs_by_conv.get(am.conversation_id, [])
        user_prompt = ""
        for idx, cm in enumerate(conv_msgs):
            if cm.id == am.id:
                for back in range(idx - 1, -1, -1):
                    if conv_msgs[back].role == "user":
                        user_prompt = conv_msgs[back].content
                        break
                break

        decision_trace = meta.get("decision_trace") or []
        explainer_trace = meta.get("explainer_trace") or {}
        tool_steps = meta.get("tool_steps") or []
        failed_steps = meta.get("failed_steps") or []
        context_trace = dict(meta.get("context_trace") or {})

        if failed_steps and tool_steps and meta.get("status") != "error":
            self_correction_count += 1

        turn_in = sum(int(d.get("estimated_input_tokens") or 0) for d in decision_trace) + int(
            explainer_trace.get("estimated_input_tokens") or 0
        )
        turn_out = sum(int(d.get("estimated_output_tokens") or 0) for d in decision_trace) + int(
            explainer_trace.get("estimated_output_tokens") or 0
        )
        turn_llm_ms = sum(int(d.get("duration_ms") or 0) for d in decision_trace) + int(
            explainer_trace.get("duration_ms") or 0
        )
        turn_api_ms = sum(int((s.get("execution") or {}).get("duration_ms") or 0) for s in tool_steps)

        est_mem = int(context_trace.get("estimated_tokens") or 0)
        default_window = (
            settings.ollama_num_ctx if meta.get("active_profile") == "local" else 128000
        )
        model_ctx_window = int(context_trace.get("model_context_window") or default_window)
        peak_prompt = int(context_trace.get("peak_prompt_tokens") or 0) or max(
            [int(d.get("estimated_input_tokens") or 0) for d in decision_trace]
            + (
                [int(explainer_trace.get("estimated_input_tokens") or 0)]
                if explainer_trace
                else []
            ),
            default=est_mem,
        )
        if context_trace:
            context_trace.setdefault("model_context_window", model_ctx_window)
            context_trace.setdefault("peak_prompt_tokens", peak_prompt)

        ctx_pct = (
            round(min(100.0, (peak_prompt / model_ctx_window) * 100.0), 1)
            if model_ctx_window > 0 and peak_prompt > 0
            else 0.0
        )
        if peak_prompt > 0:
            context_tokens_list.append(peak_prompt)
            context_window_list.append(model_ctx_window)
            context_pct_list.append(ctx_pct)
        if est_mem > 0:
            memory_tokens_list.append(est_mem)

        conv_obj = convs_by_id.get(am.conversation_id)
        turns.append(
            {
                "message_id": str(am.id),
                "conversation_id": str(am.conversation_id),
                "conversation_title": conv_obj.title if conv_obj else "Conversation",
                "created_at": am.created_at.isoformat() if am.created_at else None,
                "user_prompt": user_prompt,
                "assistant_reply": am.content,
                "status": meta.get("status") or "ok",
                "active_profile": meta.get("active_profile"),
                "fallback_used": bool(meta.get("fallback_used")),
                "llm_input_tokens": turn_in,
                "llm_output_tokens": turn_out,
                "llm_latency_ms": turn_llm_ms,
                "api_latency_ms": turn_api_ms,
                "peak_prompt_tokens": peak_prompt,
                "model_context_window": model_ctx_window,
                "context_utilization_pct": ctx_pct,
                "metadata": {**meta, **({"context_trace": context_trace} if context_trace else {})},
            }
        )

    convs_list = [
        {
            "id": str(c.id),
            "title": c.title,
            "summary_version": c.summary_version,
            "updated_at": c.updated_at.isoformat() if c.updated_at else None,
        }
        for c in db.scalars(select(Conversation).order_by(Conversation.updated_at.desc()).limit(30))
    ]

    return {
        "overview": {
            "total_turns": len(assistant_msgs),
            "total_llm_calls": len(llm_logs),
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": total_in + total_out,
            "avg_llm_latency_ms": round(sum(llm_durations) / len(llm_durations)) if llm_durations else 0,
            "p95_llm_latency_ms": _percentile(llm_durations, 95),
            "total_api_calls": len(exec_logs),
            "api_success_count": api_success_count,
            "api_failure_count": api_failure_count,
            "api_success_rate": (
                round((api_success_count / len(exec_logs)) * 100.0, 1) if exec_logs else 100.0
            ),
            "avg_api_latency_ms": round(sum(api_durations) / len(api_durations)) if api_durations else 0,
            "self_correction_count": self_correction_count,
            "fallback_count": fallback_count,
            "avg_context_tokens": (
                round(sum(context_tokens_list) / len(context_tokens_list)) if context_tokens_list else 0
            ),
            "avg_context_window": (
                round(sum(context_window_list) / len(context_window_list))
                if context_window_list
                else settings.ollama_num_ctx
            ),
            "avg_memory_tokens": (
                round(sum(memory_tokens_list) / len(memory_tokens_list)) if memory_tokens_list else 0
            ),
            "avg_context_utilization_pct": (
                round(sum(context_pct_list) / len(context_pct_list), 1) if context_pct_list else 0.0
            ),
        },
        "model_breakdown": model_breakdown,
        "operation_breakdown": operation_breakdown,
        "conversations": convs_list,
        "turns": turns,
    }
