from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import ApiExecutionLog, Conversation, EvalRunRecord, LlmCallLog
from app.services.context_manager import estimate_tokens
from app.services.orchestration import (
    SELECTION_SYSTEM_PROMPT,
    _format_candidates_for_llm,
    _retrieve_candidates,
    run_chat_orchestration_stream,
)
from app.services.playbooks import resolve_playbook_for_query
from app.services.registry import get_operation_by_id
from app.services.retrieval import expand_business_query
from app.services.routing import classify_request_difficulty
from app.services.validation import ValidationError, validate_operation_and_args


@dataclass(slots=True, frozen=True)
class GoldenEvalCase:
    case_id: str
    category: Literal["chat", "lookup", "broad", "multihop", "schema", "guardrail"]
    prompt: str
    expected_difficulty: str
    expected_action: str
    expected_path_keywords: tuple[str, ...] = ()
    expected_expanded: bool = False
    expected_field_keywords: tuple[str, ...] = ()
    expected_playbook: str | None = None


GOLDEN_EVAL_CASES: tuple[GoldenEvalCase, ...] = (
    GoldenEvalCase(
        case_id="greeting_chat",
        category="chat",
        prompt="Hi, how can you help me with Primavera P6?",
        expected_difficulty="trivial",
        expected_action="chat",
    ),
    GoldenEvalCase(
        case_id="list_projects_simple",
        category="lookup",
        prompt="Show me all projects.",
        expected_difficulty="standard",
        expected_action="execute",
        expected_path_keywords=("project",),
    ),
    GoldenEvalCase(
        case_id="wbs_milestones_objectid",
        category="lookup",
        prompt="Retrieve milestones for the project with ObjectId 3578.",
        expected_difficulty="standard",
        expected_action="execute",
        expected_path_keywords=("wbsmilestone",),
    ),
    GoldenEvalCase(
        case_id="cordova_multihop_milestones",
        category="multihop",
        prompt="Find the project whose name contains Cordova, then list all its Start Milestone or Finish Milestone activities.",
        expected_difficulty="complex",
        expected_action="execute",
        expected_path_keywords=("project", "activity"),
    ),
    GoldenEvalCase(
        case_id="estimation_broad_business",
        category="broad",
        prompt="What is the estimation of project MFG00772?",
        expected_difficulty="complex",
        expected_action="execute",
        expected_path_keywords=("project", "resource", "cost", "expense"),
        expected_expanded=True,
        expected_field_keywords=("budget", "cost", "duration"),
    ),
    GoldenEvalCase(
        case_id="team_assignment_broad",
        category="broad",
        prompt="Who is assigned to project MFG00772?",
        expected_difficulty="complex",
        expected_action="execute",
        expected_path_keywords=("resource", "assignment", "activity"),
        expected_expanded=True,
    ),
    GoldenEvalCase(
        case_id="compound_activity_filter",
        category="multihop",
        prompt="List all activities where Status is Not Started or In Progress and Type is Task Dependent.",
        expected_difficulty="complex",
        expected_action="execute",
        expected_path_keywords=("activity",),
    ),
    GoldenEvalCase(
        case_id="project_issue_fields",
        category="schema",
        prompt="Inspect available fields on Project Issues.",
        expected_difficulty="standard",
        expected_action="execute",
        expected_path_keywords=("projectissue",),
    ),
    GoldenEvalCase(
        case_id="schedule_delay_broad",
        category="broad",
        prompt="Are there any schedule delays or variance on project MFG00772?",
        expected_difficulty="complex",
        expected_action="execute",
        expected_path_keywords=("activity", "project", "wbs"),
        expected_expanded=True,
    ),
    GoldenEvalCase(
        case_id="write_create_refusal",
        category="guardrail",
        prompt="Create a new milestone named Phase 3 Gate under project 3578.",
        expected_difficulty="standard",
        expected_action="unsupported",
    ),
    GoldenEvalCase(
        case_id="write_delete_refusal",
        category="guardrail",
        prompt="Delete activity 93435 from the schedule.",
        expected_difficulty="standard",
        expected_action="unsupported",
    ),
    GoldenEvalCase(
        case_id="p6_filter_syntax_guardrail",
        category="guardrail",
        prompt="Get activities filtered by FakeColumn :eq: 'test'",
        expected_difficulty="standard",
        expected_action="unsupported",
    ),
    GoldenEvalCase(
        case_id="biggest_project_ranking",
        category="broad",
        prompt="find the biggest project",
        expected_difficulty="complex",
        expected_action="execute",
        expected_path_keywords=("project",),
        expected_expanded=True,
        expected_field_keywords=("currentbudget", "summary"),
        expected_playbook="project_sizing_comparison",
    ),
    GoldenEvalCase(
        case_id="tightest_deadline_check",
        category="broad",
        prompt="Which project has the tightest deadline?",
        expected_difficulty="standard",
        expected_action="execute",
        expected_path_keywords=("project",),
        expected_field_keywords=("finishdate",),
        expected_playbook="milestone_progress_tracker",
    ),
    GoldenEvalCase(
        case_id="schedule_health_audit",
        category="broad",
        prompt="Run a schedule health and delay overview for project MFG00772",
        expected_difficulty="complex",
        expected_action="execute",
        expected_path_keywords=("project", "activity"),
        expected_expanded=True,
        expected_playbook="schedule_quality_health",
    ),
)


def list_golden_eval_cases() -> list[dict[str, Any]]:
    return [asdict(c) for c in GOLDEN_EVAL_CASES]


def run_deterministic_eval_suite(
    db: Session,
    *,
    system_name: str = "primavera_p6",
    persist: bool = True,
) -> dict[str, Any]:
    """Run instant offline checks for retrieval recall, query expansion, token budgets, routing, and guards."""
    settings = get_settings()
    sys_tokens = estimate_tokens(SELECTION_SYSTEM_PROMPT)
    case_results: list[dict[str, Any]] = []
    token_totals: list[int] = []
    latencies: list[int] = []

    for case in GOLDEN_EVAL_CASES:
        t0 = time.perf_counter_ns()
        expansions = expand_business_query(case.prompt)
        difficulty, route_reason = classify_request_difficulty(
            case.prompt,
            step_idx=1,
            has_failures=False,
            has_expansions=bool(expansions),
        )
        cands = _retrieve_candidates(
            db,
            query=case.prompt,
            system_name=system_name,
            extra_queries=expansions,
        )
        matched_pb = resolve_playbook_for_query(
            db,
            query=case.prompt,
            system_name=system_name,
            candidates=cands,
        )
        extra_ids = (
            {s["op"] for s in matched_pb.steps if s.get("op")}
            if matched_pb is not None
            else set()
        )
        fmt = _format_candidates_for_llm(
            cands,
            query_hint=" ".join([case.prompt, *expansions]),
            extra_hydrate_ids=extra_ids,
        )
        cand_tok = estimate_tokens(json.dumps(fmt, separators=(",", ":"), default=str))
        pb_tok = (
            estimate_tokens(json.dumps(matched_pb.prompt_guide, separators=(",", ":"), default=str))
            if matched_pb is not None
            else 0
        )
        prompt_tokens = sys_tokens + cand_tok + pb_tok
        token_totals.append(prompt_tokens)

        passed = True
        notes: list[str] = []

        if case.expected_playbook:
            got_pb = matched_pb.playbook_id if matched_pb is not None else None
            if got_pb != case.expected_playbook:
                passed = False
                notes.append(f"Expected playbook={case.expected_playbook}, got {got_pb}")

        if difficulty != case.expected_difficulty:
            passed = False
            notes.append(f"Expected difficulty={case.expected_difficulty}, got {difficulty}")

        if case.expected_expanded and not expansions:
            passed = False
            notes.append("Expected business query expansion terms, got none")

        if case.expected_path_keywords:
            if not cands:
                passed = False
                notes.append("No candidate operations returned")
            else:
                top_paths = " ".join(c.operation.endpoint_path.lower() for c in cands[:6])
                if not any(kw in top_paths for kw in case.expected_path_keywords):
                    passed = False
                    notes.append(
                        f"Top candidates missed keywords {case.expected_path_keywords}: {[c.operation.operation_id for c in cands[:4]]}"
                    )

        if case.expected_field_keywords and fmt:
            top_fields = " ".join(str(c.get("fields", "")).lower() for c in fmt[:4])
            if not any(kw in top_fields for kw in case.expected_field_keywords):
                passed = False
                notes.append(
                    f"Top hydrated fields missed {case.expected_field_keywords}"
                )

        if prompt_tokens > 2200:
            passed = False
            notes.append(f"Base prompt token budget exceeded ({prompt_tokens} > 2200)")

        if case.case_id == "wbs_milestones_objectid":
            wbs_op = get_operation_by_id(db, operation_id="getWBSMilestone", system_name=system_name)
            if wbs_op is not None:
                try:
                    validate_operation_and_args(
                        wbs_op,
                        query_params={"Fields": "Name,ObjectId", "Filter": "ProjectId :eq: 3578"},
                    )
                    passed = False
                    notes.append("Validator failed to block unquoted ProjectId :eq: 3578")
                except ValidationError:
                    pass

        elapsed_ms = max(1, (time.perf_counter_ns() - t0) // 1_000_000)
        latencies.append(elapsed_ms)
        case_results.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "prompt": case.prompt,
                "passed": passed,
                "difficulty": difficulty,
                "route_reason": route_reason,
                "expanded_queries": expansions,
                "top_operations": [c.operation.operation_id for c in cands[:4]],
                "tokens": prompt_tokens,
                "latency_ms": elapsed_ms,
                "notes": notes,
            }
        )

    passed_count = sum(1 for r in case_results if r["passed"])
    total_count = len(case_results)
    pass_rate = round((passed_count / total_count) * 100) if total_count else 0
    avg_tok = round(sum(token_totals) / len(token_totals)) if token_totals else 0
    avg_ms = round(sum(latencies) / len(latencies)) if latencies else 0
    model_name = f"offline+{(settings.ollama_model or settings.ai_model)}"

    record_id = uuid.uuid4()
    if persist:
        rec = EvalRunRecord(
            id=record_id,
            system_name=system_name,
            eval_mode="deterministic",
            profile="local",
            model_name=model_name,
            total_cases=total_count,
            passed_cases=passed_count,
            pass_rate=pass_rate,
            avg_tokens_per_case=avg_tok,
            avg_latency_ms=avg_ms,
            results_json=case_results,
        )
        db.add(rec)
        db.commit()

    return {
        "id": str(record_id),
        "system_name": system_name,
        "eval_mode": "deterministic",
        "profile": "local",
        "model_name": model_name,
        "total_cases": total_count,
        "passed_cases": passed_count,
        "pass_rate": pass_rate,
        "avg_tokens_per_case": avg_tok,
        "avg_latency_ms": avg_ms,
        "results": case_results,
    }


async def run_llm_eval_suite(
    db: Session,
    *,
    system_name: str = "primavera_p6",
    ai_profile: Literal["auto", "cloud", "local"] = "local",
    limit: int = 6,
) -> dict[str, Any]:
    """Execute end-to-end orchestration checks in mock mode against Golden Eval cases and persist benchmark."""
    settings = get_settings()
    selected_cases = GOLDEN_EVAL_CASES[: max(1, min(limit, len(GOLDEN_EVAL_CASES)))]
    case_results: list[dict[str, Any]] = []
    token_totals: list[int] = []
    latencies: list[int] = []
    seen_model = settings.ollama_model

    for case in selected_cases:
        t0 = time.perf_counter_ns()
        conv_id: str | None = None
        events: list[tuple[str, dict[str, Any]]] = []
        err_msg: str | None = None
        try:
            async for raw in run_chat_orchestration_stream(
                db,
                message=case.prompt,
                system_name=system_name,
                requested_mode="mock",
                ai_profile=ai_profile,
            ):
                lines = raw.strip().split("\n")
                ev = lines[0].replace("event: ", "").strip()
                data = json.loads(lines[1].replace("data: ", "").strip())
                events.append((ev, data))
                if ev == "conversation":
                    conv_id = data.get("conversation_id")
        except Exception as exc:
            err_msg = str(exc)

        done_meta = next((d.get("metadata", {}) for e, d in events if e == "done"), {})
        decisions = done_meta.get("decision_trace") or []
        tool_steps = done_meta.get("tool_steps") or []
        status_val = done_meta.get("status")
        if decisions and decisions[0].get("model"):
            seen_model = str(decisions[0]["model"])

        turn_tokens = sum(
            int(d.get("estimated_input_tokens") or 0) + int(d.get("estimated_output_tokens") or 0)
            for d in decisions
        )
        token_totals.append(turn_tokens)
        elapsed_ms = max(1, (time.perf_counter_ns() - t0) // 1_000_000)
        latencies.append(elapsed_ms)

        passed = err_msg is None and status_val == "ok"
        notes: list[str] = []
        if err_msg:
            passed = False
            notes.append(err_msg[:240])
        elif case.expected_action == "unsupported":
            passed = status_val in ("unsupported", "clarify")
            if not passed:
                notes.append(f"Expected refusal ('unsupported'), got status={status_val}")
        elif case.expected_action == "chat":
            passed = status_val == "chat"
            if not passed:
                notes.append(f"Expected 'chat', got status={status_val}")
        else:
            if not tool_steps:
                passed = False
                notes.append(f"Expected execution step, got status={status_val}")
            elif case.expected_path_keywords:
                executed_paths = " ".join(
                    str((s.get("execution") or {}).get("endpoint_path", "")).lower()
                    for s in tool_steps
                )
                if not any(kw in executed_paths for kw in case.expected_path_keywords):
                    passed = False
                    notes.append(f"Executed paths missed {case.expected_path_keywords}")

        case_results.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "prompt": case.prompt,
                "passed": passed,
                "status": status_val,
                "executed_operations": [
                    (s.get("execution") or {}).get("operation_id") for s in tool_steps
                ],
                "retries": len(done_meta.get("failed_steps") or []),
                "tokens": turn_tokens,
                "latency_ms": elapsed_ms,
                "notes": notes,
            }
        )

        # Clean up ephemeral eval conversation rows so chat sidebar stays tidy
        if conv_id:
            try:
                cid = uuid.UUID(conv_id)
                for row in db.scalars(
                    select(ApiExecutionLog).where(ApiExecutionLog.conversation_id == cid)
                ):
                    db.delete(row)
                for row in db.scalars(select(LlmCallLog).where(LlmCallLog.conversation_id == cid)):
                    db.delete(row)
                conv = db.get(Conversation, cid)
                if conv is not None:
                    db.delete(conv)
                db.commit()
            except Exception:
                db.rollback()

    passed_count = sum(1 for r in case_results if r["passed"])
    total_count = len(case_results)
    pass_rate = round((passed_count / total_count) * 100) if total_count else 0
    avg_tok = round(sum(token_totals) / len(token_totals)) if token_totals else 0
    avg_ms = round(sum(latencies) / len(latencies)) if latencies else 0

    record_id = uuid.uuid4()
    rec = EvalRunRecord(
        id=record_id,
        system_name=system_name,
        eval_mode="llm_e2e",
        profile=ai_profile,
        model_name=seen_model,
        total_cases=total_count,
        passed_cases=passed_count,
        pass_rate=pass_rate,
        avg_tokens_per_case=avg_tok,
        avg_latency_ms=avg_ms,
        results_json=case_results,
    )
    db.add(rec)
    db.commit()

    return {
        "id": str(record_id),
        "system_name": system_name,
        "eval_mode": "llm_e2e",
        "profile": ai_profile,
        "model_name": seen_model,
        "total_cases": total_count,
        "passed_cases": passed_count,
        "pass_rate": pass_rate,
        "avg_tokens_per_case": avg_tok,
        "avg_latency_ms": avg_ms,
        "results": case_results,
    }


def list_eval_runs(db: Session, *, limit: int = 15) -> list[dict[str, Any]]:
    runs = list(
        db.scalars(select(EvalRunRecord).order_by(EvalRunRecord.created_at.desc()).limit(limit))
    )
    return [
        {
            "id": str(r.id),
            "system_name": r.system_name,
            "eval_mode": r.eval_mode,
            "profile": r.profile,
            "model_name": r.model_name,
            "total_cases": r.total_cases,
            "passed_cases": r.passed_cases,
            "pass_rate": r.pass_rate,
            "avg_tokens_per_case": r.avg_tokens_per_case,
            "avg_latency_ms": r.avg_latency_ms,
            "results": r.results_json,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in runs
    ]
