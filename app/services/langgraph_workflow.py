from __future__ import annotations

import asyncio
from typing import Any, Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from sqlalchemy.orm import Session

from app.services.ai_provider import (
    OperationSelectionDecision,
    select_operation_with_llm,
)
from app.services.analytics import compute_turn_analytics
from app.services.execution import (
    ExecutionRuntimeError,
    ExecutionSecurityError,
    execute_registered_operation,
)
import json
from app.services.orchestration import (
    MAX_DISCOVERY_CALLS,
    MAX_SELF_CORRECTIONS,
    MAX_TOOL_STEPS,
    SELECTION_SYSTEM_PROMPT,
    _format_candidates_for_llm,
)
from app.services.playbooks import resolve_playbook_for_query
from app.services.registry import get_operation_by_id
from app.services.retrieval import RetrievedOperation, expand_business_query, search_operations_multi
from app.services.routing import classify_request_difficulty, route_ai_target
from app.services.validation import ValidationError, validate_operation_and_args


class WorkflowGraphState(TypedDict, total=False):
    user_query: str
    system_name: str
    requested_mode: str
    ai_profile: Literal["auto", "cloud", "local"]
    difficulty: str
    expanded_queries: list[str]
    playbook_id: str | None
    candidates: list[dict[str, Any]]
    decision: dict[str, Any]
    executed_steps: list[dict[str, Any]]
    failed_steps: list[dict[str, Any]]
    discovery_count: int
    retry_count: int
    step_count: int
    computed_analytics: dict[str, Any] | None
    final_status: str
    error: str | None


def _get_db(config: RunnableConfig) -> Session:
    db = (config.get("configurable") or {}).get("db")
    if db is None:
        raise ValueError("LangGraph workflow requires 'db' Session in config['configurable']['db'].")
    return db


async def execute_parallel_reads(
    db: Session,
    *,
    calls: list[dict[str, Any]],
    system_name: str = "primavera_p6",
    requested_mode: str | None = None,
) -> list[dict[str, Any]]:
    """Fan out independent GET operations safely using registered operation IDs only."""

    async def _run_one(item: dict[str, Any]) -> dict[str, Any]:
        op_id = str(item.get("operation_id") or "")
        path_params = item.get("path_params") or {}
        query_params = item.get("query_params") or {}
        res = await execute_registered_operation(
            db,
            operation_id=op_id,
            system_name=system_name,
            path_params=path_params,
            query_params=query_params,
            requested_mode=requested_mode,
        )
        return {
            "operation_id": res.operation_id,
            "http_method": res.http_method,
            "resolved_path": res.resolved_path,
            "execution_mode": res.execution_mode,
            "is_simulated": res.is_simulated,
            "status_code": res.status_code,
            "response_data": res.response_data,
        }

    return list(await asyncio.gather(*(_run_one(c) for c in calls)))


def build_orchestration_graph(*, checkpointer: Any | None = None):
    """Build and compile the explicit LangGraph state machine over our modular services."""

    async def retrieve_node(state: WorkflowGraphState, config: RunnableConfig) -> dict[str, Any]:
        db = _get_db(config)
        dec = state.get("decision") or {}
        discovery_q = str(dec.get("discovery_query") or "").strip() if dec.get("action") == "discover" else ""
        query = discovery_q or str(state.get("user_query") or "")
        system_name = str(state.get("system_name") or "primavera_p6")
        difficulty, _ = classify_request_difficulty(query)
        expansions = expand_business_query(query)
        queries = [query, *expansions]
        hits: list[RetrievedOperation] = search_operations_multi(
            db,
            queries=queries,
            mode="hybrid",
            system_name=system_name,
            http_method="GET",
            limit=10,
        )
        playbook = resolve_playbook_for_query(
            db, query=query, system_name=system_name, candidates=hits
        )
        hydrated = _format_candidates_for_llm(
            hits,
            query_hint=query,
            extra_hydrate_ids=set(playbook.operation_ids) if playbook else None,
        )
        return {
            "difficulty": difficulty,
            "expanded_queries": expansions,
            "playbook_id": playbook.playbook_id if playbook else None,
            "candidates": hydrated,
            "discovery_count": int(state.get("discovery_count") or 0) + (1 if discovery_q else 0),
        }

    async def plan_node(state: WorkflowGraphState, config: RunnableConfig) -> dict[str, Any]:
        query = str(state.get("user_query") or "")
        profile: Literal["auto", "cloud", "local"] = state.get("ai_profile") or "auto"
        difficulty_raw = state.get("difficulty")
        if difficulty_raw in ("trivial", "standard", "complex", "recovery"):
            difficulty: Literal["trivial", "standard", "complex", "recovery"] = difficulty_raw
            reason = "LangGraph routed step"
        else:
            difficulty, reason = classify_request_difficulty(query)
        routed = route_ai_target(profile=profile, difficulty=difficulty, reason=reason)
        candidates = list(state.get("candidates") or [])
        failed = list(state.get("failed_steps") or [])
        executed = list(state.get("executed_steps") or [])

        planner_payload = json.dumps(
            {
                "user_request": query,
                "step": int(state.get("step_count") or 0) + 1,
                "candidates": candidates,
                "executed_operations": [
                    s["execution"]["operation_id"] for s in executed if s.get("execution")
                ],
                **({"failed_attempts": failed[-2:]} if failed else {}),
            },
            default=str,
        )
        res = await select_operation_with_llm(
            system_prompt=SELECTION_SYSTEM_PROMPT,
            user_prompt=planner_payload,
            history_messages=[],
            ai_profile=profile,
            model_override=routed.target.model if routed.target.profile == "local" else None,
        )
        dec: OperationSelectionDecision = res.decision
        return {"decision": dec.model_dump()}

    async def execute_node(state: WorkflowGraphState, config: RunnableConfig) -> dict[str, Any]:
        db = _get_db(config)
        dec = state.get("decision") or {}
        op_id = str(dec.get("selected_operation_id") or "")
        system_name = str(state.get("system_name") or "primavera_p6")
        requested_mode = str(state.get("requested_mode") or "mock")
        executed = list(state.get("executed_steps") or [])
        failed = list(state.get("failed_steps") or [])
        step_count = int(state.get("step_count") or 0) + 1
        retry_count = int(state.get("retry_count") or 0)

        op = get_operation_by_id(db, operation_id=op_id, system_name=system_name)
        if op is None:
            failed.append({"step": step_count, "operation_id": op_id, "error": "Unknown operation_id"})
            return {
                "failed_steps": failed,
                "step_count": step_count,
                "retry_count": retry_count + 1,
                "error": f"Unknown operation_id: {op_id}",
            }

        try:
            validated = validate_operation_and_args(
                op,
                path_params=dec.get("path_params") or {},
                query_params=dec.get("query_params") or {},
            )
            result = await execute_registered_operation(
                db,
                operation_id=op.operation_id,
                system_name=system_name,
                path_params=validated.path_params,
                query_params=validated.query_params,
                requested_mode=requested_mode,
            )
        except (ValidationError, ExecutionSecurityError, ExecutionRuntimeError) as exc:
            err = str(exc)
            failed.append(
                {
                    "step": step_count,
                    "operation_id": op_id,
                    "error": err,
                    "connectivity": any(
                        tok in err.lower()
                        for tok in ("nodename", "connecttimeout", "connecterror", "readtimeout", "handshake")
                    ),
                }
            )
            return {
                "failed_steps": failed,
                "step_count": step_count,
                "retry_count": retry_count + 1,
                "error": err,
            }

        executed.append(
            {
                "plan": dec,
                "execution": {
                    "operation_id": result.operation_id,
                    "http_method": result.http_method,
                    "resolved_path": result.resolved_path,
                    "query_params": result.query_params,
                    "execution_mode": result.execution_mode,
                    "is_simulated": result.is_simulated,
                    "status_code": result.status_code,
                    "response_data": result.response_data,
                },
            }
        )
        return {
            "executed_steps": executed,
            "step_count": step_count,
            "error": None,
        }

    async def analytics_node(state: WorkflowGraphState, config: RunnableConfig) -> dict[str, Any]:
        executed = list(state.get("executed_steps") or [])
        analytics = compute_turn_analytics(executed) if executed else None
        status = "error" if (state.get("error") and not executed) else "ok"
        return {"computed_analytics": analytics, "final_status": status}

    def route_after_plan(state: WorkflowGraphState) -> str:
        dec = state.get("decision") or {}
        action = str(dec.get("action") or "done")
        if action == "discover" and int(state.get("discovery_count") or 0) < MAX_DISCOVERY_CALLS:
            return "retrieve_candidates"
        if action == "execute" and int(state.get("step_count") or 0) < MAX_TOOL_STEPS:
            return "execute_operation"
        return "compute_analytics"

    def route_after_execute(state: WorkflowGraphState) -> str:
        if state.get("error"):
            failed = list(state.get("failed_steps") or [])
            last_conn = bool(failed and failed[-1].get("connectivity"))
            if (
                not last_conn
                and int(state.get("retry_count") or 0) <= MAX_SELF_CORRECTIONS
                and int(state.get("step_count") or 0) < MAX_TOOL_STEPS
            ):
                return "plan_operation"
            return "compute_analytics"
        dec = state.get("decision") or {}
        if dec.get("continue_chain") and int(state.get("step_count") or 0) < MAX_TOOL_STEPS:
            return "plan_operation"
        return "compute_analytics"

    graph = StateGraph(WorkflowGraphState)
    graph.add_node("retrieve_candidates", retrieve_node)
    graph.add_node("plan_operation", plan_node)
    graph.add_node("execute_operation", execute_node)
    graph.add_node("compute_analytics", analytics_node)

    graph.add_edge(START, "retrieve_candidates")
    graph.add_edge("retrieve_candidates", "plan_operation")
    graph.add_conditional_edges(
        "plan_operation",
        route_after_plan,
        {
            "retrieve_candidates": "retrieve_candidates",
            "execute_operation": "execute_operation",
            "compute_analytics": "compute_analytics",
        },
    )
    graph.add_conditional_edges(
        "execute_operation",
        route_after_execute,
        {
            "plan_operation": "plan_operation",
            "compute_analytics": "compute_analytics",
        },
    )
    graph.add_edge("compute_analytics", END)

    return graph.compile(checkpointer=checkpointer or MemorySaver())


async def run_workflow_graph(
    db: Session,
    *,
    thread_id: str,
    user_query: str,
    system_name: str = "primavera_p6",
    requested_mode: str = "mock",
    ai_profile: Literal["auto", "cloud", "local"] = "auto",
) -> dict[str, Any]:
    """Execute one orchestrated workflow turn via the compiled LangGraph graph."""
    compiled = build_orchestration_graph()
    result = await compiled.ainvoke(
        {
            "user_query": user_query,
            "system_name": system_name,
            "requested_mode": requested_mode,
            "ai_profile": ai_profile,
            "executed_steps": [],
            "failed_steps": [],
            "step_count": 0,
            "retry_count": 0,
            "discovery_count": 0,
        },
        config={"configurable": {"thread_id": thread_id, "db": db}},
    )
    return dict(result)
