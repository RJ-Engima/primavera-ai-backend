from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy import select

from app.db.models import ApiExecutionLog, Conversation, LlmCallLog, Message
from app.db.session import SessionLocal
from app.services.ai_provider import OperationSelectionDecision, PlannerCallResult
from app.services.context_manager import retrieve_relevant_execution_memory
from app.services.execution import ExecutionRuntimeError
from app.services.orchestration import run_chat_orchestration_stream
from app.services.registry import get_operation_by_id


def _fake_planner_result(decision: OperationSelectionDecision) -> PlannerCallResult:
    return PlannerCallResult(
        decision=decision,
        profile="local",
        provider="mock_test",
        model="mock-planner",
        message_count=3,
        estimated_input_tokens=450,
        estimated_output_tokens=60,
        retry_count=0,
        duration_ms=42,
    )


def _cleanup_conv(db, conv_id) -> None:
    if not conv_id:
        return
    for log_row in db.scalars(
        select(ApiExecutionLog).where(ApiExecutionLog.conversation_id == conv_id)
    ):
        db.delete(log_row)
    for llm_row in db.scalars(
        select(LlmCallLog).where(LlmCallLog.conversation_id == conv_id)
    ):
        db.delete(llm_row)
    conv = db.get(Conversation, conv_id)
    if conv is not None:
        db.delete(conv)
    db.commit()


@pytest.mark.asyncio
async def test_orchestration_stream_executes_mock_and_persists_tool_history_and_logs() -> None:
    with SessionLocal() as db:
        op = get_operation_by_id(db, operation_id="getProjects", system_name="primavera_p6") or get_operation_by_id(
            db, operation_id="getProject", system_name="primavera_p6"
        )
        if op is None:
            pytest.skip("No primavera_p6 project GET operation in DB")

        mock_decision = OperationSelectionDecision(
            intent_summary="Retrieve Primavera P6 projects",
            action="execute",
            selected_operation_id=op.operation_id,
            path_params={},
            query_params={"Fields": "ObjectId,Name"},
            continue_chain=False,
            reason="Matched read projects endpoint.",
        )

        async def fake_stream(**kwargs):
            yield "Simulated project summary."

        events: list[tuple[str, dict]] = []
        with (
            patch(
                "app.services.orchestration.select_operation_with_llm",
                new=AsyncMock(return_value=_fake_planner_result(mock_decision)),
            ),
            patch(
                "app.services.orchestration.stream_text_response",
                side_effect=fake_stream,
            ),
        ):
            async for raw in run_chat_orchestration_stream(
                db,
                message="Show me all projects.",
                system_name="primavera_p6",
                requested_mode="mock",
            ):
                lines = raw.strip().split("\n")
                ev = lines[0].replace("event: ", "").strip()
                data = json.loads(lines[1].replace("data: ", "").strip())
                events.append((ev, data))

        event_names = [e for e, _ in events]
        assert "conversation" in event_names
        assert "candidates" in event_names
        assert "plan" in event_names
        assert "execution" in event_names
        assert "token" in event_names
        assert "done" in event_names

        conv_id = next(d["conversation_id"] for e, d in events if e == "conversation")
        try:
            persisted_msgs = list(
                db.scalars(
                    select(Message)
                    .where(Message.conversation_id == conv_id)
                    .order_by(Message.created_at.asc())
                )
            )
            assert [m.role for m in persisted_msgs] == [
                "user",
                "assistant_tool_call",
                "tool",
                "assistant",
            ]

            llm_logs = list(
                db.scalars(select(LlmCallLog).where(LlmCallLog.conversation_id == conv_id))
            )
            assert len(llm_logs) == 2
            assert {l.purpose for l in llm_logs} == {"planner", "explainer"}

            conv = db.get(Conversation, conv_id)
            assert conv is not None
            assert conv.summary_version >= 1
        finally:
            _cleanup_conv(db, conv_id)


@pytest.mark.asyncio
async def test_orchestration_multi_step_tool_chain_and_stable_conversation_id() -> None:
    with SessionLocal() as db:
        proj_op = get_operation_by_id(db, operation_id="getProject", system_name="primavera_p6")
        act_op = get_operation_by_id(db, operation_id="getActivities", system_name="primavera_p6")
        if proj_op is None or act_op is None:
            pytest.skip("Required P6 operations not loaded in DB")

        step1 = _fake_planner_result(
            OperationSelectionDecision(
                intent_summary="Find project ID then fetch activities",
                action="execute",
                selected_operation_id=proj_op.operation_id,
                query_params={"Fields": "ObjectId,Name"},
                continue_chain=True,
                reason="First fetch projects to resolve ObjectId.",
            )
        )
        step2 = _fake_planner_result(
            OperationSelectionDecision(
                intent_summary="Fetch activities for resolved project",
                action="execute",
                selected_operation_id=act_op.operation_id,
                query_params={"Fields": "ObjectId,Name", "Filter": "ProjectObjectId :eq: 1001"},
                continue_chain=False,
                reason="Now fetch activities for project 1001.",
            )
        )

        async def fake_stream(**kwargs):
            yield "Fetched project and its activities."

        events: list[tuple[str, dict]] = []
        with (
            patch(
                "app.services.orchestration.select_operation_with_llm",
                new=AsyncMock(side_effect=[step1, step2]),
            ),
            patch(
                "app.services.orchestration.stream_text_response",
                side_effect=fake_stream,
            ),
        ):
            async for raw in run_chat_orchestration_stream(
                db,
                message="Show activities for the first project",
                system_name="primavera_p6",
                requested_mode="mock",
            ):
                lines = raw.strip().split("\n")
                ev = lines[0].replace("event: ", "").strip()
                data = json.loads(lines[1].replace("data: ", "").strip())
                events.append((ev, data))

        exec_events = [d for e, d in events if e == "execution"]
        assert len(exec_events) == 2
        assert exec_events[0]["operation_id"] == proj_op.operation_id
        assert exec_events[1]["operation_id"] == act_op.operation_id

        conv_id = next(d["conversation_id"] for e, d in events if e == "conversation")
        try:
            done_meta = next(d["metadata"] for e, d in events if e == "done")
            assert len(done_meta["tool_steps"]) == 2
        finally:
            _cleanup_conv(db, conv_id)


@pytest.mark.asyncio
async def test_orchestration_handles_greeting_chat_action() -> None:
    with SessionLocal() as db:
        mock_decision = OperationSelectionDecision(
            intent_summary="User sent a greeting",
            action="chat",
            conversational_reply="Hello! How can I help you explore Oracle Primavera P6 today?",
            reason="Greeting handled conversationally.",
        )
        events: list[tuple[str, dict]] = []
        with patch(
            "app.services.orchestration.select_operation_with_llm",
            new=AsyncMock(return_value=_fake_planner_result(mock_decision)),
        ):
            async for raw in run_chat_orchestration_stream(
                db,
                message="Hi",
                system_name="primavera_p6",
                requested_mode="mock",
            ):
                lines = raw.strip().split("\n")
                ev = lines[0].replace("event: ", "").strip()
                data = json.loads(lines[1].replace("data: ", "").strip())
                events.append((ev, data))

        plan_ev = next(d for e, d in events if e == "plan")
        assert plan_ev["action"] == "chat"
        token_ev = next(d for e, d in events if e == "token")
        assert "Primavera P6" in token_ev["delta"]

        conv_id = next(d["conversation_id"] for e, d in events if e == "conversation")
        _cleanup_conv(db, conv_id)


@pytest.mark.asyncio
async def test_orchestration_persists_failed_execution_for_next_turn() -> None:
    with SessionLocal() as db:
        op = get_operation_by_id(db, operation_id="getProjectIssueFields", system_name="primavera_p6") or get_operation_by_id(
            db, operation_id="getProjectFields", system_name="primavera_p6"
        )
        assert op is not None

        mock_decision = OperationSelectionDecision(
            intent_summary="Fetch project issue fields",
            action="execute",
            selected_operation_id=op.operation_id,
            path_params={},
            query_params={},
            continue_chain=False,
            reason="Need available fields.",
        )

        async def _fail_exec(*args, **kwargs):
            log_row = ApiExecutionLog(
                conversation_id=kwargs["conversation_id"],
                operation_id=op.operation_id,
                system_name="primavera_p6",
                http_method="GET",
                endpoint_path=op.endpoint_path,
                request_params={},
                execution_mode="live",
                is_simulated=False,
                status_code=200,
                success=False,
                error_message="Live P6 returned an invalid JSON response (HTTP 200).",
                duration_ms=15,
            )
            db.add(log_row)
            db.commit()
            raise ExecutionRuntimeError(log_row.error_message or "Live P6 error")

        events: list[tuple[str, dict]] = []
        with (
            patch(
                "app.services.orchestration.select_operation_with_llm",
                new=AsyncMock(return_value=_fake_planner_result(mock_decision)),
            ),
            patch(
                "app.services.orchestration.execute_registered_operation",
                side_effect=_fail_exec,
            ),
        ):
            async for raw in run_chat_orchestration_stream(
                db,
                message="What fields are on project issues?",
                system_name="primavera_p6",
                requested_mode="live",
            ):
                lines = raw.strip().split("\n")
                ev = lines[0].replace("event: ", "").strip()
                data = json.loads(lines[1].replace("data: ", "").strip())
                events.append((ev, data))

        conv_id = next(d["conversation_id"] for e, d in events if e == "conversation")
        conv = db.get(Conversation, conv_id)
        assert conv is not None

        try:
            err_ev = next(d for e, d in events if e == "error")
            assert "invalid JSON response" in err_ev["message"]
            msgs = list(
                db.scalars(
                    select(Message)
                    .where(Message.conversation_id == conv.id)
                    .order_by(Message.created_at.asc())
                )
            )
            assert any(m.role == "tool" and op.operation_id in m.content and "error" in m.content for m in msgs)
            assert any(
                m.role == "assistant"
                and op.operation_id in m.content
                and "Unable to complete request" in m.content
                for m in msgs
            )

            exec_ops = conv.summary_json.get("executed_operations", [])
            assert len(exec_ops) >= 1
            assert exec_ops[-1]["operation_id"] == op.operation_id
            assert exec_ops[-1]["success"] is False
            assert "invalid JSON response" in (exec_ops[-1]["error_message"] or "")

            memories = retrieve_relevant_execution_memory(
                db,
                conversation_id=conv.id,
                query="Why did that error happen on the previous interaction?",
                limit=3,
            )
            assert len(memories) >= 1
            assert memories[0]["operation_id"] == op.operation_id
            assert memories[0]["success"] is False
            assert memories[0]["status_code"] == 200
            assert "invalid JSON response" in (memories[0]["error_message"] or "")
        finally:
            _cleanup_conv(db, conv.id)


@pytest.mark.asyncio
async def test_orchestration_self_corrects_bad_filter_within_same_turn() -> None:
    with SessionLocal() as db:
        act_op = get_operation_by_id(db, operation_id="getActivities", system_name="primavera_p6")
        if act_op is None:
            pytest.skip("getActivities operation not loaded in DB")

        bad_step = _fake_planner_result(
            OperationSelectionDecision(
                intent_summary="List milestone activities for MFG00772",
                action="execute",
                selected_operation_id=act_op.operation_id,
                query_params={
                    "Fields": "Id,Name,Type",
                    "Filter": "ProjectObjectId :eq: 'MFG00772'",
                },
                continue_chain=False,
                reason="Initial attempt.",
            )
        )
        fixed_step = _fake_planner_result(
            OperationSelectionDecision(
                intent_summary="Retry with ProjectId string filter",
                action="execute",
                selected_operation_id=act_op.operation_id,
                query_params={
                    "Fields": "Id,Name,Type,ProjectId",
                    "Filter": "ProjectId :eq: 'MFG00772' :and: Type :in: 'Start Milestone','Finish Milestone'",
                },
                continue_chain=False,
                reason="Switched to ProjectId and milestone filter.",
            )
        )

        seen_prompts: list[str] = []

        async def _fake_planner(**kwargs):
            seen_prompts.append(kwargs["user_prompt"])
            return bad_step if len(seen_prompts) == 1 else fixed_step

        async def fake_stream(**kwargs):
            yield "Here are the Start Milestone and Finish Milestone activities."

        events: list[tuple[str, dict]] = []
        with (
            patch(
                "app.services.orchestration.select_operation_with_llm",
                side_effect=_fake_planner,
            ),
            patch(
                "app.services.orchestration.stream_text_response",
                side_effect=fake_stream,
            ),
        ):
            async for raw in run_chat_orchestration_stream(
                db,
                message="List Start Milestone or Finish Milestone activities for project MFG00772",
                system_name="primavera_p6",
                requested_mode="mock",
            ):
                lines = raw.strip().split("\n")
                ev = lines[0].replace("event: ", "").strip()
                data = json.loads(lines[1].replace("data: ", "").strip())
                events.append((ev, data))

        conv_id = next(d["conversation_id"] for e, d in events if e == "conversation")
        conv = db.get(Conversation, conv_id)
        assert conv is not None

        try:
            assert len(seen_prompts) == 2
            second_payload = json.loads(seen_prompts[1])
            assert "failed_attempts_this_turn" in second_payload
            assert "expects an unquoted integer" in second_payload["failed_attempts_this_turn"][0]["error"]

            attempt_err_ev = next(d for e, d in events if e == "attempt_error")
            assert attempt_err_ev["step"] == 1
            assert attempt_err_ev["will_retry"] is True
            assert attempt_err_ev["error_type"] == "validation"
            assert "expects an unquoted integer" in attempt_err_ev["error"]

            exec_ev = next(d for e, d in events if e == "execution")
            assert exec_ev["operation_id"] == act_op.operation_id
            assert exec_ev["query_params"]["Filter"] == (
                "ProjectId :eq: 'MFG00772' :and: (Type :eq: 'Start Milestone' :or: Type :eq: 'Finish Milestone')"
            )

            done_ev = next(d for e, d in events if e == "done")
            assert done_ev["metadata"]["status"] == "ok"
            assert len(done_ev["metadata"]["failed_steps"]) == 1
            assert done_ev["metadata"]["failed_steps"][0]["step"] == 1
            assert len(done_ev["metadata"]["decision_trace"]) == 2
            assert done_ev["metadata"]["decision_trace"][0]["outcome"] == "validation_error"
            assert done_ev["metadata"]["decision_trace"][1]["outcome"] == "executed"
            assert any("Normalized unsupported ':in:'" in w for w in done_ev["metadata"]["validation_warnings"])
            assert done_ev["metadata"]["context_trace"]["total_stored_messages"] == 0

            # Verify validation_error step is persisted in messages & study-export endpoint returns full trace bundle
            stored_roles = [
                m.role
                for m in db.scalars(
                    select(Message)
                    .where(Message.conversation_id == conv.id)
                    .order_by(Message.created_at.asc())
                )
            ]
            assert stored_roles == [
                "user",
                "assistant_tool_call",
                "tool",
                "assistant_tool_call",
                "tool",
                "assistant",
            ]

            from fastapi.testclient import TestClient
            from app.main import app

            study_resp = TestClient(app).get(f"/api/settings/study-export?conversation_id={conv.id}")
            assert study_resp.status_code == 200
            study_data = study_resp.json()
            assert study_data["conversation_count"] == 1
            assert len(study_data["conversations"][0]["messages"]) == 6
            assert len(study_data["llm_call_logs"]) >= 2
            assert len(study_data["api_execution_logs"]) == 1
        finally:
            for log_row in db.scalars(
                select(ApiExecutionLog).where(ApiExecutionLog.conversation_id == conv.id)
            ):
                db.delete(log_row)
            for llm_row in db.scalars(
                select(LlmCallLog).where(LlmCallLog.conversation_id == conv.id)
            ):
                db.delete(llm_row)
            db.delete(conv)
            db.commit()


@pytest.mark.asyncio
async def test_orchestration_answers_memory_followup_instead_of_leaking_planner_reason() -> None:
    with SessionLocal() as db:
        mock_decision = OperationSelectionDecision(
            intent_summary="Explain past error from memory",
            action="done",
            reason="Internal planner note: no new API call needed.",
        )

        async def _fake_mem_stream(**kwargs):
            yield "The earlier `getProjectIssue` call failed with HTTP 400."

        events: list[tuple[str, dict]] = []
        with (
            patch(
                "app.services.orchestration.select_operation_with_llm",
                new=AsyncMock(return_value=_fake_planner_result(mock_decision)),
            ),
            patch(
                "app.services.orchestration.stream_text_response",
                side_effect=_fake_mem_stream,
            ),
        ):
            async for raw in run_chat_orchestration_stream(
                db,
                message="Why did my previous request fail?",
                system_name="primavera_p6",
                requested_mode="mock",
            ):
                lines = raw.strip().split("\n")
                ev = lines[0].replace("event: ", "").strip()
                data = json.loads(lines[1].replace("data: ", "").strip())
                events.append((ev, data))

        token_ev = next(d for e, d in events if e == "token")
        assert "HTTP 400" in token_ev["delta"]
        assert "Internal planner note" not in token_ev["delta"]

        conv_id = next(d["conversation_id"] for e, d in events if e == "conversation")
        conv = db.get(Conversation, conv_id)
        if conv is not None:
            for llm_row in db.scalars(
                select(LlmCallLog).where(LlmCallLog.conversation_id == conv.id)
            ):
                db.delete(llm_row)
            db.delete(conv)
            db.commit()


@pytest.mark.asyncio
async def test_orchestration_mid_turn_discover_merges_candidates_and_executes() -> None:
    with SessionLocal() as db:
        proj_op = get_operation_by_id(db, operation_id="getProject", system_name="primavera_p6")
        if proj_op is None:
            pytest.skip("getProject operation not loaded in DB")

        discover_step = _fake_planner_result(
            OperationSelectionDecision(
                intent_summary="Discover project cost and budget endpoints",
                action="discover",
                discovery_query="project budget cost planned duration",
                reason="Initial candidates lacked expense/cost details.",
            )
        )
        exec_step = _fake_planner_result(
            OperationSelectionDecision(
                intent_summary="Retrieve project estimation fields",
                action="execute",
                selected_operation_id=proj_op.operation_id,
                query_params={"Fields": "ObjectId,Name"},
                continue_chain=False,
                reason="Querying project metrics after discovery.",
            )
        )

        async def _fake_stream(**kwargs):
            yield "Here is the project estimation overview."

        events: list[tuple[str, dict]] = []
        with (
            patch(
                "app.services.orchestration.select_operation_with_llm",
                new=AsyncMock(side_effect=[discover_step, exec_step]),
            ),
            patch(
                "app.services.orchestration.stream_text_response",
                side_effect=_fake_stream,
            ),
        ):
            async for raw in run_chat_orchestration_stream(
                db,
                message="What is the estimation of this project?",
                system_name="primavera_p6",
                requested_mode="mock",
            ):
                lines = raw.strip().split("\n")
                ev = lines[0].replace("event: ", "").strip()
                data = json.loads(lines[1].replace("data: ", "").strip())
                events.append((ev, data))

        cand_events = [d for e, d in events if e == "candidates"]
        assert len(cand_events) == 2
        done_ev = next(d for e, d in events if e == "done")
        meta = done_ev["metadata"]
        assert meta["status"] == "ok"
        assert meta["expanded_queries"]
        assert len(meta["decision_trace"]) == 2
        assert meta["decision_trace"][0]["outcome"] == "discovered"
        assert meta["decision_trace"][1]["outcome"] == "executed"
        assert meta["context_trace"]["token_budget"] == 3200

        conv_id = next(d["conversation_id"] for e, d in events if e == "conversation")
        conv = db.get(Conversation, conv_id)
        if conv is not None:
            for log_row in db.scalars(
                select(ApiExecutionLog).where(ApiExecutionLog.conversation_id == conv.id)
            ):
                db.delete(log_row)
            for llm_row in db.scalars(
                select(LlmCallLog).where(LlmCallLog.conversation_id == conv.id)
            ):
                db.delete(llm_row)
            db.delete(conv)
            db.commit()
