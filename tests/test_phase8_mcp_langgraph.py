from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from mcp.server.mcpserver.exceptions import ToolError
import pytest
from sqlalchemy import select

from app.db.models import ApiExecutionLog, ApiOperation
from app.db.session import SessionLocal
from app.main import app
from app.services.ai_provider import OperationSelectionDecision, PlannerCallResult
from app.services.async_jobs import extract_p6_job_log_facts, run_and_poll_async_job
from app.services.audit_hash import AuditHmacHasher
from app.services.langgraph_workflow import execute_parallel_reads, run_workflow_graph
from app.services.mcp_tools import (
    BASIC_MCP_TOOLS,
    FULL_MCP_TOOLS,
    REVIEW_MCP_TOOLS,
    build_mcp_server,
)
from app.services.write_governance import (
    ConfirmationTokenError,
    WriteGovernanceStore,
    WritePolicyError,
    propose_or_apply_write,
)


def _delete_recent_exec_logs(db, before_ids: set) -> None:
    rows = list(db.scalars(select(ApiExecutionLog)))
    deleted = False
    for row in rows:
        if row.id not in before_ids:
            db.delete(row)
            deleted = True
    if deleted:
        db.commit()


def test_audit_hmac_hasher_deterministic_and_key_isolated() -> None:
    h1 = AuditHmacHasher(key_bytes=b"key-one-secret-32-bytes-minimum!")
    h2 = AuditHmacHasher(key_bytes=b"key-two-secret-32-bytes-minimum!")

    fp1 = h1.fingerprint({"Fields": "ObjectId,Name", "Filter": "Status :eq: 'Active'"})
    fp1_reordered = h1.fingerprint({"Filter": "Status :eq: 'Active'", "Fields": "ObjectId,Name"})
    fp2 = h2.fingerprint({"Fields": "ObjectId,Name", "Filter": "Status :eq: 'Active'"})

    assert len(fp1) == 16
    assert fp1 == fp1_reordered
    assert fp1 != fp2
    assert h1.verify({"Fields": "ObjectId,Name", "Filter": "Status :eq: 'Active'"}, fp1) is True
    assert h1.verify({"Fields": "Other"}, fp1) is False


@pytest.mark.asyncio
async def test_write_governance_two_step_toctou_and_destructive_gates() -> None:
    with SessionLocal() as db:
        del_op = db.scalar(
            select(ApiOperation).where(
                ApiOperation.system_name == "primavera_p6",
                ApiOperation.http_method == "DELETE",
            )
        )
        if del_op is None:
            pytest.skip("No DELETE operation registered in DB")

        before_ids = {r.id for r in db.scalars(select(ApiExecutionLog))}
        store = WriteGovernanceStore()
        params = dict.fromkeys(
            [p["name"] for p in (del_op.parameters or []) if p.get("required") and p.get("in") == "query"],
            "101",
        )
        path_p = dict.fromkeys(
            [p["name"] for p in (del_op.parameters or []) if p.get("required") and p.get("in") == "path"],
            "101",
        )
        body_payload = [{"ObjectId": 101}] if del_op.request_schema else None

        try:
            dry = await propose_or_apply_write(
                db,
                operation_id=del_op.operation_id,
                path_params=path_p,
                query_params=params,
                body=body_payload,
                dry_run=True,
                owner_key="sess-a",
                requested_mode="mock",
                store=store,
                allow_writes_override=False,
            )
            assert dry["status"] == "dry_run_ready"
            assert dry["writes_enabled"] is False
            assert dry["destructive"] is True
            assert dry["confirmation_token"].startswith("p6w_")
            assert dry["confirmation_text"].startswith("CONFIRM DELETE ")

            # Refused when P6 writes are disabled
            with pytest.raises(WritePolicyError):
                await propose_or_apply_write(
                    db,
                    operation_id=del_op.operation_id,
                    path_params=path_p,
                    query_params=params,
                    body=body_payload,
                    dry_run=False,
                    confirmation_token=dry["confirmation_token"],
                    confirmation_text=dry["confirmation_text"],
                    owner_key="sess-a",
                    requested_mode="mock",
                    store=store,
                    allow_writes_override=False,
                )

            # Wrong owner rejected
            with pytest.raises(ConfirmationTokenError):
                await propose_or_apply_write(
                    db,
                    operation_id=del_op.operation_id,
                    path_params=path_p,
                    query_params=params,
                    body=body_payload,
                    dry_run=False,
                    confirmation_token=dry["confirmation_token"],
                    confirmation_text=dry["confirmation_text"],
                    owner_key="sess-other",
                    requested_mode="mock",
                    store=store,
                    allow_writes_override=True,
                )

            # Missing/wrong confirmation_text rejected for destructive write
            with pytest.raises(ConfirmationTokenError):
                await propose_or_apply_write(
                    db,
                    operation_id=del_op.operation_id,
                    path_params=path_p,
                    query_params=params,
                    body=body_payload,
                    dry_run=False,
                    confirmation_token=dry["confirmation_token"],
                    confirmation_text="WRONG CONFIRM",
                    owner_key="sess-a",
                    requested_mode="mock",
                    store=store,
                    allow_writes_override=True,
                )

            # TOCTOU state drift aborts and consumes token
            with patch(
                "app.services.write_governance._snapshot_state",
                new=AsyncMock(return_value=("drifted_state_digest", [])),
            ):
                with pytest.raises(ConfirmationTokenError, match="TOCTOU"):
                    await propose_or_apply_write(
                        db,
                        operation_id=del_op.operation_id,
                        path_params=path_p,
                        query_params=params,
                        body=body_payload,
                        dry_run=False,
                        confirmation_token=dry["confirmation_token"],
                        confirmation_text=dry["confirmation_text"],
                        owner_key="sess-a",
                        requested_mode="mock",
                        store=store,
                        allow_writes_override=True,
                    )

            # Single-use token is now consumed
            assert len(store) == 0

            # Fresh dry run + valid apply succeeds and writes HMAC fingerprint
            dry2 = await propose_or_apply_write(
                db,
                operation_id=del_op.operation_id,
                path_params=path_p,
                query_params=params,
                body=body_payload,
                dry_run=True,
                owner_key="sess-a",
                requested_mode="mock",
                store=store,
                allow_writes_override=True,
            )
            applied = await propose_or_apply_write(
                db,
                operation_id=del_op.operation_id,
                path_params=path_p,
                query_params=params,
                body=body_payload,
                dry_run=False,
                confirmation_token=dry2["confirmation_token"],
                confirmation_text=dry2["confirmation_text"],
                owner_key="sess-a",
                requested_mode="mock",
                store=store,
                allow_writes_override=True,
            )
            assert applied["status"] == "applied"
            assert applied["hmac_fingerprint"]
            # Replay must fail
            with pytest.raises(ConfirmationTokenError):
                await propose_or_apply_write(
                    db,
                    operation_id=del_op.operation_id,
                    path_params=path_p,
                    query_params=params,
                    body=body_payload,
                    dry_run=False,
                    confirmation_token=dry2["confirmation_token"],
                    confirmation_text=dry2["confirmation_text"],
                    owner_key="sess-a",
                    requested_mode="mock",
                    store=store,
                    allow_writes_override=True,
                )
        finally:
            _delete_recent_exec_logs(db, before_ids)


@pytest.mark.asyncio
async def test_async_job_polling_and_log_fact_extraction() -> None:
    sample_log = (
        "Primavera P6 Scheduling Log\n"
        "Number of Activities: 214\n"
        "Critical Activities: 18\n"
        "Earliest Data Date: 2026-06-01 08:00\n"
        "Latest Early Finish Date: 2027-02-14 16:00\n"
        "Invalid relationship loops\n"
        "None\n"
    )
    facts = extract_p6_job_log_facts(sample_log)
    assert facts == {
        "activities": 214,
        "critical": 18,
        "data_date": "2026-06-01 08:00",
        "latest_early_finish": "2027-02-14 16:00",
        "loops": False,
    }

    with SessionLocal() as db:
        res_mock = await run_and_poll_async_job(
            db,
            request_body={"ProjectObjectId": [3575]},
            execution_mode="mock",
        )
        assert res_mock["finished"] is True
        assert res_mock["is_simulated"] is True
        assert res_mock["facts"]["activities"] == 24

        calls: list[str] = []

        async def fake_live_caller(op, query_p, body_p):
            calls.append(op.endpoint_path)
            if op.endpoint_path.endswith("/job/schedule"):
                return [{"JobId": "1:99", "JobStatus": "Pending"}]
            if "readjobstatus" in op.endpoint_path.lower():
                return {"JobStatus": "Complete"}
            return [{"JobLog": sample_log}]

        res_live = await run_and_poll_async_job(
            db,
            request_body={"ProjectObjectId": [3575]},
            execution_mode="live",
            poll_interval_s=0.0,
            call_op=fake_live_caller,
        )
        assert res_live["job_id"] == "1:99"
        assert res_live["finished"] is True
        assert res_live["is_simulated"] is False
        assert res_live["facts"]["critical"] == 18


@pytest.mark.asyncio
async def test_langgraph_workflow_and_parallel_reads() -> None:
    with SessionLocal() as db:
        before_ids = {r.id for r in db.scalars(select(ApiExecutionLog))}
        fake_plan = PlannerCallResult(
            decision=OperationSelectionDecision(
                intent_summary="List projects via LangGraph state machine",
                action="execute",
                selected_operation_id="getProject",
                path_params={},
                query_params={"Fields": "ObjectId,Id,Name,FinishDate,CurrentBudget"},
                continue_chain=False,
                reason="Matched getProject.",
            ),
            profile="local",
            provider="mock_test",
            model="mock-planner",
            message_count=2,
            estimated_input_tokens=200,
            estimated_output_tokens=40,
            retry_count=0,
            duration_ms=10,
        )
        try:
            with patch(
                "app.services.langgraph_workflow.select_operation_with_llm",
                new=AsyncMock(return_value=fake_plan),
            ):
                state = await run_workflow_graph(
                    db,
                    thread_id="lg-test-1",
                    user_query="Show project budgets and deadlines",
                    requested_mode="mock",
                )
            assert state["final_status"] == "ok"
            assert len(state["executed_steps"]) == 1
            assert state["executed_steps"][0]["execution"]["operation_id"] == "getProject"
            assert state["computed_analytics"] is not None

            par = await execute_parallel_reads(
                db,
                calls=[
                    {"operation_id": "getProject", "query_params": {"Fields": "ObjectId,Name"}},
                    {"operation_id": "getProject", "query_params": {"Fields": "Id,FinishDate"}},
                ],
                requested_mode="mock",
            )
            assert len(par) == 2
            assert all(item["status_code"] == 200 for item in par)
        finally:
            _delete_recent_exec_logs(db, before_ids)


@pytest.mark.asyncio
async def test_mcp_server_tiered_profiles_annotations_and_tool_calls() -> None:
    with SessionLocal() as db:
        before_ids = {r.id for r in db.scalars(select(ApiExecutionLog))}
        try:
            basic_srv = build_mcp_server(profile="basic", db_override=db)
            review_srv = build_mcp_server(profile="review", db_override=db)
            full_srv = build_mcp_server(profile="full", db_override=db)

            assert {t.name for t in (await basic_srv.list_tools())} == set(BASIC_MCP_TOOLS)
            assert {t.name for t in (await review_srv.list_tools())} == set(REVIEW_MCP_TOOLS)
            full_tools = await full_srv.list_tools()
            assert {t.name for t in full_tools} == set(FULL_MCP_TOOLS)

            ann_by_name = {t.name: t.annotations for t in full_tools}
            assert ann_by_name["p6_discover_operations"].read_only_hint is True
            assert ann_by_name["p6_propose_or_apply_write"].read_only_hint is False
            assert ann_by_name["p6_propose_or_apply_write"].destructive_hint is True

            disc_res = await basic_srv.call_tool("p6_discover_operations", {"query": "project budget"})
            disc_payload = json.loads(disc_res.content[0].text)
            assert disc_payload["count"] >= 1

            exec_res = await basic_srv.call_tool(
                "p6_execute_read",
                {"operation_id": "getProject", "query_params": {"Fields": "ObjectId,Id,Name,CurrentBudget"}, "mode": "mock"},
            )
            exec_payload = json.loads(exec_res.content[0].text)
            assert exec_payload["status_code"] == 200
            assert "computed_analytics" in exec_payload

            with pytest.raises(ToolError):
                await basic_srv.call_tool("p6_get_operation_schema", {"operation_id": "nonExistentOp999"})

            client = TestClient(app)
            resp = client.get("/api/settings/mcp-tools?profile=review")
            assert resp.status_code == 200
            body = resp.json()
            assert body["profile"] == "review"
            assert body["tool_count"] == len(REVIEW_MCP_TOOLS)
        finally:
            _delete_recent_exec_logs(db, before_ids)
