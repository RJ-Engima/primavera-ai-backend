from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import uuid

from app.db.models import ApiExecutionLog, Conversation, Message
from app.db.session import SessionLocal
from app.services.ai_provider import format_provider_messages
from app.services.context_manager import (
    build_context_bundle,
    retrieve_relevant_execution_memory,
    update_rolling_summary,
)
from app.services.execution import build_execution_response_summary


def test_execution_response_summary_projects_key_fields() -> None:
    payload = [
        {"ObjectId": 101, "Id": "PRJ-A", "Name": "Alpha", "Status": "Active", "ExtraBlob": "x" * 200},
        {"ObjectId": 102, "Id": "PRJ-B", "Name": "Beta", "Status": "Planned", "ExtraBlob": "y" * 200},
    ]
    summary = build_execution_response_summary(payload)
    assert summary["kind"] == "list"
    assert summary["record_count"] == 2
    assert summary["sample_entities"][0]["ObjectId"] == 101
    assert summary["sample_entities"][0]["Name"] == "Alpha"
    assert "ExtraBlob" not in summary["sample_entities"][0]


def test_context_manager_rolling_summary_execution_memory_and_tool_pair_integrity() -> None:
    with SessionLocal() as db:
        conv = Conversation(
            id=uuid.uuid4(),
            title="Context persistence test",
            system_name="primavera_p6",
        )
        db.add(conv)
        db.flush()

        # Simulate multi-turn history including tool calls and execution logs
        t0 = datetime.now(timezone.utc)
        db.add(
            Message(
                id=uuid.uuid4(),
                conversation_id=conv.id,
                role="user",
                content="Show me all projects filtered by Active status.",
                metadata_json={},
                created_at=t0,
            )
        )
        db.add(
            Message(
                id=uuid.uuid4(),
                conversation_id=conv.id,
                role="assistant_tool_call",
                content=json.dumps({"operation_id": "getProject", "query_params": {"Fields": "ObjectId,Id,Name"}}),
                metadata_json={},
                created_at=t0 + timedelta(seconds=1),
            )
        )
        db.add(
            Message(
                id=uuid.uuid4(),
                conversation_id=conv.id,
                role="tool",
                content=json.dumps({"operation_id": "getProject", "status_code": 200}),
                metadata_json={},
                created_at=t0 + timedelta(seconds=2),
            )
        )
        db.add(
            Message(
                id=uuid.uuid4(),
                conversation_id=conv.id,
                role="assistant",
                content="Found 2 active projects: Alpha (101) and Beta (102).",
                metadata_json={},
                created_at=t0 + timedelta(seconds=3),
            )
        )
        db.add(
            ApiExecutionLog(
                id=uuid.uuid4(),
                conversation_id=conv.id,
                system_name="primavera_p6",
                operation_id="getProject",
                http_method="GET",
                endpoint_path="/project",
                execution_mode="mock",
                request_params={"query": {"Fields": "ObjectId,Id,Name"}},
                status_code=200,
                duration_ms=5,
                is_simulated=True,
                success=True,
                response_summary=build_execution_response_summary(
                    [
                        {"ObjectId": 101, "Id": "PRJ-A", "Name": "Alpha"},
                        {"ObjectId": 102, "Id": "PRJ-B", "Name": "Beta"},
                    ]
                ),
            )
        )
        db.commit()

        try:
            conv = update_rolling_summary(db, conv, force=True)
            assert conv.summary_version == 1
            assert len(conv.summary_json["active_entities"]) == 2
            assert conv.summary_json["active_entities"][0]["ObjectId"] == 101
            assert conv.summary_json["executed_operations"][0]["operation_id"] == "getProject"

            mem = retrieve_relevant_execution_memory(
                db, conversation_id=conv.id, query="activities for Alpha"
            )
            assert len(mem) == 1
            assert mem[0]["entities"][0]["Name"] == "Alpha"

            bundle = build_context_bundle(
                db, conv=conv, current_query="Show activities for Alpha", token_budget=2500
            )
            assert bundle.summary_version == 1
            assert bundle.total_stored_messages == 4

            # Verify native tool_calls formatting keeps assistant tool_calls paired with tool result
            native_msgs = format_provider_messages(
                system_prompt="SYS",
                history_messages=bundle.history_messages,
                current_user_content="Show activities for Alpha",
                use_native_tool_roles=True,
            )
            assert [m["role"] for m in native_msgs] == ["system", "user", "assistant", "tool", "assistant", "user"]
            assert "tool_calls" in native_msgs[2]
            assert native_msgs[3]["tool_call_id"] == native_msgs[2]["tool_calls"][0]["id"]

            # Verify JSON-mode safe formatting preserves tool sequence without requiring tools=[] param
            json_msgs = format_provider_messages(
                system_prompt="SYS",
                history_messages=bundle.history_messages,
                current_user_content="Show activities for Alpha",
                use_native_tool_roles=False,
            )
            assert [m["role"] for m in json_msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
            assert "[API_CALL]" in json_msgs[2]["content"]
            assert "[API_RESULT]" in json_msgs[3]["content"]

            # Test tight token budget trims older units cleanly while preserving summary + warning
            base_time = datetime.now(timezone.utc) + timedelta(seconds=10)
            for i in range(6):
                db.add(
                    Message(
                        id=uuid.uuid4(),
                        conversation_id=conv.id,
                        role="user",
                        content=f"Follow up turn {i} asking about Alpha schedule " + ("details " * 40),
                        metadata_json={},
                        created_at=base_time + timedelta(seconds=i),
                    )
                )
            db.commit()
            tight_bundle = build_context_bundle(
                db, conv=conv, current_query="What about Alpha?", recent_unit_window=4, token_budget=350
            )
            assert tight_bundle.trimmed_units_count > 0
            assert len(tight_bundle.warnings) > 0
            assert tight_bundle.summary_json["active_entities"][0]["ObjectId"] == 101
        finally:
            db.delete(conv)
            db.commit()
