from __future__ import annotations

from datetime import datetime
import json
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy import select

from app.db.models import ApiExecutionLog, Conversation, LlmCallLog
from app.db.session import SessionLocal
from app.services.ai_provider import OperationSelectionDecision, PlannerCallResult
from app.services.analytics import (
    compute_cpm_and_whatif,
    compute_schedule_forensics,
    compute_turn_analytics,
)
from app.services.analytics.cost_evm import compute_cost_and_sizing
from app.services.analytics.normalizer import (
    classify_records,
    normalize_rel_type,
    normalize_status,
    parse_calendar_rule,
    parse_float,
    parse_p6_datetime,
)
from app.services.analytics.schedule_health import compute_schedule_health, working_days_between
from app.services.orchestration import run_chat_orchestration_stream
from app.services.registry import get_operation_by_id


def test_normalizer_handles_p6_string_numbers_enums_and_paths() -> None:
    assert parse_float("80.0") == 80.0
    assert parse_float("1,250.5") == 1250.5
    assert parse_float(True) is None
    assert parse_float(" ") is None

    dt = parse_p6_datetime("2026-06-15T08:00:00-04:00")
    assert dt == datetime(2026, 6, 15, 8, 0, 0)

    assert normalize_status("TK_NotStart") == "not_started"
    assert normalize_status("In Progress") == "in_progress"
    assert normalize_status("TK_Complete") == "completed"

    assert normalize_rel_type("PR_FS") == "FS"
    assert normalize_rel_type("Start to Start") == "SS"

    assert classify_records(endpoint_path="/project", rows=[{"Id": "P1"}]) == "projects"
    assert classify_records(endpoint_path="/activity", rows=[{"ActivityId": "A1"}]) == "activities"
    assert (
        classify_records(
            endpoint_path="/custom",
            rows=[{"PredecessorActivityObjectId": 1, "SuccessorActivityObjectId": 2}],
        )
        == "relationships"
    )


def test_cost_evm_computes_ratios_eac_and_rankings() -> None:
    projects = [
        {
            "ObjectId": 1,
            "Id": "ALPHA",
            "Name": "Alpha Plant",
            "CurrentBudget": "100000.0",
            "SummaryPlannedValueByCost": "50000.0",
            "SummaryEarnedValueByCost": "40000.0",
            "SummaryActualTotalCost": "45000.0",
            "SummaryPlannedDuration": "800.0",
            "SummaryActivityCount": "120",
        },
        {
            "ObjectId": 2,
            "Id": "BETA",
            "Name": "Beta Tower",
            "CurrentBudget": 200000,
            "SummaryPlannedValueByCost": 100000,
            "SummaryEarnedValueByCost": 80000,
            "SummaryActualTotalCost": 75000,
            "SummaryPlannedDuration": 400,
            "SummaryCompletedActivityCount": 10,
            "SummaryInProgressActivityCount": 20,
            "SummaryNotStartedActivityCount": 30,
        },
    ]

    result = compute_cost_and_sizing(projects=projects, cost_rows=[])
    assert result is not None
    assert result["records_analyzed"] == 2

    evm = result["evm"]
    assert evm["bac"] == 300000.0
    assert evm["pv"] == 150000.0
    assert evm["ev"] == 120000.0
    assert evm["ac"] == 120000.0
    assert evm["cv"] == 0.0
    assert evm["cpi"] == 1.0
    assert evm["sv"] == -30000.0
    assert evm["spi"] == 0.8
    assert evm["eac_cpi"] == 300000.0
    assert evm["tcpi_bac"] == 1.0

    rankings = result["rankings"]
    assert rankings["top_by_budget_or_cost"][0]["Id"] == "BETA"
    assert rankings["top_by_duration"][0]["Id"] == "ALPHA"
    assert rankings["top_by_activity_count"][0]["Id"] == "ALPHA"
    assert rankings["top_by_activity_count"][1]["count"] == 60


def test_working_days_between_handles_weekends_holidays_and_24h() -> None:
    # Mon 2026-06-01 08:00 -> Mon 2026-06-08 08:00 skips Sat/Sun = 5 workdays
    start = datetime(2026, 6, 1, 8, 0)
    finish = datetime(2026, 6, 8, 8, 0)
    assert working_days_between(start, finish, hours_per_day=8.0) == 5.0

    # Excluding one weekday holiday leaves 4 workdays
    assert working_days_between(start, finish, hours_per_day=8.0, holidays={"2026-06-03"}) == 4.0

    # Elapsed 24h calendar includes weekends
    assert working_days_between(start, finish, elapsed_24h=True) == 7.0


def test_schedule_health_projects_only_and_full_dcma_checks() -> None:
    proj_only = compute_schedule_health(
        activities=[],
        projects=[
            {
                "Id": "LATE",
                "Name": "Late Finish",
                "DataDate": "2026-06-01T08:00:00",
                "FinishDate": "2026-06-15T16:00:00",
                "SummaryBaselineFinishDate": "2026-06-08T16:00:00",
            },
            {
                "Id": "SOON",
                "Name": "Tight Deadline",
                "DataDate": "2026-06-01T08:00:00",
                "FinishDate": "2026-06-05T16:00:00",
                "SummaryBaselineFinishDate": "2026-06-05T16:00:00",
            },
        ],
    )
    assert proj_only is not None
    assert proj_only["earliest_deadlines"][0]["Id"] == "SOON"
    assert proj_only["largest_baseline_slips"][0]["Id"] == "LATE"
    assert proj_only["largest_baseline_slips"][0]["slip_workdays"] == 5.0

    activities = [
        {
            "ObjectId": 101,
            "ActivityId": "A100",
            "Name": "Complete Foundation",
            "Status": "Completed",
            "Type": "Task Dependent",
            "ActualStartDate": "2026-05-01T08:00:00",
            "ActualFinishDate": "2026-05-15T16:00:00",
            "TotalFloat": "0.0",
        },
        {
            "ObjectId": 102,
            "ActivityId": "A200",
            "Name": "Erect Steel",
            "Status": "In Progress",
            "Type": "Task Dependent",
            "TotalFloat": "-16.0",
            "PrimaryConstraintType": "Mandatory Finish",
            "RemainingDuration": "400.0",
            "RemainingEarlyStartDate": "2026-06-02T08:00:00",
            "FinishDate": "2026-07-10T16:00:00",
            "BaselineFinishDate": "2026-07-03T16:00:00",
        },
        {
            "ObjectId": 103,
            "ActivityId": "A300",
            "Name": "Commissioning",
            "Status": "Not Started",
            "Type": "Task Dependent",
            "TotalFloat": "480.0",
            "PrimaryConstraintType": "",
            "RemainingDuration": "40.0",
            "RemainingEarlyStartDate": "2026-07-13T08:00:00",
        },
        {
            "ObjectId": 104,
            "ActivityId": "A400",
            "Name": "Project Oversight LOE",
            "Status": "In Progress",
            "Type": "Level of Effort",
            "TotalFloat": "0.0",
        },
    ]
    relationships = [
        {
            "PredecessorActivityObjectId": 101,
            "SuccessorActivityObjectId": 102,
            "Type": "Finish to Start",
            "Lag": "0.0",
        },
        {
            "PredecessorActivityObjectId": 102,
            "SuccessorActivityObjectId": 103,
            "Type": "Start to Start",
            "Lag": "16.0",
        },
    ]
    projects = [{"Id": "P1", "DataDate": "2026-06-01T08:00:00"}]

    health = compute_schedule_health(
        activities=activities,
        relationships=relationships,
        projects=projects,
        calendars=[{"HoursPerDay": "8.0"}],
    )
    assert health is not None
    assert health["total_activities"] == 4
    assert health["open_activities"] == 2  # excludes completed + LOE summary
    assert health["status_counts"] == {"not_started": 1, "in_progress": 2, "completed": 1}

    fp = health["float_profile"]
    assert fp["negative_float_count"] == 1
    assert fp["critical_count"] == 1
    assert fp["buckets"]["<0d"] == 1
    assert fp["buckets"][">44d"] == 1
    assert fp["min_float_d"] == -2.0
    assert fp["max_float_d"] == 60.0

    dcma = health["dcma_checks"]
    assert dcma["negative_float"]["pct"] == 50.0
    assert dcma["negative_float"]["pass"] is False
    assert dcma["high_float"]["pct"] == 50.0
    assert dcma["hard_constraints"]["count"] == 1
    assert dcma["high_duration"]["count"] == 1
    assert dcma["lags"]["count"] == 1
    assert dcma["fs_links"]["pct"] == 50.0
    assert dcma["fs_links"]["pass"] is False

    assert health["weighted_score"]["grade"] in {"A", "B", "C", "D", "F"}
    assert health["largest_finish_slips"][0]["ActivityId"] == "A200"


def test_compute_turn_analytics_detects_data_date_mismatch_and_oos() -> None:
    executed_steps = [
        {
            "execution": {
                "resolved_path": "/project",
                "response_data": [
                    {
                        "ObjectId": 1,
                        "Id": "P1",
                        "Name": "Plant 1",
                        "DataDate": "2026-06-01T00:00:00",
                        "CurrentBudget": "50000.0",
                        "FinishDate": "2026-08-01T16:00:00",
                    },
                    {
                        "ObjectId": 2,
                        "Id": "P2",
                        "Name": "Plant 2",
                        "DataDate": "2026-05-15T00:00:00",
                        "CurrentBudget": "25000.0",
                        "FinishDate": "2026-07-01T16:00:00",
                    },
                ],
            }
        },
        {
            "execution": {
                "resolved_path": "/activity",
                "response_data": [
                    {"ObjectId": 10, "ActivityId": "A10", "Status": "In Progress", "TotalFloat": "0"},
                    {"ObjectId": 11, "ActivityId": "A11", "Status": "In Progress", "TotalFloat": "8"},
                ],
            }
        },
        {
            "execution": {
                "resolved_path": "/relationship",
                "response_data": [
                    {"PredecessorActivityObjectId": 10, "SuccessorActivityObjectId": 11, "Type": "PR_FS"},
                ],
            }
        },
    ]
    analytics = compute_turn_analytics(executed_steps)
    assert analytics is not None
    assert analytics["cost_and_sizing"]["evm"]["bac"] == 75000.0
    assert analytics["schedule_health"]["out_of_sequence_count"] == 1
    assert len(analytics["data_dates_seen"]) == 2
    assert "data_date_mismatch_warning" in analytics


@pytest.mark.asyncio
async def test_orchestration_attaches_computed_analytics_to_explainer_and_metadata() -> None:
    with SessionLocal() as db:
        op = get_operation_by_id(db, operation_id="getProject", system_name="primavera_p6")
        if op is None:
            pytest.skip("getProject operation not in DB")

        decision = PlannerCallResult(
            decision=OperationSelectionDecision(
                intent_summary="Retrieve projects for analytics verification",
                action="execute",
                selected_operation_id=op.operation_id,
                path_params={},
                query_params={"Fields": "ObjectId,Id,Name,FinishDate,CurrentBudget"},
                continue_chain=False,
                reason="Mock analytics integration check.",
            ),
            profile="local",
            provider="mock_test",
            model="mock-planner",
            message_count=2,
            estimated_input_tokens=300,
            estimated_output_tokens=40,
            retry_count=0,
            duration_ms=25,
        )

        captured_user_prompts: list[str] = []

        async def fake_stream(**kwargs):
            captured_user_prompts.append(str(kwargs.get("user_prompt") or ""))
            telemetry = kwargs.get("telemetry_out")
            if isinstance(telemetry, dict):
                telemetry.update(
                    {
                        "provider": "mock_test",
                        "model": "mock-explainer",
                        "profile": "local",
                        "input_tokens": 200,
                        "output_tokens": 30,
                    }
                )
            yield "Deterministic summary verified."

        events: list[tuple[str, dict]] = []
        with (
            patch("app.services.orchestration.select_operation_with_llm", new=AsyncMock(return_value=decision)),
            patch("app.services.orchestration.stream_text_response", side_effect=fake_stream),
        ):
            async for raw in run_chat_orchestration_stream(
                db,
                message="Which project has the biggest budget and tightest deadline?",
                system_name="primavera_p6",
                requested_mode="mock",
            ):
                lines = raw.strip().split("\n")
                ev = lines[0].replace("event: ", "").strip()
                data = json.loads(lines[1].replace("data: ", "").strip())
                events.append((ev, data))

        conv_id = next(d["conversation_id"] for e, d in events if e == "conversation")
        try:
            done_payload = next(d for e, d in events if e == "done")
            meta_analytics = done_payload["metadata"].get("computed_analytics")
            assert isinstance(meta_analytics, dict)
            assert "cost_and_sizing" in meta_analytics or "schedule_health" in meta_analytics

            assert len(captured_user_prompts) == 1
            explain_json = json.loads(captured_user_prompts[0])
            assert "computed_analytics" in explain_json
            assert "interactive_dataset" in meta_analytics
            assert "interactive_dataset" not in explain_json["computed_analytics"]
            expected_summary = {k: v for k, v in meta_analytics.items() if k != "interactive_dataset"}
            assert explain_json["computed_analytics"] == expected_summary
        finally:
            for log_row in db.scalars(select(ApiExecutionLog).where(ApiExecutionLog.conversation_id == conv_id)):
                db.delete(log_row)
            for llm_row in db.scalars(select(LlmCallLog).where(LlmCallLog.conversation_id == conv_id)):
                db.delete(llm_row)
            conv = db.get(Conversation, conv_id)
            if conv is not None:
                db.delete(conv)
            db.commit()


def test_calendar_rule_five_eac_variants_and_scurve() -> None:
    cal = parse_calendar_rule(
        {
            "Name": "Middle East Sun-Thu 10h",
            "HoursPerDay": "10.0",
            "StandardWorkWeek": {
                "StandardWorkHours": [
                    {"DayOfWeek": "Sunday", "WorkTime": [{"FromTime": "07:00"}]},
                    {"DayOfWeek": "Friday", "WorkTime": []},
                    {"DayOfWeek": "Saturday", "WorkTime": []},
                ]
            },
            "HolidayOrExceptions": {
                "HolidayOrException": [
                    {"Date": "2026-06-03T00:00:00", "WorkTime": []},
                    {"Date": "2026-06-04T00:00:00", "WorkTime": [{"FromTime": "07:00"}]},
                ]
            },
        }
    )
    assert cal["hours_per_day"] == 10.0
    assert cal["non_working_weekdays"] == {4, 5}
    assert cal["holidays"] == {"2026-06-03"}
    assert cal["is_24h"] is False

    projects = [
        {
            "ObjectId": 1,
            "Id": "P-EVM",
            "Name": "EVM Curve Project",
            "StartDate": "2026-01-01T08:00:00",
            "FinishDate": "2026-03-31T16:00:00",
            "CurrentBudget": "100000.0",
            "SummaryPlannedValueByCost": "50000.0",
            "SummaryEarnedValueByCost": "40000.0",
            "SummaryActualTotalCost": "50000.0",
            "SummaryRemainingTotalCost": "65000.0",
        }
    ]
    res = compute_cost_and_sizing(projects=projects, cost_rows=[])
    assert res is not None
    evm = res["evm"]
    assert evm["eac_at_completion"] == 115000.0
    assert evm["eac_typical"] == 110000.0
    assert evm["eac_cpi"] == 125000.0
    assert evm["eac_cpi_spi"] > 125000.0
    assert evm["eac_composite_80_20"] > evm["eac_typical"]
    assert len(res["scurve"]) == 13
    assert res["scurve"][0]["period"] == "2026-W01"
    assert res["scurve"][-1]["cum_pv"] == pytest.approx(50000.0, rel=1e-2)


def test_forensics_driving_path_redundant_fs_and_cpm_whatif() -> None:
    activities = [
        {
            "ObjectId": 1,
            "ActivityId": "A10",
            "Name": "Site Prep",
            "Status": "Completed",
            "Type": "Task Dependent",
            "ActualStartDate": "2026-05-01T08:00:00",
            "ActualFinishDate": "2026-05-08T16:00:00",
            "RemainingDuration": "16.0",  # Anomaly: completed with remaining duration > 0
        },
        {
            "ObjectId": 2,
            "ActivityId": "A20",
            "Name": "Foundation",
            "Status": "In Progress",
            "Type": "Task Dependent",
            "TotalFloat": "0.0",
            "RemainingDuration": "40.0",  # 5d
            "BaselineStartDate": "2026-05-11T08:00:00",
            "BaselineFinishDate": "2026-05-15T16:00:00",
            "StartDate": "2026-05-11T08:00:00",
            "FinishDate": "2026-05-20T16:00:00",
        },
        {
            "ObjectId": 3,
            "ActivityId": "A30",
            "Name": "Superstructure",
            "Status": "Not Started",
            "Type": "Task Dependent",
            "TotalFloat": "0.0",
            "RemainingDuration": "80.0",  # 10d
            "BaselineStartDate": "2026-05-18T08:00:00",
            "BaselineFinishDate": "2026-05-29T16:00:00",
            "StartDate": "2026-05-21T08:00:00",
            "FinishDate": "2026-06-05T16:00:00",
        },
    ]
    relationships = [
        {"PredecessorActivityObjectId": 1, "SuccessorActivityObjectId": 2, "Type": "FS", "Lag": "0.0"},
        {"PredecessorActivityObjectId": 2, "SuccessorActivityObjectId": 3, "Type": "FS", "Lag": "0.0"},
        {"PredecessorActivityObjectId": 1, "SuccessorActivityObjectId": 3, "Type": "FS", "Lag": "0.0"},  # Transitive redundant!
    ]
    projects = [{"Id": "P1", "DataDate": "2026-05-12T08:00:00", "MustFinishByDate": "2026-06-01T16:00:00"}]

    forensics = compute_schedule_forensics(
        activities=activities,
        relationships=relationships,
        projects=projects,
    )
    assert forensics is not None
    assert forensics["redundant_fs_links"]["count"] == 1
    assert forensics["redundant_fs_links"]["examples"][0]["from"] == "A10"
    assert forensics["redundant_fs_links"]["examples"][0]["to"] == "A30"
    assert forensics["redundant_fs_links"]["examples"][0]["via"] == "A20"
    assert len(forensics["driving_path_summary"]) >= 2
    assert forensics["driving_path_summary"][-1]["ActivityId"] == "A30"
    assert forensics["update_anomalies"][0]["ActivityId"] == "A10"
    assert forensics["slip_decomposition"][0]["ActivityId"] == "A30"
    assert "cpli" in forensics["performance_indices"]

    cpm = compute_cpm_and_whatif(activities=activities, relationships=relationships, slip_days=5.0)
    assert cpm is not None
    assert cpm["baseline_project_duration_d"] == 15.0
    assert cpm["what_if_scenario"]["simulated_duration_d"] == 20.0
    assert cpm["what_if_scenario"]["delta_project_days"] == 5.0
    mc = cpm["monte_carlo_risk"]
    assert mc["p10_days"] <= mc["p50_days"] <= mc["p80_days"] <= mc["p95_days"]
