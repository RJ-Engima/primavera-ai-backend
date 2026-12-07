from __future__ import annotations

from typing import Any

from app.services.analytics.cost_evm import compute_cost_and_sizing
from app.services.analytics.cpm_whatif import compute_cpm_and_whatif
from app.services.analytics.forensics import compute_schedule_forensics
from app.services.analytics.normalizer import (
    classify_records,
    normalize_rel_type,
    normalize_status,
    parse_calendar_rule,
    parse_float,
    parse_p6_datetime,
)
from app.services.analytics.schedule_health import compute_schedule_health, working_days_between


def _build_interactive_dataset(
    *,
    projects: list[dict[str, Any]],
    activities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    wbs_rows: list[dict[str, Any]],
    hpd: float,
    holidays: set[str],
    non_working_weekdays: set[int],
    elapsed_24h: bool,
) -> dict[str, Any] | None:
    """Emit compact indexed sliceable rows for client-side React KPI slicing & CPM sensitivity."""
    wbs_names: dict[str, str] = {}
    for w in wbs_rows:
        w_oid = w.get("ObjectId")
        w_label = str(w.get("Name") or w.get("Code") or "").strip()
        if w_oid is not None and w_label:
            wbs_names[str(w_oid)] = w_label

    if activities:
        rows: list[dict[str, Any]] = []
        for a in activities[:200]:
            tf_raw = parse_float(a.get("TotalFloat"))
            tf_d = round(tf_raw / max(1.0, hpd), 2) if tf_raw is not None else None
            fin = parse_p6_datetime(a.get("FinishDate") or a.get("EarlyFinishDate") or a.get("ActualFinishDate"))
            bl_fin = parse_p6_datetime(a.get("BaselineFinishDate") or a.get("PlannedFinishDate"))
            slip_d = (
                working_days_between(
                    bl_fin,
                    fin,
                    hours_per_day=hpd,
                    holidays=holidays,
                    non_working_weekdays=non_working_weekdays,
                    elapsed_24h=elapsed_24h,
                )
                if (fin is not None and bl_fin is not None)
                else None
            )
            w_oid = a.get("WBSObjectId")
            wbs_label = (
                wbs_names.get(str(w_oid))
                or str(a.get("WBSName") or a.get("WBSCode") or (f"WBS {w_oid}" if w_oid is not None else ""))
            )
            dur_h = parse_float(a.get("RemainingDuration"))
            if dur_h is None:
                dur_h = parse_float(a.get("PlannedDuration"))
            budget = (
                parse_float(a.get("PlannedTotalCost"))
                or parse_float(a.get("PlannedCost"))
                or parse_float(a.get("AtCompletionTotalCost"))
            )
            actual = parse_float(a.get("ActualTotalCost")) or parse_float(a.get("ActualCost"))
            rows.append(
                {
                    "oid": a.get("ObjectId"),
                    "code": str(a.get("ActivityId") or a.get("Id") or ""),
                    "name": str(a.get("Name") or ""),
                    "wbs": wbs_label or "Unassigned",
                    "status": normalize_status(a.get("Status")),
                    **({"float_d": tf_d} if tf_d is not None else {}),
                    **({"dur_h": round(dur_h, 1)} if dur_h is not None else {}),
                    **({"budget": round(budget, 2)} if budget is not None else {}),
                    **({"actual": round(actual, 2)} if actual is not None else {}),
                    **({"slip_d": slip_d} if slip_d is not None else {}),
                    **({"finish": fin.strftime("%Y-%m-%d")} if fin is not None else {}),
                }
            )
        links = [
            {
                "p": rel.get("PredecessorActivityObjectId"),
                "s": rel.get("SuccessorActivityObjectId"),
                "t": normalize_rel_type(rel.get("Type")),
                "lag_h": parse_float(rel.get("Lag")) or 0.0,
            }
            for rel in relationships[:400]
            if rel.get("PredecessorActivityObjectId") is not None and rel.get("SuccessorActivityObjectId") is not None
        ]
        return {
            "entity_type": "activities",
            "total_available": len(activities),
            "hours_per_day": hpd,
            "rows": rows,
            **({"links": links} if links else {}),
        }

    if projects:
        proj_rows: list[dict[str, Any]] = []
        for p in projects[:150]:
            fin = parse_p6_datetime(p.get("FinishDate") or p.get("ScheduledFinishDate") or p.get("MustFinishByDate"))
            bl_fin = parse_p6_datetime(p.get("SummaryBaselineFinishDate"))
            slip_d = (
                working_days_between(
                    bl_fin,
                    fin,
                    hours_per_day=hpd,
                    holidays=holidays,
                    non_working_weekdays=non_working_weekdays,
                    elapsed_24h=elapsed_24h,
                )
                if (fin is not None and bl_fin is not None)
                else None
            )
            budget = (
                parse_float(p.get("CurrentBudget"))
                or parse_float(p.get("SummaryAtCompletionTotalCost"))
                or parse_float(p.get("SummaryPlannedCost"))
            )
            actual = parse_float(p.get("SummaryActualTotalCost")) or parse_float(p.get("ActualCost"))
            dur_h = parse_float(p.get("SummaryAtCompletionDuration")) or parse_float(p.get("SummaryPlannedDuration"))
            proj_rows.append(
                {
                    "oid": p.get("ObjectId"),
                    "code": str(p.get("Id") or ""),
                    "name": str(p.get("Name") or ""),
                    "wbs": str(p.get("ParentEPSObjectId") or "Portfolio"),
                    "status": normalize_status(p.get("Status")),
                    **({"dur_h": round(dur_h, 1)} if dur_h is not None else {}),
                    **({"budget": round(budget, 2)} if budget is not None else {}),
                    **({"actual": round(actual, 2)} if actual is not None else {}),
                    **({"slip_d": slip_d} if slip_d is not None else {}),
                    **({"finish": fin.strftime("%Y-%m-%d")} if fin is not None else {}),
                }
            )
        return {
            "entity_type": "projects",
            "total_available": len(projects),
            "hours_per_day": hpd,
            "rows": proj_rows,
        }

    return None


def compute_turn_analytics(executed_steps: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Run deterministic REST-portable P6 analytics across all records fetched in a turn."""
    if not executed_steps:
        return None

    projects: list[dict[str, Any]] = []
    activities: list[dict[str, Any]] = []
    relationships: list[dict[str, Any]] = []
    cost_rows: list[dict[str, Any]] = []
    calendars: list[dict[str, Any]] = []
    wbs_rows: list[dict[str, Any]] = []
    data_dates: list[str] = []

    for step in executed_steps:
        ex = step.get("execution") or {}
        endpoint_path = str(ex.get("resolved_path") or ex.get("endpoint_path") or "")
        payload = ex.get("response_data")
        rows = (
            [r for r in payload if isinstance(r, dict)]
            if isinstance(payload, list)
            else ([payload] if isinstance(payload, dict) and "fields" not in payload else [])
        )
        if not rows:
            continue

        for row in rows:
            dd = parse_p6_datetime(row.get("DataDate"))
            if dd is not None:
                ds = dd.strftime("%Y-%m-%d %H:%M")
                if ds not in data_dates:
                    data_dates.append(ds)

        kind = classify_records(endpoint_path=endpoint_path, rows=rows)
        if kind == "projects":
            projects.extend(rows)
        elif kind == "activities":
            activities.extend(rows)
        elif kind == "relationships":
            relationships.extend(rows)
        elif kind in ("expenses", "assignments", "baselines"):
            cost_rows.extend(rows)
        elif kind == "calendars":
            calendars.extend(rows)
        elif kind == "wbs":
            wbs_rows.extend(rows)

    cal_rule = parse_calendar_rule(calendars[0] if calendars else None)
    hpd = float(cal_rule["hours_per_day"])
    hols: set[str] = set(cal_rule["holidays"])
    off_days: set[int] = set(cal_rule["non_working_weekdays"])
    elapsed_24h = bool(cal_rule["is_24h"])

    analytics: dict[str, Any] = {}
    cost_summary = compute_cost_and_sizing(
        projects=projects,
        cost_rows=cost_rows,
        activities=activities,
    )
    if cost_summary:
        analytics["cost_and_sizing"] = cost_summary

    sched_summary = compute_schedule_health(
        activities=activities,
        relationships=relationships,
        projects=projects,
        calendars=calendars,
    )
    if sched_summary:
        analytics["schedule_health"] = sched_summary

    forensics_summary = compute_schedule_forensics(
        activities=activities,
        relationships=relationships,
        projects=projects,
        hours_per_day=hpd,
        holidays=hols,
        non_working_weekdays=off_days,
        elapsed_24h=elapsed_24h,
    )
    if forensics_summary:
        analytics["forensics"] = forensics_summary

    cpm_summary = compute_cpm_and_whatif(
        activities=activities,
        relationships=relationships,
        hours_per_day=hpd,
    )
    if cpm_summary:
        analytics["cpm_simulation"] = cpm_summary

    interactive_dataset = _build_interactive_dataset(
        projects=projects,
        activities=activities,
        relationships=relationships,
        wbs_rows=wbs_rows,
        hpd=hpd,
        holidays=hols,
        non_working_weekdays=off_days,
        elapsed_24h=elapsed_24h,
    )
    if interactive_dataset and analytics:
        analytics["interactive_dataset"] = interactive_dataset

    if data_dates:
        analytics["data_dates_seen"] = data_dates
        if len(data_dates) > 1:
            analytics["data_date_mismatch_warning"] = (
                "Multiple distinct DataDates observed across executed calls; compare timelines cautiously."
            )

    return analytics or None
