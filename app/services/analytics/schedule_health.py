from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from app.services.analytics.normalizer import (
    HARD_CONSTRAINTS,
    is_summary_activity_type,
    normalize_rel_type,
    normalize_status,
    parse_calendar_rule,
    parse_float,
    parse_p6_datetime,
)

DCMA_LIMIT_DAYS = 44.0

_HC_WEIGHTS: dict[str, tuple[int, str, float]] = {
    # check -> (weight, direction 'at_most'|'at_least', threshold_pct_or_ratio)
    "logic": (20, "at_most", 5.0),
    "logic_density": (20, "at_least", 1.5),
    "negative_float": (15, "at_most", 0.0),
    "high_float": (10, "at_most", 5.0),
    "hard_constraints": (10, "at_most", 5.0),
    "high_duration": (5, "at_most", 5.0),
    "leads": (5, "at_most", 0.0),
    "lags": (5, "at_most", 5.0),
    "fs_links": (5, "at_least", 90.0),
}


def working_days_between(
    start: datetime,
    finish: datetime,
    *,
    hours_per_day: float = 8.0,
    holidays: set[str] | None = None,
    non_working_weekdays: set[int] | None = None,
    elapsed_24h: bool = False,
) -> float:
    """Compute signed working days between two datetimes using calendar workweeks/holidays or 24h elapsed."""
    if start == finish:
        return 0.0
    sign = 1.0 if finish >= start else -1.0
    a, b = (start, finish) if finish >= start else (finish, start)
    if elapsed_24h:
        return round(sign * ((b - a).total_seconds() / 86400.0), 2)

    cur = a.date()
    end_d = b.date()
    hols = holidays or set()
    off_days = {5, 6} if non_working_weekdays is None else non_working_weekdays
    workdays = 0
    while cur < end_d:
        if cur.weekday() not in off_days and cur.isoformat() not in hols:
            workdays += 1
        cur += timedelta(days=1)
    # Fractional intra-day hours clamped neatly to daily hours
    sec_diff = (b.hour * 3600 + b.minute * 60) - (a.hour * 3600 + a.minute * 60)
    frac_days = max(-1.0, min(1.0, sec_diff / (max(1.0, hours_per_day) * 3600.0)))
    return round(sign * max(0.0, workdays + frac_days), 2)


def _float_bucket_label(tf_days: float) -> str:
    if tf_days < 0:
        return "<0d"
    if tf_days == 0:
        return "0d"
    if tf_days <= 10:
        return "0-10d"
    if tf_days <= DCMA_LIMIT_DAYS:
        return "10-44d"
    return ">44d"


def _grade_for_score(points: float) -> str:
    if points >= 90:
        return "A"
    if points >= 80:
        return "B"
    if points >= 70:
        return "C"
    if points >= 55:
        return "D"
    return "F"


def compute_schedule_health(
    *,
    activities: list[dict[str, Any]],
    relationships: list[dict[str, Any]] | None = None,
    projects: list[dict[str, Any]] | None = None,
    calendars: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Compute DCMA-aligned schedule quality, float buckets, open ends, and slip metrics."""
    if not activities and not projects:
        return None

    default_cal_rule = parse_calendar_rule(calendars[0] if calendars else None)
    cal_by_oid: dict[float, dict[str, Any]] = {}
    for cal in calendars or []:
        rule = parse_calendar_rule(cal)
        c_oid = parse_float(cal.get("ObjectId"))
        if c_oid is not None:
            cal_by_oid[c_oid] = rule

    hpd = float(default_cal_rule["hours_per_day"])
    default_hols: set[str] = set(default_cal_rule["holidays"])
    default_off: set[int] = set(default_cal_rule["non_working_weekdays"])
    default_24h = bool(default_cal_rule["is_24h"])

    data_date: datetime | None = None
    for proj in projects or []:
        dd = parse_p6_datetime(proj.get("DataDate"))
        if dd is not None:
            data_date = dd
            break

    if not activities:
        # Project-level deadline / slip highlights when only projects were queried
        deadlines: list[tuple[datetime, dict[str, Any]]] = []
        slip_rows: list[tuple[float, dict[str, Any]]] = []
        for p in projects or []:
            fin = (
                parse_p6_datetime(p.get("FinishDate"))
                or parse_p6_datetime(p.get("ScheduledFinishDate"))
                or parse_p6_datetime(p.get("MustFinishByDate"))
            )
            label = {k: p[k] for k in ("Id", "Name", "ObjectId") if p.get(k) not in (None, "")}
            if fin is not None:
                deadlines.append((fin, {**label, "finish": fin.strftime("%Y-%m-%d")}))
            bl_fin = parse_p6_datetime(p.get("SummaryBaselineFinishDate"))
            if fin is not None and bl_fin is not None:
                slip_d = working_days_between(
                    bl_fin,
                    fin,
                    hours_per_day=hpd,
                    holidays=default_hols,
                    non_working_weekdays=default_off,
                    elapsed_24h=default_24h,
                )
                slip_rows.append((slip_d, {**label, "slip_workdays": slip_d}))
        out_proj: dict[str, Any] = {}
        if data_date is not None:
            out_proj["data_date"] = data_date.strftime("%Y-%m-%d")
        if deadlines:
            deadlines.sort(key=lambda pair: pair[0])
            out_proj["earliest_deadlines"] = [d for _, d in deadlines[:5]]
        if slip_rows:
            slip_rows.sort(key=lambda pair: pair[0], reverse=True)
            out_proj["largest_baseline_slips"] = [s for _, s in slip_rows[:5]]
        return out_proj or None

    status_counts = {"not_started": 0, "in_progress": 0, "completed": 0}
    open_work: list[dict[str, Any]] = []
    task_rsrc_open: list[dict[str, Any]] = []

    tf_values_days: list[tuple[float, dict[str, Any]]] = []
    buckets = {"<0d": 0, "0d": 0, "0-10d": 0, "10-44d": 0, ">44d": 0}
    negative_float_count = 0
    critical_count = 0
    high_float_count = 0
    hard_constraint_count = 0
    high_duration_count = 0
    invalid_dates_count = 0
    slip_items: list[tuple[float, dict[str, Any]]] = []

    has_tf = False
    has_cstr = False
    has_dur = False

    for act in activities:
        st = normalize_status(act.get("Status"))
        if st in status_counts:
            status_counts[st] += 1
        is_completed = st == "completed"
        summary_type = is_summary_activity_type(act.get("Type"))
        if not is_completed and not summary_type:
            open_work.append(act)
            task_rsrc_open.append(act)

        tf_raw = parse_float(act.get("TotalFloat"))
        if tf_raw is not None and not is_completed and not summary_type:
            has_tf = True
            # P6 REST usually returns TotalFloat in hours (matching PMDB); treat uniformly via hpd
            tf_days = round(tf_raw / hpd, 2)
            buckets[_float_bucket_label(tf_days)] += 1
            if tf_days < 0:
                negative_float_count += 1
            if tf_days <= 0:
                critical_count += 1
            if tf_days > DCMA_LIMIT_DAYS:
                high_float_count += 1
            lbl = {k: act[k] for k in ("Id", "ActivityId", "Name", "ObjectId") if act.get(k) not in (None, "")}
            tf_values_days.append((tf_days, {**lbl, "total_float_d": tf_days}))

        if "PrimaryConstraintType" in act or "SecondaryConstraintType" in act:
            has_cstr = True
            if not is_completed and not summary_type:
                c1 = str(act.get("PrimaryConstraintType") or "").strip().lower()
                c2 = str(act.get("SecondaryConstraintType") or "").strip().lower()
                if c1 in HARD_CONSTRAINTS or c2 in HARD_CONSTRAINTS:
                    hard_constraint_count += 1

        rem_dur = parse_float(act.get("RemainingDuration"))
        if rem_dur is None:
            rem_dur = parse_float(act.get("PlannedDuration"))
        if rem_dur is not None and not is_completed and not summary_type:
            has_dur = True
            if (rem_dur / hpd) > DCMA_LIMIT_DAYS:
                high_duration_count += 1

        if data_date is not None:
            as_dt = parse_p6_datetime(act.get("ActualStartDate"))
            af_dt = parse_p6_datetime(act.get("ActualFinishDate"))
            es_dt = parse_p6_datetime(act.get("RemainingEarlyStartDate") or act.get("EarlyStartDate"))
            if (as_dt and as_dt > data_date) or (af_dt and af_dt > data_date) or (not is_completed and es_dt and es_dt < data_date):
                invalid_dates_count += 1

        fin_dt = parse_p6_datetime(act.get("FinishDate") or act.get("EarlyFinishDate") or act.get("ActualFinishDate"))
        bl_dt = parse_p6_datetime(act.get("BaselineFinishDate") or act.get("PlannedFinishDate"))
        if fin_dt is not None and bl_dt is not None:
            cal_rule = cal_by_oid.get(parse_float(act.get("CalendarObjectId")) or -1.0, default_cal_rule)
            var_d = working_days_between(
                bl_dt,
                fin_dt,
                hours_per_day=float(cal_rule["hours_per_day"]),
                holidays=cal_rule["holidays"],
                non_working_weekdays=cal_rule["non_working_weekdays"],
                elapsed_24h=bool(cal_rule["is_24h"]),
            )
            if abs(var_d) > 0.1:
                lbl = {k: act[k] for k in ("Id", "ActivityId", "Name", "ObjectId") if act.get(k) not in (None, "")}
                slip_items.append((var_d, {**lbl, "finish_var_workdays": var_d}))

    checks: dict[str, dict[str, Any]] = {}
    open_n = len(open_work)
    if open_n > 0 and has_tf:
        neg_pct = round((negative_float_count / open_n) * 100.0, 1)
        high_pct = round((high_float_count / open_n) * 100.0, 1)
        checks["negative_float"] = {"count": negative_float_count, "out_of": open_n, "pct": neg_pct, "pass": neg_pct <= 0.0}
        checks["high_float"] = {"count": high_float_count, "out_of": open_n, "pct": high_pct, "pass": high_pct <= 5.0}
    if open_n > 0 and has_cstr:
        cstr_pct = round((hard_constraint_count / open_n) * 100.0, 1)
        checks["hard_constraints"] = {"count": hard_constraint_count, "out_of": open_n, "pct": cstr_pct, "pass": cstr_pct <= 5.0}
    if open_n > 0 and has_dur:
        hd_pct = round((high_duration_count / open_n) * 100.0, 1)
        checks["high_duration"] = {"count": high_duration_count, "out_of": open_n, "pct": hd_pct, "pass": hd_pct <= 5.0}
    if data_date is not None and activities:
        inv_pct = round((invalid_dates_count / len(activities)) * 100.0, 1)
        checks["invalid_dates"] = {"count": invalid_dates_count, "out_of": len(activities), "pct": inv_pct, "pass": inv_pct <= 0.0}

    rels = relationships or []
    oos_count = 0
    if rels:
        act_by_oid = {parse_float(a.get("ObjectId")): a for a in activities if parse_float(a.get("ObjectId")) is not None}
        preds_of: dict[float, list[dict[str, Any]]] = {}
        succs_of: dict[float, list[dict[str, Any]]] = {}
        leads_n = 0
        lags_n = 0
        fs_n = 0
        open_succ_links = 0
        for rel in rels:
            s_oid = parse_float(rel.get("SuccessorActivityObjectId"))
            p_oid = parse_float(rel.get("PredecessorActivityObjectId"))
            if s_oid is not None:
                preds_of.setdefault(s_oid, []).append(rel)
            if p_oid is not None:
                succs_of.setdefault(p_oid, []).append(rel)
            rtype = normalize_rel_type(rel.get("Type"))
            lag_h = parse_float(rel.get("Lag")) or 0.0
            succ_act = act_by_oid.get(s_oid) if s_oid is not None else None
            pred_act = act_by_oid.get(p_oid) if p_oid is not None else None
            if succ_act and normalize_status(succ_act.get("Status")) != "completed":
                open_succ_links += 1
                if rtype == "FS":
                    fs_n += 1
                if lag_h < 0:
                    leads_n += 1
                elif lag_h > 0:
                    lags_n += 1
            if (
                succ_act
                and pred_act
                and rtype == "FS"
                and normalize_status(succ_act.get("Status")) != "not_started"
                and normalize_status(pred_act.get("Status")) != "completed"
            ):
                oos_count += 1

        if open_n > 0:
            open_ends = 0
            for a in open_work:
                oid = parse_float(a.get("ObjectId"))
                if oid is None:
                    continue
                if not preds_of.get(oid) or not succs_of.get(oid):
                    open_ends += 1
            logic_pct = round((open_ends / open_n) * 100.0, 1)
            density = round(open_succ_links / open_n, 2)
            checks["logic"] = {"count": open_ends, "out_of": open_n, "pct": logic_pct, "pass": logic_pct <= 5.0}
            checks["logic_density"] = {"value": density, "pass": density >= 1.5}
        if open_succ_links > 0:
            leads_pct = round((leads_n / open_succ_links) * 100.0, 1)
            lags_pct = round((lags_n / open_succ_links) * 100.0, 1)
            fs_pct = round((fs_n / open_succ_links) * 100.0, 1)
            checks["leads"] = {"count": leads_n, "out_of": open_succ_links, "pct": leads_pct, "pass": leads_pct <= 0.0}
            checks["lags"] = {"count": lags_n, "out_of": open_succ_links, "pct": lags_pct, "pass": lags_pct <= 5.0}
            checks["fs_links"] = {"count": fs_n, "out_of": open_succ_links, "pct": fs_pct, "pass": fs_pct >= 90.0}

    # Weighted DCMA score over available evaluated checks
    earned = 0.0
    possible = 0
    for chk_name, (wt, direction, thr) in _HC_WEIGHTS.items():
        if chk_name not in checks:
            continue
        possible += wt
        metric = checks[chk_name]["value"] if chk_name == "logic_density" else checks[chk_name]["pct"]
        if checks[chk_name]["pass"]:
            earned += wt
        elif direction == "at_most" and thr > 0 and metric <= thr * 2.0:
            earned += wt * 0.5
        elif direction == "at_least" and metric >= thr * 0.9:
            earned += wt * 0.5

    summary: dict[str, Any] = {
        "total_activities": len(activities),
        "open_activities": open_n,
        "status_counts": status_counts,
        "hours_per_day": hpd,
    }
    if has_tf:
        tf_values_days.sort(key=lambda pair: pair[0])
        summary["float_profile"] = {
            "critical_count": critical_count,
            "negative_float_count": negative_float_count,
            "min_float_d": tf_values_days[0][0],
            "max_float_d": tf_values_days[-1][0],
            "buckets": buckets,
            "most_critical": [item for _, item in tf_values_days[:3]],
        }
    if checks:
        summary["dcma_checks"] = checks
    if possible > 0:
        pts = round((earned / possible) * 100.0, 1)
        summary["weighted_score"] = {"points": pts, "grade": _grade_for_score(pts), "evaluated_weight": possible}
    if oos_count > 0:
        summary["out_of_sequence_count"] = oos_count
    if slip_items:
        slip_items.sort(key=lambda pair: pair[0], reverse=True)
        summary["largest_finish_slips"] = [item for _, item in slip_items[:5]]
    return summary
