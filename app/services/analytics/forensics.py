from __future__ import annotations

from collections import deque
from datetime import datetime
from typing import Any

from app.services.analytics.normalizer import (
    is_summary_activity_type,
    normalize_rel_type,
    normalize_status,
    parse_float,
    parse_p6_datetime,
)
from app.services.analytics.schedule_health import working_days_between


def _act_label(act: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in ("ActivityId", "Id", "Name", "ObjectId"):
        if act.get(k) not in (None, ""):
            out[k] = act[k]
    return out


def compute_schedule_forensics(
    *,
    activities: list[dict[str, Any]],
    relationships: list[dict[str, Any]] | None = None,
    projects: list[dict[str, Any]] | None = None,
    hours_per_day: float = 8.0,
    holidays: set[str] | None = None,
    non_working_weekdays: set[int] | None = None,
    elapsed_24h: bool = False,
) -> dict[str, Any] | None:
    """Compute driving-path chains, redundant FS links, slip decomposition, CPLI/BEI, and update anomalies."""
    if not activities:
        return None

    data_date: datetime | None = None
    proj_must_fin: datetime | None = None
    for proj in projects or []:
        if data_date is None:
            data_date = parse_p6_datetime(proj.get("DataDate"))
        if proj_must_fin is None:
            proj_must_fin = parse_p6_datetime(proj.get("MustFinishByDate"))

    def _wd(a: datetime, b: datetime) -> float:
        return working_days_between(
            a,
            b,
            hours_per_day=hours_per_day,
            holidays=holidays,
            non_working_weekdays=non_working_weekdays,
            elapsed_24h=elapsed_24h,
        )

    act_by_oid: dict[float, dict[str, Any]] = {}
    slip_decompositions: list[dict[str, Any]] = []
    update_anomalies: list[dict[str, Any]] = []
    max_early_fin: datetime | None = None
    earliest_es: datetime | None = None

    bei_planned_due = 0
    bei_completed = 0

    for act in activities:
        oid = parse_float(act.get("ObjectId"))
        if oid is not None:
            act_by_oid[oid] = act

        st = normalize_status(act.get("Status"))
        is_sum = is_summary_activity_type(act.get("Type"))

        es = parse_p6_datetime(act.get("EarlyStartDate") or act.get("RemainingEarlyStartDate") or act.get("StartDate"))
        ef = parse_p6_datetime(act.get("EarlyFinishDate") or act.get("RemainingEarlyFinishDate") or act.get("FinishDate"))
        if es and (earliest_es is None or es < earliest_es):
            earliest_es = es
        if ef and (max_early_fin is None or ef > max_early_fin):
            max_early_fin = ef

        # Update integrity anomalies
        as_dt = parse_p6_datetime(act.get("ActualStartDate"))
        af_dt = parse_p6_datetime(act.get("ActualFinishDate"))
        rem_dur = parse_float(act.get("RemainingDuration"))
        if not is_sum:
            if st == "completed":
                if af_dt is None and any(k in act for k in ("ActualFinishDate", "ActualStartDate")):
                    update_anomalies.append({**_act_label(act), "issue": "Completed activity missing ActualFinishDate"})
                if rem_dur is not None and rem_dur > 0:
                    update_anomalies.append({**_act_label(act), "issue": f"Completed activity still has RemainingDuration={rem_dur}h"})
            elif st in ("not_started", "in_progress") and af_dt is not None:
                update_anomalies.append({**_act_label(act), "issue": f"Open activity ({st}) already has ActualFinishDate"})
            if data_date and as_dt and as_dt > data_date:
                update_anomalies.append({**_act_label(act), "issue": "ActualStartDate occurs after project DataDate"})

        # Slip decomposition: start_var + duration_delta == finish_var
        cur_st = parse_p6_datetime(act.get("StartDate") or act.get("EarlyStartDate") or act.get("ActualStartDate"))
        cur_fin = parse_p6_datetime(act.get("FinishDate") or act.get("EarlyFinishDate") or act.get("ActualFinishDate"))
        bl_st = parse_p6_datetime(act.get("BaselineStartDate") or act.get("PlannedStartDate"))
        bl_fin = parse_p6_datetime(act.get("BaselineFinishDate") or act.get("PlannedFinishDate"))
        if cur_st and cur_fin and bl_st and bl_fin:
            start_var = _wd(bl_st, cur_st)
            finish_var = _wd(bl_fin, cur_fin)
            cur_dur = _wd(cur_st, cur_fin)
            bl_dur = _wd(bl_st, bl_fin)
            dur_delta = round(cur_dur - bl_dur, 2)
            if abs(finish_var) >= 0.5 or abs(start_var) >= 0.5:
                slip_decompositions.append(
                    {
                        **_act_label(act),
                        "start_var_workdays": start_var,
                        "duration_delta_workdays": dur_delta,
                        "finish_var_workdays": finish_var,
                    }
                )

        if data_date and bl_fin and not is_sum:
            if bl_fin <= data_date:
                bei_planned_due += 1
            if st == "completed" and (af_dt is None or af_dt <= data_date):
                bei_completed += 1

    slip_decompositions.sort(key=lambda r: float(r.get("finish_var_workdays") or 0.0), reverse=True)

    # Relationships forensics: redundant transitive FS + backward controlling driving chain
    rels = relationships or []
    fs_adj: dict[float, set[float]] = {}
    fs_edges: list[tuple[float, float]] = []
    preds_of: dict[float, list[tuple[float, str, float]]] = {}

    for rel in rels:
        p_oid = parse_float(rel.get("PredecessorActivityObjectId"))
        s_oid = parse_float(rel.get("SuccessorActivityObjectId"))
        if p_oid is None or s_oid is None:
            continue
        rtype = normalize_rel_type(rel.get("Type"))
        lag_h = parse_float(rel.get("Lag")) or 0.0
        preds_of.setdefault(s_oid, []).append((p_oid, rtype, lag_h))
        if rtype == "FS" and lag_h == 0.0:
            fs_adj.setdefault(p_oid, set()).add(s_oid)
            fs_edges.append((p_oid, s_oid))

    redundant_fs: list[dict[str, Any]] = []
    for u, v in fs_edges:
        # BFS from neighbors w != v of u up to depth 3 to see if u -> ... -> v already exists
        visited = {u}
        q: deque[tuple[float, float, int]] = deque()
        for w in fs_adj.get(u, ()):
            if w != v:
                visited.add(w)
                q.append((w, w, 1))
        found_via: float | None = None
        while q and found_via is None:
            cur_node, first_hop, depth = q.popleft()
            if depth > 3:
                continue
            for nxt in fs_adj.get(cur_node, ()):
                if nxt == v:
                    found_via = first_hop
                    break
                if nxt not in visited:
                    visited.add(nxt)
                    q.append((nxt, first_hop, depth + 1))
        if found_via is not None:
            u_act = act_by_oid.get(u, {"ObjectId": int(u)})
            v_act = act_by_oid.get(v, {"ObjectId": int(v)})
            via_act = act_by_oid.get(found_via, {"ObjectId": int(found_via)})
            redundant_fs.append(
                {
                    "from": u_act.get("ActivityId") or u_act.get("Name") or int(u),
                    "to": v_act.get("ActivityId") or v_act.get("Name") or int(v),
                    "via": via_act.get("ActivityId") or via_act.get("Name") or int(found_via),
                }
            )

    # Driving path backward walk from top slipped or lowest-float open target activity
    driving_chain: list[dict[str, Any]] = []
    if preds_of and act_by_oid:
        target_oid: float | None = None
        if slip_decompositions:
            top_oid = parse_float(slip_decompositions[0].get("ObjectId"))
            if top_oid is not None and top_oid in act_by_oid:
                target_oid = top_oid
        if target_oid is None:
            open_oids = [
                oid
                for oid, a in act_by_oid.items()
                if normalize_status(a.get("Status")) != "completed" and not is_summary_activity_type(a.get("Type"))
            ]
            if open_oids:
                target_oid = min(
                    open_oids,
                    key=lambda oid: (
                        parse_float(act_by_oid[oid].get("TotalFloat"))
                        if parse_float(act_by_oid[oid].get("TotalFloat")) is not None
                        else 999999.0
                    ),
                )

        if target_oid is not None:
            cur = target_oid
            seen_chain: set[float] = set()
            while cur is not None and cur not in seen_chain and len(driving_chain) < 12:
                seen_chain.add(cur)
                cur_act = act_by_oid.get(cur, {"ObjectId": int(cur)})
                tf_raw = parse_float(cur_act.get("TotalFloat"))
                tf_d = round(tf_raw / max(1.0, hours_per_day), 2) if tf_raw is not None else None
                driving_chain.append(
                    {
                        **_act_label(cur_act),
                        "status": normalize_status(cur_act.get("Status")),
                        **({"total_float_d": tf_d} if tf_d is not None else {}),
                    }
                )
                cand_preds = [p for p in preds_of.get(cur, []) if p[0] not in seen_chain and p[0] in act_by_oid]
                if not cand_preds:
                    break
                # Controlling predecessor = open preferred, minimal TotalFloat, latest finish
                def _pred_priority(item: tuple[float, str, float]) -> tuple[int, float, str]:
                    p_oid, _, _ = item
                    pa = act_by_oid[p_oid]
                    is_done = 1 if normalize_status(pa.get("Status")) == "completed" else 0
                    ptf = parse_float(pa.get("TotalFloat"))
                    tf_key = ptf if ptf is not None else 999999.0
                    fin_str = str(pa.get("FinishDate") or pa.get("EarlyFinishDate") or "")
                    return (is_done, tf_key, fin_str)

                best_pred = min(cand_preds, key=_pred_priority)
                driving_chain[-1]["driven_by_link"] = best_pred[1]
                cur = best_pred[0]
            driving_chain.reverse()

    out: dict[str, Any] = {}
    if slip_decompositions:
        out["slip_decomposition"] = slip_decompositions[:10]
    if update_anomalies:
        out["update_anomalies"] = update_anomalies[:10]
    if redundant_fs:
        out["redundant_fs_links"] = {
            "count": len(redundant_fs),
            "examples": redundant_fs[:8],
        }
    if len(driving_chain) >= 2:
        out["driving_path_summary"] = driving_chain

    # CPLI and BEI
    indices: dict[str, float] = {}
    if bei_planned_due > 0:
        indices["bei"] = round(bei_completed / bei_planned_due, 3)
    ref_start = data_date or earliest_es
    if ref_start and max_early_fin and max_early_fin > ref_start:
        cpl_days = max(1.0, _wd(ref_start, max_early_fin))
        if proj_must_fin is not None:
            proj_float_d = _wd(max_early_fin, proj_must_fin)
            indices["cpli"] = round((cpl_days + proj_float_d) / cpl_days, 3)
        else:
            # Estimate CPLI using min open total float across activities if MustFinishByDate is absent
            open_tfs = [
                (parse_float(a.get("TotalFloat")) or 0.0) / max(1.0, hours_per_day)
                for a in activities
                if normalize_status(a.get("Status")) != "completed"
                and not is_summary_activity_type(a.get("Type"))
                and parse_float(a.get("TotalFloat")) is not None
            ]
            if open_tfs:
                min_tf_d = min(open_tfs)
                indices["cpli"] = round((cpl_days + min_tf_d) / cpl_days, 3)
    if indices:
        out["performance_indices"] = indices

    return out or None
