from __future__ import annotations

from collections import deque
import random
from typing import Any

from app.services.analytics.normalizer import (
    is_summary_activity_type,
    normalize_rel_type,
    normalize_status,
    parse_float,
)


def _edge_es_constraint(pred_es: float, pred_ef: float, succ_dur: float, rtype: str, lag_d: float) -> float:
    if rtype == "FS":
        return pred_ef + lag_d
    if rtype == "SS":
        return pred_es + lag_d
    if rtype == "FF":
        return (pred_ef + lag_d) - succ_dur
    if rtype == "SF":
        return (pred_es + lag_d) - succ_dur
    return pred_ef + lag_d


def _edge_lf_constraint(succ_ls: float, succ_lf: float, pred_dur: float, rtype: str, lag_d: float) -> float:
    if rtype == "FS":
        return succ_ls - lag_d
    if rtype == "SS":
        return (succ_ls - lag_d) + pred_dur
    if rtype == "FF":
        return succ_lf - lag_d
    if rtype == "SF":
        return (succ_lf - lag_d) + pred_dur
    return succ_ls - lag_d


def _run_cpm_pass(
    topo_order: list[int],
    durations: dict[int, float],
    succs: dict[int, list[tuple[int, str, float]]],
    preds: dict[int, list[tuple[int, str, float]]],
) -> tuple[float, dict[int, float], dict[int, float], dict[int, float]]:
    es: dict[int, float] = {n: 0.0 for n in topo_order}
    ef: dict[int, float] = {}
    for n in topo_order:
        d = durations[n]
        start_val = 0.0
        for p, rtype, lag_d in preds.get(n, ()):
            if p not in ef:
                continue
            start_val = max(start_val, _edge_es_constraint(es[p], ef[p], d, rtype, lag_d))
        es[n] = max(0.0, start_val)
        ef[n] = es[n] + d

    proj_dur = max(ef.values(), default=0.0)
    lf: dict[int, float] = {n: proj_dur for n in topo_order}
    ls: dict[int, float] = {}
    for n in reversed(topo_order):
        d = durations[n]
        fin_val = proj_dur
        for s, rtype, lag_d in succs.get(n, ()):
            if s not in ls:
                continue
            fin_val = min(fin_val, _edge_lf_constraint(ls[s], lf[s], d, rtype, lag_d))
        lf[n] = fin_val
        ls[n] = fin_val - d

    tf = {n: round(ls[n] - es[n], 2) for n in topo_order}
    return round(proj_dur, 2), es, ef, tf


def compute_cpm_and_whatif(
    *,
    activities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    hours_per_day: float = 8.0,
    slip_activity_oid: int | None = None,
    slip_days: float = 5.0,
    monte_carlo_runs: int = 200,
) -> dict[str, Any] | None:
    """Run read-only topological CPM forward/backward pass, +slip what-if shock, and PERT Monte Carlo percentiles."""
    if not activities:
        return None

    hpd = max(1.0, hours_per_day)
    act_map: dict[int, dict[str, Any]] = {}
    base_dur: dict[int, float] = {}

    for act in activities:
        if is_summary_activity_type(act.get("Type")):
            continue
        oid_f = parse_float(act.get("ObjectId"))
        if oid_f is None:
            continue
        oid = int(oid_f)
        act_map[oid] = act
        if normalize_status(act.get("Status")) == "completed":
            base_dur[oid] = 0.0
        else:
            rem_h = parse_float(act.get("RemainingDuration"))
            if rem_h is None:
                rem_h = parse_float(act.get("PlannedDuration"))
            base_dur[oid] = max(0.0, round((rem_h or 0.0) / hpd, 2))

    if len(act_map) < 2 or not any(v > 0 for v in base_dur.values()):
        return None

    succs: dict[int, list[tuple[int, str, float]]] = {oid: [] for oid in act_map}
    preds: dict[int, list[tuple[int, str, float]]] = {oid: [] for oid in act_map}
    indeg: dict[int, int] = {oid: 0 for oid in act_map}

    for rel in relationships:
        p_f = parse_float(rel.get("PredecessorActivityObjectId"))
        s_f = parse_float(rel.get("SuccessorActivityObjectId"))
        if p_f is None or s_f is None:
            continue
        p_oid, s_oid = int(p_f), int(s_f)
        if p_oid not in act_map or s_oid not in act_map or p_oid == s_oid:
            continue
        rtype = normalize_rel_type(rel.get("Type"))
        lag_d = round((parse_float(rel.get("Lag")) or 0.0) / hpd, 2)
        succs[p_oid].append((s_oid, rtype, lag_d))
        preds[s_oid].append((p_oid, rtype, lag_d))
        indeg[s_oid] += 1

    # Kahn topological sort; append any residual cycle nodes gracefully at the tail
    q: deque[int] = deque(oid for oid, deg in indeg.items() if deg == 0)
    topo_order: list[int] = []
    while q:
        node = q.popleft()
        topo_order.append(node)
        for s_oid, _, _ in succs[node]:
            indeg[s_oid] -= 1
            if indeg[s_oid] == 0:
                q.append(s_oid)
    if len(topo_order) < len(act_map):
        seen = set(topo_order)
        topo_order.extend(oid for oid in act_map if oid not in seen)

    base_proj_d, _, base_ef, base_tf = _run_cpm_pass(topo_order, base_dur, succs, preds)
    critical_oids = [oid for oid in topo_order if base_tf.get(oid, 1.0) <= 0.01 and base_dur.get(oid, 0.0) > 0]
    critical_path = [
        {
            "ObjectId": oid,
            **({"ActivityId": act_map[oid]["ActivityId"]} if act_map[oid].get("ActivityId") else {}),
            **({"Name": act_map[oid]["Name"]} if act_map[oid].get("Name") else {}),
            "duration_d": base_dur[oid],
            "total_float_d": base_tf[oid],
        }
        for oid in critical_oids[:12]
    ]

    # What-if slip scenario on selected activity or first critical open activity
    shock_oid = slip_activity_oid if (slip_activity_oid in act_map) else (critical_oids[0] if critical_oids else topo_order[0])
    shock_durs = dict(base_dur)
    shock_durs[shock_oid] = round(shock_durs[shock_oid] + max(0.0, slip_days), 2)
    sim_proj_d, _, sim_ef, _ = _run_cpm_pass(topo_order, shock_durs, succs, preds)
    impacted_n = sum(1 for oid in topo_order if sim_ef.get(oid, 0.0) > base_ef.get(oid, 0.0) + 0.01)

    shock_act = act_map[shock_oid]
    what_if_scenario = {
        "target_activity": {
            "ObjectId": shock_oid,
            **({"ActivityId": shock_act["ActivityId"]} if shock_act.get("ActivityId") else {}),
            **({"Name": shock_act["Name"]} if shock_act.get("Name") else {}),
        },
        "injected_slip_d": slip_days,
        "baseline_duration_d": base_proj_d,
        "simulated_duration_d": sim_proj_d,
        "delta_project_days": round(sim_proj_d - base_proj_d, 2),
        "impacted_activities": impacted_n,
    }

    # Deterministic-seed PERT Monte Carlo risk pass across open durations
    rng = random.Random(42)
    samples: list[float] = []
    runs = max(50, min(monte_carlo_runs, 500))
    for _ in range(runs):
        mc_durs: dict[int, float] = {}
        for oid, d in base_dur.items():
            if d <= 0:
                mc_durs[oid] = 0.0
            else:
                mc_durs[oid] = round(rng.triangular(d * 0.85, d * 1.35, d), 2)
        mc_es: dict[int, float] = {}
        mc_ef: dict[int, float] = {}
        for n in topo_order:
            d = mc_durs[n]
            st_v = 0.0
            for p, rtype, lag_d in preds.get(n, ()):
                if p in mc_ef:
                    st_v = max(st_v, _edge_es_constraint(mc_es[p], mc_ef[p], d, rtype, lag_d))
            mc_es[n] = max(0.0, st_v)
            mc_ef[n] = mc_es[n] + d
        samples.append(round(max(mc_ef.values(), default=0.0), 2))
    samples.sort()

    def _pct(q_val: float) -> float:
        idx = min(len(samples) - 1, max(0, int(round(q_val * (len(samples) - 1)))))
        return samples[idx]

    return {
        "baseline_project_duration_d": base_proj_d,
        "critical_activity_count": len(critical_oids),
        "critical_path": critical_path,
        "what_if_scenario": what_if_scenario,
        "monte_carlo_risk": {
            "runs": runs,
            "p10_days": _pct(0.10),
            "p50_days": _pct(0.50),
            "p80_days": _pct(0.80),
            "p95_days": _pct(0.95),
            "mean_days": round(sum(samples) / len(samples), 2),
        },
    }
