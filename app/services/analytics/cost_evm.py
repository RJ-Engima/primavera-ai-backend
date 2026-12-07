from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from app.services.analytics.normalizer import parse_float, parse_p6_datetime

_BUDGET_FIELDS = (
    "CurrentBudget",
    "OriginalBudget",
    "SummaryBudgetAtCompletionByCost",
    "SummaryAtCompletionTotalCost",
    "SummaryPlannedCost",
    "PlannedCost",
    "AtCompletionTotalCost",
)
_PV_FIELDS = ("SummaryPlannedValueByCost", "PlannedValueCost", "SummaryPlannedCost", "PlannedCost")
_EV_FIELDS = ("SummaryEarnedValueByCost", "EarnedValueCost")
_AC_FIELDS = (
    "SummaryActualTotalCost",
    "ActualTotalCost",
    "ActualCost",
    "ActualRegularCost",
)
_ETC_FIELDS = ("SummaryRemainingTotalCost", "RemainingTotalCost", "RemainingCost", "SummaryEstimateToCompleteByCost")
_DURATION_FIELDS = ("SummaryAtCompletionDuration", "SummaryPlannedDuration", "PlannedDuration", "AtCompletionDuration")
_ACTIVITY_COUNT_FIELDS = ("SummaryActivityCount",)


def _first_numeric(row: dict[str, Any], candidates: tuple[str, ...]) -> float | None:
    for key in candidates:
        val = parse_float(row.get(key))
        if val is not None:
            return val
    return None


def _row_label(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("Id", "ActivityId", "Name", "ObjectId"):
        if row.get(key) not in (None, ""):
            out[key] = row[key]
    return out


def _build_scurve_series(rows: list[dict[str, Any]], *, max_buckets: int = 16) -> list[dict[str, Any]]:
    """Build time-phased incremental and cumulative PV/EV/AC buckets across dated P6 items."""
    spans: list[tuple[datetime, datetime, float, float, float]] = []
    min_dt: datetime | None = None
    max_dt: datetime | None = None

    for row in rows:
        st = parse_p6_datetime(
            row.get("StartDate")
            or row.get("PlannedStartDate")
            or row.get("ActualStartDate")
            or row.get("EarlyStartDate")
        )
        fin = parse_p6_datetime(
            row.get("FinishDate")
            or row.get("PlannedFinishDate")
            or row.get("ActualFinishDate")
            or row.get("EarlyFinishDate")
            or row.get("ScheduledFinishDate")
        )
        if st is None and fin is None:
            continue
        if st is None:
            st = fin
        if fin is None or fin < st:
            fin = st

        pv = _first_numeric(row, _PV_FIELDS) or _first_numeric(row, _BUDGET_FIELDS) or 0.0
        ev = _first_numeric(row, _EV_FIELDS) or 0.0
        ac = _first_numeric(row, _AC_FIELDS) or 0.0
        if pv == 0.0 and ev == 0.0 and ac == 0.0:
            continue

        assert st is not None and fin is not None
        min_dt = st if min_dt is None or st < min_dt else min_dt
        max_dt = fin if max_dt is None or fin > max_dt else max_dt
        spans.append((st, fin, pv, ev, ac))

    if not spans or min_dt is None or max_dt is None:
        return []

    total_days = max(1, (max_dt.date() - min_dt.date()).days + 1)
    use_weekly = total_days <= 98

    def _bucket_key(d: datetime) -> str:
        if use_weekly:
            iso = d.isocalendar()
            return f"{iso.year}-W{iso.week:02d}"
        return d.strftime("%Y-%m")

    buckets: dict[str, dict[str, float]] = {}
    for st, fin, pv, ev, ac in spans:
        span_days = max(1, (fin.date() - st.date()).days + 1)
        step = max(1, span_days // 12) if span_days > 60 else 1
        samples: list[str] = []
        cur = st
        while cur.date() <= fin.date():
            samples.append(_bucket_key(cur))
            cur += timedelta(days=step)
        if not samples:
            samples = [_bucket_key(st)]
        n = float(len(samples))
        for k in samples:
            entry = buckets.setdefault(k, {"pv": 0.0, "ev": 0.0, "ac": 0.0})
            entry["pv"] += pv / n
            entry["ev"] += ev / n
            entry["ac"] += ac / n

    ordered_keys = sorted(buckets.keys())
    if len(ordered_keys) > max_buckets:
        # Coarsen evenly so S-curve series fits cleanly in UI and trace JSON
        group_size = (len(ordered_keys) + max_buckets - 1) // max_buckets
        merged: list[tuple[str, dict[str, float]]] = []
        for idx in range(0, len(ordered_keys), group_size):
            chunk = ordered_keys[idx : idx + group_size]
            label = chunk[-1]
            agg = {"pv": 0.0, "ev": 0.0, "ac": 0.0}
            for ck in chunk:
                agg["pv"] += buckets[ck]["pv"]
                agg["ev"] += buckets[ck]["ev"]
                agg["ac"] += buckets[ck]["ac"]
            merged.append((label, agg))
    else:
        merged = [(k, buckets[k]) for k in ordered_keys]

    series: list[dict[str, Any]] = []
    cum_pv = cum_ev = cum_ac = 0.0
    for period, vals in merged:
        cum_pv += vals["pv"]
        cum_ev += vals["ev"]
        cum_ac += vals["ac"]
        series.append(
            {
                "period": period,
                "pv": round(vals["pv"], 2),
                "ev": round(vals["ev"], 2),
                "ac": round(vals["ac"], 2),
                "cum_pv": round(cum_pv, 2),
                "cum_ev": round(cum_ev, 2),
                "cum_ac": round(cum_ac, 2),
            }
        )
    return series


def compute_cost_and_sizing(
    *,
    projects: list[dict[str, Any]],
    cost_rows: list[dict[str, Any]],
    activities: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Compute portfolio/project EVM indicators and sizing rankings from REST JSON rows."""
    target_rows = projects or cost_rows
    if not target_rows:
        return None

    bac_total = 0.0
    pv_total = 0.0
    ev_total = 0.0
    ac_total = 0.0
    etc_total = 0.0
    has_bac = has_pv = has_ev = has_ac = has_etc = False

    budget_ranked: list[tuple[float, dict[str, Any]]] = []
    duration_ranked: list[tuple[float, dict[str, Any]]] = []
    act_count_ranked: list[tuple[float, dict[str, Any]]] = []

    for row in target_rows:
        bac = _first_numeric(row, _BUDGET_FIELDS)
        if bac is not None:
            has_bac = True
            bac_total += bac
            budget_ranked.append((bac, {**_row_label(row), "value": round(bac, 2)}))

        pv = _first_numeric(row, _PV_FIELDS)
        if pv is not None:
            has_pv = True
            pv_total += pv

        ev = _first_numeric(row, _EV_FIELDS)
        if ev is not None:
            has_ev = True
            ev_total += ev

        ac = _first_numeric(row, _AC_FIELDS)
        if ac is not None:
            has_ac = True
            ac_total += ac

        etc = _first_numeric(row, _ETC_FIELDS)
        if etc is not None:
            has_etc = True
            etc_total += etc

        dur = _first_numeric(row, _DURATION_FIELDS)
        if dur is not None:
            duration_ranked.append((dur, {**_row_label(row), "hours": round(dur, 1)}))

        acnt = _first_numeric(row, _ACTIVITY_COUNT_FIELDS)
        if acnt is None:
            c1 = parse_float(row.get("SummaryCompletedActivityCount")) or 0.0
            c2 = parse_float(row.get("SummaryInProgressActivityCount")) or 0.0
            c3 = parse_float(row.get("SummaryNotStartedActivityCount")) or 0.0
            if any(
                row.get(k) is not None
                for k in (
                    "SummaryCompletedActivityCount",
                    "SummaryInProgressActivityCount",
                    "SummaryNotStartedActivityCount",
                )
            ):
                acnt = c1 + c2 + c3
        if acnt is not None:
            act_count_ranked.append((acnt, {**_row_label(row), "count": int(acnt)}))

    result: dict[str, Any] = {"records_analyzed": len(target_rows)}
    evm: dict[str, Any] = {}
    if has_bac:
        evm["bac"] = round(bac_total, 2)
    if has_pv:
        evm["pv"] = round(pv_total, 2)
    if has_ev:
        evm["ev"] = round(ev_total, 2)
    if has_ac:
        evm["ac"] = round(ac_total, 2)
    if has_etc:
        evm["etc"] = round(etc_total, 2)
    cpi_val = (ev_total / ac_total) if (has_ev and has_ac and ac_total > 0) else None
    spi_val = (ev_total / pv_total) if (has_ev and has_pv and pv_total > 0) else None

    if has_ev and has_ac:
        evm["cv"] = round(ev_total - ac_total, 2)
        if cpi_val is not None:
            evm["cpi"] = round(cpi_val, 3)
    if has_ev and has_pv:
        evm["sv"] = round(ev_total - pv_total, 2)
        if spi_val is not None:
            evm["spi"] = round(spi_val, 3)

    if has_ac and has_etc:
        eac_bu = ac_total + etc_total
        evm["eac_at_completion"] = round(eac_bu, 2)
        evm["etc_at_completion"] = round(etc_total, 2)
        if has_bac:
            evm["vac_at_completion"] = round(bac_total - eac_bu, 2)

    if has_bac and has_ev and has_ac:
        rem_work = max(0.0, bac_total - ev_total)
        # 1. Atypical / Budget rate EAC = AC + (BAC - EV)
        eac_typical = ac_total + rem_work
        evm["eac_typical"] = round(eac_typical, 2)
        evm["etc_typical"] = round(rem_work, 2)
        evm["vac_typical"] = round(bac_total - eac_typical, 2)

        # 2. Typical CPI EAC = BAC / CPI
        if cpi_val and cpi_val > 0:
            eac_cpi = bac_total / cpi_val
            evm["eac_cpi"] = round(eac_cpi, 2)
            evm["etc_cpi"] = round(max(0.0, eac_cpi - ac_total), 2)
            evm["vac_cpi"] = round(bac_total - eac_cpi, 2)

        # 3. Composite CPI*SPI EAC = AC + (BAC - EV) / (CPI * SPI)
        if cpi_val and spi_val and (cpi_val * spi_val) > 0:
            eac_cs = ac_total + (rem_work / (cpi_val * spi_val))
            evm["eac_cpi_spi"] = round(eac_cs, 2)
            evm["etc_cpi_spi"] = round(max(0.0, eac_cs - ac_total), 2)
            evm["vac_cpi_spi"] = round(bac_total - eac_cs, 2)

            # 4. Composite 80/20 Weighted EAC = AC + (BAC - EV) / (0.8*CPI + 0.2*SPI)
            w_denom = 0.8 * cpi_val + 0.2 * spi_val
            if w_denom > 0:
                eac_w = ac_total + (rem_work / w_denom)
                evm["eac_composite_80_20"] = round(eac_w, 2)
                evm["etc_composite_80_20"] = round(max(0.0, eac_w - ac_total), 2)
                evm["vac_composite_80_20"] = round(bac_total - eac_w, 2)

        denom = bac_total - ac_total
        if denom > 0:
            evm["tcpi_bac"] = round(rem_work / denom, 3)

    if evm:
        result["evm"] = evm

    scurve_source = activities if (activities and any(_first_numeric(a, _BUDGET_FIELDS) or _first_numeric(a, _AC_FIELDS) for a in activities)) else target_rows
    scurve = _build_scurve_series(scurve_source)
    if scurve:
        result["scurve"] = scurve

    rankings: dict[str, Any] = {}
    if budget_ranked:
        budget_ranked.sort(key=lambda pair: pair[0], reverse=True)
        rankings["top_by_budget_or_cost"] = [item for _, item in budget_ranked[:5]]
    if duration_ranked:
        duration_ranked.sort(key=lambda pair: pair[0], reverse=True)
        rankings["top_by_duration"] = [item for _, item in duration_ranked[:5]]
    if act_count_ranked:
        act_count_ranked.sort(key=lambda pair: pair[0], reverse=True)
        rankings["top_by_activity_count"] = [item for _, item in act_count_ranked[:5]]
    if rankings:
        result["rankings"] = rankings

    if not evm and not rankings:
        return None
    return result
