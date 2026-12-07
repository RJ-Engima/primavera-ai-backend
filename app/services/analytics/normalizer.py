from __future__ import annotations

import re
from datetime import datetime
from typing import Any

_TZ_SUFFIX_RE = re.compile(r"([+-]\d{2}:?\d{2}|Z)$", flags=re.IGNORECASE)

STATUS_MAP = {
    "not started": "not_started",
    "tk_notstart": "not_started",
    "in progress": "in_progress",
    "tk_active": "in_progress",
    "active": "in_progress",
    "completed": "completed",
    "complete": "completed",
    "tk_complete": "completed",
}

SUMMARY_ACTIVITY_TYPES = {
    "level of effort",
    "wbs summary",
    "tt_loe",
    "tt_wbs",
}

REL_TYPE_MAP = {
    "finish to start": "FS",
    "pr_fs": "FS",
    "fs": "FS",
    "start to start": "SS",
    "pr_ss": "SS",
    "ss": "SS",
    "finish to finish": "FF",
    "pr_ff": "FF",
    "ff": "FF",
    "start to finish": "SF",
    "pr_sf": "SF",
    "sf": "SF",
}

HARD_CONSTRAINTS = {
    "start on",
    "finish on",
    "mandatory start",
    "mandatory finish",
    "start on or before",
    "finish on or before",
    "cs_mso",
    "cs_meo",
    "cs_mandstart",
    "cs_mandfin",
    "cs_msob",
    "cs_meob",
}


def parse_float(val: Any) -> float | None:
    """Parse numeric values cleanly, including P6 REST string numbers such as '80.0'."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    text = str(val).strip()
    if not text:
        return None
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


def parse_p6_datetime(val: Any) -> datetime | None:
    """Normalize P6 REST ISO timestamps (stripping wall-clock TZ offset) to datetime."""
    if val is None:
        return None
    text = str(val).strip()
    if not text:
        return None
    cleaned = _TZ_SUFFIX_RE.sub("", text).replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(cleaned[:26], fmt)
        except ValueError:
            continue
    return None


def normalize_status(val: Any) -> str:
    if val is None:
        return "unknown"
    low = str(val).strip().lower()
    return STATUS_MAP.get(low, low or "unknown")


def is_summary_activity_type(val: Any) -> bool:
    if val is None:
        return False
    return str(val).strip().lower() in SUMMARY_ACTIVITY_TYPES


def normalize_rel_type(val: Any) -> str:
    if val is None:
        return "FS"
    low = str(val).strip().lower()
    return REL_TYPE_MAP.get(low, low.upper() or "FS")


_WEEKDAY_INDEX = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}


def parse_calendar_rule(cal: dict[str, Any] | None) -> dict[str, Any]:
    """Extract hours_per_day, non_working_weekdays, holidays, and is_24h from a P6 REST calendar dict."""
    if not isinstance(cal, dict):
        return {
            "hours_per_day": 8.0,
            "non_working_weekdays": {5, 6},
            "holidays": set(),
            "is_24h": False,
        }

    cal_type = str(cal.get("Type") or cal.get("CalendarType") or "").strip().lower()
    cal_name = str(cal.get("Name") or "").strip().lower()
    hpd = parse_float(cal.get("HoursPerDay"))
    is_24h = bool(
        cal.get("Is24Hour")
        or "24" in cal_type
        or "24 hour" in cal_name
        or "rcal_24hour" in cal_name
        or (hpd is not None and hpd >= 24.0)
    )
    resolved_hpd = float(hpd) if (hpd and hpd > 0) else (24.0 if is_24h else 8.0)

    non_working: set[int] = set() if is_24h else {5, 6}
    workweek = cal.get("StandardWorkWeek")
    if isinstance(workweek, dict):
        sw_items = workweek.get("StandardWorkHours")
        if isinstance(sw_items, list) and sw_items:
            parsed_non_working: set[int] = set()
            for entry in sw_items:
                if not isinstance(entry, dict):
                    continue
                day_idx = _WEEKDAY_INDEX.get(str(entry.get("DayOfWeek") or "").strip().lower())
                if day_idx is None:
                    continue
                work_times = entry.get("WorkTime")
                if not work_times:
                    parsed_non_working.add(day_idx)
            non_working = parsed_non_working

    holidays: set[str] = set()
    hol_container = cal.get("HolidayOrExceptions")
    hol_list = (
        hol_container.get("HolidayOrException")
        if isinstance(hol_container, dict)
        else (hol_container if isinstance(hol_container, list) else [])
    )
    if isinstance(hol_list, list):
        for exc in hol_list:
            if not isinstance(exc, dict):
                continue
            work_times = exc.get("WorkTime")
            # Empty WorkTime denotes a non-working holiday/exception day
            if work_times:
                continue
            dt = parse_p6_datetime(exc.get("Date") or exc.get("StartDate"))
            if dt is not None:
                holidays.add(dt.strftime("%Y-%m-%d"))

    return {
        "hours_per_day": resolved_hpd,
        "non_working_weekdays": non_working,
        "holidays": holidays,
        "is_24h": is_24h,
    }


def classify_records(
    *,
    endpoint_path: str,
    rows: list[dict[str, Any]],
) -> str:
    """Infer entity family from endpoint path and field keys without hardcoded op IDs."""
    path_low = endpoint_path.lower()
    keys = {str(k).lower() for row in rows[:5] for k in row.keys()}
    if "/relationship" in path_low or (
        "predecessoractivityobjectid" in keys and "successoractivityobjectid" in keys
    ):
        return "relationships"
    if "/resourceassignment" in path_low or (
        "resourceobjectid" in keys and "activityobjectid" in keys
    ):
        return "assignments"
    if "/activity" in path_low or ("activityid" in keys or "totalfloat" in keys):
        return "activities"
    if "/projectexpense" in path_low or "/expense" in path_low:
        return "expenses"
    if "/baselineproject" in path_low or "originalprojectobjectid" in keys:
        return "baselines"
    if "/project" in path_low or any(
        k in keys for k in ("currentbudget", "summaryplannedcost", "summaryactivitycount")
    ):
        return "projects"
    if "/wbs" in path_low:
        return "wbs"
    if "/calendar" in path_low:
        return "calendars"
    return "generic"
