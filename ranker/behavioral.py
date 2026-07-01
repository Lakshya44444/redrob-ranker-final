"""Behavioral availability multiplier from the 23 Redrob signals.

JD: "a perfect-on-paper candidate who hasn't logged in for 6 months and has a
5% recruiter response rate is, for hiring purposes, not actually available.
Down-weight them appropriately."

We map availability to a multiplier in [BEHAVIOR_FLOOR, BEHAVIOR_CEIL]. Fit is
never fully overridden (floor > 0), but a clearly-unreachable candidate is
pushed well down, and a responsive/active one gets a modest lift.
"""

from datetime import date
from typing import Dict

from . import config as C

_REF = date.fromisoformat(C.REFERENCE_DATE)


def _days_since(date_str: str) -> float:
    try:
        d = date.fromisoformat(date_str)
        return (_REF - d).days
    except Exception:
        return 999.0


def multiplier(c: Dict, feat: Dict) -> float:
    s = c.get("redrob_signals", {}) or {}

    resp = s.get("recruiter_response_rate", 0.0) or 0.0          # 0..1
    days_inactive = _days_since(s.get("last_active_date", ""))
    open_flag = bool(s.get("open_to_work_flag", False))
    interview = s.get("interview_completion_rate", 0.0) or 0.0    # 0..1
    notice = s.get("notice_period_days", 90) or 90               # 0..180
    saved = s.get("saved_by_recruiters_30d", 0) or 0
    verified = bool(s.get("verified_email")) and bool(s.get("verified_phone"))

    # --- sub-scores, each ~0..1 --------------------------------------------
    # Responsiveness is the strongest availability signal.
    f_resp = min(resp / 0.6, 1.0)

    # Recency: full credit if active within 30d, zero past ~180d.
    f_active = max(0.0, min(1.0, (180.0 - days_inactive) / 150.0))

    f_open = 1.0 if open_flag else 0.55
    f_interview = min(interview / 0.7, 1.0) if interview > 0 else 0.5

    # Notice period: sub-30 ideal, decays toward 180.
    f_notice = max(0.0, min(1.0, (150.0 - notice) / 150.0 + 0.2))

    f_saved = min(saved / 5.0, 1.0)
    f_verified = 1.0 if verified else 0.85

    avail = (0.34 * f_resp + 0.24 * f_active + 0.12 * f_open +
             0.10 * f_interview + 0.10 * f_notice + 0.06 * f_saved +
             0.04 * f_verified)

    mult = C.BEHAVIOR_FLOOR + (C.BEHAVIOR_CEIL - C.BEHAVIOR_FLOOR) * avail

    feat["resp_rate"] = round(resp, 2)
    feat["days_inactive"] = int(days_inactive)
    feat["open_to_work"] = open_flag
    feat["notice_days"] = int(notice)
    feat["behavior_mult"] = round(mult, 3)
    feat["low_availability"] = (resp < 0.2 and days_inactive > 90) or \
        (days_inactive > 150)
    return mult
