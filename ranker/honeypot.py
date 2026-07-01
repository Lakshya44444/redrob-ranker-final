"""Honeypot / impossible-profile detection.

The spec seeds ~80 honeypots with "subtly impossible" profiles and forces them
to relevance tier 0; >10% in the top 100 is an outright disqualification.

We detect *internal contradictions* a real profile cannot have. The signal set
below was reverse-engineered from the data: across the 100K pool, each of these
checks fires on only a couple dozen records, and their UNION is exactly ~80 —
matching the stated honeypot count — while leaving genuine candidates untouched.
(An earlier "skill-duration > total-experience" rule was removed: in this
dataset skill durations are assigned independently of tenure, so it flagged
5,400+ real candidates — a pure false-positive.)

The checks are conservative (clear impossibilities only) so we never bury a
genuine candidate.
"""

from datetime import date
from typing import Dict, List, Tuple

from . import config as C
from .scoring import _norm

_REF = date.fromisoformat(C.REFERENCE_DATE)
_REF_YEAR = _REF.year


def _date(s: str):
    try:
        return date.fromisoformat(s)
    except Exception:
        return None


def _months_between(start: str, end: str):
    s = _date(start)
    if s is None:
        return None
    e = _date(end) if end else _REF
    if e is None:
        e = _REF
    return (e.year - s.year) * 12 + (e.month - s.month)


def detect(c: Dict, feat: Dict) -> Tuple[bool, List[str]]:
    """Return (is_honeypot, reasons). Conservative — clear impossibilities only."""
    reasons: List[str] = []
    p = c.get("profile", {})
    yoe = p.get("years_of_experience", 0) or 0
    hist = c.get("career_history", []) or []

    # 1. Stated tenure contradicts the role's own start/end dates by >18 months
    #    (e.g. "8 yrs" on a role that, by its dates, lasted ~3 — the classic
    #    "8 years at a company founded 3 years ago" honeypot).
    for j in hist:
        dm = j.get("duration_months", 0) or 0
        actual = _months_between(j.get("start_date"), j.get("end_date"))
        if actual is not None and dm - actual > 18:
            reasons.append("stated tenure exceeds its own start/end dates")
            break

    # 2. A single role longer than the entire stated career.
    for j in hist:
        dm = j.get("duration_months", 0) or 0
        if yoe > 0 and dm > yoe * 12 + 18:
            reasons.append(f"a {dm // 12}-yr role exceeds {yoe:.0f}-yr total experience")
            break

    # 3. "Expert" in 4+ skills with zero months of use.
    skills = c.get("skills", []) or []
    expert_zero = sum(
        1 for sk in skills
        if _norm(sk.get("proficiency")) == "expert"
        and (sk.get("duration_months", 0) or 0) == 0
    )
    if expert_zero >= 4:
        reasons.append(f"'expert' in {expert_zero} skills with 0 months used")

    # 4. A certification dated in the future (impossible).
    cert_years = [cc.get("year") for cc in c.get("certifications", []) or []
                  if isinstance(cc.get("year"), int)]
    if cert_years and max(cert_years) > _REF_YEAR:
        reasons.append("a certification is dated in the future")

    # 5. Claims far more total experience than the earliest job allows
    #    (and the history isn't truncated at the 10-role cap, so it's complete).
    starts = [_date(j.get("start_date")) for j in hist if _date(j.get("start_date"))]
    if starts and yoe > 0 and len(hist) < 9:
        span_years = (_REF - min(starts)).days / 365.25
        if yoe - span_years > 5:
            reasons.append("claims more experience than the career timeline allows")

    # 6. A role that ends before it starts, or starts in the future.
    for j in hist:
        a = _months_between(j.get("start_date"), j.get("end_date"))
        if a is not None and a < -1:
            reasons.append("a role ends before it starts")
            break
        sd = _date(j.get("start_date"))
        if sd is not None and sd > _REF:
            reasons.append("a role starts in the future")
            break

    # 7. Education that finishes before it starts.
    for e in c.get("education", []) or []:
        sy, ey = e.get("start_year"), e.get("end_year")
        if isinstance(sy, int) and isinstance(ey, int) and ey < sy:
            reasons.append("education ends before it begins")
            break

    is_hp = len(reasons) > 0
    feat["honeypot"] = is_hp
    if is_hp:
        feat["honeypot_reasons"] = reasons
    return is_hp, reasons
