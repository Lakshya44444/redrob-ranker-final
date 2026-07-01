"""Structured (non-embedding) scoring components.

Every function returns a float in [0, 1] (except where noted) and is a pure
function of one candidate dict. Each also stashes human-readable facts into the
``feat`` dict so the reasoning generator never has to re-derive — and never
hallucinates — anything.
"""

from typing import Dict, List

from . import config as C
from .text import career_text


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _norm(s: str) -> str:
    return (s or "").strip().lower()


def _titles(c: Dict) -> List[str]:
    p = c.get("profile", {})
    titles = [p.get("current_title", "")]
    titles += [j.get("title", "") for j in c.get("career_history", [])]
    return [_norm(t) for t in titles if t]


def _role_value(title: str) -> float:
    """Best matching role-taxonomy value for a single normalised title."""
    best = None
    for key, val in C.ROLE_SCORES.items():
        if key in title:
            best = val if best is None else max(best, val)
    return best if best is not None else C.ROLE_DEFAULT


# ---------------------------------------------------------------------------
# role / title fit  — the primary anti-keyword-stuffer signal
# ---------------------------------------------------------------------------
def role_score(c: Dict, feat: Dict) -> float:
    titles = _titles(c)
    if not titles:
        feat["role_value"] = C.ROLE_DEFAULT
        return C.ROLE_DEFAULT

    current = titles[0]
    cur_val = _role_value(current)
    # Best title anywhere in the career (rewards a genuine ML past even if the
    # current title drifted), but the current title dominates.
    hist_val = max((_role_value(t) for t in titles[1:]), default=cur_val)
    score = 0.72 * cur_val + 0.28 * hist_val

    feat["current_title"] = c.get("profile", {}).get("current_title", "")
    feat["role_value"] = round(score, 3)
    feat["role_is_offtarget"] = cur_val < 0.2
    feat["role_is_core"] = cur_val >= 0.9
    return max(0.0, min(1.0, score))


# ---------------------------------------------------------------------------
# career evidence — plain-language proof of real IR / ML / ranking work
# ---------------------------------------------------------------------------
def career_evidence_score(c: Dict, feat: Dict) -> float:
    text = career_text(c)

    strong = [k for k in C.EVIDENCE_STRONG if k in text]
    med = [k for k in C.EVIDENCE_MED if k in text]
    infra = [k for k in C.EVIDENCE_INFRA if k in text]
    deploy = [k for k in C.EVIDENCE_DEPLOY if k in text]

    # Saturating contributions: a couple of strong hits matter a lot, the rest
    # add diminishing value so a thesaurus dump can't run the score up.
    s_strong = min(len(strong), 3) / 3.0
    s_med = min(len(med), 4) / 4.0
    s_infra = min(len(infra), 3) / 3.0
    s_deploy = min(len(deploy), 2) / 2.0

    score = 0.45 * s_strong + 0.25 * s_med + 0.18 * s_infra + 0.12 * s_deploy

    feat["evidence_strong"] = strong[:4]
    feat["evidence_infra"] = infra[:4]
    feat["evidence_deploy"] = bool(deploy)
    feat["has_real_evidence"] = bool(strong) or len(infra) >= 1
    return max(0.0, min(1.0, score))


# ---------------------------------------------------------------------------
# skill genuineness — endorsement + duration + Redrob assessment, not count
# ---------------------------------------------------------------------------
_PROF = {"beginner": 0.25, "intermediate": 0.5, "advanced": 0.8, "expert": 1.0}


def skill_score(c: Dict, feat: Dict) -> float:
    skills = c.get("skills", []) or []
    assessments = c.get("redrob_signals", {}).get("skill_assessment_scores", {}) or {}
    assess_norm = {_norm(k): v for k, v in assessments.items()}

    relevant_named = []
    trust_total = 0.0
    for sk in skills:
        name = _norm(sk.get("name", ""))
        if name not in C.RELEVANT_SKILLS:
            continue
        relevant_named.append(sk.get("name", ""))

        prof = _PROF.get(_norm(sk.get("proficiency", "")), 0.4)
        endorse = sk.get("endorsements", 0) or 0
        dur = sk.get("duration_months", 0) or 0

        # A skill is only "trusted" if backed by something real:
        #   - real time-on-skill, OR endorsements, OR a Redrob assessment score.
        dur_factor = min(dur / 24.0, 1.0)          # 2 yrs -> full
        endorse_factor = min(endorse / 20.0, 1.0)
        assess = assess_norm.get(name)
        assess_factor = (assess / 100.0) if assess is not None else 0.0

        backing = max(dur_factor, endorse_factor, assess_factor)
        # "expert" with zero backing is a stuffing tell -> contributes ~nothing.
        trust_total += prof * backing

    # Redrob assessment on core role skills, independent of the self-listed set.
    core_assess = [v for k, v in assess_norm.items()
                   if k in C.SKILL_ASSESSMENT_RELEVANT]
    assess_component = (max(core_assess) / 100.0) if core_assess else 0.0

    raw = 0.7 * min(trust_total / 4.0, 1.0) + 0.3 * assess_component

    feat["relevant_skills"] = relevant_named[:5]
    feat["n_relevant_skills"] = len(relevant_named)
    feat["best_assessment"] = round(max(core_assess), 0) if core_assess else None
    return max(0.0, min(1.0, raw))


# ---------------------------------------------------------------------------
# explicit keyword-stuffer index  — operationalises the JD's central trap
# ---------------------------------------------------------------------------
def stuffer_penalty(c: Dict, feat: Dict) -> float:
    """Penalty (<=1) when a profile pads its skills list with AI buzzwords it
    cannot back up. The decisive case the JD calls out: "a candidate who has all
    the AI keywords listed as skills but whose title is Marketing Manager".

    Fires only on the *mismatch*: many buzz skills, NO real career evidence, and
    a non-ML title. A genuine ML engineer (core role or real evidence) is exempt.
    """
    skills = c.get("skills", []) or []
    buzz = sum(1 for sk in skills if _norm(sk.get("name", "")) in C.AI_BUZZ_SKILLS)
    has_evidence = feat.get("has_real_evidence") or feat.get("role_is_core")
    role = feat.get("role_value", 0.0)

    if buzz >= 4 and not has_evidence and role < 0.5:
        pen = max(0.45, 1.0 - 0.12 * (buzz - 3))  # the more padding, the harsher
    else:
        pen = 1.0

    feat["stuffer_buzz"] = buzz
    feat["stuffer_penalty"] = round(pen, 3)
    feat["is_keyword_stuffer"] = pen < 1.0
    return pen


# ---------------------------------------------------------------------------
# experience band
# ---------------------------------------------------------------------------
def experience_score(c: Dict, feat: Dict) -> float:
    yrs = c.get("profile", {}).get("years_of_experience", 0) or 0
    feat["years"] = round(yrs, 1)

    if C.EXP_IDEAL_LOW <= yrs <= C.EXP_IDEAL_HIGH:
        s = 1.0
    elif C.EXP_OK_LOW <= yrs <= C.EXP_OK_HIGH:
        s = 0.9
    elif yrs < C.EXP_OK_LOW:
        # ramp from 0 at 0 yrs to 0.9 at 5 yrs
        s = max(0.0, 0.9 * (yrs / C.EXP_OK_LOW))
    else:
        # over 9 yrs: decay, JD says bar gets higher but not disqualifying
        over = yrs - C.EXP_OK_HIGH
        s = max(0.35, 0.9 - 0.06 * over)

    feat["exp_in_band"] = C.EXP_OK_LOW <= yrs <= C.EXP_OK_HIGH
    return s


# ---------------------------------------------------------------------------
# location / relocation
# ---------------------------------------------------------------------------
def location_score(c: Dict, feat: Dict) -> float:
    p = c.get("profile", {})
    loc = _norm(p.get("location", ""))
    country = _norm(p.get("country", ""))
    relocate = bool(c.get("redrob_signals", {}).get("willing_to_relocate", False))

    primary = any(tok in loc for tok in C.LOCATION_PRIMARY)
    welcome = any(tok in loc for tok in C.LOCATION_WELCOME)
    in_india = "india" in country

    if primary:
        s = 1.0
    elif welcome:
        s = 0.92
    elif in_india:
        s = 0.78 if relocate else 0.6
    else:  # outside India — JD: case-by-case, no visa sponsorship
        s = 0.4 if relocate else 0.2

    feat["location"] = p.get("location", "")
    feat["country"] = p.get("country", "")
    feat["loc_primary"] = primary or welcome
    feat["willing_to_relocate"] = relocate
    return s


# ---------------------------------------------------------------------------
# education (minor)
# ---------------------------------------------------------------------------
_TIER = {"tier_1": 1.0, "tier_2": 0.8, "tier_3": 0.6, "tier_4": 0.45,
         "unknown": 0.5}
_GOOD_FIELDS = ("computer", "software", "data", "machine learning",
                "artificial intelligence", "statistics", "mathematics",
                "electronics", "information")


def education_score(c: Dict, feat: Dict) -> float:
    edus = c.get("education", []) or []
    if not edus:
        return 0.5
    best = 0.0
    best_field = ""
    for e in edus:
        t = _TIER.get(_norm(e.get("tier", "unknown")), 0.5)
        field = _norm(e.get("field_of_study", ""))
        f = 1.0 if any(g in field for g in _GOOD_FIELDS) else 0.6
        val = 0.6 * t + 0.4 * f
        if val > best:
            best, best_field = val, e.get("field_of_study", "")
    feat["education_field"] = best_field
    return best
