"""Soft-disqualifier penalties straight from the JD's "explicitly do NOT want".

These are *multiplicative* penalties in (0, 1], not hard cuts: the JD frames
them as "we will probably not move forward", and we want a candidate who is
otherwise extraordinary to still be able to surface. Each penalty also records
why, so the reasoning can be honest about concerns.
"""

from typing import Dict, List

from . import config as C
from .scoring import _norm
from .text import career_text


def _companies(c: Dict) -> List[str]:
    cs = [c.get("profile", {}).get("current_company", "")]
    cs += [j.get("company", "") for j in c.get("career_history", [])]
    return [_norm(x) for x in cs if x]


def consulting_only(c: Dict) -> bool:
    """All employers are services/consulting firms -> JD soft-disqualifier."""
    comps = _companies(c)
    if not comps:
        return False
    def is_consult(name):
        return any(f in name for f in C.CONSULTING_FIRMS)
    return all(is_consult(x) for x in comps)


def pure_research(c: Dict) -> bool:
    """Research-only career with no production/deployment signal."""
    text = career_text(c)
    research_markers = ("research scientist", "phd researcher", "postdoc",
                        "post-doctoral", "professor", "lecturer",
                        "research fellow", "academic")
    has_research = any(m in text for m in research_markers)
    if not has_research:
        return False
    deployment = any(d in text for d in C.EVIDENCE_DEPLOY) or \
        "product" in text or "engineer" in text
    return not deployment


def offdomain_no_nlp(c: Dict) -> bool:
    """CV / speech / robotics focus without any NLP / IR exposure."""
    text = career_text(c)
    off = sum(1 for t in C.OFFDOMAIN_TOKENS if t in text)
    nlp = any(t in text for t in C.NLP_IR_TOKENS)
    return off >= 2 and not nlp


def title_chaser(c: Dict) -> bool:
    """Optimising titles by hopping companies every ~1.5 yrs (JD: not a fit)."""
    roles = c.get("career_history", []) or []
    if len(roles) < 3:
        return False
    short = [j for j in roles if (j.get("duration_months") or 0) < 20]
    # Mostly short stints across a multi-job career.
    return len(short) >= 3 and len(short) / len(roles) >= 0.6


def penalty(c: Dict, feat: Dict) -> float:
    """Combine penalties multiplicatively; record concerns for reasoning."""
    mult = 1.0
    concerns = []

    if consulting_only(c):
        mult *= 0.55
        concerns.append("services/consulting-only career history")
    if pure_research(c):
        mult *= 0.5
        concerns.append("research-only background, little production signal")
    if offdomain_no_nlp(c):
        mult *= 0.55
        concerns.append("CV/speech focus without NLP/IR exposure")
    if title_chaser(c):
        mult *= 0.8
        concerns.append("frequent short stints (title-hopping pattern)")

    feat["dq_concerns"] = concerns
    feat["dq_mult"] = round(mult, 3)
    return mult
