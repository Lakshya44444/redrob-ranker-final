"""Generate the per-candidate reasoning string.

Hard rules (Stage-4 manual review checks these):
  * Specific facts only — every claim is read from ``feat``, which is populated
    directly from the candidate's profile, so we cannot hallucinate.
  * Connect to JD requirements (retrieval/ranking, product over services,
    5-9 yrs, location, availability).
  * Acknowledge concerns honestly where they exist.
  * Vary phrasing so sampled rows are not templated — via rotated lead phrases,
    a rotated strength order, and an optional trailing fact. Grammar is kept
    bulletproof (no clever templates that risk broken sentences).
  * Tone matches *actual fit*, not just rank.
"""

from typing import Dict, List

_LEAD = {
    "high": ["Strong fit:", "Top match:", "Clear fit:", "Excellent alignment:",
             "Hire-worthy:", "Squarely on-profile:", "Standout:"],
    "mid": ["Plausible fit:", "Partial match:", "Worth a look:",
            "Mixed signals:", "Adjacent but credible:"],
    "low": ["Weak fit:", "Borderline:", "Adjacent only:",
            "Included with reservations:", "Tail of the list:"],
}

# pretty-print infra / evidence tokens that have a canonical casing
_PRETTY = {
    "faiss": "FAISS", "bm25": "BM25", "pinecone": "Pinecone", "qdrant": "Qdrant",
    "weaviate": "Weaviate", "milvus": "Milvus", "opensearch": "OpenSearch",
    "elasticsearch": "Elasticsearch", "pytorch": "PyTorch",
    "tensorflow": "TensorFlow", "sentence-transformer": "sentence-transformers",
    "bge": "BGE", "e5": "E5", "hugging face": "Hugging Face",
    "huggingface": "Hugging Face",
}


def _pretty(tok: str) -> str:
    return _PRETTY.get(tok.lower(), tok)


def _cap(s: str) -> str:
    return s[0].upper() + s[1:] if s else s


def _join(items: List[str]) -> str:
    items = [i for i in items if i]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def _fit_level(feat: Dict) -> str:
    role = feat.get("role_value", 0.0)
    if feat.get("role_is_core") or (feat.get("has_real_evidence") and role >= 0.55):
        return "high"
    if feat.get("role_is_offtarget") or (not feat.get("has_real_evidence")
                                         and role < 0.45):
        return "low"
    return "mid"


def _strengths(feat: Dict) -> List[str]:
    """Grammatical fragments; each reads cleanly when capitalised as a sentence."""
    s: List[str] = []
    if feat.get("role_is_core"):
        s.append("the title is squarely an ML/AI engineering role")
    ev = feat.get("evidence_strong") or []
    if ev:
        s.append(f"career history shows {_join([_pretty(e) for e in ev[:2]])}")
    infra = feat.get("evidence_infra") or []
    if infra:
        s.append(f"hands-on with {_join([_pretty(i) for i in infra[:2]])}")
    if feat.get("evidence_deploy") and not ev:
        s.append("describes production deployment work")
    if feat.get("best_assessment"):
        s.append(f"scored {int(feat['best_assessment'])}/100 on the Redrob assessment")
    return s


def _extra_fact(feat: Dict, rot: int) -> str:
    """A single optional trailing fact for natural variation (not duplicated above)."""
    cov = feat.get("facets_covered") or []
    opts = []
    if len(cov) >= 3:
        opts.append(f"Covers {len(cov)}/6 JD facets ({', '.join(cov[:3])}).")
    if feat.get("loc_primary") and feat.get("location"):
        opts.append(f"Based in {feat['location']}.")
    if feat.get("resp_rate", 0) >= 0.6:
        opts.append(f"Responsive to recruiters ({feat['resp_rate']} response rate).")
    if feat.get("exp_in_band") and feat.get("years") is not None:
        opts.append(f"{feat['years']} yrs sits in the 5-9 band.")
    return opts[rot % len(opts)] if opts else ""


def _concerns(feat: Dict, title: str) -> List[str]:
    c: List[str] = list(feat.get("dq_concerns") or [])
    yrs = feat.get("years")
    if feat.get("role_is_offtarget"):
        c.append(f"non-engineering current title ({title})")
    if not feat.get("has_real_evidence") and not feat.get("role_is_core"):
        c.append("no direct retrieval/ranking work in the history")
    if not feat.get("exp_in_band") and yrs is not None:
        c.append(f"{yrs} yrs outside the 5-9 band")
    if feat.get("low_availability"):
        c.append(f"low availability ({feat.get('resp_rate')} response, "
                 f"{feat.get('days_inactive')}d inactive)")
    elif feat.get("resp_rate", 1) < 0.2:
        c.append(f"low recruiter response ({feat.get('resp_rate')})")
    country = (feat.get("country") or "").lower()
    if not feat.get("loc_primary") and country and "india" not in country:
        if feat.get("willing_to_relocate"):
            c.append(f"in {feat.get('country')} but open to relocate")
        else:
            c.append(f"in {feat.get('country')}, no visa sponsorship")
    if feat.get("notice_days", 0) and feat["notice_days"] > 60:
        c.append(f"{feat['notice_days']}-day notice")
    return c


def build(feat: Dict, rank: int, cand_id: str) -> str:
    rot = int(cand_id[-3:]) if cand_id[-3:].isdigit() else rank
    title = feat.get("current_title") or "candidate"
    yrs = feat.get("years")
    head = title + (f", {yrs} yrs" if yrs is not None else "")

    strengths = _strengths(feat)
    concerns = _concerns(feat, title)
    level = _fit_level(feat)
    lead = _LEAD[level][rot % len(_LEAD[level])]

    if level == "high":
        st = strengths[:]
        # rotate strength order so the opening fact varies across candidates
        if len(st) > 1 and rot % 2:
            st[0], st[1] = st[1], st[0]
        body = f"{head}. " + (_cap(_join(st[:3])) + "." if st else
                              "matches the product-ML retrieval/ranking profile.")
        extra = _extra_fact(feat, rot)
        if extra and rot % 3 == 0:
            body += f" {extra}"
        if concerns:
            body += f" Concern: {concerns[0]}."
    elif level == "mid":
        body = f"{head}. "
        body += _cap(_join(strengths[:2])) + "." if strengths else \
            "adjacent technical background with partial role alignment."
        if concerns:
            body += f" But {_join(concerns[:2])}."
    else:  # low
        limiting = _join(concerns[:2]) if concerns else "only adjacent relevance"
        body = f"{head}. Ranked here mainly due to {limiting}."
        if strengths:
            body += f" Minor credit for {_join(strengths[:1])}."

    text = f"{lead} {body}"
    text = " ".join(text.split()).replace(" .", ".").replace("..", ".")
    return text
