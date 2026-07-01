"""Build the natural-language document we embed / cross-encode per candidate.

We emphasise headline, summary, titles and (trimmed) career-history
*descriptions* — where real work is described in plain language — and we keep
the document compact (~700-900 chars). Compactness matters twice over: it keeps
CPU encoding within budget, and it stops a long keyword-padded profile from
diluting the signal.
"""

from typing import Dict

_SUMMARY_CAP = 420
_DESC_CAP = 160
_MAX_ROLES = 5
_DOC_CAP = 900


def candidate_document(c: Dict) -> str:
    """Compact free-text representation of a candidate for embedding / reranking."""
    p = c.get("profile", {})
    parts = []

    headline = p.get("headline")
    if headline:
        parts.append(headline.strip())

    summary = (p.get("summary") or "").strip()
    if summary:
        parts.append(summary[:_SUMMARY_CAP])

    for job in c.get("career_history", [])[:_MAX_ROLES]:
        title = job.get("title", "")
        company = job.get("company", "")
        desc = (job.get("description", "") or "").strip()
        header = " at ".join(x for x in [title, company] if x)
        line = header
        if desc:
            line = f"{header}: {desc[:_DESC_CAP]}" if header else desc[:_DESC_CAP]
        if line:
            parts.append(line)

    doc = "\n".join(parts).strip()
    return doc[:_DOC_CAP]


def career_text(c: Dict) -> str:
    """Lowercased blob of titles + FULL descriptions + summary for keyword scans.

    (Kept full — the lexical evidence/honeypot scans want all the text; only the
    embedding/CE document is truncated.)
    """
    p = c.get("profile", {})
    chunks = [p.get("summary", ""), p.get("headline", ""), p.get("current_title", "")]
    for job in c.get("career_history", []):
        chunks.append(job.get("title", ""))
        chunks.append(job.get("description", ""))
    return " \n ".join(chunks).lower()
