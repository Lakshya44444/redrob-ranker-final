#!/usr/bin/env python3
"""Independent offline validation of the ranking — the de-risking harness.

WHY THIS EXISTS
---------------
`evaluate.py` grades the ranker against an expert-rubric proxy that is built
from the *same* features the ranker uses, so its absolute NDCG is partly
circular (we are honest about this in that file). This script gives an
**independent** signal: it asks a strong LLM (offline, during development only)
to grade a stratified sample of candidates into graded-relevance tiers 0-4
against the JD, WITHOUT seeing our scores — then measures how well our top-100
submission orders those independent labels.

This is the single best estimate we have of the real hidden-ground-truth metric,
and it tells us whether our hand-set weights / cross-encoder blend are actually
calibrated. The labelling LLM call is a DEVELOPMENT step: it is NOT part of
`rank.py` and never runs at ranking time (the spec forbids hosted-LLM calls
during ranking — this is allowed pre-computation / evaluation).

USAGE
-----
    export ANTHROPIC_API_KEY=sk-...        # dev machine only
    export ANTHROPIC_MODEL=<model-name>
    python validate_offline.py \
        --candidates ../India_.../candidates.jsonl \
        --submission ./submission.csv \
        --sample 200

Labels are cached to artifacts/offline_labels.json so re-runs are free. If no
API key is present the script explains what it would do and exits cleanly.
"""

import argparse
import csv
import json
import os
import time

import numpy as np

from ranker.embeddings import load_artifacts
from ranker.loader import load_candidates
from ranker.pipeline import score_pool
from evaluate import ndcg_at_k, map_at_k, p_at_k

MODEL = os.environ.get("ANTHROPIC_MODEL")
LABELS_PATH = "offline_labels.json"

# The grading rubric handed to the LLM. Mirrors the JD's intent but is written
# independently of our scoring code, so agreement is meaningful.
RUBRIC = """You are a meticulous technical recruiter grading candidates for this role:

Senior AI Engineer (founding team) at a Series-A product company. Owns the
intelligence layer: search, ranking, retrieval and recommendation systems.
MUST HAVE: production experience with embeddings-based retrieval and vector/
hybrid search; strong Python; hands-on evaluation of ranking systems (NDCG/MRR/
MAP/AB-testing); shipped ranking/search/recsys to real users at a PRODUCT
company; ~5-9 years (a guide, not a hard rule); based in or relocating to India
(Pune/Noida/Hyderabad/Mumbai/Delhi-NCR/Bangalore preferred; no visa sponsorship).
EXPLICITLY NOT WANTED: pure-research/academic careers with no production; "AI
experience" that is only recent LangChain-on-OpenAI with no pre-LLM ML; people
who stopped writing code; pure services/consulting-only careers; CV/speech-only
with no NLP/IR. Keyword-stuffed profiles (many AI skills listed but a non-ML
title and no real evidence) are LOW. Internally impossible profiles are 0.

Grade into a graded-relevance tier:
4 = ideal hire: core ML/AI-engineering role + clear production retrieval/ranking/
    recsys evidence + product company + in-band experience.
3 = strong: clearly relevant and hireable, minor gaps.
2 = plausible / adjacent: some relevant signal, real gaps.
1 = weak: mostly off-target, only tangential relevance.
0 = irrelevant, disqualified, keyword-stuffer, or impossible profile.
Judge genuine fit, not keyword count. Be honest about gaps."""

SCHEMA = {
    "type": "object",
    "properties": {
        "tier": {"type": "integer", "enum": [0, 1, 2, 3, 4]},
        "reason": {"type": "string"},
    },
    "required": ["tier", "reason"],
    "additionalProperties": False,
}


def candidate_brief(c):
    """Compact, factual profile for the grader (no scores, no hints)."""
    p = c.get("profile", {})
    s = c.get("redrob_signals", {})
    lines = [
        f"Title: {p.get('current_title','?')} | Years: {p.get('years_of_experience','?')}",
        f"Location: {p.get('location','?')}, {p.get('country','?')}",
        f"Summary: {(p.get('summary','') or '')[:400]}",
    ]
    for j in c.get("career_history", [])[:5]:
        lines.append(f"- {j.get('title','')} @ {j.get('company','')} "
                     f"({j.get('duration_months',0)}mo): "
                     f"{(j.get('description','') or '')[:200]}")
    skills = ", ".join(sk.get("name", "") for sk in c.get("skills", [])[:15])
    lines.append(f"Skills: {skills}")
    lines.append(f"Signals: response_rate={s.get('recruiter_response_rate')}, "
                 f"open_to_work={s.get('open_to_work_flag')}, "
                 f"relocate={s.get('willing_to_relocate')}")
    return "\n".join(lines)


def label_one(client, brief):
    msg = client.messages.create(
        model=MODEL,
        max_tokens=400,
        system=[{"type": "text", "text": RUBRIC,
                 "cache_control": {"type": "ephemeral"}}],  # JD cached across calls
        messages=[{"role": "user",
                   "content": "Return only JSON matching this schema: "
                              f"{json.dumps(SCHEMA)}\n\n"
                              f"Grade this candidate.\n\n{brief}"}],
    )
    if msg.stop_reason == "refusal":
        return None
    text = next((b.text for b in msg.content if b.type == "text"), "")
    d = json.loads(text)
    return int(d["tier"]), d.get("reason", "")


def stratified_sample(order, n_sample, seed=0):
    """Top-100 (the actual submission) + a random tail draw, so the label set
    spans the full relevance range, not just the easy positives."""
    rng = np.random.default_rng(seed)
    top = list(order[:100])
    tail_pool = list(order[100:5000])
    n_tail = max(0, n_sample - len(top))
    tail = list(rng.choice(tail_pool, size=min(n_tail, len(tail_pool)),
                           replace=False)) if tail_pool else []
    return top + [int(i) for i in tail]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--submission", default="./submission.csv")
    ap.add_argument("--artifacts", default="./artifacts")
    ap.add_argument("--sample", type=int, default=200)
    ap.add_argument("--out", default="./offline_validation_report.md")
    args = ap.parse_args()

    if not MODEL:
        print("No ANTHROPIC_MODEL set. This is a development-time validation "
              "step and is not used by the submitted ranker.")
        return

    if not (os.environ.get("ANTHROPIC_API_KEY") or
            os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        print("No ANTHROPIC_API_KEY set. This is a development-time validation "
              "step (it does NOT run during ranking). Set the key and re-run to\n"
              "  - label a stratified sample of candidates with an independent LLM\n"
              "  - measure the submission's NDCG@10/@50 against those labels\n"
              "  - get a Spearman(rank, independent-tier) calibration number.\n"
              "Labels cache to artifacts/offline_labels.json for free re-runs.")
        return

    import anthropic
    client = anthropic.Anthropic()

    cands = load_candidates(args.candidates)
    art = load_artifacts(args.artifacts)
    finals, _ = score_pool(cands, art, args.artifacts, rerank=True)
    finals = np.asarray(finals)
    order = np.argsort(-finals, kind="stable")
    id2pos = {cands[int(i)]["candidate_id"]: r
              for r, i in enumerate(order, start=1)}

    sample_idx = stratified_sample(order, args.sample)

    # resume from cache
    cache_path = os.path.join(args.artifacts, LABELS_PATH)
    labels = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            labels = json.load(f)
        print(f"[validate] resuming {len(labels)} cached labels")

    t0 = time.time()
    for n, i in enumerate(sample_idx, 1):
        cid = cands[i]["candidate_id"]
        if cid in labels:
            continue
        try:
            res = label_one(client, candidate_brief(cands[i]))
        except Exception as e:
            print(f"[validate] {cid} error: {e}")
            continue
        if res is None:
            continue
        tier, reason = res
        labels[cid] = {"tier": tier, "reason": reason}
        if n % 20 == 0:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(labels, f)
            print(f"[validate] {n}/{len(sample_idx)} labelled "
                  f"({time.time()-t0:.0f}s)")
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(labels, f)

    # ---- metrics on the SUBMISSION against independent labels ----
    sub_ids = []
    with open(args.submission, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sub_ids.append(row["candidate_id"])

    # relevance over the labelled sample, aligned to the ranker order
    rel = np.array([labels.get(cands[int(i)]["candidate_id"], {}).get("tier", 0)
                    for i in sample_idx], dtype=float)
    sample_order = np.argsort(  # position of each sampled cand within the sample
        [id2pos[cands[int(i)]["candidate_id"]] for i in sample_idx], kind="stable")

    ndcg10 = ndcg_at_k(sample_order, rel, 10)
    ndcg50 = ndcg_at_k(sample_order, rel, 50)
    mapk = map_at_k(sample_order, rel, 100)
    p10 = p_at_k(sample_order, rel, 10)

    # Spearman of submission rank vs independent tier (negative rank so higher
    # rank-position number = worse; we expect strong positive correlation).
    labelled_top = [(id2pos[cid], labels[cid]["tier"])
                    for cid in sub_ids if cid in labels]
    rho = None
    if len(labelled_top) > 5:
        try:
            from scipy.stats import spearmanr
            ranks = np.array([r for r, _ in labelled_top])
            tiers = np.array([t for _, t in labelled_top])
            rho, _ = spearmanr(-ranks, tiers)
        except Exception:
            pass

    tier_hist = {t: sum(1 for v in labels.values() if v["tier"] == t)
                 for t in range(5)}
    top10_tiers = [labels[c]["tier"] for c in sub_ids[:10] if c in labels]

    lines = [
        "# Independent Offline Validation\n",
        f"_Model: {MODEL}. Labelled {len(labels)} candidates "
        f"(stratified: submission top-100 + random tail). The grader never saw "
        f"our scores._\n",
        "## Submission quality vs INDEPENDENT LLM labels\n",
        f"- **NDCG@10:** {ndcg10:.3f}",
        f"- **NDCG@50:** {ndcg50:.3f}",
        f"- **MAP:** {mapk:.3f}",
        f"- **P@10:** {p10:.3f}",
        f"- **composite (spec formula):** "
        f"{0.5*ndcg10+0.3*ndcg50+0.15*mapk+0.05*p10:.3f}",
    ]
    if rho is not None:
        lines.append(f"- **Spearman(submission rank, independent tier):** "
                     f"{rho:+.3f}  (n={len(labelled_top)})")
    lines.append(f"\n_Independent tier histogram over labelled set:_ {tier_hist}")
    lines.append(f"\n_Independent tiers of our top-10 picks:_ {top10_tiers}  "
                 f"(want these all 3-4)\n")
    report = "\n".join(lines) + "\n"

    with open(args.out, "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print(f"[validate] wrote {args.out}  (labels cached at {cache_path})")


if __name__ == "__main__":
    main()
