#!/usr/bin/env python3
"""Self-evaluation + ablation harness.

The JD's single hardest requirement is "designing evaluation frameworks for
ranking systems — NDCG, MRR, MAP, offline-to-online correlation". We can't see
the hidden ground truth, so we do the honest, rigorous thing:

  1. OBJECTIVE checks (these map directly to known ground-truth properties):
       - honeypot rate in top-100      (ground truth forces honeypots -> tier 0)
       - keyword-stuffer rate in top-100
       - JD-disqualifier leakage in top-100
       - experience-in-band / India share / role mix
     These need no proxy labels and are the most trustworthy signal we have.

  2. A transparent EXPERT-RUBRIC proxy ground truth (graded tiers 0-4 from
     explicit JD criteria), used ONLY for a component ABLATION: we progressively
     enable dense -> +sparse(RRF) -> +structured-rules -> +behavioral -> +CE and
     watch NDCG/MAP/MRR move. Absolute numbers are indicative (it's a proxy);
     the RELATIVE deltas are the point — they show every component earns its
     place. We are explicit that this is not the real leaderboard metric.

Run:  python evaluate.py --candidates ../India_.../candidates.jsonl
"""

import argparse

import numpy as np

from ranker import config as C
from ranker.disqualifiers import consulting_only, offdomain_no_nlp, pure_research
from ranker.embeddings import load_artifacts
from ranker.loader import load_candidates
from ranker.pipeline import score_all, score_pool
from ranker.scoring import _norm
from ranker.text import career_text


# ---------------------------------------------------------------------------
# expert rubric  ->  graded relevance tier 0..4   (proxy ground truth)
# ---------------------------------------------------------------------------
def rubric_tier(c, feat):
    if feat.get("honeypot"):
        return 0
    title = _norm(c["profile"].get("current_title"))
    core = feat.get("role_is_core") or feat.get("role_value", 0) >= 0.9
    offtarget = feat.get("role_is_offtarget")
    text = career_text(c)
    strong = sum(1 for k in C.EVIDENCE_STRONG if k in text)
    infra = sum(1 for k in C.EVIDENCE_INFRA if k in text)
    exp_band = bool(feat.get("exp_in_band"))
    product = not consulting_only(c)
    available = (c.get("redrob_signals", {}).get("recruiter_response_rate", 0) or 0) >= 0.3
    evidence = strong >= 1 or infra >= 2

    if offtarget and not evidence:
        return 0
    if core and evidence and exp_band and product and available:
        return 4
    if (core or evidence) and exp_band and product:
        return 3
    if core or evidence or infra >= 1:
        return 2
    if feat.get("role_value", 0) >= 0.5:
        return 1
    return 0


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def _dcg(gains):
    return np.sum(gains / np.log2(np.arange(2, len(gains) + 2)))


def ndcg_at_k(order, rel, k):
    top = rel[order[:k]]
    ideal = np.sort(rel)[::-1][:k]
    idcg = _dcg(ideal)
    return float(_dcg(top) / idcg) if idcg > 0 else 0.0


def map_at_k(order, rel, k, thresh=3):
    hits, precs = 0, []
    for i, idx in enumerate(order[:k], start=1):
        if rel[idx] >= thresh:
            hits += 1
            precs.append(hits / i)
    total_rel = int((rel >= thresh).sum())
    denom = min(total_rel, k)
    return float(np.sum(precs) / denom) if denom > 0 else 0.0


def mrr(order, rel, thresh=3):
    for i, idx in enumerate(order, start=1):
        if rel[idx] >= thresh:
            return 1.0 / i
    return 0.0


def p_at_k(order, rel, k, thresh=3):
    return float((rel[order[:k]] >= thresh).sum() / k)


def metrics(score, rel):
    order = np.argsort(-np.asarray(score), kind="stable")
    return {
        "NDCG@10": ndcg_at_k(order, rel, 10),
        "NDCG@50": ndcg_at_k(order, rel, 50),
        "MAP": map_at_k(order, rel, 100),
        "MRR": mrr(order, rel),
        "P@10": p_at_k(order, rel, 10),
        "honeypots@100": None,  # filled by caller (needs feats)
    }


def composite(m):
    return 0.50 * m["NDCG@10"] + 0.30 * m["NDCG@50"] + 0.15 * m["MAP"] + 0.05 * m["P@10"]


# ---------------------------------------------------------------------------
# offline-to-online correlation proxy
# ---------------------------------------------------------------------------
# The JD explicitly names "offline-to-online correlation" as a core skill. We
# can't run an online A/B test, but we CAN ask: do the candidates our *fit*
# model scores highly also attract independent recruiter interest on the
# platform? We correlate the fit score (base fit, BEFORE the behavioral
# multiplier) against engagement signals the behavioral multiplier does NOT
# consume — so the correlation is not mechanical. A positive rank correlation
# is evidence that offline fit tracks a real-world "recruiters want this person"
# signal; a flat/negative one would be a warning that our fit notion is
# disconnected from how the market actually behaves.
_ONLINE_SIGNALS = [
    ("search_appearance_30d", "recruiter-search appearances (30d)"),
    ("profile_views_received_30d", "profile views received (30d)"),
    ("saved_by_recruiters_30d", "saved by recruiters (30d)"),
]


def offline_online_correlation(cands, feats):
    """Spearman rank correlation of fit-score vs independent engagement signals.

    Restricted to genuine candidates (fit > 0) so honeypots/stuffers — which we
    deliberately bury — don't dominate the correlation. Returns list of
    (label, rho, n) or None if scipy is unavailable.
    """
    try:
        from scipy.stats import spearmanr
    except Exception:
        return None
    idx = [i for i, f in enumerate(feats)
           if f is not None and f.get("base", 0) > 0 and not f.get("honeypot")]
    fit = np.array([feats[i]["base"] for i in idx], dtype=float)
    out = []
    for key, label in _ONLINE_SIGNALS:
        sig = np.array([cands[i].get("redrob_signals", {}).get(key, 0) or 0
                        for i in idx], dtype=float)
        if np.ptp(sig) == 0:
            continue
        rho, _ = spearmanr(fit, sig)
        out.append((label, float(rho), len(idx)))
    return out


# ---------------------------------------------------------------------------
# bootstrap CI for the headline metric (resample the pool, re-rank, re-score)
# ---------------------------------------------------------------------------
def bootstrap_ci(score, rel, n_boot=300, seed=0):
    """Percentile bootstrap CI for composite + NDCG@10. Resamples candidates
    with replacement and recomputes the metric, so the reported deltas come
    with an uncertainty band instead of a single fragile point estimate."""
    rng = np.random.default_rng(seed)
    n = len(score)
    comps, ndcg10 = [], []
    for _ in range(n_boot):
        samp = rng.integers(0, n, n)
        s, r = np.asarray(score)[samp], np.asarray(rel)[samp]
        m = metrics(s, r)
        comps.append(composite(m))
        ndcg10.append(m["NDCG@10"])
    pct = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return {"composite": pct(comps), "NDCG@10": pct(ndcg10)}


def topk_overlap(a, b, k):
    return len(set(a[:k]) & set(b[:k])) / float(k)


def _apply_known_ce(scores, feats, ce_blend):
    out = np.asarray(scores, dtype=float).copy()
    for i, feat in enumerate(feats):
        if "ce_score" not in feat:
            continue
        sem = ce_blend * feat["ce_score"] + (1.0 - ce_blend) * feat["semantic_stage1"]
        out[i] = (feat["base_no_sem"] + C.WEIGHTS["semantic"] * sem) * feat["dq_mult"] * feat["behavior_mult"]
    return out


def stability_checks(cands, rel, fused, feats, finals):
    """Stress-test hand weights without using hidden labels."""
    base_order = np.argsort(-np.asarray(finals), kind="stable")
    original_weights = dict(C.WEIGHTS)
    scenarios = []

    def score_with_weights(label, overrides):
        total = sum(original_weights.values())
        weights = dict(original_weights)
        for key, mult in overrides.items():
            weights[key] *= mult
        scale = total / sum(weights.values())
        for key in weights:
            weights[key] *= scale
        C.WEIGHTS.clear()
        C.WEIGHTS.update(weights)
        try:
            stage1, stage_feats = score_all(cands, fused)
            score = _apply_known_ce(stage1, stage_feats, C.CE_BLEND)
        finally:
            C.WEIGHTS.clear()
            C.WEIGHTS.update(original_weights)
        scenarios.append((label, score))

    score_with_weights("semantic weight +15%", {"semantic": 1.15})
    score_with_weights("semantic weight -15%", {"semantic": 0.85})
    score_with_weights("role weight +15%", {"role": 1.15})
    score_with_weights("career evidence +15%", {"career": 1.15})
    score_with_weights("skill trust +15%", {"skill": 1.15})
    score_with_weights("location weight -20%", {"location": 0.80})

    for blend in (0.35, 0.65):
        scenarios.append((f"CE blend {blend:.2f}", _apply_known_ce(finals, feats, blend)))

    rows = []
    for label, score in scenarios:
        order = np.argsort(-np.asarray(score), kind="stable")
        m = metrics(score, rel)
        rows.append({
            "scenario": label,
            "top10": topk_overlap(base_order, order, 10),
            "top50": topk_overlap(base_order, order, 50),
            "top100": topk_overlap(base_order, order, 100),
            "composite": composite(m),
        })
    return rows


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--artifacts", default="./artifacts")
    ap.add_argument("--out", default="./eval_report.md")
    args = ap.parse_args()

    cands = load_candidates(args.candidates)
    art = load_artifacts(args.artifacts)
    finals, feats, ret = score_pool(cands, art, args.artifacts, rerank=True,
                                    return_components=True)
    finals = np.asarray(finals)
    n = len(cands)

    rel = np.array([rubric_tier(cands[i], feats[i]) for i in range(n)])
    hp = np.array([1 if feats[i].get("honeypot") else 0 for i in range(n)])

    w = C.WEIGHTS["semantic"]
    base = np.array([feats[i]["base_no_sem"] for i in range(n)])
    dq = np.array([feats[i]["dq_mult"] for i in range(n)])
    beh = np.array([feats[i]["behavior_mult"] for i in range(n)])
    fused = ret["fused"]

    # ablation variants (progressively richer)
    variants = {
        "1. dense only (bge)": ret["dense"],
        "2. + sparse BM25 (RRF hybrid)": fused,
        "3. + structured rules + honeypot/stuffer/DQ": (base + w * fused) * dq,
        "4. + behavioral availability": (base + w * fused) * dq * beh,
        "5. + cross-encoder rerank (FULL)": finals,
    }

    def hp_at_100(score):
        order = np.argsort(-np.asarray(score), kind="stable")
        return int(hp[order[:100]].sum())

    rows = []
    for name, sc in variants.items():
        m = metrics(sc, rel)
        m["honeypots@100"] = hp_at_100(sc)
        m["composite"] = composite(m)
        rows.append((name, m))

    # objective robustness checks on the FULL system
    order = np.argsort(-finals, kind="stable")
    top100 = order[:100]
    yrs = np.array([cands[i]["profile"].get("years_of_experience", 0) for i in top100])
    checks = {
        "honeypots in top-100": int(hp[top100].sum()),
        "keyword-stuffers in top-100": int(sum(feats[i].get("is_keyword_stuffer", False) for i in top100)),
        "consulting-only in top-100": int(sum(consulting_only(cands[i]) for i in top100)),
        "offdomain-no-NLP in top-100": int(sum(offdomain_no_nlp(cands[i]) for i in top100)),
        "research-only in top-100": int(sum(pure_research(cands[i]) for i in top100)),
        "experience in 5-9 band": f"{int(((yrs>=5)&(yrs<=9)).sum())}/100",
        "India-based": f"{int(sum('india' in cands[i]['profile'].get('country','').lower() for i in top100))}/100",
    }

    tier_dist = {int(t): int((rel == t).sum()) for t in range(5)}

    # offline-to-online correlation (JD-named: "offline-to-online correlation")
    corr = offline_online_correlation(cands, feats)

    # uncertainty band on the headline metric for the full system
    ci = bootstrap_ci(finals, rel)

    # stability against plausible hand-tuning changes
    stability = stability_checks(cands, rel, fused, feats, finals)

    # ---- render ----
    lines = ["# Self-Evaluation Report\n",
             "## 1. Objective robustness checks (full system)\n",
             "_These map directly to known ground-truth properties; no proxy labels needed._\n"]
    for k, v in checks.items():
        lines.append(f"- **{k}:** {v}")
    lines.append(f"\n_Rubric tier distribution over pool (proxy):_ {tier_dist}\n")
    lines.append("## 2. Component ablation vs expert-rubric proxy ground truth\n")
    lines.append("_Proxy metric - read the deltas, not the absolutes._\n")
    hdr = "| variant | NDCG@10 | NDCG@50 | MAP | MRR | P@10 | composite | honeypots@100 |"
    sep = "|" + "---|" * 8
    lines += [hdr, sep]
    for name, m in rows:
        lines.append(f"| {name} | {m['NDCG@10']:.3f} | {m['NDCG@50']:.3f} | "
                     f"{m['MAP']:.3f} | {m['MRR']:.3f} | {m['P@10']:.3f} | "
                     f"{m['composite']:.3f} | {m['honeypots@100']} |")

    lines.append(f"\n_Full-system 95% bootstrap CI (300 resamples): "
                 f"composite [{ci['composite'][0]:.3f}, {ci['composite'][1]:.3f}], "
                 f"NDCG@10 [{ci['NDCG@10'][0]:.3f}, {ci['NDCG@10'][1]:.3f}]._\n")

    lines.append("## 3. Offline-to-online correlation proxy\n")
    lines.append("_JD asks for 'offline-to-online correlation'. We can't A/B "
                 "online, so we test whether our offline **fit** score (pre-"
                 "behavioral) rank-correlates with independent recruiter-"
                 "engagement signals the behavioral multiplier never consumes. "
                 "Positive = offline fit tracks real recruiter demand._\n")
    if corr:
        for label, rho, n in corr:
            lines.append(f"- **fit vs {label}:** Spearman rho = {rho:+.3f}  (n={n})")
    else:
        lines.append("- _scipy unavailable - install scipy to compute._")

    lines.append("\n## 4. Weight and top-k stability checks\n")
    lines.append("_Stress test for the hand-tuned-weight criticism. Each row perturbs "
                 "one important setting and compares the result with the submitted "
                 "full-system ranking. High top-100 overlap means the shortlist is "
                 "not fragile to small reasonable changes._\n")
    lines.append("| scenario | top-10 overlap | top-50 overlap | top-100 overlap | proxy composite |")
    lines.append("|---|---:|---:|---:|---:|")
    for row in stability:
        lines.append(f"| {row['scenario']} | {row['top10']:.2f} | {row['top50']:.2f} | "
                     f"{row['top100']:.2f} | {row['composite']:.3f} |")
    report = "\n".join(lines) + "\n"

    with open(args.out, "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print(f"[evaluate] wrote {args.out}")


if __name__ == "__main__":
    main()
