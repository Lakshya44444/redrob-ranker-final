#!/usr/bin/env python3
"""Produce the top-100 submission CSV for the Redrob Senior-AI-Engineer JD.

This is the Stage-3 reproduction entrypoint. With precomputed artifacts present
it runs in well under the 5-minute CPU budget and makes no network calls.

    python rank.py --candidates ./candidates.jsonl --out ./submission.csv

Options:
    --artifacts DIR   precomputed embeddings dir (default ./artifacts)
    --top-n N         number of candidates to output (default 100)
"""

import argparse
import csv
import time

from ranker import config as C
from ranker.embeddings import load_artifacts
from ranker.loader import load_candidates
from ranker.pipeline import rank as rank_candidates
from ranker.reasoning import build as build_reason


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--artifacts", default="./artifacts")
    ap.add_argument("--top-n", type=int, default=C.TOP_N)
    args = ap.parse_args()

    t0 = time.time()
    candidates = load_candidates(args.candidates)
    print(f"[rank] loaded {len(candidates)} candidates ({time.time()-t0:.1f}s)")

    artifacts = load_artifacts(args.artifacts)
    if artifacts is None:
        print("[rank] no precomputed artifacts found -> encoding on the fly "
              "(expected only for small samples)")
    else:
        print(f"[rank] using precomputed embeddings {artifacts['emb'].shape}")

    ranked = rank_candidates(candidates, artifacts, top_n=args.top_n,
                             artifacts_dir=args.artifacts)

    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["candidate_id", "rank", "score", "reasoning"])
        for pos, score, cid, feat in ranked:
            reason = build_reason(feat, pos, cid)
            w.writerow([cid, pos, f"{score:.{C.OUTPUT_PRECISION}f}", reason])

    print(f"[rank] wrote {len(ranked)} rows to {args.out} "
          f"(total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
