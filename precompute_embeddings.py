#!/usr/bin/env python3
"""Offline pre-computation: embed the candidate pool + the JD once.

This step may exceed the 5-minute ranking budget (the spec allows that for
pre-computation). It writes three artifacts that ``rank.py`` consumes:
    artifacts/embeddings.npy     (N x 384 float32, L2-normalised)
    artifacts/candidate_ids.json (length-N list, row-aligned)
    artifacts/jd_embedding.npy   (384 float32)

Usage:
    python precompute_embeddings.py --candidates ../India_runs_.../candidates.jsonl \
        --artifacts ./artifacts
"""

import argparse
import time

from ranker import config as C
from ranker.embeddings import (encode_facets, encode_passages, encode_query,
                               save_artifacts, save_facets)
from ranker.loader import iter_candidates
from ranker.text import candidate_document


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--artifacts", default="./artifacts")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    t0 = time.time()
    ids, docs = [], []
    for c in iter_candidates(args.candidates):
        ids.append(c["candidate_id"])
        docs.append(candidate_document(c))
    print(f"Loaded {len(ids)} candidates in {time.time()-t0:.1f}s")

    t1 = time.time()
    jd_vec = encode_query(C.JD_QUERY_TEXT)
    emb = encode_passages(docs, batch_size=args.batch_size, show_progress=True)
    print(f"Encoded in {time.time()-t1:.1f}s  shape={emb.shape}")

    fnames, fmat = encode_facets(C.FACETS)
    save_artifacts(args.artifacts, ids, emb, jd_vec)
    save_facets(args.artifacts, fnames, fmat)
    print(f"Saved artifacts (+{len(fnames)} facets) to {args.artifacts}  "
          f"(total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
