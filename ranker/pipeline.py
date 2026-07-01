"""End-to-end scoring pipeline.

Three retrieval signals, fused, then a cross-encoder rerank of the shortlist:

  Stage 0  dense (bge bi-encoder)  +  sparse (BM25)  --RRF-->  retrieval score
  Stage 1  retrieval x structured-fit x behavioral  (honeypots -> bottom)
  Stage 2  cross-encoder rerank of the top ~1.5K, fused into the retrieval term

Everything below the model calls is interpretable and recorded in ``feat`` for
the reasoning + explainability layers.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

from . import behavioral, config as C, disqualifiers, honeypot, scoring
from .sparse import BM25, reciprocal_rank_fusion
from .text import candidate_document


# ---------------------------------------------------------------------------
# stage 0: dense + sparse retrieval, fused with Reciprocal Rank Fusion
# ---------------------------------------------------------------------------
def _dense_raw(candidates: List[Dict], artifacts: Optional[Dict],
               docs: List[str]) -> np.ndarray:
    n = len(candidates)
    sims = np.zeros(n, dtype=np.float32)
    if artifacts is not None:
        id2row, emb, jd = artifacts["id2row"], artifacts["emb"], \
            artifacts["jd"].reshape(-1)
        missing_idx, missing_docs = [], []
        for i, c in enumerate(candidates):
            row = id2row.get(c["candidate_id"])
            if row is None:
                missing_idx.append(i)
                missing_docs.append(docs[i])
            else:
                sims[i] = float(emb[row] @ jd)
        if missing_docs:
            from .embeddings import encode_passages
            mv = encode_passages(missing_docs)
            for k, i in enumerate(missing_idx):
                sims[i] = float(mv[k] @ jd)
    else:
        from . import embeddings as E
        jd = E.encode_query(C.JD_QUERY_TEXT)
        mv = E.encode_passages(docs, show_progress=len(docs) > 1000)
        sims = (mv @ jd).astype(np.float32)
    return sims


def _candidate_matrix(candidates, artifacts, docs):
    """Return an (N, D) embedding matrix aligned to `candidates` (encode misses)."""
    id2row, emb = artifacts["id2row"], artifacts["emb"]
    D = emb.shape[1]
    mat = np.zeros((len(candidates), D), dtype=np.float32)
    missing_idx, missing_docs = [], []
    for i, c in enumerate(candidates):
        row = id2row.get(c["candidate_id"])
        if row is None:
            missing_idx.append(i); missing_docs.append(docs[i])
        else:
            mat[i] = emb[row]
    if missing_docs:
        from .embeddings import encode_passages
        mv = encode_passages(missing_docs)
        for k, i in enumerate(missing_idx):
            mat[i] = mv[k]
    return mat


def _retrieval(candidates: List[Dict], artifacts: Optional[Dict],
               docs: List[str]) -> Dict[str, np.ndarray]:
    """Return normalised dense, sparse, RRF-fused scores, and per-facet sims."""
    dense_raw = _dense_raw(candidates, artifacts, docs)
    min_df = 2 if len(docs) >= 50 else 1
    bm = BM25(docs, min_df=min_df)
    sparse_raw = bm.score(C.JD_QUERY_TEXT)
    fused_raw = reciprocal_rank_fusion(dense_raw, sparse_raw)
    out = {
        "dense": _norm01(dense_raw),
        "sparse": _norm01(sparse_raw),
        "fused": _norm01(fused_raw),
    }
    # JD-facet decomposition (interpretable per-requirement match)
    if artifacts is not None and "facets" in artifacts:
        mat = _candidate_matrix(candidates, artifacts, docs)
        fac_raw = mat @ artifacts["facets"].T            # (N, F) cosine
        names = artifacts["facet_names"]
        fac_norm = np.stack([_norm01(fac_raw[:, j]) for j in range(fac_raw.shape[1])],
                            axis=1)
        out["facets"] = fac_norm
        out["facet_names"] = names
    return out


def _norm01(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, None)
    lo, hi = float(np.percentile(x, 1)), float(np.percentile(x, 99))
    if hi <= lo:
        m = float(x.max())
        return (x / m) if m > 0 else np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


# ---------------------------------------------------------------------------
# stage 1: hybrid score for every candidate
# ---------------------------------------------------------------------------
def _final_from_parts(base_no_sem: float, sem: float, dq: float, beh: float
                     ) -> float:
    return (base_no_sem + C.WEIGHTS["semantic"] * sem) * dq * beh


def score_all(candidates: List[Dict], sem: np.ndarray
             ) -> Tuple[np.ndarray, List[Dict]]:
    w = C.WEIGHTS
    n = len(candidates)
    finals = np.zeros(n, dtype=np.float64)
    feats: List[Dict] = [None] * n

    for i, c in enumerate(candidates):
        feat: Dict = {}
        is_hp, _ = honeypot.detect(c, feat)
        if is_hp:
            feat.update(base_no_sem=0.0, dq_mult=0.0, behavior_mult=0.0,
                        semantic_stage1=float(sem[i]))
            feats[i] = feat
            finals[i] = C.HONEYPOT_SCORE
            continue

        s_sem = float(sem[i])
        base_no_sem = (
            w["role"] * scoring.role_score(c, feat) +
            w["career"] * scoring.career_evidence_score(c, feat) +
            w["experience"] * scoring.experience_score(c, feat) +
            w["skill"] * scoring.skill_score(c, feat) +
            w["location"] * scoring.location_score(c, feat) +
            w["education"] * scoring.education_score(c, feat)
        )
        # explicit keyword-stuffer penalty (named, explainable trap defense)
        stuffer = scoring.stuffer_penalty(c, feat)
        base_no_sem *= stuffer

        dq = disqualifiers.penalty(c, feat)
        beh = behavioral.multiplier(c, feat)

        feat.update(base_no_sem=base_no_sem, dq_mult=dq, behavior_mult=beh,
                    semantic_stage1=round(s_sem, 3), semantic=round(s_sem, 3),
                    base=round(base_no_sem + w["semantic"] * s_sem, 3))
        finals[i] = _final_from_parts(base_no_sem, s_sem, dq, beh)
        feats[i] = feat

    return finals, feats


# ---------------------------------------------------------------------------
# stage 2: cross-encoder rerank of the top shortlist
# ---------------------------------------------------------------------------
def _rerank_shortlist(docs, finals, feats, top_idx, artifacts_dir):
    from .embeddings import cross_encode
    ce = cross_encode(C.JD_QUERY_TEXT, [docs[i] for i in top_idx],
                      model_path=_local_ce_path(artifacts_dir))
    if ce is None:
        return False
    ce = 1.0 / (1.0 + np.exp(-ce))
    ce_norm = _norm01(ce)
    for k, i in enumerate(top_idx):
        f = feats[i]
        stage1 = f["semantic_stage1"]
        fused = C.CE_BLEND * float(ce_norm[k]) + (1 - C.CE_BLEND) * stage1
        finals[i] = _final_from_parts(f["base_no_sem"], fused,
                                      f["dq_mult"], f["behavior_mult"])
        f["semantic"] = round(fused, 3)
        f["ce_score"] = round(float(ce_norm[k]), 3)
    return True


def _local_ce_path(artifacts_dir):
    import os
    p = os.path.join(artifacts_dir, "ce_model") if artifacts_dir else None
    return p if (p and os.path.isdir(p)) else None


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
def score_pool(candidates, artifacts, artifacts_dir="./artifacts", rerank=True,
               top_n=C.TOP_N, return_components=False):
    """Score the whole pool. Returns (finals, feats[, components])."""
    docs = [candidate_document(c) for c in candidates]
    ret = _retrieval(candidates, artifacts, docs)
    finals, feats = score_all(candidates, ret["fused"])
    facets = ret.get("facets")
    fnames = ret.get("facet_names")
    for i, f in enumerate(feats):
        if f is None:
            continue
        f["sem_dense"] = round(float(ret["dense"][i]), 3)
        f["sem_sparse"] = round(float(ret["sparse"][i]), 3)
        if facets is not None:
            sims = {n: round(float(facets[i, j]), 3) for j, n in enumerate(fnames)}
            f["facet_sims"] = sims
            f["facets_covered"] = [C.FACET_LABELS.get(n, n) for n in C.FACET_ORDER
                                   if sims.get(n, 0) >= C.FACET_COVER_THRESHOLD]
            f["facets_missing"] = [C.FACET_LABELS.get(n, n) for n in C.FACET_ORDER
                                   if sims.get(n, 0) < C.FACET_COVER_THRESHOLD]

    if rerank and len(candidates) > top_n:
        k = min(C.SHORTLIST_K, len(candidates))
        top_idx = [int(i) for i in np.argsort(-finals)[:k]
                   if finals[i] > C.HONEYPOT_SCORE]
        if top_idx:
            _rerank_shortlist(docs, finals, feats, top_idx, artifacts_dir)

    if return_components:
        return finals, feats, ret
    return finals, feats


def rank(candidates: List[Dict], artifacts: Optional[Dict],
         top_n: int = C.TOP_N, artifacts_dir: str = "./artifacts",
         rerank: bool = True) -> List[Tuple[int, float, str, Dict]]:
    """Top-N as (rank, score, candidate_id, feat). Score non-increasing with
    rank; ties broken by candidate_id ascending (validator requirement)."""
    finals, feats = score_pool(candidates, artifacts, artifacts_dir, rerank,
                               top_n=top_n)
    # Round to OUTPUT precision before sorting so any genuinely-tied written
    # scores stay candidate_id-ascending (exactly what the validator enforces).
    # We use 6 decimals, not 4: rounding is the only thing that can manufacture
    # a tie, and a tie is then broken arbitrarily by candidate_id. At 4 decimals
    # the model's fine-grained ordering near the top (where NDCG@10 is decided)
    # collapsed into id-order; at 6 decimals the model's own score *is* the
    # secondary tie-break the spec asks for, while non-increasing-by-rank and
    # the equal-score/id-ascending rule both still hold (rounding is monotonic).
    rounded = np.round(finals, C.OUTPUT_PRECISION)
    order = sorted(range(len(candidates)),
                   key=lambda i: (-rounded[i], candidates[i]["candidate_id"]))
    return [(pos, float(rounded[i]), candidates[i]["candidate_id"], feats[i])
            for pos, i in enumerate(order[:top_n], start=1)]
