"""Dense bi-encoder + cross-encoder helpers (CPU).

Two-stage retrieve-then-rerank design, sized for the compute constraints:

  * Bi-encoder (BAAI/bge-small-en-v1.5, 384-dim) embeds all 100K candidates
    ONCE, offline, in ``precompute_embeddings.py`` (pre-computation may exceed
    the 5-min window). ``rank.py`` loads the matrix + precomputed JD vector and
    does only NumPy cosine — no model, no network.
  * Cross-encoder (cross-encoder/ms-marco-MiniLM-L-6-v2) reranks ONLY a small
    shortlist (~1.5K) at ranking time. That is a few seconds of CPU and is the
    "small ranker over precomputed features" the spec explicitly asks for. The
    model loads from the local HF cache (loading a cached model is not a network
    API call); if it is unavailable, ranking degrades gracefully to bi-encoder
    only and still produces a valid submission.

bge needs an instruction prefix on the QUERY side only (standard for the model).
"""

import json
import os
from typing import Dict, List, Optional

import numpy as np

BI_MODEL = "BAAI/bge-small-en-v1.5"
CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# bge-v1.5 query instruction (passage side gets no prefix).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_bi = None
_ce = None


def _tune_threads():
    try:
        import torch
        torch.set_num_threads(os.cpu_count() or 4)
    except Exception:
        pass


def get_bi():
    global _bi
    if _bi is None:
        _tune_threads()
        from sentence_transformers import SentenceTransformer
        _bi = SentenceTransformer(BI_MODEL, device="cpu")
    return _bi


def get_ce(model_path: Optional[str] = None):
    """Load the cross-encoder; return None if unavailable (graceful degrade)."""
    global _ce
    if _ce is None:
        _tune_threads()
        try:
            from sentence_transformers import CrossEncoder
            _ce = CrossEncoder(model_path or CE_MODEL, device="cpu")
        except Exception as e:  # offline + uncached, or load error
            print(f"[embeddings] cross-encoder unavailable ({e}); "
                  f"falling back to bi-encoder only.")
            _ce = False
    return _ce or None


def encode_passages(texts: List[str], batch_size: int = 64,
                    show_progress: bool = False) -> np.ndarray:
    """Encode candidate documents (passage side, no prefix), L2-normalised."""
    emb = get_bi().encode(texts, batch_size=batch_size, convert_to_numpy=True,
                          normalize_embeddings=True, show_progress_bar=show_progress)
    return emb.astype(np.float32)


def encode_query(text: str) -> np.ndarray:
    """Encode the JD query (with bge instruction prefix), L2-normalised."""
    emb = get_bi().encode([QUERY_PREFIX + text], convert_to_numpy=True,
                          normalize_embeddings=True)
    return emb[0].astype(np.float32)


def cross_encode(query: str, docs: List[str], batch_size: int = 64,
                 model_path: Optional[str] = None) -> Optional[np.ndarray]:
    """Cross-encoder relevance of (query, doc) pairs. None if CE unavailable."""
    ce = get_ce(model_path)
    if ce is None:
        return None
    pairs = [(query, d) for d in docs]
    scores = ce.predict(pairs, batch_size=batch_size, convert_to_numpy=True)
    return np.asarray(scores, dtype=np.float32)


# ---------------------------------------------------------------------------
# artifact IO (bi-encoder matrix)
# ---------------------------------------------------------------------------
def artifact_paths(artifacts_dir: str) -> Dict[str, str]:
    return {
        "emb": os.path.join(artifacts_dir, "embeddings.npy"),
        "ids": os.path.join(artifacts_dir, "candidate_ids.json"),
        "jd": os.path.join(artifacts_dir, "jd_embedding.npy"),
        "facets": os.path.join(artifacts_dir, "facet_embeddings.npy"),
        "facet_names": os.path.join(artifacts_dir, "facet_names.json"),
    }


def encode_facets(facets: Dict[str, str]):
    """Encode JD requirement facets (query side). Returns (names, matrix FxD)."""
    names = list(facets.keys())
    mat = np.stack([encode_query(facets[n]) for n in names]).astype(np.float32)
    return names, mat


def save_facets(artifacts_dir: str, names: List[str], mat: np.ndarray) -> None:
    os.makedirs(artifacts_dir, exist_ok=True)
    paths = artifact_paths(artifacts_dir)
    np.save(paths["facets"], mat)
    with open(paths["facet_names"], "w", encoding="utf-8") as f:
        json.dump(names, f)


def save_artifacts(artifacts_dir: str, ids: List[str], emb: np.ndarray,
                   jd_vec: np.ndarray) -> None:
    os.makedirs(artifacts_dir, exist_ok=True)
    paths = artifact_paths(artifacts_dir)
    np.save(paths["emb"], emb)
    np.save(paths["jd"], jd_vec)
    with open(paths["ids"], "w", encoding="utf-8") as f:
        json.dump(ids, f)


def load_artifacts(artifacts_dir: str) -> Optional[Dict]:
    paths = artifact_paths(artifacts_dir)
    required = ["emb", "ids", "jd"]
    if not all(os.path.exists(paths[k]) for k in required):
        return None
    emb = np.load(paths["emb"])
    jd = np.load(paths["jd"])
    with open(paths["ids"], "r", encoding="utf-8") as f:
        ids = json.load(f)
    out = {"id2row": {cid: i for i, cid in enumerate(ids)}, "emb": emb, "jd": jd}
    if os.path.exists(paths["facets"]) and os.path.exists(paths["facet_names"]):
        out["facets"] = np.load(paths["facets"])
        with open(paths["facet_names"], "r", encoding="utf-8") as f:
            out["facet_names"] = json.load(f)
    return out
