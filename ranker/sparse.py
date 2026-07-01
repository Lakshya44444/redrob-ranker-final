"""BM25 sparse lexical retriever (zero extra dependencies; scikit-learn only).

Why sparse *and* dense? The JD explicitly wants engineers with "strong opinions
about retrieval (hybrid vs dense)" and production experience with BM25 /
hybrid-search infra. Dense embeddings capture meaning (the plain-language Tier-5
who never says "RAG"); BM25 captures exact, discriminative terms ("FAISS",
"NDCG", "learning to rank", "recommendation") that a recruiter actually greps
for. Fusing the two (Reciprocal Rank Fusion) is the textbook hybrid-IR recipe
and is what a real Redrob ranking system would do.

The index is built at ranking time from the candidate corpus in a few seconds
on CPU — no precomputed artifact required, so it reproduces self-contained.
"""

from typing import List

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer


class BM25:
    """Okapi BM25 over a fixed corpus, queryable by free text."""

    def __init__(self, docs: List[str], k1: float = 1.5, b: float = 0.75,
                 min_df: int = 2):
        self.k1, self.b = k1, b
        # unigram counts; light english stoplist; keep tech tokens like "bm25"
        self.vec = CountVectorizer(
            lowercase=True, token_pattern=r"(?u)\b[a-z0-9][a-z0-9+.#-]+\b",
            stop_words="english", min_df=min_df, max_features=60000,
        )
        tf = self.vec.fit_transform(docs).tocsr().astype(np.float32)  # (N, V)
        self.tf = tf
        self.doc_len = np.asarray(tf.sum(axis=1)).ravel() + 1e-6
        self.avgdl = float(self.doc_len.mean())
        n_docs = tf.shape[0]
        df = np.asarray((tf > 0).sum(axis=0)).ravel()
        # BM25 idf (with +1 smoothing to stay non-negative)
        self.idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)

    def score(self, query: str) -> np.ndarray:
        """BM25 score of every doc against `query`. Shape (N,)."""
        q = self.vec.transform([query]).tocoo()
        term_ids = np.unique(q.col)
        if term_ids.size == 0:
            return np.zeros(self.tf.shape[0], dtype=np.float32)

        # length normalisation denominator factor per doc
        norm = self.k1 * (1.0 - self.b + self.b * self.doc_len / self.avgdl)
        scores = np.zeros(self.tf.shape[0], dtype=np.float32)
        tf_csc = self.tf.tocsc()
        for t in term_ids:
            col = tf_csc.getcol(t)
            if col.nnz == 0:
                continue
            rows = col.indices
            f = col.data
            contrib = self.idf[t] * (f * (self.k1 + 1.0)) / (f + norm[rows])
            scores[rows] += contrib
        return scores


def reciprocal_rank_fusion(*score_arrays: np.ndarray, k: int = 60) -> np.ndarray:
    """Fuse several score arrays by RRF: sum 1/(k + rank). Higher = better.

    RRF is rank-based, so it is robust to the different score *scales* of a dense
    cosine and a BM25 score without any hand-tuned weighting — a standard,
    defensible hybrid-retrieval choice.
    """
    n = len(score_arrays[0])
    fused = np.zeros(n, dtype=np.float64)
    for s in score_arrays:
        # rank 0 = best; argsort descending then invert to ranks
        order = np.argsort(-s, kind="stable")
        ranks = np.empty(n, dtype=np.int64)
        ranks[order] = np.arange(n)
        fused += 1.0 / (k + ranks)
    return fused
