"""Baselines: BM25 (exact keyword matching) and zero-shot CLIP; plus the frozen-MiniLM dense reference."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer


class BM25:
    """Okapi BM25 (k1=1.5, b=0.75, Lucene-style non-negative IDF) over the concatenated text segments."""

    def __init__(self, texts, k1: float = 1.5, b: float = 0.75):
        self.vec = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b\w\w+\b", dtype=np.float32)
        tf = self.vec.fit_transform(list(texts)).tocsr()
        N = tf.shape[0]
        df = np.asarray((tf > 0).sum(0)).ravel()
        idf = np.log(1 + (N - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(tf.sum(1)).ravel()
        avg = max(float(dl.mean()), 1e-8)
        c = tf.tocoo()
        w = c.data * (k1 + 1) / (c.data + k1 * (1 - b + b * dl[c.row] / avg)) * idf[c.col]
        self.W = sparse.csr_matrix((w, (c.row, c.col)), shape=tf.shape).T.tocsr()   # terms x docs

    def scores(self, queries) -> np.ndarray:
        Q = self.vec.transform(list(queries)).tocsr()
        Q.data[:] = 1.0
        return (Q @ self.W).toarray()


def zero_shot_clip_scores(fe: dict) -> torch.Tensor:
    """Un-tuned CLIP for queries and documents; a document is the average of its CLIP text embedding and its
    CLIP image embedding (text only if it has no image)."""
    tcn, vn = F.normalize(fe["t_clip"], dim=-1), F.normalize(fe["v"], dim=-1)
    D = F.normalize(torch.where(fe["h"][:, None], tcn + vn, tcn), dim=-1)
    return F.normalize(fe["q_clip"], dim=-1) @ D.T


def frozen_minilm_scores(fe: dict) -> torch.Tensor:
    """Dense text-only reference with no training: MiniLM question vs mean-pooled MiniLM document."""
    return F.normalize(fe["q"], dim=-1) @ F.normalize(fe["t"], dim=-1).T
