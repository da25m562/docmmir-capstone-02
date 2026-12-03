"""Ranking metrics for the one-relevant-document-per-query setting (query i <-> document i)."""
from __future__ import annotations

import numpy as np
import torch


def ranks_from_scores(S) -> np.ndarray:
    """1-based rank of the ground-truth document for each query (diagonal of the score matrix).
    Ties are handled pessimistically: documents with an equal score count as ranked above."""
    S = torch.as_tensor(S).float()
    pos = S.diag()[:, None]
    greater = (S > pos).sum(1)
    ties = (S == pos).sum(1) - 1
    return (1 + greater + ties).float().cpu().numpy()


def summarize(rank) -> dict:
    r = np.asarray(rank, dtype=np.float64)
    return {
        "Recall@1": float((r <= 1).mean()),
        "Recall@5": float((r <= 5).mean()),
        "Recall@10": float((r <= 10).mean()),
        "MRR": float((1.0 / r).mean()),
        "nDCG@10": float(np.where(r <= 10, 1.0 / np.log2(r + 1), 0.0).mean()),
        "MRR@10": float(np.where(r <= 10, 1.0 / r, 0.0).mean()),
    }


def bootstrap_mean_ci(values, n: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI of the mean of per-query values (reciprocal ranks or paired differences)."""
    v = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n, len(v)))
    means = v[idx].mean(1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
