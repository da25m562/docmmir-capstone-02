"""Small, dependency-light helpers: path normalisation, query/text cleaning, chunking, seeding."""
from __future__ import annotations

import random
import re

import numpy as np
import torch

IMG_EXT = re.compile(r"\.(jpe?g|png|gif|bmp|webp|tiff?)$", re.I)


def norm_key(p) -> str:
    """Normalise an image path (the dataset removed file suffixes; archives may prefix './')."""
    p = str(p).replace("\\", "/")
    p = re.sub(r"^(\./)+", "", p).lstrip("/")
    return IMG_EXT.sub("", p)


# Tried in this priority order when matching parquet image paths to archive member names.
SCHEMES = {
    "full": lambda k: k,
    "drop_first_dir": lambda k: k.split("/", 1)[1] if "/" in k else k,
    "basename": lambda k: k.rsplit("/", 1)[-1],
}


def clean_query(q) -> str:
    """Remove the 'Q:' marker; if several queries are present keep the first."""
    if q is None:
        return ""
    if not isinstance(q, str):
        q = list(q)
        q = str(q[0]) if len(q) else ""
    parts = [p.strip() for p in re.split(r"(?:^|\s)Q\s*:\s*", q) if p.strip()]
    return parts[0] if parts else q.strip()


def full_text(texts) -> str:
    if texts is None:
        return ""
    if isinstance(texts, str):
        return texts
    return " ".join(str(t) for t in texts)


def make_chunks(text: str, words: int = 180, max_chunks: int | None = None) -> list[str]:
    """Consecutive chunks of at most `words` words; an empty document -> [""] (embedding of the empty string)."""
    w = text.split()
    if max_chunks:
        w = w[: words * max_chunks]
    if not w:
        return [""]
    return [" ".join(w[i : i + words]) for i in range(0, len(w), words)]


def l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def pick_device(pref: str = "auto") -> str:
    if pref == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if pref == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA requested but not available; using CPU")
        return "cpu"
    return pref


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
