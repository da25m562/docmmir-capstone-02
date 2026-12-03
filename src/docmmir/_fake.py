"""Deterministic hash-based stand-ins for the pretrained encoders.

Used ONLY by the test-suite / CI (env DOCMMIR_FAKE_ENCODERS=1) so the whole pipeline can be exercised without
downloading models. They are not part of the method and give no meaningful semantic quality.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache

import numpy as np
from PIL import Image


@lru_cache(maxsize=None)
def _hv(word: str, dim: int) -> np.ndarray:
    seed = int(hashlib.md5(word.encode()).hexdigest()[:8], 16)
    return np.random.RandomState(seed).randn(dim).astype(np.float32)


class FakeST:
    def __init__(self, name: str, device: str | None = None):
        self.name = name
        self.dim = 512 if "clip" in name else 384

    def eval(self):
        return self

    def parameters(self):
        return []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, items, batch_size=32, convert_to_numpy=True, show_progress_bar=False, **kw):
        out = []
        for it in items:
            if isinstance(it, Image.Image):
                c = np.asarray(it.convert("RGB").resize((4, 4))).reshape(-1, 3).mean(0)
                out.append(_hv(f"img{int(c[0]) // 8}_{int(c[1]) // 8}", self.dim))
            else:
                ws = it.split()
                out.append(sum(_hv(w, self.dim) for w in ws) if ws else _hv("<EMPTY>", self.dim))
        return np.stack(out).astype(np.float32)


class FakeTok:
    @classmethod
    def from_pretrained(cls, name):
        return cls()

    def __call__(self, strs, add_special_tokens=False, truncation=True, max_length=60):
        return {"input_ids": [s.split()[:max_length] for s in strs]}

    def batch_decode(self, ids, skip_special_tokens=True):
        return [" ".join(x) for x in ids]
