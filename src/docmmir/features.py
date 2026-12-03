"""Cache the frozen-encoder features once; the fusion layer then trains on them without re-running the encoders."""
from __future__ import annotations

import time

import numpy as np
import torch

from .config import Config
from .data import SPLITS, load_corpus
from .utils import make_chunks


def build_features(cfg: Config, enc, docs: list, img_emb: dict, clip_text: bool = False) -> dict:
    """q: question (MiniLM, 384) | t: mean-pooled text chunks (MiniLM, 384) | v: mean-pooled image embeddings
    (CLIP, 512) | h: has-image flag. t_clip/q_clip (CLIP text, 512) only for the zero-shot CLIP baseline."""
    chunks = [make_chunks(d["text"], cfg.chunk_words, cfg.max_chunks or None) for d in docs]
    out = dict(t=enc.mean_pool("minilm", chunks), q=enc.embed_text("minilm", [d["query"] for d in docs], bs=256))
    n = len(docs)
    V, H = torch.zeros(n, 512), torch.zeros(n, dtype=torch.bool)
    for i, d in enumerate(docs):
        if d["img_keys"]:
            V[i] = torch.from_numpy(np.stack([img_emb[k] for k in d["img_keys"]]).astype(np.float32)).mean(0)
            H[i] = True
    out["v"], out["h"] = V, H
    if clip_text:
        out["t_clip"] = enc.mean_pool("clip", chunks, bs=256)
        out["q_clip"] = enc.embed_text("clip", [d["query"] for d in docs], bs=256)
    return out


def run(cfg: Config, enc, log=print) -> dict:
    docs, img_emb, _ = load_corpus(cfg)
    t0 = time.time()
    feats = {}
    for s in SPLITS:
        log(f"encoding {s}: {len(docs[s])} documents")
        feats[s] = build_features(cfg, enc, docs[s], img_emb, clip_text=(s == "test"))
    torch.save(feats, cfg.path("features.pt"))
    log(f"features saved to {cfg.path('features.pt')} in {time.time()-t0:.0f}s "
        f"| test docs with images: {int(feats['test']['h'].sum())}")
    return feats


def load_features(cfg: Config) -> dict:
    p = cfg.path("features.pt")
    if not p.exists():
        raise SystemExit(f"{p} not found - run `docmmir features` first")
    return torch.load(p)
