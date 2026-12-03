import math

import numpy as np
import torch

from docmmir.baselines import BM25
from docmmir.config import PRESETS, apply_overrides, Config
from docmmir.metrics import bootstrap_mean_ci, ranks_from_scores, summarize
from docmmir.model import N_PARAMS_FULL, Fusion
from docmmir.utils import clean_query, make_chunks, norm_key


def test_clean_query():
    assert clean_query("Q: what is x? Q: second") == "what is x?"
    assert clean_query("Q: what is x?\nQ: another") == "what is x?"
    assert clean_query("plain question") == "plain question"
    assert clean_query(["Q: from a list", "Q: other"]) == "from a list"
    assert clean_query(None) == "" and clean_query("") == ""
    assert clean_query("What is FAQ: usage") == "What is FAQ: usage"   # 'Q:' inside a word is not a marker


def test_norm_key():
    assert norm_key("./image/wiki/a_0.JPG") == "image/wiki/a_0"
    assert norm_key("image\\wiki\\a_0") == "image/wiki/a_0"
    assert norm_key("/image/a") == "image/a"


def test_make_chunks():
    assert make_chunks("") == [""] and make_chunks("   ") == [""]
    c = make_chunks(" ".join(["w"] * 400), 180)
    assert [len(x.split()) for x in c] == [180, 180, 40]
    assert len(make_chunks(" ".join(["w"] * 4000), 180, max_chunks=6)) == 6


def test_metrics_known_values():
    S = torch.arange(12, 0, -1).float().repeat(12, 1)   # row q: doc d scores 12 - d (strictly descending)
    S[1, 1] = 9.5                                         # query 1: docs 0 (12) and 2 (10) beat doc 1 -> rank 3
    S[2, 2] = -1.0                                        # query 2: every other document beats doc 2 -> rank 12
    r = ranks_from_scores(S)[:3]
    assert list(r) == [1, 3, 12]
    s = summarize(r)
    assert s["Recall@1"] == 1 / 3 and s["Recall@5"] == 2 / 3 and s["Recall@10"] == 2 / 3
    assert math.isclose(s["MRR"], (1 + 1 / 3 + 1 / 12) / 3)
    assert math.isclose(s["nDCG@10"], (1 + 1 / math.log2(4)) / 3)


def test_ties_are_pessimistic():
    S = torch.zeros(4, 4)
    assert list(ranks_from_scores(S)) == [4, 4, 4, 4]


def test_bootstrap_ci_contains_mean():
    m, lo, hi = bootstrap_mean_ci(np.random.RandomState(0).rand(200))
    assert lo <= m <= hi


def test_bm25_finds_obvious_document():
    docs = ["apple banana fruit salad", "quantum physics lecture notes", "football match report"]
    bm = BM25(docs)
    assert bm.scores(["quantum physics"])[0].argmax() == 1
    assert bm.scores(["football"])[0].argmax() == 2


def test_fusion_matches_report():
    assert sum(p.numel() for p in Fusion().parameters()) == N_PARAMS_FULL == 344_833
    m = Fusion()
    q = torch.randn(5, 384)
    # identity-initialised text projection -> starts as the frozen MiniLM space
    assert torch.allclose(m.enc_q(q), torch.nn.functional.normalize(q, dim=-1), atol=1e-6)
    assert math.isclose(m.alpha().item(), 0.8, rel_tol=1e-5)


def test_document_without_image_uses_text_branch_only():
    m = Fusion()
    t, v = torch.randn(3, 384), torch.randn(3, 512)
    h = torch.tensor([False, True, False])
    d = m.enc_d(t, v, h)
    assert torch.allclose(d[0], m.enc_q(t)[0], atol=1e-6)
    assert not torch.allclose(d[1], m.enc_q(t)[1], atol=1e-3)


def test_config_overrides_and_presets():
    cfg = apply_overrides(Config(), ["epochs=3", "lr=0.01"])
    assert cfg.epochs == 3 and cfg.lr == 0.01
    assert {"laptop", "medium", "t4", "tiny"} <= set(PRESETS)
