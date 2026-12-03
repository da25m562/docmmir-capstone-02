"""Evaluate baselines, the proposed model and the ablations on the held-out test pool; write results/ files."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .baselines import BM25, frozen_minilm_scores, zero_shot_clip_scores
from .config import Config
from .data import DOMS, SPLITS, load_corpus
from .features import load_features
from .metrics import bootstrap_mean_ci, ranks_from_scores, summarize
from .model import VARIANTS, load_model, model_scores

MAIN = ["Zero-shot CLIP", "BM25", "Frozen MiniLM (no training)", "Proposed Dual-Encoder + Fusion"]
ABL = ["Full model (InfoNCE)", "Text-only (no visual info)", "Image-only (no textual info)", "Full model, BCE loss"]
COLS = ["Recall@1", "Recall@5", "Recall@10", "MRR", "nDCG@10"]
MARK_START, MARK_END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def md_table(df: pd.DataFrame, index_name: str = "") -> str:
    head = [index_name] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * len(df.columns)) + "|"]
    for idx, row in df.iterrows():
        cells = [str(int(v)) if c == "n" else f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)
                 for c, v in zip(df.columns, row)]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def compute_ranks(cfg: Config, device: str = "cpu"):
    docs, _, _ = load_corpus(cfg)
    feats = load_features(cfg)
    test, fe = docs["test"], feats["test"]
    Fd = {k: v.to(device) for k, v in fe.items() if k in ("q", "t", "v", "h")}
    ranks, extra = {}, {}
    ranks["Zero-shot CLIP"] = ranks_from_scores(zero_shot_clip_scores(fe))
    bm = BM25([d["text"] for d in test])
    ranks["BM25"] = ranks_from_scores(torch.from_numpy(bm.scores([d["query"] for d in test])))
    ranks["Frozen MiniLM (no training)"] = ranks_from_scores(frozen_minilm_scores(fe))
    names = {"full": "Proposed Dual-Encoder + Fusion", "text": "Text-only (no visual info)",
             "image": "Image-only (no textual info)", "full_bce": "Full model, BCE loss"}
    for key in VARIANTS:
        m, ck = load_model(cfg, key, device)
        ranks[names[key]] = ranks_from_scores(model_scores(m, Fd).cpu())
        if key == "full":
            extra["alpha"] = float(m.alpha().item())
            extra["best_val_mrr10"] = ck["best_val_mrr10"]
            extra["frozen_val_mrr10"] = ck["frozen_val_mrr10"]
    ranks["Full model (InfoNCE)"] = ranks["Proposed Dual-Encoder + Fusion"]
    return docs, fe, ranks, extra


def build_tables(docs, fe, ranks):
    test = docs["test"]
    main = pd.DataFrame({k: summarize(ranks[k]) for k in MAIN}).T[COLS]
    abl = pd.DataFrame({k: summarize(ranks[k]) for k in ABL}).T[COLS]
    # 95% bootstrap CI of MRR and the paired difference vs BM25
    ci = {k: bootstrap_mean_ci(1.0 / ranks[k]) for k in MAIN}
    main["MRR 95% CI"] = [f"[{ci[k][1]:.3f}, {ci[k][2]:.3f}]" for k in MAIN]
    diff = bootstrap_mean_ci(1.0 / ranks[MAIN[3]] - 1.0 / ranks["BM25"])
    h = fe["h"].numpy()
    slices = {**{d: np.array([x["domain"] == d for x in test]) for d in DOMS},
              "with image": h, "no image": ~h}
    rows = []
    for name in MAIN:
        for sl, mask in slices.items():
            if mask.sum():
                s = summarize(ranks[name][mask])
                rows.append(dict(Method=name, Slice=sl, n=int(mask.sum()), **{k: s[k] for k in ("Recall@10", "MRR", "nDCG@10")}))
    per = pd.DataFrame(rows)
    return main, abl, per, diff


def render_markdown(cfg, docs, main, abl, per, diff, extra) -> str:
    test = docs["test"]
    n_img = sum(bool(d["img_keys"]) for d in test)
    counts = {s: len(docs[s]) for s in SPLITS}
    piv = per.pivot(index="Slice", columns="Method", values="Recall@10")
    piv = piv[[m for m in MAIN if m in piv.columns]].reindex([s for s in [*DOMS, "with image", "no image"] if s in piv.index])
    pivm = per.pivot(index="Slice", columns="Method", values="MRR")
    pivm = pivm[[m for m in MAIN if m in pivm.columns]].reindex(piv.index)
    nn = per.drop_duplicates("Slice").set_index("Slice")["n"].reindex(piv.index)
    piv.insert(0, "n", nn)
    pivm.insert(0, "n", nn)
    parts = [
        f"**Demo-scale evaluation** - train/valid/test documents: {counts['train']}/{counts['valid']}/{counts['test']}; "
        f"test pool = {len(test)} candidate documents ({n_img} with images), one relevant document per question. "
        f"The candidate pool is much smaller than the full 19,204-document DocMMIR test split, so these numbers are "
        f"**not comparable** to full-pool numbers. Single training seed (seed={cfg.seed}).",
        "", "#### Proposed vs baselines", md_table(main, "Method"), "",
        f"Paired bootstrap, MRR(Proposed) - MRR(BM25) = {diff[0]:+.3f} (95% CI [{diff[1]:+.3f}, {diff[2]:+.3f}]).",
        f"Learned fusion weight alpha (text share) = {extra['alpha']:.3f}. Validation MRR@10: frozen MiniLM "
        f"{extra['frozen_val_mrr10']:.3f} -> trained {extra['best_val_mrr10']:.3f}.",
        "", "#### Ablations", md_table(abl, "Configuration"), "",
        "#### Recall@10 by slice", md_table(piv, "Slice"), "",
        "#### MRR by slice", md_table(pivm, "Slice"),
    ]
    return "\n".join(parts)


def inject_into_readme(readme: Path, block: str) -> bool:
    txt = readme.read_text()
    if MARK_START not in txt or MARK_END not in txt:
        return False
    new = re.sub(re.escape(MARK_START) + r".*?" + re.escape(MARK_END),
                 lambda _: f"{MARK_START}\n{block}\n{MARK_END}", txt, flags=re.S)
    readme.write_text(new)
    return True


def run(cfg: Config, device: str = "cpu", update_readme: str | None = None, log=print) -> dict:
    docs, fe, ranks, extra = compute_ranks(cfg, device)
    main, abl, per, diff = build_tables(docs, fe, ranks)
    out = cfg.path("results")
    out.mkdir(parents=True, exist_ok=True)
    main.to_csv(out / "metrics_main.csv")
    abl.to_csv(out / "metrics_ablation.csv")
    per.to_csv(out / "metrics_by_slice.csv", index=False)
    np.savez_compressed(out / "ranks.npz", **{re.sub(r"\W+", "_", k): v for k, v in ranks.items()})
    md = render_markdown(cfg, docs, main, abl, per, diff, extra)
    (out / "RESULTS.md").write_text("# Results\n\n" + md + "\n")
    (out / "metrics.json").write_text(json.dumps(dict(
        main=main.drop(columns=["MRR 95% CI"]).to_dict("index"), ablation=abl.to_dict("index"),
        paired_mrr_diff_vs_bm25=dict(mean=diff[0], lo=diff[1], hi=diff[2]), **extra), indent=2))
    log("\n" + md)
    log(f"\nresults written to {out}/")
    if update_readme:
        ok = inject_into_readme(Path(update_readme), md)
        log(f"README updated: {update_readme}" if ok else f"[warn] result markers not found in {update_readme}")
    return dict(main=main, ablation=abl, by_slice=per)
