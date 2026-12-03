"""`docmmir` command-line interface.

  docmmir prefetch                   download the pretrained encoders (do this once, while online)
  docmmir prepare  [--preset P]      stream images + build the demo corpus      -> workdir/corpus.jsonl.gz, ...
  docmmir features                   cache frozen-encoder features              -> workdir/features.pt
  docmmir train                      train the fusion layer (+ ablation variants) -> workdir/models/
  docmmir evaluate                   baselines + proposed + ablations           -> workdir/results/
  docmmir demo                       interactive command-line live demo
  docmmir search "question"          one-shot search
  docmmir all                        prepare -> features -> train -> evaluate
  docmmir status                     which artifacts exist
"""
from __future__ import annotations

import argparse
import sys
import time

from . import __version__
from .config import PRESETS, resolve_config, save_config
from .encoders import Encoders
from .utils import pick_device, set_seed

ARTIFACTS = {
    "prepare": ["corpus.jsonl.gz", "images.npz", "thumbs.pkl"],
    "features": ["features.pt"],
    "train": ["models/full.pt", "models/text.pt", "models/image.pt", "models/full_bce.pt"],
    "evaluate": ["results/RESULTS.md"],
}


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--workdir", default=None, help="where artifacts live (default: ./workdir or $DOCMMIR_WORKDIR)")
    p.add_argument("--preset", choices=sorted(PRESETS), default=None,
                   help="corpus-size preset, used by `prepare` (laptop | medium (default) | t4 | tiny)")
    p.add_argument("--set", dest="sets", action="append", metavar="KEY=VALUE",
                   help="override a config value, e.g. --set epochs=10 --set max_images=2000")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="docmmir", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"docmmir {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prefetch", "prepare", "features", "train", "status"):
        _common(sub.add_parser(name))
    p = sub.add_parser("evaluate")
    _common(p)
    p.add_argument("--update-readme", metavar="README.md", default=None,
                   help="replace the block between the RESULTS markers in this README with the new tables")
    p = sub.add_parser("demo")
    _common(p)
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--montage", action="store_true", help="save image thumbnails of the results to workdir/last_results.png")
    p.add_argument("--no-color", action="store_true")
    p = sub.add_parser("search")
    _common(p)
    p.add_argument("question")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--no-bm25", action="store_true")
    p = sub.add_parser("all", help="prepare -> features -> train -> evaluate (skips stages whose outputs exist)")
    _common(p)
    p.add_argument("--force", action="store_true", help="re-run every stage")
    p.add_argument("--update-readme", metavar="README.md", default=None)
    return ap


def _exists(cfg, stage) -> bool:
    return all(cfg.path(a).exists() for a in ARTIFACTS[stage])


def _train(cfg, device) -> None:
    from .features import load_features
    from .model import N_PARAMS_FULL, VARIANTS, Fusion, save_model, train_variant
    n = sum(p.numel() for p in Fusion().parameters())
    assert n == N_PARAMS_FULL, n
    print(f"trainable parameters (full model): {n:,}")
    feats = load_features(cfg)
    for name, (mode, loss) in VARIANTS.items():
        t0 = time.time()
        print(f"training '{name}' (mode={mode}, loss={loss}) on {len(feats['train']['q'])} documents ...")
        m, info = train_variant(cfg, feats, device, mode, loss)
        save_model(cfg, name, m, info)
        print(f"  done in {time.time() - t0:.0f}s")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cfg = resolve_config(args.workdir, args.preset, args.sets, args.device)
    device = pick_device(cfg.device)
    set_seed(cfg.seed)
    cmd = args.cmd
    if cmd != "status":
        print(f"[docmmir] workdir={cfg.workdir} device={device}")

    if cmd == "status":
        for stage, arts in ARTIFACTS.items():
            print(f"{stage:9s} {'done' if _exists(cfg, stage) else 'missing'}  ({', '.join(arts[:2])}...)")
        return 0
    if cmd == "prefetch":
        enc = Encoders(device, cfg.encode_batch)
        _ = enc.minilm, enc.clip, enc.clip_tok
        print("encoders cached")
        return 0

    def do_prepare():
        from .data import prepare
        prepare(cfg, Encoders(device, cfg.encode_batch))

    def do_features():
        from .features import run
        run(cfg, Encoders(device, cfg.encode_batch))

    def do_eval():
        from .evaluate import run
        run(cfg, device, getattr(args, "update_readme", None))

    if cmd == "prepare":
        do_prepare()
    elif cmd == "features":
        do_features()
    elif cmd == "train":
        _train(cfg, device)
    elif cmd == "evaluate":
        do_eval()
    elif cmd == "all":
        force = args.force
        if force or not _exists(cfg, "prepare"):
            do_prepare()
        else:
            print("[skip] prepare (outputs exist; use --force)")
        if force or not _exists(cfg, "features"):
            do_features()
        else:
            print("[skip] features")
        if force or not _exists(cfg, "train"):
            _train(cfg, device)
        else:
            print("[skip] train")
        do_eval()
    elif cmd == "demo":
        from .demo import repl
        repl(cfg, device, k=args.k, montage=args.montage, color=False if args.no_color else None)
    elif cmd == "search":
        from .demo import show
        from .retrieval import Retriever
        R = Retriever(cfg, device)
        show(R, args.question, args.k, not args.no_bm25)
    return 0


if __name__ == "__main__":
    sys.exit(main())
