"""End-to-end: prepare -> features -> train -> evaluate -> search/demo on a synthetic dataset (stub encoders)."""
import json

import numpy as np

from docmmir import cli
from docmmir.demo import repl
from docmmir.retrieval import Retriever
from docmmir.config import resolve_config


def test_full_pipeline(fake_hf, capsys, monkeypatch):
    wd = fake_hf / "wd"
    common = ["--workdir", str(wd), "--device", "cpu"]
    readme = fake_hf / "README.md"
    readme.write_text("# x\n<!-- RESULTS:START -->\nold\n<!-- RESULTS:END -->\nrest\n")

    assert cli.main(["prepare", "--preset", "tiny", *common]) == 0
    rep = json.loads((wd / "prepare_report.json").read_text())
    assert rep["matching"]["path_scheme_used"] == "full"           # './' prefixes and missing suffixes handled
    assert sum(rep["docs_with_image"]["test"].values()) >= 10       # the test pool exercises the image branch
    assert (wd / "corpus.jsonl.gz").exists() and (wd / "thumbs.pkl").exists()

    assert cli.main(["features", *common]) == 0       # config is picked up from workdir/config.json
    assert cli.main(["train", *common]) == 0
    for n in ("full", "text", "image", "full_bce"):
        assert (wd / "models" / f"{n}.pt").exists()

    assert cli.main(["evaluate", "--update-readme", str(readme), *common]) == 0
    res = wd / "results"
    for f in ("RESULTS.md", "metrics_main.csv", "metrics_ablation.csv", "metrics_by_slice.csv", "metrics.json", "ranks.npz"):
        assert (res / f).exists(), f
    m = json.loads((res / "metrics.json").read_text())
    assert set(m["main"]) == {"Zero-shot CLIP", "BM25", "Frozen MiniLM (no training)", "Proposed Dual-Encoder + Fusion"}
    assert 0 <= m["main"]["BM25"]["MRR"] <= 1
    # lexical synthetic data: BM25 and the dense model should both solve most queries; CLIP-on-hashes is a sanity floor
    assert m["main"]["BM25"]["Recall@10"] > 0.9
    assert m["main"]["Proposed Dual-Encoder + Fusion"]["Recall@10"] > 0.9
    txt = readme.read_text()
    assert "Proposed vs baselines" in txt and "old" not in txt and txt.endswith("rest\n")
    z = np.load(res / "ranks.npz")
    assert all(z[k].min() >= 1 for k in z.files)

    # search + interactive demo
    cfg = resolve_config(str(wd), None, None, "cpu")
    R = Retriever(cfg, "cpu")
    top = R.search(R.docs[0]["query"], 3)
    assert len(top) == 3 and top[0][0] == 0
    assert R.search_bm25(R.docs[0]["query"], 1)[0][0] == 0
    assert cli.main(["search", R.docs[1]["query"], *common]) == 0

    inputs = iter([":help", ":examples", ":random", ":random arxiv", ":random img", ":k 2", ":bm25 off",
                   R.docs[2]["query"], ":nonsense", ":quit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
    capsys.readouterr()
    repl(cfg, "cpu", k=3, montage=True, color=False)
    out = capsys.readouterr().out
    assert "ground truth" in out and "Proposed" in out and "BM25" in out
    assert (wd / "last_results.png").exists()

    capsys.readouterr()
    assert cli.main(["status", *common]) == 0
    assert capsys.readouterr().out.count("done") == 4


def test_all_command_skips_finished_stages(fake_hf, capsys):
    wd = fake_hf / "wd2"
    args = ["all", "--preset", "tiny", "--workdir", str(wd), "--device", "cpu", "--set", "epochs=2"]
    assert cli.main(args) == 0
    capsys.readouterr()
    assert cli.main(args) == 0                      # second run: every expensive stage is skipped
    out = capsys.readouterr().out
    assert "[skip] prepare" in out and "[skip] features" in out and "[skip] train" in out
    assert json.loads((wd / "config.json").read_text())["epochs"] == 2


def test_missing_artifacts_give_clear_errors(tmp_path):
    import pytest
    with pytest.raises(SystemExit) as e:
        cli.main(["train", "--workdir", str(tmp_path / "nothing"), "--device", "cpu"])
    assert "features" in str(e.value)
