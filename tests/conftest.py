"""Synthetic DocMMIR-shaped dataset + network stubs so the whole pipeline runs offline in CI."""
import io
import random
import tarfile

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

VOC = [f"w{i}" for i in range(400)]


@pytest.fixture()
def fake_hf(tmp_path, monkeypatch):
    rng = random.Random(0)
    root = tmp_path / "hf"
    root.mkdir()
    files, members = {}, []
    for split, n in [("train", 600), ("valid", 120), ("test", 200)]:
        for dom, frac in [("wiki", 0.5), ("arxiv", 0.25), ("slide", 0.25)]:
            rows = {k: [] for k in ["id", "title", "class", "query", "texts", "images", "num_images", "domain"]}
            for j in range(int(n * frac)):
                did = f"{dom}{split}{j}"
                topic = rng.sample(VOC, 8)
                texts = [" ".join(rng.choices(VOC, k=20) + topic) for _ in range(rng.randint(1, 15))]
                nimg = rng.choice([0, 1, 3]) if dom != "arxiv" else 1
                imgs = [f"image/{dom}/{did}_{k}" for k in range(nimg)]
                for p in imgs:   # archive members: './' prefix and no extension, like the real archive's quirks
                    im = Image.new("RGB", (rng.randint(16, 80), 40), (rng.randint(0, 255), rng.randint(0, 255), 100))
                    b = io.BytesIO()
                    im.save(b, "PNG")
                    members.append(("./" + p, b.getvalue()))
                rows["id"].append(did); rows["title"].append(f"title {did}"); rows["class"].append("c")
                rows["query"].append("Q: " + " ".join(topic[:5]) + " Q: a second query that must be ignored")
                rows["texts"].append(texts); rows["images"].append(imgs)
                rows["num_images"].append(nimg); rows["domain"].append(dom)
            p = root / f"{dom}_{split}.parquet"
            pq.write_table(pa.table(rows), p, row_group_size=40)
            files[f"{split}/{dom}/{dom}_{split}.parquet"] = str(p)
    rng.shuffle(members)
    with tarfile.open(root / "part00.tar.gz", "w:gz") as tar:
        d = tarfile.TarInfo("./image")
        d.type = tarfile.DIRTYPE
        tar.addfile(d)
        j = tarfile.TarInfo("./image/readme.txt")
        j.size = 5
        tar.addfile(j, io.BytesIO(b"hello"))
        for name, data in members[:400]:
            t = tarfile.TarInfo(name)
            t.size = len(data)
            tar.addfile(t, io.BytesIO(data))

    from docmmir import data

    class FakeApi:
        def list_repo_files(self, repo, repo_type=None):
            return list(files) + ["archives/image.tar.gz.part00"]

    class Resp:
        def __init__(self):
            self.raw = open(root / "part00.tar.gz", "rb")
        def __enter__(self): return self
        def __exit__(self, *a): self.raw.close()
        def raise_for_status(self): pass

    monkeypatch.setattr(data, "HfApi", FakeApi)
    monkeypatch.setattr(data, "hf_hub_download", lambda repo, fn, repo_type=None: files[fn])
    monkeypatch.setattr(data, "hf_hub_url", lambda repo, fn, repo_type=None: "http://fake/" + fn)
    monkeypatch.setattr(data.requests, "get", lambda url, **kw: Resp())
    monkeypatch.setenv("DOCMMIR_FAKE_ENCODERS", "1")
    return tmp_path
