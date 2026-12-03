"""DocMMIR access: parquet metadata, streamed image archive, corpus selection and on-disk corpus format.

Why the corpus is a subset: the full image collection is ~802 GB (94 archive parts). The archive is one gzip
stream cut into parts, so we read the *first* part only, embed images on the fly (nothing is stored but a small
thumbnail) and stop after `max_images` images or `max_stream_sec` seconds.
"""
from __future__ import annotations

import gzip
import io
import json
import pickle
import random
import tarfile
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
from PIL import Image
from tqdm.auto import tqdm

from .config import Config, save_config
from .utils import SCHEMES, clean_query, full_text, norm_key

Image.MAX_IMAGE_PIXELS = None
SPLITS = ("train", "valid", "test")
DOMS = ("wiki", "arxiv", "slide")


def parquet_name(split: str, dom: str) -> str:
    return f"{split}/{dom}/{dom}_{split}.parquet"


# ----------------------------------------------------------------------------- image streaming
def stream_images(cfg: Config, enc, url: str, log=print):
    """Stream the first archive part; return (key -> L2-normalised fp16 CLIP embedding, key -> JPEG thumbnail, info)."""
    store, thumbs, names_seen = {}, {}, []
    pend_img, pend_key = [], []
    stats = {"members": 0, "undecodable": 0}
    t0 = time.time()

    def flush():
        if not pend_img:
            return
        e = enc.embed_images(pend_img)
        for k, v in zip(pend_key, e):
            store[k] = v.astype(np.float16)
        pend_img.clear()
        pend_key.clear()

    pbar = tqdm(total=cfg.max_images, desc="streaming images")
    try:
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            r.raw.decode_content = False
            with tarfile.open(fileobj=r.raw, mode="r|gz") as tar:
                for m in tar:
                    if not m.isfile():
                        continue
                    stats["members"] += 1
                    if len(names_seen) < 8:
                        names_seen.append(m.name)
                    key = norm_key(m.name)
                    if key in store or key in pend_key:
                        continue
                    data = tar.extractfile(m).read()
                    try:
                        img = Image.open(io.BytesIO(data))
                        if img.format == "JPEG":
                            img.draft("RGB", (512, 512))
                        img = img.convert("RGB")
                        if img.width < 8 or img.height < 8:
                            raise ValueError("tiny")
                    except Exception:
                        stats["undecodable"] += 1
                        continue
                    th = img.copy()
                    th.thumbnail((200, 200))
                    buf = io.BytesIO()
                    th.save(buf, "JPEG", quality=70)
                    thumbs[key] = buf.getvalue()
                    img.thumbnail((448, 448))
                    pend_img.append(img)
                    pend_key.append(key)
                    pbar.update(1)
                    if len(pend_img) >= 64:
                        flush()
                    if len(store) + len(pend_img) >= cfg.max_images or time.time() - t0 > cfg.max_stream_sec:
                        break
    except Exception as e:  # network hiccup: keep what we have
        log(f"[warn] stream stopped early: {e!r} - continuing with what was read")
    flush()
    pbar.close()
    info = dict(images=len(store), seconds=round(time.time() - t0, 1), member_examples=names_seen, **stats)
    return store, thumbs, info


# ----------------------------------------------------------------------------- metadata scan + matching
def scan_matches(local: dict, img_keys, log=print):
    """Match parquet image paths to streamed images, trying 3 path schemes; return the best one."""
    store_by_scheme = {s: {} for s in SCHEMES}
    for k in img_keys:
        for s, fn in SCHEMES.items():
            store_by_scheme[s][fn(k)] = k
    ids_all, hits, sample_paths = {}, {s: {} for s in SCHEMES}, []
    for (sp, dm), path in tqdm(local.items(), desc="scanning metadata"):
        t = pq.read_table(path, columns=["id", "images"])
        ids_all[(sp, dm)] = t.column("id").to_pylist()
        for i, imgs in enumerate(t.column("images").to_pylist()):
            if not imgs:
                continue
            if len(sample_paths) < 5 and i % 997 == 0:
                sample_paths.append(imgs[0])
            if not store_by_scheme["full"]:
                continue
            ks = [norm_key(p) for p in imgs]
            for sch, fn in SCHEMES.items():
                st = store_by_scheme[sch]
                found = [st[fn(k)] for k in ks if fn(k) in st]
                if found:
                    hits[sch].setdefault((sp, dm), {})[i] = list(dict.fromkeys(found))
        del t
    tot = {s: sum(len(v) for v in hits[s].values()) for s in SCHEMES}
    best = max(SCHEMES, key=lambda s: (tot[s], -list(SCHEMES).index(s)))
    used = best if tot[best] else None
    matched = hits[best] if used else {}
    info = dict(path_scheme_hits=tot, path_scheme_used=used, parquet_path_examples=sample_paths)
    log(f"documents matched per path scheme: {tot} -> using: {used or 'none (text-only corpus)'}")
    if used is None:
        log("[warn] no parquet image path matched a streamed image: continuing text-only (image branch inactive)")
    if used == "basename":
        log("[warn] only basename matching worked; a few images may be attributed to the wrong document")
    return ids_all, matched, info


# ----------------------------------------------------------------------------- corpus selection
def select_documents(cfg: Config, ids_all: dict, matched: dict, log=print):
    rng = random.Random(cfg.seed)
    n_per = {"train": cfg.n_train, "valid": cfg.n_val, "test": cfg.n_test}
    m_by = {s: [(dm, i, ks) for (sp, dm), d in matched.items() if sp == s for i, ks in d.items()] for s in SPLITS}
    moved = []
    need = cfg.min_test_img_docs - len(m_by["test"])
    if need > 0 and len(m_by["train"]) >= 2:
        k = min(need, len(m_by["train"]) // 2)
        moved = rng.sample(m_by["train"], k)
        mv = {(dm, i) for dm, i, _ in moved}
        m_by["train"] = [x for x in m_by["train"] if (x[0], x[1]) not in mv]
        log(f"only {len(m_by['test'])} official test docs have images -> held out {k} matched train docs "
            f"into the test pool (they are excluded from training)")
    sel = []
    for lab in SPLITS:
        sel += [dict(label=lab, src=lab, dom=dm, idx=i, keys=ks) for dm, i, ks in m_by[lab]]
    sel += [dict(label="test", src="train", dom=dm, idx=i, keys=ks) for dm, i, ks in moved]
    for lab in SPLITS:
        for dm in DOMS:
            taken = {e["idx"] for e in sel if e["src"] == lab and e["dom"] == dm}
            quota = round(cfg.domain_mix[dm] * n_per[lab])
            cands = [i for i in range(len(ids_all[(lab, dm)])) if i not in taken]
            for i in rng.sample(cands, min(quota, len(cands))):
                sel.append(dict(label=lab, src=lab, dom=dm, idx=i, keys=[]))
    return sel, len(moved)


def load_rows(path, wanted) -> dict:
    """Read only the wanted ids from a parquet file, one row group at a time (bounded memory)."""
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    cols = [c for c in ("id", "title", "query", "texts", "images") if c in names]
    vs = pa.array(list(wanted), type=pf.schema_arrow.field("id").type)
    out = {}
    for rg in range(pf.num_row_groups):
        idc = pf.read_row_group(rg, columns=["id"]).column("id")
        mask = pc.is_in(idc, value_set=vs)
        if not bool(pc.any(mask).as_py()):
            continue
        for row in pf.read_row_group(rg, columns=cols).filter(mask).to_pylist():
            out[row["id"]] = row
        if len(out) >= len(wanted):
            break
    return out


def load_documents(local: dict, ids_all: dict, sel: list, rng: random.Random) -> dict:
    docs = {s: [] for s in SPLITS}
    groups = {}
    for e in sel:
        groups.setdefault((e["src"], e["dom"]), []).append(e)
    for (src, dm), es in tqdm(groups.items(), desc="loading documents"):
        want = {ids_all[(src, dm)][e["idx"]]: e for e in es}
        for rid, row in load_rows(local[(src, dm)], want).items():
            e = want[rid]
            q = clean_query(row.get("query"))
            if not q:
                continue
            docs[e["label"]].append(dict(
                uid=f"{dm}:{rid}", split=e["label"], domain=dm, title=str(row.get("title") or ""), query=q,
                text=full_text(row.get("texts")), img_keys=e["keys"], n_images_total=len(row.get("images") or [])))
    for s in SPLITS:
        rng.shuffle(docs[s])
    return docs


# ----------------------------------------------------------------------------- on-disk corpus
def save_corpus(cfg: Config, docs: dict, img_emb: dict, thumbs: dict, report: dict) -> None:
    save_config(cfg)
    used = {k for s in SPLITS for d in docs[s] for k in d["img_keys"]}
    with gzip.open(cfg.path("corpus.jsonl.gz"), "wt", encoding="utf-8") as f:
        for s in SPLITS:
            for d in docs[s]:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
    keys = sorted(used)
    emb = np.stack([img_emb[k] for k in keys]).astype(np.float16) if keys else np.zeros((0, 512), np.float16)
    np.savez_compressed(cfg.path("images.npz"), keys=np.array(keys, dtype=str), emb=emb)
    with open(cfg.path("thumbs.pkl"), "wb") as f:
        pickle.dump({k: thumbs[k] for k in keys if k in thumbs}, f)
    cfg.path("prepare_report.json").write_text(json.dumps(report, indent=2))


def load_corpus(cfg: Config):
    """-> (docs by split, key->embedding dict, key->thumbnail-bytes dict)."""
    docs = {s: [] for s in SPLITS}
    p = cfg.path("corpus.jsonl.gz")
    if not p.exists():
        raise SystemExit(f"{p} not found - run `docmmir prepare` first")
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            docs[d["split"]].append(d)
    z = np.load(cfg.path("images.npz"))
    img_emb = {str(k): e for k, e in zip(z["keys"], z["emb"])}
    with open(cfg.path("thumbs.pkl"), "rb") as f:
        thumbs = pickle.load(f)
    return docs, img_emb, thumbs


# ----------------------------------------------------------------------------- orchestration
def prepare(cfg: Config, enc, log=print) -> dict:
    api = HfApi()
    repo_files = api.list_repo_files(cfg.repo, repo_type="dataset")
    if cfg.archive_part not in repo_files:
        raise SystemExit(f"archive part {cfg.archive_part!r} not found in {cfg.repo}; archive-like files: "
                         f"{[f for f in repo_files if 'archive' in f][:5]}")
    missing = [parquet_name(s, d) for s in SPLITS for d in DOMS if parquet_name(s, d) not in repo_files]
    if missing:
        raise SystemExit(f"parquet files not found: {missing}; parquet-like files: "
                         f"{[f for f in repo_files if f.endswith('.parquet')][:12]}")
    log("[1/4] streaming images from the first archive part ...")
    img_emb, thumbs, sinfo = stream_images(cfg, enc, hf_hub_url(cfg.repo, cfg.archive_part, repo_type="dataset"), log)
    log(f"      {sinfo['images']} images embedded in {sinfo['seconds']}s; members read {sinfo['members']}, "
        f"undecodable {sinfo['undecodable']}; examples: {sinfo['member_examples'][:3]}")
    log("[2/4] downloading parquet metadata ...")
    local = {(s, d): hf_hub_download(cfg.repo, parquet_name(s, d), repo_type="dataset") for s in SPLITS for d in DOMS}
    log("[3/4] matching image paths and selecting documents ...")
    ids_all, matched, minfo = scan_matches(local, img_emb.keys(), log)
    rng = random.Random(cfg.seed)
    sel, n_moved = select_documents(cfg, ids_all, matched, log)
    log("[4/4] loading selected documents ...")
    docs = load_documents(local, ids_all, sel, rng)
    counts = {s: {d: sum(x["domain"] == d for x in docs[s]) for d in DOMS} for s in SPLITS}
    with_img = {s: {d: sum(x["domain"] == d and bool(x["img_keys"]) for x in docs[s]) for d in DOMS} for s in SPLITS}
    report = dict(stream=sinfo, matching=minfo, held_out_train_docs_moved_to_test=n_moved,
                  docs=counts, docs_with_image=with_img)
    save_corpus(cfg, docs, img_emb, thumbs, report)
    log(f"saved corpus to {cfg.path()}  | docs: {counts} | with images: {with_img}")
    return report
