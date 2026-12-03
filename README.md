# DocMMIR Capstone: Question-Grounded Multimodal Document Ranking

**Dhrubajyoti Mondal · DA25M562 · IIT Madras (Department of Data Science and AI)**

Given a natural-language question, rank multimodal documents (text + images) by relevance.
Dataset: **DocMMIR** (EMNLP 2025 Findings, arXiv:2505.19312).

**Method.** Frozen encoders + a small trainable fusion layer:

```
document text   -> MiniLM-L6-v2 (384-d) per chunk -> mean pool 
document images -> CLIP ViT-B/32 (512-d) per image -> mean pool -> Linear 512→384                                                     
question        -> MiniLM-L6-v2 (384-d) -> text projection (identity-initialised)
ranking         -> cosine similarity 
training        -> symmetric InfoNCE with in-batch negatives on cached frozen features
```

Only the fusion layer (~0.34M parameters) is trained. Encoder outputs are computed once and cached.

## Dataset facts used by this code

* 488,467 documents (train 450,079 / valid 19,184 / test 19,204) in three domains: Wikipedia, arXiv, slides.
* The "537" average in the paper is a **token** count per document (cl100k_base), not a segment count. Documents are lists of text blocks.
* Text and metadata are small Parquet files (~0.5 GB). **Images are one 802 GB `image.tar.gz` split into 94 parts**; the parts form a single gzip stream and cannot be extracted independently.
* The official **`DocMMIR_sample`** repo has 35,399 documents (train Parquet only) and a 19-part (~59.6 GB) image archive.
  The multimodal experiment uses it, because every image of its documents is in that archive.
* Queries start with `Q:`; the code strips it.

## Experiments

Frozen pretrained encoders — MiniLM (`all-MiniLM-L6-v2`, 384-D, text and questions) and CLIP ViT-B/32 (512-D, images) — are mean-pooled per document; a small **trainable fusion layer (344,833 parameters)** maps both into one 384-D space. Documents are ranked by cosine similarity (FAISS HNSW index; exact search is used for the reported metrics). Baselines: **BM25** and **zero-shot CLIP**. Ablations: text-only, and image-only. Metrics: Recall@10, MRR, nDCG@10. 


## Quick start on Google Colab (T4 GPU)

`Runtime → Change runtime type → T4 GPU`, then in a notebook:

```py
!git clone https://github.com/da25m562/docmmir-capstone-02 && cd docmmir-capstone && pip install -q -e .
%cd docmmir-capstone
!docmmir all --preset t4 --workdir /content/workdir --update-readme README.md
```

For the live demo, check the "Capstone_Demo_01" and "Capstone_Demo_02" notebooks in the repository. 


## Design decisions and limitations (state these in the report)

* Documents are chunked into ≤180-word pieces because MiniLM reads ≤256 word-pieces; very long slide decks are truncated.
* At most 8 images per document (evenly spaced) are embedded.
* Exact search is used for all reported numbers; Chroma's HNSW index is approximate (checked against exact search in the tests).
* Frozen CLIP ViT-B/32 zero-shot is expected to be weak on this benchmark (the paper reports near-zero for ViT-B/32).

## Results

| System | Recall@10 | MRR | nDCG@10 |
|---|---|---|---|
| Zero-shot CLIP B/32 | 0.620 | 0.522 | 0.541 | 
| BM25 | 0.863 | 0.793 | 0.808 | 
| Proposed Full Model | 0.959 | 0.894 | 0.909 | 
| Trained text-only | 0.959 | 0.894 | 0.909 | 
| Trained image-only | 0.053 | 0.028 | 0.033 | 

## Reference

*DocMMIR: A Framework for Document Multi-modal Information Retrieval*, Findings of EMNLP 2025 (arXiv:2505.19312).

