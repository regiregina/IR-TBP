"""Index dense (bge-m3) dan pencarian.

Bangun index SEKALI di Colab (GPU), simpan ke Drive:

    python -m src.retrieval.dense build --chunking fixed --size 256 --overlap 32 \
        --model BAAI/bge-m3 --out /content/drive/MyDrive/IR-TBP-index/fixed256_bge-m3

Isi folder index: chunks.jsonl, embeddings.npy (float16, ternormalisasi), index_manifest.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import manifest as mf
from paths import MANIFEST as CORPUS_MANIFEST

from .chunking import fixed_chunks, hf_offsets_fn, load_passages, passage_chunks

_ENC = {}


def get_encoder(model_name: str):
    if model_name not in _ENC:
        from sentence_transformers import SentenceTransformer
        _ENC[model_name] = SentenceTransformer(model_name)
    return _ENC[model_name]


def encode(model_name, texts, batch_size=64, max_len=512):
    m = get_encoder(model_name)
    m.max_seq_length = max_len
    e = m.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                 convert_to_numpy=True, show_progress_bar=len(texts) > 100)
    return e.astype(np.float32)


def build(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    p = load_passages()
    if args.chunking == "fixed":
        chunks = fixed_chunks(p, hf_offsets_fn(args.model), args.size, args.overlap)
    else:
        chunks = passage_chunks(p)
    print(f"[index] {len(p)} passage -> {len(chunks)} chunk ({args.chunking})")
    t0 = time.time()
    emb = encode(args.model, chunks["text"].tolist(), args.batch_size, max_len=max(args.size + 16, 512))
    np.save(out / "embeddings.npy", emb.astype(np.float16))
    chunks.to_json(out / "chunks.jsonl", orient="records", lines=True, force_ascii=False)
    meta = {"chunking": args.chunking, "size": args.size, "overlap": args.overlap,
            "model": args.model, "n_chunks": len(chunks), "dim": int(emb.shape[1]),
            "encode_seconds": round(time.time() - t0, 1), "built_at": mf.now(),
            "corpus_manifest_sha256": mf.sha256_file(CORPUS_MANIFEST) if Path(CORPUS_MANIFEST).exists() else "",
            "embeddings_sha256": mf.sha256_file(out / "embeddings.npy"),
            "chunks_sha256": mf.sha256_file(out / "chunks.jsonl")}
    mf.write(out / "index_manifest.json", meta)
    print(json.dumps(meta, indent=2))


class DenseIndex:
    def __init__(self, index_dir, model_name=None):
        d = Path(index_dir)
        self.meta = json.loads((d / "index_manifest.json").read_text(encoding="utf-8"))
        self.model = model_name or self.meta["model"]
        assert self.model == self.meta["model"], "model query harus sama dengan model index"
        self.chunks = pd.read_json(d / "chunks.jsonl", lines=True, dtype={"chunk_id": str, "passage_id": str,
                                                                          "doc_id": str, "release_day": str})
        self.emb = np.load(d / "embeddings.npy").astype(np.float32)
        self.release = self.chunks["release_day"].to_numpy()

    def info(self):
        return {"index_model": self.meta["model"], "index_chunking": self.meta["chunking"],
                "index_size": self.meta.get("size"), "index_overlap": self.meta.get("overlap"),
                "index_embeddings_sha256": self.meta["embeddings_sha256"]}

    def search(self, query: str, k: int = 10, date_to: str | None = None, qvec=None):
        """Kembalikan DataFrame chunk teratas (+ kolom score). date_to: filter release_day <= date_to."""
        q = qvec if qvec is not None else encode(self.model, [query])[0]
        scores = self.emb @ q
        if date_to is not None:
            scores = np.where(self.release <= date_to, scores, -np.inf)
        top = np.argsort(-scores)[:k]
        top = top[np.isfinite(scores[top])]
        res = self.chunks.iloc[top].copy()
        res["score"] = scores[top]
        return res


def unique_passages(chunk_df) -> list:
    """Urutan passage_id unik dari ranking chunk (untuk Recall@k terhadap qrels)."""
    seen, out = set(), []
    for pid in chunk_df["passage_id"]:
        if pid not in seen:
            seen.add(pid)
            out.append(pid)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--chunking", choices=["fixed", "passage"], default="fixed")
    b.add_argument("--size", type=int, default=256)
    b.add_argument("--overlap", type=int, default=32)
    b.add_argument("--model", default="BAAI/bge-m3")
    b.add_argument("--batch-size", type=int, default=64)
    b.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a)


if __name__ == "__main__":
    main()
