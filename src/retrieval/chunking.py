"""Chunking untuk index retrieval.

`fixed`: potongan token tetap (B2/B3; default 256 token, overlap 32) di atas teks
dokumen utuh (gabungan passage berurutan). Setiap chunk dipetakan ke passage_id
induk dengan tumpang-tindih karakter terbesar, supaya sitasi dan qrels (yang
memakai passage_id) tetap bisa dinilai.

`passage`: satu chunk = satu passage_v1 (paragraph-aware, varian A1).
"""
from __future__ import annotations

import pandas as pd

from src.eval.data import passage_meta
from paths import PASSAGES

SEP = "\n\n"


def load_passages() -> pd.DataFrame:
    p = pd.read_csv(PASSAGES, usecols=["passage_id", "doc_id", "passage_no", "text", "retrieval_eligible"],
                    dtype={"passage_id": str, "doc_id": str, "text": str}, low_memory=False)
    p = p[p["retrieval_eligible"].astype(str).str.lower() == "true"].copy()
    p["passage_no"] = p["passage_no"].astype(int)
    p["text"] = p["text"].fillna("").map(lambda s: " ".join(s.split()))
    pm = passage_meta()
    p["release_day"] = p["passage_id"].map(pm["release_day"])
    p["source"] = p["passage_id"].map(pm["source"])
    return p.sort_values(["doc_id", "passage_no"])


def passage_chunks(p: pd.DataFrame) -> pd.DataFrame:
    out = p[["passage_id", "doc_id", "release_day", "source", "text"]].copy()
    out.insert(0, "chunk_id", out["passage_id"])
    return out.reset_index(drop=True)


def fixed_chunks(p: pd.DataFrame, offsets_fn, size: int = 256, overlap: int = 32) -> pd.DataFrame:
    """offsets_fn(text) -> list (start_char, end_char) per token (tokenizer embedding)."""
    assert 0 <= overlap < size
    rows = []
    for doc_id, g in p.groupby("doc_id", sort=False):
        spans, parts, pos = [], [], 0
        for r in g.itertuples(index=False):
            spans.append((pos, pos + len(r.text), r.passage_id))
            parts.append(r.text)
            pos += len(r.text) + len(SEP)
        text = SEP.join(parts)
        offs = [o for o in offsets_fn(text) if o[1] > o[0]]
        if not offs:
            continue
        step, i, n = size - overlap, 0, 0
        while i < len(offs):
            win = offs[i:i + size]
            a, b = win[0][0], win[-1][1]
            best = max(spans, key=lambda s: min(b, s[1]) - max(a, s[0]))
            first = g.iloc[0]
            rows.append({"chunk_id": f"{doc_id}_c{n:03d}", "passage_id": best[2], "doc_id": doc_id,
                         "release_day": first.release_day, "source": first.source,
                         "text": text[a:b], "char_start": a, "char_end": b})
            n += 1
            if i + size >= len(offs):
                break
            i += step
    return pd.DataFrame(rows)


def hf_offsets_fn(model_name: str):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)

    def fn(text):
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
        return enc["offset_mapping"]
    return fn
