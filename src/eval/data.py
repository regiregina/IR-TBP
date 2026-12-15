"""Pemuat data untuk harness.

Pemisahan keras:
- `load_visible`  -> satu-satunya input untuk sistem (claim_id, claim_text, as_of).
- `load_gold`, `load_qrels` -> hanya dipakai metrics.py, tidak pernah dikirim ke sistem.
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "phase_2_benchmark_construction"))
from paths import PASSAGES, REGISTER  # noqa: E402
from schema import HIDDEN_FIELDS, VISIBLE_FIELDS  # noqa: E402

BENCH = Path(os.environ.get("BI_BENCH_DIR", ROOT / "phase_2_benchmark_construction" / "benchmark_v1"))
SPLITS = ("dev", "test")


def _iso_day(s: pd.Series) -> pd.Series:
    """BI: 2024-05-08, Wikipedia: 2024-05-08T03:11:22Z -> 2024-05-08 (string)."""
    d = pd.to_datetime(s, utc=True, format="ISO8601", errors="coerce")
    return d.dt.tz_localize(None).dt.strftime("%Y-%m-%d")


def load_visible(split: str) -> pd.DataFrame:
    assert split in SPLITS, split
    df = pd.read_csv(BENCH / f"claims_{split}_visible.csv", dtype=str)
    leaked = [c for c in df.columns if c in HIDDEN_FIELDS]
    assert not leaked, f"kolom tersembunyi bocor ke input sistem: {leaked}"
    df = df[list(VISIBLE_FIELDS)].copy()
    df["as_of"] = _iso_day(df["as_of"])          # aman bila Excel mengubah format tanggal
    assert df["as_of"].notna().all(), "ada as_of yang tidak bisa di-parse"
    return df


def load_gold(split: str) -> pd.DataFrame:
    assert split in SPLITS, split
    g = pd.read_json(BENCH / f"claims_{split}_final.jsonl", lines=True, dtype={"as_of": str})
    g["as_of"] = _iso_day(g["as_of"])
    return g.set_index("claim_id")


def load_qrels() -> pd.DataFrame:
    q = pd.read_csv(BENCH / "qrels.csv", dtype={"claim_id": str, "passage_id": str, "doc_id": str})
    q["relevance"] = q["relevance"].astype(int)
    return q


@lru_cache(maxsize=1)
def passage_meta() -> pd.DataFrame:
    """passage_id -> doc_id, source, release_date (YYYY-MM-DD), page_key (untuk Wikipedia)."""
    p = pd.read_csv(PASSAGES, usecols=["passage_id", "doc_id", "source"], dtype=str, low_memory=False)
    r = pd.read_csv(REGISTER, usecols=["doc_id", "release_date", "wiki_title"], dtype=str, low_memory=False)
    r["release_day"] = _iso_day(r["release_date"])
    r["release_ts"] = pd.to_datetime(r["release_date"], utc=True, format="ISO8601", errors="coerce")
    m = p.merge(r[["doc_id", "release_day", "release_ts", "wiki_title"]], on="doc_id", how="left")
    missing = m["release_day"].isna().sum()
    assert missing == 0, f"{missing} passage tanpa release_date di register"
    return m.set_index("passage_id")


@lru_cache(maxsize=1)
def wiki_latest_index() -> pd.DataFrame:
    """Per halaman Wikipedia: daftar (release_ts, doc_id) terurut, untuk cek revisi terbaru <= as_of."""
    r = pd.read_csv(REGISTER, usecols=["doc_id", "source", "release_date", "wiki_title"], dtype=str, low_memory=False)
    w = r[r["source"].str.contains("wiki", na=False)].copy()
    w["release_ts"] = pd.to_datetime(w["release_date"], utc=True, format="ISO8601")
    w["release_day"] = w["release_ts"].dt.tz_localize(None).dt.strftime("%Y-%m-%d")
    return w.sort_values("release_ts")


def latest_wiki_doc(page: str, as_of: str):
    """doc_id revisi terbaru halaman `page` yang terbit <= as_of (hari as_of dihitung)."""
    w = wiki_latest_index()
    c = w[(w["wiki_title"] == page) & (w["release_day"] <= as_of)]
    return None if c.empty else c.iloc[-1]["doc_id"]
