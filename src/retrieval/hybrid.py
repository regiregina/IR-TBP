"""Retriever B3: BM25 + dense + Reciprocal Rank Fusion + cross-encoder reranker + filter tanggal.

Filter metadata (dari korpus, bukan label):
- release_day <= as_of
- Wikipedia: hanya revisi terbaru <= as_of untuk setiap halaman
Filter diterapkan SEBELUM ranking, jadi dokumen masa depan tidak pernah sampai ke model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from paths import REGISTER

from .bm25 import BM25
from .dense import DenseIndex, encode

_RERANKER = {}


def get_reranker(name: str):
    if name not in _RERANKER:
        import torch
        from sentence_transformers import CrossEncoder
        ce = CrossEncoder(name, max_length=512)
        if torch.cuda.is_available():
            ce.model.half()
        _RERANKER[name] = ce
    return _RERANKER[name]


def rerank_scores(name: str, query: str, texts) -> np.ndarray:
    ce = get_reranker(name)
    return np.asarray(ce.predict([(query, t) for t in texts], batch_size=16, show_progress_bar=False),
                      dtype=np.float32)


class HybridRetriever:
    def __init__(self, index_dir: str, reranker: str = "BAAI/bge-reranker-v2-m3",
                 n_first: int = 50, n_rerank: int = 30, rrf_k: int = 60, wiki_latest_only: bool = True,
                 mode: str = "hybrid"):
        self.dense = DenseIndex(index_dir)
        self.chunks = self.dense.chunks
        self.bm25 = BM25(self.chunks["text"].tolist())
        self.reranker, self.n_first, self.n_rerank, self.rrf_k = reranker, n_first, n_rerank, rrf_k
        self.wiki_latest_only = wiki_latest_only
        assert mode in ("hybrid", "dense", "bm25"), mode      # dense/bm25 hanya untuk ablasi A2
        self.mode = mode
        reg = pd.read_csv(REGISTER, usecols=["doc_id", "source", "release_date", "wiki_title"],
                          dtype=str, low_memory=False)
        reg["ts"] = pd.to_datetime(reg["release_date"], utc=True, format="ISO8601")
        self.wiki = reg[reg["source"].str.contains("wiki", na=False)].sort_values("ts")
        self.wiki["day"] = self.wiki["ts"].dt.tz_localize(None).dt.strftime("%Y-%m-%d")
        self.is_wiki = self.chunks["source"].str.contains("wiki", na=False).to_numpy()
        self.release = self.chunks["release_day"].to_numpy()
        self.doc = self.chunks["doc_id"].to_numpy()

    def info(self):
        return {**self.dense.info(), "bm25": "k1=1.5,b=0.75,angka dinormalisasi,tanpa stopword",
                "fusion": f"RRF k={self.rrf_k}", "n_first": self.n_first, "n_rerank": self.n_rerank,
                "reranker": self.reranker, "date_filter": "release_date<=as_of",
                "wiki_latest_only": self.wiki_latest_only, "mode": self.mode}

    def allowed_mask(self, as_of: str) -> np.ndarray:
        ok = self.release <= as_of
        if self.wiki_latest_only:
            w = self.wiki[self.wiki["day"] <= as_of]
            latest = set(w.groupby("wiki_title")["doc_id"].last())   # revisi terbaru per halaman
            ok &= ~self.is_wiki | np.isin(self.doc, list(latest))
        return ok

    def search(self, query: str, as_of: str, k: int = 10) -> pd.DataFrame:
        ok = self.allowed_mask(as_of)
        if not ok.any():
            return self.chunks.iloc[[]].assign(score=[])
        # 1) dua retriever pertama, hanya pada chunk yang lolos filter
        d_rank = b_rank = np.array([], dtype=int)
        if self.mode in ("hybrid", "dense"):
            dense_s = np.where(ok, self.dense.emb @ encode(self.dense.model, [query])[0], -np.inf)
            d_rank = np.argsort(-dense_s)[: self.n_first]
            d_rank = d_rank[np.isfinite(dense_s[d_rank])]
        if self.mode in ("hybrid", "bm25"):
            bm25_s = np.where(ok, self.bm25.scores(query), -np.inf)
            b_rank = np.argsort(-bm25_s)[: self.n_first]
            b_rank = b_rank[np.isfinite(bm25_s[b_rank]) & (bm25_s[b_rank] > 0)]
        # 2) Reciprocal Rank Fusion
        fused = {}
        for ranks in (d_rank, b_rank):
            for r, i in enumerate(ranks):
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + r + 1)
        cand = sorted(fused, key=fused.get, reverse=True)[: self.n_rerank]
        res = self.chunks.iloc[cand].copy()
        res["rrf"] = [fused[i] for i in cand]
        # 3) cross-encoder reranker
        res["score"] = rerank_scores(self.reranker, query, res["text"].tolist()) if self.reranker else res["rrf"]
        return res.sort_values("score", ascending=False).head(max(k, 1))
