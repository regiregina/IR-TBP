"""B2: B1 + dense retrieval (bge-m3), chunk tetap 256/32, top-5 ke konteks.

Prompt, few-shot, model, dan sampling SAMA dengan B1. Tidak ada filter tanggal di
retrieval (filter baru ditambahkan di B3); model sendiri yang harus mengabaikan
dokumen setelah as_of, dan harness mengukur kebocoran waktunya.
"""
from __future__ import annotations

import os

from src.retrieval.dense import DenseIndex, unique_passages

from .b1 import FewShotRAG

_IDX = {}


def index_dir(cfg) -> str:
    r = cfg["retrieval"]
    base = os.environ.get("BI_INDEX_DIR", r.get("index_base", "indexes"))
    return os.path.join(base, r["index_name"])


class B2(FewShotRAG):
    name = "b2"

    def __init__(self, cfg, seed):
        super().__init__(cfg, seed)
        d = index_dir(cfg)
        if d not in _IDX:
            _IDX[d] = DenseIndex(d, cfg["retrieval"].get("model"))
        self.index = _IDX[d]
        r = cfg["retrieval"]
        self.k_context, self.k_eval = r.get("k_context", 5), r.get("k_eval", 10)

    def info(self):
        return {**super().info(), **self.index.info(), "index_dir": index_dir(self.cfg)}

    def search(self, claim_text, as_of):
        return self.index.search(claim_text, k=max(self.k_eval * 3, self.k_context))   # tanpa filter tanggal

    def retrieve(self, claim_id, claim_text, as_of):
        res = self.search(claim_text, as_of)
        self._ranked = unique_passages(res)[: self.k_eval]       # untuk Recall@k/nDCG/MRR
        top = res.head(self.k_context)
        return [{"passage_id": r.passage_id, "text": r.text, "chunk_id": r.chunk_id}
                for r in top.itertuples(index=False)]

    def verify(self, claim_id, claim_text, as_of):
        out = super().verify(claim_id, claim_text, as_of)
        ctx = out["retrieved"]
        out["trace"] = {"context_chunks": [c["chunk_id"] for c in ctx],
                        "context_passages": [c["passage_id"] for c in ctx]}
        out["retrieved"] = self._ranked
        return out
