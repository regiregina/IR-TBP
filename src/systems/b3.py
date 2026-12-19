"""B3: B2 + BM25 + Reciprocal Rank Fusion + cross-encoder reranker + filter release_date <= as_of
(dan revisi Wikipedia terbaru per halaman). Prompt, generator, dan k_context SAMA dengan B2.
"""
from __future__ import annotations

from src.retrieval.hybrid import HybridRetriever

from .b1 import FewShotRAG
from .b2 import B2, index_dir

_RET = {}


class B3(B2):
    name = "b3"

    def __init__(self, cfg, seed):
        FewShotRAG.__init__(self, cfg, seed)                  # lewati B2.__init__ (index dense dimuat di sini)
        r = cfg["retrieval"]
        key = (index_dir(cfg), r.get("reranker"), r.get("n_first", 50), r.get("n_rerank", 30), r.get("mode", "hybrid"))
        if key not in _RET:
            _RET[key] = HybridRetriever(index_dir(cfg), reranker=r.get("reranker", "BAAI/bge-reranker-v2-m3"),
                                        n_first=r.get("n_first", 50), n_rerank=r.get("n_rerank", 30),
                                        rrf_k=r.get("rrf_k", 60), wiki_latest_only=r.get("wiki_latest_only", True),
                                        mode=r.get("mode", "hybrid"))
        self.retriever = _RET[key]
        self.k_context, self.k_eval = r.get("k_context", 5), r.get("k_eval", 10)

    def info(self):
        return {**FewShotRAG.info(self), **self.retriever.info(), "index_dir": index_dir(self.cfg)}

    def search(self, claim_text, as_of):
        return self.retriever.search(claim_text, as_of, k=max(self.k_eval * 3, self.k_context))
