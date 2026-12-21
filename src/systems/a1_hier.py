"""A1 (hierarchical / small-to-big): retrieval memakai chunk kecil 256/32 (indeks fixed256_bge-m3 yang sama),
tetapi yang dibaca model adalah PASSAGE INDUK dari chunk yang lolos, tanpa duplikat, maksimal k_context passage.

Hanya cara membentuk konteks yang berbeda dari B3. Retriever, reranker, filter tanggal, prompt, dan model sama.
Catatan: konteks lebih panjang per item (passage utuh sampai context_max_chars), jadi token masuk naik; ini
diukur dan dilaporkan sebagai biayanya.
"""
from __future__ import annotations

from src.retrieval.dense import unique_passages

from .b3 import B3
from .context import passage_text


class B3Hier(B3):
    name = "a1_hier"

    def retrieve(self, claim_id, claim_text, as_of):
        res = self.search(claim_text, as_of)
        self._ranked = unique_passages(res)[: self.k_eval]          # Recall@k/nDCG dihitung pada passage, seperti B3
        tx = passage_text()
        seen, ctx = set(), []
        for r in res.itertuples(index=False):
            if r.passage_id in seen:
                continue
            seen.add(r.passage_id)
            ctx.append({"passage_id": r.passage_id, "text": str(tx.loc[r.passage_id]), "chunk_id": r.chunk_id})
            if len(ctx) >= self.k_context:
                break
        return ctx
