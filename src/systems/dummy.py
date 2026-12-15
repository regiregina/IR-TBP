"""Sistem palsu untuk menguji harness TANPA GPU. Bukan baseline, jangan dilaporkan sebagai hasil.

- AlwaysNEI : selalu abstain. Harus menghasilkan false_refusal_rate = 1 untuk item answerable.
- Oracle    : membaca gold + qrels (sengaja curang) -> semua metrik harus sempurna.
              Hanya jalan bila config `test_only_reads_gold: true`.
- Broken    : sengaja mengeluarkan teks non-JSON / sitasi bocor, untuk menguji schema failure
              dan pendeteksi kebocoran waktu.
"""
from __future__ import annotations

import json

from .base import System


class AlwaysNEI(System):
    name = "always_nei"

    def info(self):
        return {"model": "none (dummy)"}

    def verify(self, claim_id, claim_text, as_of):
        out = {"verdict": "NOT_ENOUGH_EVIDENCE", "as_of": as_of, "claim_atoms": [claim_text],
               "evidence_for": [], "evidence_against": [], "rationale": "",
               "abstain_reason": "sistem dummy selalu abstain"}
        return {"raw": json.dumps(out, ensure_ascii=False), "retrieved": []}


class Oracle(System):
    name = "oracle"

    def __init__(self, cfg, seed):
        super().__init__(cfg, seed)
        assert cfg.get("test_only_reads_gold") is True, "Oracle hanya untuk uji harness"
        from src.eval.data import load_gold, load_qrels, passage_meta
        self.gold = load_gold(cfg["split"])
        q = load_qrels()
        self.q = q.sort_values("relevance", ascending=False)
        self.pm = passage_meta()

    def info(self):
        return {"model": "oracle (BACA GOLD - hanya uji harness)"}

    def verify(self, claim_id, claim_text, as_of):
        g = self.gold.loc[claim_id]
        qq = self.q[self.q.claim_id == claim_id]
        ev = [{"doc_id": r.doc_id, "passage_id": r.passage_id,
               "release_date": self.pm.at[r.passage_id, "release_day"]}
              for r in qq[qq.relevance >= 2].itertuples()]
        out = {"verdict": g["label"], "as_of": as_of, "claim_atoms": [claim_text],
               "evidence_for": ev if g["label"] == "SUPPORTED" else [],
               "evidence_against": ev if g["label"] == "REFUTED" else [],
               "rationale": "oracle",
               "abstain_reason": "oracle" if g["label"] == "NOT_ENOUGH_EVIDENCE" else ""}
        return {"raw": "```json\n" + json.dumps(out, ensure_ascii=False) + "\n```",
                "retrieved": qq.passage_id.tolist()}


class Broken(System):
    """Item ganjil: teks bukan JSON (tanpa repair). Item genap: mengutip passage terbaru di korpus."""
    name = "broken"

    def __init__(self, cfg, seed):
        super().__init__(cfg, seed)
        from src.eval.data import passage_meta
        pm = passage_meta()
        self.latest = pm.sort_values("release_day").index[-1]
        self.latest_doc = pm.loc[self.latest, "doc_id"]
        self.i = 0

    def verify(self, claim_id, claim_text, as_of):
        self.i += 1
        if self.i % 2:
            return {"raw": "Maaf, saya tidak yakin."}
        out = {"verdict": "SUPPORTED", "as_of": as_of, "claim_atoms": [claim_text],
               "evidence_for": [{"doc_id": self.latest_doc, "passage_id": self.latest},
                                {"doc_id": "x", "passage_id": "passage_karangan"}],
               "rationale": "bocor"}
        return {"raw": json.dumps(out)}

    def repair(self, claim_id, claim_text, as_of, raw, error):
        return None
