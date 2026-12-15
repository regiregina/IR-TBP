"""B1: B0 + 4 contoh few-shot tetap dari train + aturan abstain eksplisit + parse-and-retry.

Kelas `FewShotRAG` juga menjadi dasar B2/B3: subclass cukup mengganti `retrieve()`.
Prompt (template + file few-shot) SAMA untuk B1-B3, sesuai PDF ("B2: prompt B1").
"""
from __future__ import annotations

import json

from src.eval.contract import SCHEMA_HINTS
from src.eval.manifest import sha256_text

from .b0 import ROOT, PromptSystem
from .context import format_context
from .llm import item_seed


class FewShotRAG(PromptSystem):
    name = "fewshot_rag"

    def __init__(self, cfg, seed):
        super().__init__(cfg, seed)
        self.fewshot_path = ROOT / cfg["fewshot"]
        self.fewshot_raw = self.fewshot_path.read_text(encoding="utf-8")
        self.fewshot = json.loads(self.fewshot_raw)
        # few-shot wajib dari train (2016-2021); tidak dipilih ulang per item
        assert all(ex["claim_id"].startswith("tr-") for ex in self.fewshot), "few-shot harus dari train"
        assert all(ex["as_of"] <= "2021-12-31" for ex in self.fewshot)
        self.max_chars = cfg.get("context_max_chars", 900)          # konteks klaim yang dinilai
        self.fewshot_max_chars = cfg.get("fewshot_max_chars", 900)  # konteks contoh: tetap sama B1-B3
        self.normalize = bool(cfg.get("normalize_numbers", False))  # '145, 4' -> '145,4' (v3+)
        system, user = self.template.split("### USER")
        self.schema_version = cfg.get("schema_hint", "v1")
        self.schema = SCHEMA_HINTS[self.schema_version]
        self.system_msg = system.replace("### SYSTEM", "").strip().replace("{schema}", self.schema)
        self.user_tmpl = user.strip()

    def info(self):
        return {**super().info(),
                "fewshot_file": str(self.cfg["fewshot"]),
                "fewshot_sha256": sha256_text(self.fewshot_raw),
                "schema_hint": self.schema_version,
                "prompt_bundle_sha256": sha256_text(self.template + self.fewshot_raw + self.schema
                                                     + ("|norm" if self.normalize else "")),
                "fewshot_ids": [ex["claim_id"] for ex in self.fewshot],
                "retrieval": self.cfg.get("retrieval", {"type": "none"}),
                "context_max_chars": self.max_chars, "fewshot_max_chars": self.fewshot_max_chars,
                "normalize_numbers": self.normalize}

    # --- diganti oleh B2/B3 ---
    def retrieve(self, claim_id, claim_text, as_of):
        return []

    def _user(self, claim_text, as_of, pids, max_chars=None):
        return self.user_tmpl.format(claim_text=claim_text, as_of=as_of,
                                     context=format_context(pids, max_chars or self.max_chars, self.normalize))

    def messages(self, claim_text, as_of, pids):
        msgs = [{"role": "system", "content": self.system_msg}]
        for ex in self.fewshot:
            msgs.append({"role": "user", "content": self._user(ex["claim_text"], ex["as_of"], ex["passages"],
                                                                self.fewshot_max_chars)})
            msgs.append({"role": "assistant", "content": json.dumps(ex["output"], ensure_ascii=False)})
        msgs.append({"role": "user", "content": self._user(claim_text, as_of, pids)})
        return msgs

    def verify(self, claim_id, claim_text, as_of):
        pids = self.retrieve(claim_id, claim_text, as_of)
        self._last = self.messages(claim_text, as_of, pids)
        r = self.gen.chat(self._last, item_seed(self.seed, claim_id))
        return {"raw": r["text"], "retrieved": pids, "tokens_in": r["tokens_in"],
                "tokens_out": r["tokens_out"], "trace": {"n_context": len(pids)}}


class B1(FewShotRAG):
    name = "b1"
