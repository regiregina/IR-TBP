"""B0: zero-shot. Klaim + as_of -> output contract. Tanpa retrieval, tool, verifikasi."""
from __future__ import annotations

from pathlib import Path

from src.eval.contract import SCHEMA_HINT
from src.eval.manifest import sha256_text

from .base import System
from .llm import HFGenerator, item_seed

ROOT = Path(__file__).resolve().parents[2]

REPAIR_MSG = ("Keluaranmu sebelumnya tidak valid: {error}\n"
              "Tulis ulang HANYA satu objek JSON sesuai skema, tanpa teks lain.")


class PromptSystem(System):
    """Dasar untuk sistem berbasis prompt (B0, B1, dst.)."""

    def __init__(self, cfg, seed):
        super().__init__(cfg, seed)
        self.prompt_path = ROOT / cfg["prompt"]
        self.template = self.prompt_path.read_text(encoding="utf-8")
        self.gen = HFGenerator(cfg)

    def info(self):
        return {**self.gen.info(), "prompt_file": str(self.cfg["prompt"]),
                "prompt_sha256": sha256_text(self.template), "index": "", "retrieval": "none"}

    def messages(self, claim_text, as_of, context=""):
        system, user = self.template.split("### USER")
        user = user.format(claim_text=claim_text, as_of=as_of, schema=SCHEMA_HINT, context=context)
        return [{"role": "system", "content": system.replace("### SYSTEM", "").strip()},
                {"role": "user", "content": user.strip()}]

    def verify(self, claim_id, claim_text, as_of):
        self._last = self.messages(claim_text, as_of)
        r = self.gen.chat(self._last, item_seed(self.seed, claim_id))
        return {"raw": r["text"], "retrieved": [], "tokens_in": r["tokens_in"],
                "tokens_out": r["tokens_out"]}

    def repair(self, claim_id, claim_text, as_of, raw, error):
        msgs = self._last + [{"role": "assistant", "content": raw},
                             {"role": "user", "content": REPAIR_MSG.format(error=error)}]
        r = self.gen.chat(msgs, item_seed(self.seed, claim_id, "repair"))
        return {"raw": r["text"], "tokens_in": r["tokens_in"], "tokens_out": r["tokens_out"]}


class B0(PromptSystem):
    name = "b0"
