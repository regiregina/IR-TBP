"""Antarmuka sistem. Semua B0-B6 (dan sistem uji) mengikuti kontrak ini.

Sistem HANYA menerima claim_id, claim_text, as_of. Ia mengembalikan dict:
    raw         : teks mentah keluaran model (wajib; disimpan apa adanya)
    retrieved   : list passage_id terurut hasil retrieval (kosong untuk B0/B1)
    tokens_in, tokens_out : int (opsional)
    trace       : dict bebas (langkah planner, panggilan tool, dsb.)
"""
from __future__ import annotations

import importlib


class System:
    name = "base"

    def __init__(self, cfg: dict, seed: int):
        self.cfg, self.seed = cfg, seed

    def info(self) -> dict:
        """Masuk ke run manifest: model, versi, prompt sha256, index, adapter, sampling."""
        return {}

    def verify(self, claim_id: str, claim_text: str, as_of: str) -> dict:
        raise NotImplementedError

    def repair(self, claim_id: str, claim_text: str, as_of: str, raw: str, error: str):
        """Satu kali kesempatan memperbaiki output yang bukan JSON valid. None = tidak didukung."""
        return None


def load_system(cfg: dict, seed: int) -> System:
    mod, cls = cfg["system"].split(":")
    return getattr(importlib.import_module(mod), cls)(cfg, seed)
