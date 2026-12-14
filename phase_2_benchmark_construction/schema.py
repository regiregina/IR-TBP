"""Skema klaim benchmark."""
from __future__ import annotations

import re
from datetime import date
from typing import List

from pydantic import BaseModel, field_validator, model_validator

LABELS = {"SUPPORTED", "REFUTED", "NOT_ENOUGH_EVIDENCE"}
SLICES = {"easy", "multi_hop", "conflict", "no_evidence"}
CONFLICT_TYPES = {"none", "temporal_bi", "cross_source"}
NEI_REASONS = {"belum_terbit", "tidak_ada_dokumen", "tidak_disebut"}
TOPICS = {"moneter", "indikator", "kelembagaan"}
GUIDELINE_VERSIONS = {"v1"}

# Hanya tiga ini yang boleh dilihat sistem (prompt, retriever, evaluator-tanpa-gold).
VISIBLE_FIELDS = ("claim_id", "claim_text", "as_of")
HIDDEN_FIELDS = ("label", "gold_atoms", "topic", "slice", "conflict_type", "event_id",
                 "nei_reason", "author", "guideline_version", "source_doc_ids", "template")

_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class Claim(BaseModel):
    claim_id: str
    claim_text: str
    as_of: str
    label: str
    gold_atoms: List[dict]
    topic: str
    slice: str
    conflict_type: str = "none"
    event_id: str
    nei_reason: str = ""
    author: str
    guideline_version: str = "v1"
    source_doc_ids: List[str] = []   # bukti emas (relevansi 2) untuk menyemai qrels
    template: str = ""               # asal klaim otomatis; kosong untuk klaim tulis tangan

    @field_validator("as_of")
    @classmethod
    def _as_of(cls, v):
        if not _DATE.match(v):
            raise ValueError("as_of harus YYYY-MM-DD")
        date.fromisoformat(v)
        return v

    @field_validator("claim_text")
    @classmethod
    def _text(cls, v):
        if len(v.strip()) < 15:
            raise ValueError("claim_text terlalu pendek")
        return v.strip()

    @field_validator("label")
    @classmethod
    def _label(cls, v):
        if v not in LABELS:
            raise ValueError(f"label harus salah satu dari {sorted(LABELS)}")
        return v

    @field_validator("slice")
    @classmethod
    def _slice(cls, v):
        if v not in SLICES:
            raise ValueError(f"slice harus salah satu dari {sorted(SLICES)}")
        return v

    @field_validator("conflict_type")
    @classmethod
    def _ct(cls, v):
        if v not in CONFLICT_TYPES:
            raise ValueError(f"conflict_type harus salah satu dari {sorted(CONFLICT_TYPES)}")
        return v

    @field_validator("topic")
    @classmethod
    def _topic(cls, v):
        if v not in TOPICS:
            raise ValueError(f"topic harus salah satu dari {sorted(TOPICS)}")
        return v

    @field_validator("guideline_version")
    @classmethod
    def _gv(cls, v):
        if v not in GUIDELINE_VERSIONS:
            raise ValueError("guideline_version tidak dikenal")
        return v

    @model_validator(mode="after")
    def _consistency(self):
        if not self.gold_atoms:
            raise ValueError("gold_atoms tidak boleh kosong")
        for a in self.gold_atoms:
            if not {"subject", "predicate", "object"} <= set(a):
                raise ValueError("setiap atom butuh subject, predicate, object")
        if (self.label == "NOT_ENOUGH_EVIDENCE") != (self.nei_reason != ""):
            raise ValueError("nei_reason wajib diisi tepat bila label NOT_ENOUGH_EVIDENCE")
        if self.nei_reason and self.nei_reason not in NEI_REASONS:
            raise ValueError(f"nei_reason harus salah satu dari {sorted(NEI_REASONS)}")
        if (self.slice == "conflict") != (self.conflict_type != "none"):
            raise ValueError("slice=conflict harus berpasangan dengan conflict_type != none")
        if self.slice == "no_evidence" and self.label != "NOT_ENOUGH_EVIDENCE":
            raise ValueError("slice=no_evidence harus berlabel NOT_ENOUGH_EVIDENCE")
        return self


def visible(claim: dict) -> dict:
    """Satu-satunya pandangan klaim yang boleh diberikan ke sistem."""
    return {k: claim[k] for k in VISIBLE_FIELDS}
