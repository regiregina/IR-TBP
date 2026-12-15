"""Output contract sistem dan parser-nya.

Semua konfigurasi B0-B6 wajib mengeluarkan JSON dengan bentuk `VerifyOutput`.
Harness mem-parse teks mentah model; kalau gagal, sistem diberi satu kali
kesempatan memperbaiki (lihat run.py). Kalau tetap gagal -> schema failure.
"""
from __future__ import annotations

import json
import re
from datetime import date
from typing import List, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

VERDICTS = ("SUPPORTED", "REFUTED", "NOT_ENOUGH_EVIDENCE")
NEI = "NOT_ENOUGH_EVIDENCE"


class Evidence(BaseModel):
    doc_id: str
    passage_id: str
    release_date: str = ""          # yang ditulis model; harness tetap memakai tanggal korpus
    quote: str = ""


class VerifyOutput(BaseModel):
    verdict: str
    as_of: str
    claim_atoms: List[str] = Field(default_factory=list)
    evidence_for: List[Evidence] = Field(default_factory=list)
    evidence_against: List[Evidence] = Field(default_factory=list)
    rationale: str = ""
    abstain_reason: str = ""

    @field_validator("verdict")
    @classmethod
    def _verdict(cls, v):
        v = v.strip().upper().replace(" ", "_")
        if v in ("NEI", "NOT_ENOUGH_INFO"):
            v = NEI
        if v not in VERDICTS:
            raise ValueError(f"verdict harus salah satu dari {VERDICTS}")
        return v

    @field_validator("as_of")
    @classmethod
    def _as_of(cls, v):
        date.fromisoformat(v.strip()[:10])
        return v.strip()[:10]

    @model_validator(mode="after")
    def _abstain(self):
        if self.verdict == NEI and not self.abstain_reason.strip():
            raise ValueError("abstain_reason wajib diisi bila verdict NOT_ENOUGH_EVIDENCE")
        return self

    def cited(self) -> List[Evidence]:
        return list(self.evidence_for) + list(self.evidence_against)


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str) -> Optional[dict]:
    """Ambil objek JSON pertama dari teks model (toleran terhadap ```json dan teks pengantar)."""
    if not text:
        return None
    m = _FENCE.search(text)
    cand = m.group(1) if m else text
    start = cand.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(cand)):
        ch = cand[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                blob = cand[start:i + 1]
                blob = re.sub(r",\s*([}\]])", r"\1", blob)   # koma menggantung
                try:
                    return json.loads(blob)
                except json.JSONDecodeError:
                    return None
    return None


def parse(text: str):
    """Kembalikan (VerifyOutput | None, pesan_error)."""
    obj = extract_json(text)
    if obj is None:
        return None, "tidak ada objek JSON yang valid"
    try:
        return VerifyOutput.model_validate(obj), ""
    except ValidationError as e:
        return None, "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())


SCHEMA_HINT = json.dumps({
    "verdict": "SUPPORTED | REFUTED | NOT_ENOUGH_EVIDENCE",
    "as_of": "YYYY-MM-DD",
    "claim_atoms": ["klaim atomik 1", "klaim atomik 2"],
    "evidence_for": [{"doc_id": "...", "passage_id": "...", "release_date": "YYYY-MM-DD", "quote": "..."}],
    "evidence_against": [],
    "rationale": "alasan singkat",
    "abstain_reason": "wajib diisi bila NOT_ENOUGH_EVIDENCE, selain itu kosong",
}, ensure_ascii=False, indent=2)

# v2 (dipakai prompt b1_v2+): abstain_reason tepat setelah verdict dan hanya ditulis bila NEI.
# Validasi kontrak TIDAK berubah; hanya contoh format di prompt.
SCHEMA_HINT_V2 = json.dumps({
    "verdict": "SUPPORTED | REFUTED | NOT_ENOUGH_EVIDENCE",
    "abstain_reason": "HANYA bila verdict NOT_ENOUGH_EVIDENCE: satu kalimat alasan (belum terbit / tidak ada dokumen / kurang presisi)",
    "as_of": "YYYY-MM-DD",
    "claim_atoms": ["klaim atomik 1", "klaim atomik 2"],
    "evidence_for": [{"doc_id": "...", "passage_id": "...", "release_date": "YYYY-MM-DD", "quote": "..."}],
    "evidence_against": [],
    "rationale": "alasan singkat",
}, ensure_ascii=False, indent=2)
SCHEMA_HINTS = {"v1": SCHEMA_HINT, "v2": SCHEMA_HINT_V2}

# v3 (prompt b1_v3+): bukti dulu, putusan belakangan. Urutan kolom memaksa model menyalin
# kutipan dokumen sebelum memilih verdict. Validasi kontrak tetap sama.
SCHEMA_HINT_V3 = json.dumps({
    "as_of": "YYYY-MM-DD",
    "claim_atoms": ["klaim atomik 1", "klaim atomik 2"],
    "evidence_for": [{"doc_id": "...", "passage_id": "...", "release_date": "YYYY-MM-DD", "quote": "kalimat dari dokumen yang mendukung"}],
    "evidence_against": [{"doc_id": "...", "passage_id": "...", "release_date": "YYYY-MM-DD", "quote": "kalimat dari dokumen yang membantah"}],
    "rationale": "bandingkan angka/tanggal/nama di klaim dengan kutipan",
    "verdict": "SUPPORTED | REFUTED | NOT_ENOUGH_EVIDENCE",
    "abstain_reason": "HANYA bila NOT_ENOUGH_EVIDENCE: satu kalimat alasan",
}, ensure_ascii=False, indent=2)
SCHEMA_HINTS["v3"] = SCHEMA_HINT_V3
