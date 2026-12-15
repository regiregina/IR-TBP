"""Pemeriksa angka deterministik untuk verifier B4 (mode hybrid).

Angka yang diperiksa dari klaim: nilai dengan satuan (%, persen, bps, basis poin, miliar, triliun)
atau angka desimal. Tanggal, tahun, dan bilangan bulat tanpa satuan (mis. "6 kali") diabaikan.

Sebuah angka klaim dianggap TERLIHAT bila sama dengan angka di passage yang dikutip, atau sama
dengan selisih dua angka di passage itu (klaim selisih: "lebih rendah US$4,0 miliar", "naik 25 bps").
bps dibandingkan sebagai poin persentase (25 bps = 0,25).

Status:
- no_numbers : klaim tidak punya angka yang bisa diperiksa
- ok         : semua angka klaim terlihat
- precision  : ada angka klaim yang lebih presisi daripada dokumen (145,33 vs 145,3) -> NEI (pedoman)
- missing    : ada angka klaim yang tidak terlihat
"""
from __future__ import annotations

import itertools
import re

from .context import normalize_numbers

_NUM = re.compile(r"(\d+(?:[.,]\d+)?)\s*(%|persen|bps|basis\s+poin|miliar|triliun)?", re.I)


def _val(s):
    return float(s.replace(".", "").replace(",", ".")) if "," in s else float(s)


def numbers(text, claim=False):
    out = []
    for m in _NUM.finditer(normalize_numbers(str(text))):
        raw, unit = m.group(1), (m.group(2) or "").lower()
        dec = len(raw.split(",")[1]) if "," in raw else 0
        if "." in raw and "," not in raw:        # "5.75" gaya Inggris
            dec = len(raw.split(".")[1])
            v = float(raw)
        else:
            try:
                v = _val(raw)
            except ValueError:
                continue
        if not unit and dec == 0:                # tanggal, tahun, hitungan -> abaikan
            continue
        if unit in ("bps", "basis poin") or unit.startswith("basis"):
            v, dec = v / 100, 2
        out.append((round(v, 6), dec, unit))
    return out


def check(claim_text, cited_texts):
    cl = numbers(claim_text, claim=True)
    if not cl:
        return "no_numbers", []
    tv = {v for t in cited_texts for v, _, _ in numbers(t)}
    diffs = {round(abs(a - b), 6) for a, b in itertools.combinations(tv, 2)}
    seen = tv | diffs
    detail, status = [], "ok"
    for v, dec, unit in cl:
        if any(abs(v - s) < 1e-6 for s in seen):
            detail.append({"angka": v, "status": "terlihat"})
            continue
        coarse = round(v, 1)
        if dec >= 2 and abs(coarse - v) > 1e-9 and any(abs(coarse - s) < 1e-6 for s in seen):
            detail.append({"angka": v, "status": "lebih_presisi"})
            status = "precision"
            continue
        detail.append({"angka": v, "status": "tidak_terlihat"})
        if status == "ok":
            status = "missing"
    return status, detail
