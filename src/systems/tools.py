"""Tool B6 (allowlist). Semua argumen divalidasi Pydantic; batas waktu as_of ditegakkan di SISI SISTEM,
bukan diserahkan ke model. Tidak ada akses jaringan, eval, atau sistem berkas.

- search_corpus(query, k<=10, date_to<=as_of) : index lokal (retriever B3), date_to dipotong ke as_of
- calculator(expression)                       : parser aritmetika sendiri (+ - * / ( ) angka), tanpa eval
- resolve_date(text)                           : frasa waktu Indonesia -> rentang tanggal ISO
- temporal_check(passage_id)                   : release_date passage dan apakah berlaku pada as_of
"""
from __future__ import annotations

import ast
import calendar
import operator
import re

from pydantic import BaseModel, Field, ValidationError

from src.eval.data import latest_wiki_doc, passage_meta

from .context import normalize_numbers

BULAN = {b: i for i, b in enumerate(["januari", "februari", "maret", "april", "mei", "juni", "juli", "agustus",
                                      "september", "oktober", "november", "desember"], 1)}


class SearchArgs(BaseModel):
    query: str = Field(min_length=2, max_length=200)
    k: int = Field(default=5, ge=1, le=10)
    date_to: str | None = None


class CalcArgs(BaseModel):
    expression: str = Field(min_length=1, max_length=120)


class DateArgs(BaseModel):
    text: str = Field(min_length=3, max_length=120)


class TemporalArgs(BaseModel):
    passage_id: str = Field(min_length=3, max_length=80)


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_calc(expr: str) -> float:
    e = normalize_numbers(expr).replace("%", "")
    e = re.sub(r"(\d),(\d)", r"\1.\2", e)                   # desimal Indonesia -> titik
    if not re.fullmatch(r"[\d\s.+\-*/()]+", e):
        raise ValueError("hanya angka dan + - * / ( ) yang diizinkan")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("ekspresi tidak didukung")
    return round(float(ev(ast.parse(e, mode="eval"))), 6)


def resolve_date(text: str):
    t = text.lower()
    m = re.search(r"(\d{1,2})\s+(januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|november|desember)\s+(\d{4})", t)
    if m:
        return {"tanggal": f"{int(m.group(3))}-{BULAN[m.group(2)]:02d}-{int(m.group(1)):02d}"}
    m = re.search(r"(januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|november|desember)\s+(\d{4})", t)
    if m:
        mon, yr = BULAN[m.group(1)], int(m.group(2))
        last = calendar.monthrange(yr, mon)[1]
        return {"mulai": f"{yr}-{mon:02d}-01", "akhir": f"{yr}-{mon:02d}-{last:02d}",
                "catatan": "data 'akhir <bulan>' biasanya dirilis BI awal bulan berikutnya; keputusan RDG dirilis di bulan itu"}
    m = re.search(r"\b(20\d{2}|19\d{2})\b", t)
    if m:
        return {"mulai": f"{m.group(1)}-01-01", "akhir": f"{m.group(1)}-12-31"}
    raise ValueError("frasa waktu tidak dikenali")


class Toolbox:
    ALLOWED = ("search_corpus", "calculator", "resolve_date", "temporal_check")

    def __init__(self, retriever, as_of: str, snippet_chars: int = 350, allowed=None):
        self.ret, self.as_of, self.snip = retriever, as_of, snippet_chars
        # allowlist bisa dipersempit lewat config (ablasi A5), tidak pernah diperluas melebihi ALLOWED
        self.allowed = tuple(t for t in (allowed or self.ALLOWED) if t in self.ALLOWED)
        self.found = []                                  # DataFrame hasil search (untuk konteks generator)
        self.notes = []                                  # hasil calculator untuk catatan generator

    def call(self, name: str, args: dict):
        if name not in self.allowed:
            return {"error": f"tool '{name}' tidak diizinkan. Pilihan: {', '.join(self.allowed)}"}, "tidak_diizinkan"
        try:
            if name == "search_corpus":
                a = SearchArgs.model_validate(args)
                date_to = min(a.date_to or self.as_of, self.as_of)        # tidak bisa melihat masa depan
                res = self.ret.search(a.query, date_to, k=a.k)
                self.found.append(res)
                return {"hasil": [{"passage_id": r.passage_id, "release_date": r.release_day,
                                   "cuplikan": normalize_numbers(" ".join(r.text.split()))[: self.snip]}
                                  for r in res.itertuples(index=False)],
                        "date_to_dipakai": date_to}, "ok"
            if name == "calculator":
                a = CalcArgs.model_validate(args)
                v = safe_calc(a.expression)
                self.notes.append(f"{a.expression} = {v:g}")
                return {"hasil": v}, "ok"
            if name == "resolve_date":
                return {"hasil": resolve_date(DateArgs.model_validate(args).text)}, "ok"
            if name == "temporal_check":
                a = TemporalArgs.model_validate(args)
                pm = passage_meta()
                if a.passage_id not in pm.index:
                    return {"error": "passage_id tidak ada di korpus"}, "error"
                m = pm.loc[a.passage_id]
                ok = m["release_day"] <= self.as_of
                stale = None
                if isinstance(m["wiki_title"], str) and m["wiki_title"] and str(m["source"]).startswith("wiki"):
                    stale = latest_wiki_doc(m["wiki_title"], self.as_of) != m["doc_id"]
                return {"hasil": {"release_date": m["release_day"], "berlaku_pada_as_of": bool(ok),
                                  "revisi_wikipedia_usang": stale}}, "ok"
        except ValidationError as e:
            return {"error": "argumen tidak valid: " + "; ".join(x["msg"] for x in e.errors())}, "argumen_invalid"
        except Exception as e:                                         # noqa: BLE001
            return {"error": str(e)[:200]}, "error"
