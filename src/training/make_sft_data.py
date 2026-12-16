"""Susun data latih SFT untuk B5 (LoRA/QLoRA) dari klaim TRAIN, dengan format SAMA dengan generator B4.

    python -m src.training.make_sft_data --config configs/b4.yaml --out /content/drive/MyDrive/IR-TBP-sft

Per klaim train (2016-2021, tidak bersinggungan dengan dev/test):
- konteks  : retriever B3/B4 dengan kueri klaim utuh + filter release_date <= as_of (top-k_context).
             Untuk SUPPORTED/REFUTED, bila passage bukti emas tidak terambil, passage itu menggantikan
             chunk terakhir supaya target bisa dikutip (dicatat di kolom `gold_injected`).
- prompt   : system + user dari prompt generator B4 (b1_v3), angka dinormalisasi. Few-shot TIDAK
             dimasukkan secara default (urutan token ~2,3k, bukan ~5,5k) supaya QLoRA muat di T4;
             saat inferensi B5 tetap memakai prompt B4 lengkap (dicatat sebagai keterbatasan).
- target   : JSON urutan v3 (as_of, claim_atoms, evidence_*, rationale, verdict, abstain_reason).
Keluaran   : sft_train.jsonl, sft_val.jsonl (split per event_id, 10%), sft_manifest.json.
Format baris: {"claim_id", "event_id", "label", "messages": [system, user, assistant], "gold_injected"}
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import pandas as pd
import yaml

from src.eval import manifest as mf
from src.eval.contract import VerifyOutput
from src.eval.data import ROOT
from src.retrieval.hybrid import HybridRetriever
from src.systems.b2 import index_dir
from src.systems.context import normalize_numbers

TRAIN = ROOT / "phase_2_benchmark_construction" / "claims" / "train_auto.jsonl"
_SENT = re.compile(r"(?<=[.!?])\s+")
_NUMSENT = re.compile(r"\d+,\d+\s*(%|persen|miliar)|\d+\s*bps", re.I)
NEI_REASON = {"belum_terbit": "Bukti keputusan yang diklaim belum terbit pada as_of.",
              "tidak_ada": "Tidak ada dokumen yang berlaku pada as_of yang menyebut fakta ini.",
              "kurang_presisi": "Dokumen yang berlaku kurang presisi dibanding klaim."}


_DKOM = re.compile(r"^.*?DKom\s*", re.I)


def key_sentence(text: str) -> str:
    t = normalize_numbers(" ".join(str(text).split()))
    for s in _SENT.split(t):
        if _NUMSENT.search(s):
            return _DKOM.sub("", s.strip())[:300]
    return t[:300]


def build_target(row, as_of, ctx, gold_pids):
    # satu bukti: chunk emas paling awal di dokumennya (tempat keputusan/angka utama siaran pers)
    gold = sorted((c for c in ctx if c["passage_id"] in gold_pids), key=lambda c: c["chunk_id"])[:1]
    ev = [{"doc_id": c["doc_id"], "passage_id": c["passage_id"], "release_date": c["release_day"],
           "quote": key_sentence(c["text"])} for c in gold]
    lab = row.label
    if lab == "SUPPORTED":
        rat = f"Dokumen terbaru yang berlaku (rilis {ev[0]['release_date']}) menyebut nilai yang sama dengan klaim."
    elif lab == "REFUTED":
        rat = f"Dokumen terbaru yang berlaku (rilis {ev[0]['release_date']}) menyebut nilai yang berbeda dengan klaim."
    else:
        rat = "Tidak ada dokumen yang terbit sampai as_of yang memuat keputusan atau angka yang diklaim."
    out = {"as_of": as_of, "claim_atoms": [row.claim_text.rstrip(".")],
           "evidence_for": ev if lab == "SUPPORTED" else [],
           "evidence_against": ev if lab == "REFUTED" else [],
           "rationale": rat, "verdict": lab}
    if lab == "NOT_ENOUGH_EVIDENCE":
        out["abstain_reason"] = NEI_REASON.get(row.nei_reason, NEI_REASON["tidak_ada"])
    VerifyOutput.model_validate(out)                       # target wajib lolos output contract
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/b4.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    r = cfg["retrieval"]
    k_ctx, max_chars = r.get("k_context", 5), cfg.get("context_max_chars", 1400)
    tmpl = (ROOT / cfg["prompt"]).read_text(encoding="utf-8")
    from src.eval.contract import SCHEMA_HINTS
    system, user = tmpl.split("### USER")
    system = system.replace("### SYSTEM", "").strip().replace("{schema}", SCHEMA_HINTS[cfg.get("schema_hint", "v3")])
    user = user.strip()
    fewshot_ids = {ex["claim_id"] for ex in json.load(open(ROOT / cfg["fewshot"], encoding="utf-8"))}

    ret = HybridRetriever(index_dir(cfg), reranker=r.get("reranker"), n_first=r.get("n_first", 50),
                          n_rerank=r.get("n_rerank", 30), rrf_k=r.get("rrf_k", 60))
    chunks = ret.chunks
    train = pd.read_json(TRAIN, lines=True, dtype={"as_of": str})
    assert train["as_of"].max() <= "2021-12-31", "data latih harus dari periode train"
    train = train[~train.claim_id.isin(fewshot_ids)]       # contoh few-shot tidak ikut dilatih
    if a.limit:
        train = train.head(a.limit)

    from src.systems.context import format_context
    rows, n_inj = [], 0
    for row in train.itertuples(index=False):
        as_of = str(row.as_of)[:10]
        res = ret.search(row.claim_text, as_of, k=k_ctx)
        ctx = [{"passage_id": x.passage_id, "doc_id": x.doc_id, "text": x.text, "release_day": x.release_day,
                "chunk_id": x.chunk_id} for x in res.itertuples(index=False)]
        gold_docs = set(row.source_doc_ids or [])
        gold_pids = {c["passage_id"] for c in ctx if c["doc_id"] in gold_docs}
        injected = False
        if row.label != "NOT_ENOUGH_EVIDENCE" and not gold_pids:
            g = chunks[chunks.doc_id.isin(gold_docs) & (chunks.release_day <= as_of)].sort_values("chunk_id").head(1)
            if g.empty:
                continue                                     # bukti emas tidak ada di index -> lewati
            x = g.iloc[0]
            ctx = ctx[: k_ctx - 1] + [{"passage_id": x.passage_id, "doc_id": x.doc_id, "text": x.text,
                                       "release_day": x.release_day, "chunk_id": x.chunk_id}]
            gold_pids, injected = {x.passage_id}, True
            n_inj += 1
        target = build_target(row, as_of, ctx, gold_pids)
        u = user.format(claim_text=row.claim_text, as_of=as_of,
                        context=format_context([{"passage_id": c["passage_id"], "text": c["text"]} for c in ctx],
                                               max_chars, normalize=bool(cfg.get("normalize_numbers", False))))
        rows.append({"claim_id": row.claim_id, "event_id": row.event_id, "label": row.label,
                     "gold_injected": injected,
                     "messages": [{"role": "system", "content": system}, {"role": "user", "content": u},
                                  {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}]})

    events = sorted({x["event_id"] for x in rows})
    random.Random(a.seed).shuffle(events)
    val_ev = set(events[: max(1, int(len(events) * a.val_frac))])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("sft_train", [x for x in rows if x["event_id"] not in val_ev]),
                       ("sft_val", [x for x in rows if x["event_id"] in val_ev])):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for x in part:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    lab = pd.Series([x["label"] for x in rows]).value_counts().to_dict()
    man = {"built_at": mf.now(), "config": a.config, "prompt": cfg["prompt"], "schema_hint": cfg.get("schema_hint"),
           "fewshot_in_training": False, "k_context": k_ctx, "n_rows": len(rows), "labels": lab,
           "n_gold_injected": n_inj, "n_val_events": len(val_ev),
           "train_sha256": mf.sha256_file(out / "sft_train.jsonl"), "val_sha256": mf.sha256_file(out / "sft_val.jsonl"),
           "source": str(TRAIN.relative_to(ROOT)), "source_sha256": mf.sha256_file(TRAIN),
           "retrieval": {k: r.get(k) for k in ("index_name", "reranker", "n_first", "n_rerank", "rrf_k")}}
    mf.write(out / "sft_manifest.json", man)
    print(json.dumps(man, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
