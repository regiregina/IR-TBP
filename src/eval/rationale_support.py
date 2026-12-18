"""Rationale support (dinilai manusia), sesuai metrik dosen untuk Temporal Fact-Checking.

Pertanyaan untuk penilai: "Apakah alasan (rationale) jawaban sistem DIDUKUNG oleh teks bukti
yang dikutipnya?" Ini BUKAN menilai benar/salah verdict; label gold sengaja disembunyikan.

1) Buat lembar penilaian (sampel acak berstrata per verdict, hanya jawaban yang mengutip bukti):
    python -m src.eval.rationale_support make --run /content/drive/MyDrive/IR-TBP-runs/b3v3_test_s1 \
        --n 50 --out /content/drive/MyDrive/IR-TBP-runs/rationale_b3_test_s1

   Hasil: sheet_A.csv dan sheet_B.csv (isi sama, untuk dua penilai terpisah) + sample_ids.json

2) Isi kolom `support` di lembar masing-masing:
     2 = didukung penuh   (semua klaim penting di rationale ada di teks bukti)
     1 = didukung sebagian (ada yang didukung, ada yang tidak tercantum / berlebihan)
     0 = tidak didukung   (rationale tidak sesuai, bertentangan, atau mengutip hal yang tidak ada)
   Kolom `catatan` opsional. Jangan berdiskusi sebelum keduanya selesai.

3) Hitung skor dan kesepakatan:
    python -m src.eval.rationale_support score --dir /content/drive/MyDrive/IR-TBP-runs/rationale_b3_test_s1
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.data import load_gold
from src.systems.context import normalize_numbers, passage_text

LEVELS = (0, 1, 2)


def _chunk_texts(run: Path):
    """Teks chunk yang benar-benar dilihat model (dari index), bila index tersedia."""
    man = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    d = man.get("index_dir") or ""
    base = os.environ.get("BI_INDEX_DIR")
    if base and man.get("config", {}).get("retrieval", {}).get("index_name"):
        d = os.path.join(base, man["config"]["retrieval"]["index_name"])
    p = Path(d) / "chunks.jsonl"
    if not p.exists():
        return {}
    ch = pd.read_json(p, lines=True, dtype={"chunk_id": str, "passage_id": str})
    return dict(zip(ch["chunk_id"], ch["text"]))


def make(a):
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(run / "outputs.jsonl", encoding="utf-8")]
    chunks, ptext = _chunk_texts(run), passage_text()
    vis = {}
    split = "test" if "_test_" in run.name else "dev"
    gold = load_gold(split)
    cand = []
    for r in rows:
        p = r.get("parsed")
        if not p or p["verdict"] == "NOT_ENOUGH_EVIDENCE":
            continue
        ev = p.get("evidence_for", []) + p.get("evidence_against", [])
        if not ev or not str(p.get("rationale", "")).strip():
            continue
        cand.append((r, p, ev))
    if not cand:
        raise SystemExit("Tidak ada jawaban SUPPORTED/REFUTED yang mengutip bukti di run ini.")
    rng = np.random.default_rng(a.seed)
    by_v = {}
    for c in cand:
        by_v.setdefault(c[1]["verdict"], []).append(c)
    n = min(a.n, len(cand))
    take = []
    for v, items in sorted(by_v.items()):                     # alokasi proporsional per verdict
        k = max(1, round(n * len(items) / len(cand)))
        idx = rng.permutation(len(items))[:k]
        take += [items[i] for i in idx]
    take = take[:n]
    sheet = []
    for r, p, ev in take:
        ctx = dict(zip(r.get("trace", {}).get("context_passages", []),
                       r.get("trace", {}).get("context_chunks", [])))
        bukti = []
        for i, e in enumerate(ev[:3], 1):
            pid = e.get("passage_id", "")
            txt = chunks.get(ctx.get(pid, ""), "") or (ptext.get(pid, "") if pid in ptext.index else "")
            txt = normalize_numbers(" ".join(str(txt).split()))[:900] or "(passage tidak ditemukan di korpus)"
            bukti.append(f"[{i}] {pid} (rilis {e.get('release_date', '')}): {txt}")
        sheet.append({"claim_id": r["claim_id"], "claim_text": gold.at[r["claim_id"], "claim_text"],
                      "as_of": gold.at[r["claim_id"], "as_of"], "verdict_sistem": p["verdict"],
                      "rationale": p["rationale"], "bukti_dikutip": "\n\n".join(bukti),
                      "support": "", "catatan": ""})
    df = pd.DataFrame(sheet).sample(frac=1, random_state=a.seed)        # urutan acak
    for who in ("A", "B"):
        df.to_csv(out / f"sheet_{who}.csv", index=False, encoding="utf-8-sig")
    (out / "sample_ids.json").write_text(json.dumps({"run": str(run), "seed": a.seed, "n": len(df),
                                                     "claim_ids": df["claim_id"].tolist()}, indent=1))
    print(f"[make] {len(df)} item ({df.verdict_sistem.value_counts().to_dict()}) -> {out}/sheet_A.csv, sheet_B.csv")


def kappa(a, b, weights=None):
    a, b = np.asarray(a), np.asarray(b)
    k = len(LEVELS)
    o = np.zeros((k, k))
    for x, y in zip(a, b):
        o[x, y] += 1
    o /= o.sum()
    e = np.outer(o.sum(1), o.sum(0))
    w = np.ones((k, k)) - np.eye(k) if weights is None else np.array([[((i - j) / (k - 1)) ** 2 for j in range(k)] for i in range(k)])
    return float(1 - (w * o).sum() / (w * e).sum()) if (w * e).sum() else 1.0


def score(a):
    d = Path(a.dir)
    A = pd.read_csv(d / "sheet_A.csv", dtype={"claim_id": str}).set_index("claim_id")
    B = pd.read_csv(d / "sheet_B.csv", dtype={"claim_id": str}).set_index("claim_id").loc[A.index]
    for name, s in (("A", A), ("B", B)):
        bad = s[~s["support"].isin(LEVELS)].index.tolist()
        if bad:
            raise SystemExit(f"Lembar {name}: kolom support kosong/tidak valid untuk {bad[:5]}...")
    sa, sb = A["support"].astype(int), B["support"].astype(int)
    meta = json.loads((d / "sample_ids.json").read_text())
    run = Path(meta["run"])
    items = pd.read_csv(run / "item_scores.csv", dtype={"claim_id": str}).set_index("claim_id").loc[A.index]
    agree = sa == sb
    res = {"n": len(A), "agreement": round(float(agree.mean()), 3),
           "cohen_kappa": round(kappa(sa, sb), 3), "weighted_kappa": round(kappa(sa, sb, "quadratic"), 3),
           "disagreements": A.index[~agree].tolist()}
    # skor resmi dari lembar adjudikasi bila ada, selain itu rata-rata dua penilai
    adj = d / "sheet_adjudicated.csv"
    if adj.exists():
        fin = pd.read_csv(adj, dtype={"claim_id": str}).set_index("claim_id").loc[A.index]["support"].astype(int)
        res["source"] = "adjudikasi"
    else:
        fin = (sa + sb) / 2
        res["source"] = "rata-rata dua penilai (belum adjudikasi)"
    res.update({"rationale_support_mean_0to2": round(float(fin.mean()), 3),
                "rationale_support_rate": round(float((fin / 2).mean()), 3),
                "fully_supported_share": round(float((fin == 2).mean()), 3),
                "unsupported_share": round(float((fin == 0).mean()), 3),
                "support_rate_when_verdict_correct": round(float((fin[items["correct"]] / 2).mean()), 3)
                if items["correct"].any() else None,
                "support_rate_when_verdict_wrong": round(float((fin[~items["correct"]] / 2).mean()), 3)
                if (~items["correct"]).any() else None})
    (d / "rationale_support.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--run", required=True)
    m.add_argument("--n", type=int, default=50)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--dir", required=True)
    a = ap.parse_args(argv)
    make(a) if a.cmd == "make" else score(a)


if __name__ == "__main__":
    main()
