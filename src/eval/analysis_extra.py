"""Analisis tambahan dari run yang sudah ada (tanpa GPU).

1) Uji halusinasi: sampel 30 keluaran per konfigurasi (terstratifikasi per slice, seed tetap), dengan indikator otomatis
   - sitasi_palsu   : passage yang dikutip tidak ada di korpus atau tidak ada di hasil retrieval yang tersedia untuk sistem
   - angka_tak_didukung : angka di rationale yang tidak muncul di klaim maupun di passage yang dikutip
   - kutipan_tak_cocok  : (bila ada `quote`) kutipan tidak ditemukan di teks passage
   Hasil juga ditulis ke CSV dengan kolom `penilaian_manual` (0 = tidak ada halusinasi, 1 = ada) untuk diisi dua penilai.

     python -m src.eval.analysis_extra halusinasi --runs-dir $RUNS --split test --configs b0v... b3v3 b4v3h2 b5v3 b6v3

2) Fairness per sumber bukti / topik / slice / jenis konflik: tabel metrik per kelompok untuk banyak konfigurasi + selisih terbesar.

     python -m src.eval.analysis_extra fairness --runs-dir $RUNS --split test --configs b2v3 b3v3 b4v3h2 b5v3 b6v3
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

NUM = re.compile(r"\d+(?:[.,]\d+)?")


def norm_num(s):
    return s.replace(".", "").replace(",", ".") if re.search(r"\d,\d", s) else s


def nums(text):
    return {norm_num(x).rstrip("0").rstrip(".") if "." in norm_num(x) else norm_num(x) for x in NUM.findall(text or "")}


def load_run(R, name, split, seed=1):
    d = Path(R) / f"{name}_{split}_s{seed}"
    out = pd.read_json(d / "outputs.jsonl", lines=True, dtype={"claim_id": str})
    out = out.drop_duplicates("claim_id", keep="last")
    sc = pd.read_csv(d / "item_scores.csv", dtype={"claim_id": str})
    return d, out, sc


def halusinasi(a):
    try:
        from src.systems.context import passage_text
        from src.eval.data import passage_meta
        tx, pm = passage_text(), passage_meta()
    except Exception as e:                              # noqa: BLE001
        raise SystemExit(f"Butuh korpus lokal/Colab (passage_text): {e}")
    allrows = []
    for n in a.configs:
        d, out, sc = load_run(a.runs_dir, n, a.split, a.seed)
        sc = sc.set_index("claim_id")
        samp = (sc.reset_index().groupby("slice", group_keys=False)
                .apply(lambda g: g.sample(min(len(g), max(1, round(30 * len(g) / len(sc)))), random_state=0)))
        samp = samp.head(30)
        for r in out[out.claim_id.isin(samp.claim_id)].itertuples(index=False):
            p = r.parsed if isinstance(r.parsed, dict) else None
            if p is None:
                allrows.append({"config": n, "claim_id": r.claim_id, "verdict": "SCHEMA_FAILURE", "sitasi_palsu": False,
                                "angka_tak_didukung": False, "kutipan_tak_cocok": False})
                continue
            cited = [e for e in (p.get("evidence_for") or []) + (p.get("evidence_against") or [])]
            avail = set(r.retrieved or [])
            fake = [e["passage_id"] for e in cited if e["passage_id"] not in pm.index or e["passage_id"] not in avail]
            ctext = " ".join(str(tx.get(e["passage_id"], "")) for e in cited)
            claim = sc.loc[r.claim_id, "claim_text"] if "claim_text" in sc else ""
            known = nums(ctext) | nums(claim) | nums(p.get("as_of", ""))
            unsup = sorted(x for x in nums(p.get("rationale", "")) if x not in known and len(x) > 2)
            badq = [e["passage_id"] for e in cited if e.get("quote") and " ".join(e["quote"].split())[:60]
                    not in " ".join(str(tx.get(e["passage_id"], "")).split())]
            allrows.append({"config": n, "claim_id": r.claim_id, "verdict": p["verdict"], "sitasi_palsu": bool(fake),
                            "angka_tak_didukung": bool(unsup), "kutipan_tak_cocok": bool(badq),
                            "detail": json.dumps({"sitasi": fake, "angka": unsup, "kutipan": badq}, ensure_ascii=False),
                            "rationale": p.get("rationale", ""), "penilaian_manual": ""})
    df = pd.DataFrame(allrows)
    out_dir = Path(a.runs_dir) / f"halusinasi_{a.split}"
    out_dir.mkdir(exist_ok=True)
    df.to_csv(out_dir / "sampel.csv", index=False)
    summ = (df.groupby("config")[["sitasi_palsu", "angka_tak_didukung", "kutipan_tak_cocok"]].mean().round(3)
            .assign(n=df.groupby("config").size()))
    summ["ada_indikator"] = df.assign(x=df[["sitasi_palsu", "angka_tak_didukung", "kutipan_tak_cocok"]].any(axis=1)) \
        .groupby("config")["x"].mean().round(3)
    summ.to_csv(out_dir / "ringkasan.csv")
    print(summ.to_markdown())
    print(f"-> {out_dir}")


def fairness(a):
    METR = ["macro_f1", "accuracy", "false_confident_rate", "false_refusal_rate"]
    rows = []
    for n in a.configs:
        g = pd.read_csv(Path(a.runs_dir) / f"{n}_{a.split}_s{a.seed}" / "metrics_by_group.csv")
        g = g[g["group"].isin(["evidence_source", "topic", "slice", "conflict_type"])]
        rows.append(g.assign(config=n))
    df = pd.concat(rows)
    piv = df.pivot_table(index=["group", "value", "n"], columns="config", values=METR[0]).round(3)
    gap = (df.groupby(["config", "group"])["macro_f1"].agg(lambda s: s.max() - s.min()).round(3).unstack("group"))
    out_dir = Path(a.runs_dir) / f"fairness_{a.split}"
    out_dir.mkdir(exist_ok=True)
    df.to_csv(out_dir / "per_kelompok_semua_metrik.csv", index=False)
    piv.to_csv(out_dir / "macro_f1_per_kelompok.csv")
    gap.to_csv(out_dir / "selisih_terbesar_macro_f1.csv")
    print("Macro-F1 per kelompok:\n" + piv.to_markdown())
    print("\nSelisih terbesar antar kelompok (Macro-F1):\n" + gap.to_markdown())
    print(f"-> {out_dir}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("halusinasi", "fairness"):
        s = sub.add_parser(name)
        s.add_argument("--runs-dir", required=True)
        s.add_argument("--split", default="test")
        s.add_argument("--seed", type=int, default=1)
        s.add_argument("--configs", nargs="+", required=True)
    a = ap.parse_args(argv)
    {"halusinasi": halusinasi, "fairness": fairness}[a.cmd](a)


if __name__ == "__main__":
    main()
