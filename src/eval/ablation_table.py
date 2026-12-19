"""Tabel ablasi: metrik utama + latensi p50/p95 + selisih terhadap run acuan (McNemar + CI bootstrap).

    python -m src.eval.ablation_table --runs-dir $RUNS --split dev --ref b3v3 \
        --runs a2_bm25_dev a2_dense_dev a2_hybrid_norerank_dev b3v3 a7_k2_dev a7_k10_dev

Nama run = nama config (tanpa akhiran _<split>_s<seed>). Keluaran: ablation_<split>.md dan .csv di runs-dir.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .stats import bootstrap_diff, mcnemar

COLS = ["macro_f1", "false_confident_rate", "false_refusal_rate", "temporal_accuracy", "evidence_recall",
        "recall@10", "ndcg@10", "tokens_in_mean"]


def latency(d: Path):
    p = d / "outputs.jsonl"
    if not p.exists():
        return None, None
    v = [json.loads(l).get("latency_s") for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    v = [x for x in v if x is not None]
    return (float(np.percentile(v, 50)), float(np.percentile(v, 95))) if v else (None, None)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ref", required=True, help="nama run acuan, mis. b3v3")
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args(argv)
    R = Path(a.runs_dir)
    path = lambda n: R / f"{n}_{a.split}_s{a.seed}"        # noqa: E731
    ref = pd.read_csv(path(a.ref) / "item_scores.csv", dtype={"claim_id": str}).set_index("claim_id")
    rows = []
    for n in a.runs:
        d = path(n)
        if not (d / "metrics.json").exists():
            print(f"[lewati] {n}: belum ada metrics.json")
            continue
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        if not m.get("complete", False):
            print(f"[lewati] {n}: belum lengkap")
            continue
        p50, p95 = latency(d)
        row = {"run": n, **{c: m.get(c) for c in COLS}, "ci95_macro_f1": m.get("macro_f1_ci95"),
               "latency_p50": p50, "latency_p95": p95}
        if n != a.ref:
            s = pd.read_csv(d / "item_scores.csv", dtype={"claim_id": str}).set_index("claim_id")
            ids = ref.index.intersection(s.index)
            diff, lo, hi = bootstrap_diff(ref.loc[ids].gold.tolist(), ref.loc[ids].pred.tolist(), s.loc[ids].pred.tolist())
            _, _, p = mcnemar(ref.loc[ids].correct.tolist(), s.loc[ids].correct.tolist())
            row.update({"delta_f1_vs_ref": round(diff, 4), "ci_delta": [round(lo, 4), round(hi, 4)], "mcnemar_p": round(p, 4)})
        rows.append(row)
    df = pd.DataFrame(rows)
    out = R / f"ablation_{a.split}"
    df.to_csv(str(out) + ".csv", index=False)
    show = df.copy()
    for c in show.select_dtypes("number"):
        show[c] = show[c].round(3)
    Path(str(out) + ".md").write_text(show.to_markdown(index=False), encoding="utf-8")
    print(show.to_markdown(index=False))
    print(f"-> {out}.md / .csv")


if __name__ == "__main__":
    main()
