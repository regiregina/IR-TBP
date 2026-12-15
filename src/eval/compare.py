"""Bandingkan dua run pada item yang sama (McNemar + CI selisih Macro-F1).

    python -m src.eval.compare runs/b0_dev_s1 runs/b1_dev_s1
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from .stats import bootstrap_diff, mcnemar


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    a = ap.parse_args(argv)
    A = pd.read_csv(f"{a.run_a}/item_scores.csv", dtype={"claim_id": str}).set_index("claim_id")
    B = pd.read_csv(f"{a.run_b}/item_scores.csv", dtype={"claim_id": str}).set_index("claim_id")
    ids = A.index.intersection(B.index)
    assert len(ids) == len(A) == len(B), "kedua run harus memuat item yang sama"
    A, B = A.loc[ids], B.loc[ids]
    d, lo, hi = bootstrap_diff(A.gold.tolist(), A.pred.tolist(), B.pred.tolist())
    b01, b10, p = mcnemar(A.correct.tolist(), B.correct.tolist())
    res = {"n": len(ids), "macro_f1_diff_b_minus_a": round(d, 4), "ci95": [round(lo, 4), round(hi, 4)],
           "mcnemar_a_only_correct": b01, "mcnemar_b_only_correct": b10, "mcnemar_p": round(p, 4),
           "signifikan": bool(p < 0.05 or lo > 0 or hi < 0)}
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
