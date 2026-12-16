"""Rekap metrik banyak run menjadi satu tabel (Markdown + CSV) untuk laporan.

    python -m src.eval.summarize --runs-dir /content/drive/MyDrive/IR-TBP-runs --split test

Run dengan beberapa seed (nama sama, akhiran _s1/_s2/_s3) dirata-rata dan diberi simpangan baku.
Run uji cepat (_limit*) diabaikan.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

COLS = ["macro_f1", "accuracy", "false_confident_rate", "false_refusal_rate", "temporal_accuracy",
        "evidence_recall", "citation_precision", "recall@10", "ndcg@10", "latency_p50", "tokens_in_mean"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rows = []
    for d in sorted(Path(a.runs_dir).iterdir()):
        m = re.fullmatch(rf"(.+)_{a.split}_s(\d+)", d.name)
        if not m or not (d / "metrics.json").exists():
            continue
        met = json.loads((d / "metrics.json").read_text())
        if not met.get("complete", False):
            print(f"[lewati] {d.name}: belum lengkap")
            continue
        rows.append({"config": m.group(1), "seed": int(m.group(2)), **{c: met.get(c) for c in COLS},
                     "ci_lo": met.get("macro_f1_ci95", [None, None])[0], "ci_hi": met.get("macro_f1_ci95", [None, None])[1]})
    if not rows:
        raise SystemExit("Tidak ada run lengkap untuk split ini.")
    df = pd.DataFrame(rows)
    g = df.groupby("config")
    tab = g[COLS].mean().round(3)
    tab.insert(0, "n_seed", g.size())
    tab.insert(2, "macro_f1_sd", g["macro_f1"].std().round(3))
    one = g.first()
    tab.insert(3, "ci95_seed1", [f"[{lo:.3f}; {hi:.3f}]" for lo, hi in zip(one["ci_lo"], one["ci_hi"])])
    tab = tab.sort_values("macro_f1", ascending=False)
    out = Path(a.out or Path(a.runs_dir) / f"summary_{a.split}")
    tab.to_csv(f"{out}.csv")
    try:
        md = tab.to_markdown()
    except ImportError:                                   # tabulate tidak terpasang
        md = tab.to_string()
    Path(f"{out}.md").write_text(md, encoding="utf-8")
    print(tab.to_string())
    print(f"\n-> {out}.csv / .md")


if __name__ == "__main__":
    main()
