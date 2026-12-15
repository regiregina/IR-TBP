"""Kalibrasi ambang skor kecukupan bukti B4 di DEV (tanpa LLM, hanya retriever B3).

    python -m src.eval.calibrate_sufficiency --config configs/b4.yaml

Untuk setiap klaim dev: skor reranker tertinggi dengan kueri = teks klaim. Ambang dipilih
yang paling baik memisahkan klaim answerable (gold != NEI) dari klaim NEI (balanced accuracy).
Hanya dipakai di dev; hasilnya ditulis manual ke configs/b4.yaml dan dicatat di laporan.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import yaml

from src.eval.data import load_gold, load_visible
from src.retrieval.hybrid import HybridRetriever
from src.systems.b2 import index_dir


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    r = cfg["retrieval"]
    ret = HybridRetriever(index_dir(cfg), reranker=r.get("reranker"), n_first=r.get("n_first", 50),
                          n_rerank=r.get("n_rerank", 30), rrf_k=r.get("rrf_k", 60))
    vis, gold = load_visible("dev"), load_gold("dev")
    s, y = [], []
    for row in vis.itertuples(index=False):
        res = ret.search(row.claim_text, row.as_of, k=5)
        s.append(float(res["score"].max()) if len(res) else 0.0)
        y.append(gold.at[row.claim_id, "label"] != "NOT_ENOUGH_EVIDENCE")
    s, y = np.array(s), np.array(y)
    print(f"answerable n={y.sum()} skor median={np.median(s[y]):.3f} | NEI n={(~y).sum()} median={np.median(s[~y]):.3f}")
    best = max(np.unique(s), key=lambda t: ((s[y] >= t).mean() + (s[~y] < t).mean()) / 2)
    ba = ((s[y] >= best).mean() + (s[~y] < best).mean()) / 2
    print(f"ambang terbaik = {best:.3f} (balanced accuracy {ba:.3f})")
    for t in (0.05, 0.1, 0.2, 0.3, 0.5, best):
        print(f"  tau={t:.3f}: answerable lolos {(s[y] >= t).mean():.2f}, NEI tertahan {(s[~y] < t).mean():.2f}")


if __name__ == "__main__":
    main()
