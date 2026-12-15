"""Uji statistik: bootstrap CI 95% Macro-F1 dan McNemar berpasangan.

Klaim "lebih baik" di laporan hanya boleh dipakai bila CI selisih tidak memuat 0
atau McNemar p < 0,05 (definisi di laporan).
"""
from __future__ import annotations

from math import comb

import numpy as np

from .metrics import macro_f1


def bootstrap_ci(gold, pred, n_boot=2000, seed=0, alpha=0.05):
    gold, pred = np.asarray(gold), np.asarray(pred)
    rng = np.random.default_rng(seed)
    n = len(gold)
    vals = [macro_f1(gold[i], pred[i]) for i in (rng.integers(0, n, n) for _ in range(n_boot))]
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(macro_f1(gold, pred)), float(lo), float(hi)


def bootstrap_diff(gold, pred_a, pred_b, n_boot=2000, seed=0, alpha=0.05):
    """CI selisih Macro-F1 (B - A) pada item yang sama."""
    gold, a, b = map(np.asarray, (gold, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    n = len(gold)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        diffs.append(macro_f1(gold[i], b[i]) - macro_f1(gold[i], a[i]))
    lo, hi = np.nanpercentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(macro_f1(gold, b) - macro_f1(gold, a)), float(lo), float(hi)


def mcnemar(correct_a, correct_b):
    """McNemar exact (binomial dua sisi). Kembalikan (b01, b10, p)."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    b01 = int((a & ~b).sum())    # A benar, B salah
    b10 = int((~a & b).sum())    # A salah, B benar
    n = b01 + b10
    if n == 0:
        return b01, b10, 1.0
    k = min(b01, b10)
    p = sum(comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return b01, b10, min(1.0, p)
