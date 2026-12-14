"""Cohen's kappa dua anotator + daftar ketidaksepakatan untuk adjudikasi.

Pemakaian: python kappa.py A.csv B.csv [--out adjudication.csv]
Kolom wajib: claim_id, label (SUPPORTED / REFUTED / NOT_ENOUGH_EVIDENCE).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ADJUDICATION  # noqa: E402

LABELS = ["SUPPORTED", "REFUTED", "NOT_ENOUGH_EVIDENCE"]


def compare(a: pd.DataFrame, b: pd.DataFrame):
    m = a[["claim_id", "claim_text", "as_of", "label"]].merge(
        b[["claim_id", "label"]], on="claim_id", suffixes=("_A", "_B"))
    bad = m[~m.label_A.isin(LABELS) | ~m.label_B.isin(LABELS)]
    if len(bad):
        raise ValueError(f"{len(bad)} baris berlabel kosong/tidak sah, mis. {bad.claim_id.iloc[0]}")
    kappa = cohen_kappa_score(m.label_A, m.label_B, labels=LABELS)
    cm = pd.DataFrame(confusion_matrix(m.label_A, m.label_B, labels=LABELS), index=LABELS, columns=LABELS)
    return m, kappa, cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--out", default=str(ADJUDICATION / "disagreements.csv"))
    x = ap.parse_args()
    A = pd.read_csv(x.a, dtype=str).fillna("")
    B = pd.read_csv(x.b, dtype=str).fillna("")
    m, kappa, cm = compare(A, B)
    dis = m[m.label_A != m.label_B].assign(label_final="", alasan="")
    Path(x.out).parent.mkdir(parents=True, exist_ok=True)
    dis.to_csv(x.out, index=False, encoding="utf-8-sig")
    print(f"klaim dibandingkan: {len(m)} | sepakat: {len(m) - len(dis)} | kappa = {kappa:.3f}")
    print(cm)
    print(f"ketidaksepakatan -> {x.out}")
    if kappa < 0.6:
        print("PERINGATAN: kappa < 0,6. Revisi pedoman dan ulangi pilot sebelum lanjut.")


if __name__ == "__main__":
    main()
