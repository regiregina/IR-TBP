"""Lembar anotasi buta. Hanya claim_id, claim_text, as_of yang ditampilkan; kolom isian kosong.
Urutan diacak berbeda untuk tiap anotator. Label, slice, conflict_type tidak pernah keluar."""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ANNOTATION  # noqa: E402
from phase_2_benchmark_construction.schema import visible  # noqa: E402

FILL = ["label", "atoms", "evidence_passage_ids", "catatan"]


def export(rows, out_path, seed):
    rows = [visible(r) for r in rows]
    random.Random(seed).shuffle(rows)
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["claim_id", "claim_text", "as_of"] + FILL)
        w.writeheader()
        for r in rows:
            w.writerow({**r, **{k: "" for k in FILL}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("claims")
    ap.add_argument("--out-dir", default=str(ANNOTATION))
    ap.add_argument("--annotators", default="A,B")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rows = [json.loads(x) for x in Path(a.claims).read_text(encoding="utf-8").splitlines() if x.strip()]
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    stem = Path(a.claims).stem
    for i, name in enumerate(a.annotators.split(",")):
        p = Path(a.out_dir) / f"{stem}_{name}.csv"
        export(rows, p, a.seed + i)
        print("ditulis:", p)


if __name__ == "__main__":
    main()
