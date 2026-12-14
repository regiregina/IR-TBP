"""Cek kebocoran antar split: event_id bersama, near-duplicate claim_text, as_of di luar jendela."""
import argparse
import json
import re
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import CLAIMS, DEV_TEST_START, TRAIN_END  # noqa: E402


def shingles(text, n=3):
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def load(p):
    p = Path(p)
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def check(splits, threshold=0.8, n=3):
    problems = []
    for name, rows in splits.items():
        for r in rows:
            if name == "train" and r["as_of"] > TRAIN_END:
                problems.append(f"{name}/{r['claim_id']}: as_of {r['as_of']} setelah {TRAIN_END}")
            if name in ("dev", "test") and r["as_of"] < DEV_TEST_START:
                problems.append(f"{name}/{r['claim_id']}: as_of {r['as_of']} sebelum {DEV_TEST_START}")
    for (na, ra), (nb, rb) in combinations(splits.items(), 2):
        shared = {r["event_id"] for r in ra} & {r["event_id"] for r in rb}
        problems += [f"event_id {e} ada di {na} dan {nb}" for e in sorted(shared)]
        sa = [(r["claim_id"], shingles(r["claim_text"], n)) for r in ra]
        sb = [(r["claim_id"], shingles(r["claim_text"], n)) for r in rb]
        for ia, xa in sa:
            for ib, xb in sb:
                j = jaccard(xa, xb)
                if j >= threshold:
                    problems.append(f"near-dup {na}/{ia} ~ {nb}/{ib} (Jaccard {j:.2f})")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(CLAIMS))
    ap.add_argument("--threshold", type=float, default=0.8)
    a = ap.parse_args()
    splits = {n: load(Path(a.dir) / f"{f}.jsonl") for n, f in
              [("train", "train_auto"), ("dev", "dev"), ("test", "test")]}
    splits = {k: v for k, v in splits.items() if v}
    print({k: len(v) for k, v in splits.items()})
    problems = check(splits, a.threshold)
    for p in problems[:60]:
        print(" -", p)
    print("Tidak ada kebocoran." if not problems else f"{len(problems)} masalah.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
