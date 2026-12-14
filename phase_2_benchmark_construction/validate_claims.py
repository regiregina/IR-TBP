"""Validasi berkas klaim: skema, duplikat, aturan temporal per split, komposisi dev/test."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DEV_TEST_START, TRAIN_END  # noqa: E402
from phase_2_benchmark_construction.schema import Claim  # noqa: E402

TEST_TARGET = {"easy": 30, "multi_hop": 30, "conflict": 30, "no_evidence": 20}
TEST_CONFLICT = {"temporal_bi": 12, "cross_source": 18}


def load(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def validate(rows, split):
    errors, claims = [], []
    for i, r in enumerate(rows, 1):
        try:
            claims.append(Claim(**r))
        except Exception as e:  # noqa: BLE001
            errors.append(f"baris {i} ({r.get('claim_id')}): {str(e).splitlines()[-1]}")
    ids = Counter(c.claim_id for c in claims)
    errors += [f"claim_id ganda: {k}" for k, v in ids.items() if v > 1]
    pair = Counter((c.claim_text, c.as_of) for c in claims)
    errors += [f"klaim+as_of ganda: {k[0][:50]}" for k, v in pair.items() if v > 1]
    for c in claims:
        if split == "train" and c.as_of > TRAIN_END:
            errors.append(f"{c.claim_id}: as_of {c.as_of} melewati {TRAIN_END}")
        if split in ("dev", "test") and c.as_of < DEV_TEST_START:
            errors.append(f"{c.claim_id}: as_of {c.as_of} sebelum {DEV_TEST_START}")
    return claims, errors


def composition(claims, split):
    by_slice = Counter(c.slice for c in claims)
    by_conf = Counter(c.conflict_type for c in claims if c.slice == "conflict")
    print("slice:", dict(by_slice), "| conflict_type:", dict(by_conf), "| label:", dict(Counter(c.label for c in claims)))
    print("topic:", dict(Counter(c.topic for c in claims)), "| event_id unik:", len({c.event_id for c in claims}))
    if split == "test":
        warn = [f"slice {k}: {by_slice.get(k, 0)} (target {v})" for k, v in TEST_TARGET.items() if by_slice.get(k, 0) != v]
        warn += [f"conflict {k}: {by_conf.get(k, 0)} (target {v})" for k, v in TEST_CONFLICT.items() if by_conf.get(k, 0) != v]
        if len(claims) != 110:
            warn.append(f"jumlah {len(claims)} (target 110)")
        print("Komposisi test:", "sesuai target" if not warn else warn)
    if split == "dev" and len(claims) != 50:
        print(f"Dev: {len(claims)} klaim (target 50)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--split", choices=["train", "dev", "test"], required=True)
    a = ap.parse_args()
    claims, errors = validate(load(a.path), a.split)
    print(f"{len(claims)} klaim valid, {len(errors)} masalah")
    for e in errors[:50]:
        print(" -", e)
    composition(claims, a.split)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
