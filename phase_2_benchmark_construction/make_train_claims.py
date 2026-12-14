"""Klaim train semi-otomatis dari rantai keputusan RDG (source_register.csv).

Per keputusan RDG ke-i (<= 2021) dibuat lima klaim:
  level_S    suku bunga pada as_of setelah keputusan = nilai sebenarnya       -> SUPPORTED
  level_R    nilai salah                                                       -> REFUTED
  event_S    "Pada RDG <bulan>, BI <menaikkan/menurunkan/mempertahankan> ..."  -> SUPPORTED (as_of setelah rilis)
  event_R    aksi/angka salah                                                  -> REFUTED
  event_NEI  klaim event_S yang sama, as_of sebelum rilis                      -> NOT_ENOUGH_EVIDENCE (belum_terbit)
Semua klaim satu keputusan berbagi event_id = rdg_<tanggal>. Deterministik untuk seed yang sama.
"""
import argparse
import json
import random
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import CLAIMS, REGISTER, TRAIN_END  # noqa: E402
from phase_2_benchmark_construction.schema import Claim  # noqa: E402

BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus",
         "September", "Oktober", "November", "Desember"]
BI_RATE, RR7 = "BI Rate", "BI 7-Day Reverse Repo Rate"   # BI-Rate (2023+) = nama baru deret modern
LEVEL_TEMPLATES = [
    "Pada {tgl}, {name} berada di level {val}.",
    "Per {tgl}, {name} sebesar {val}.",
    "Suku bunga kebijakan Bank Indonesia ({name}) tercatat {val} pada {tgl}.",
]


def fmt_date(iso: str) -> str:
    y, m, d = iso.split("-")
    return f"{int(d)} {BULAN[int(m) - 1]} {y}"


def fmt_rate(v: float) -> str:
    return f"{v:.2f}".replace(".", ",") + "%"


def add_days(iso: str, n: int) -> str:
    return (date.fromisoformat(iso) + timedelta(days=n)).isoformat()


def _num(x):
    x = str(x).strip().replace(",", ".")
    return float(x) if x else None


def canon_name(raw: str) -> str:
    """BI7DRR / BI 7-Day Reverse Repo Rate -> satu nama; 'BI-Rate' (nama baru) dan 'BI Rate' (lama) dipertahankan."""
    r = raw.strip()
    if r.upper().replace(" ", "") == "BI7DRR" or "reverse repo" in r.lower():
        return RR7
    return r


def load_decisions(register_path) -> list:
    """Satu baris per keputusan RDG. Dua deret: 'legacy' (BI Rate, sebelum 19 Agustus 2016) dan 'modern'
    (BI7DRR, kemudian dinamai ulang BI-Rate). Aksi (naik/turun/tetap) dibandingkan dalam deret yang sama."""
    df = pd.read_csv(register_path, dtype=str).fillna("")
    d = df[df["is_rdg_decision"].str.lower() == "true"].sort_values("release_date")
    out, prev = [], {"legacy": None, "modern": None}
    for r in d.itertuples():
        name = canon_name(r.rate_name)
        series = "legacy" if name == BI_RATE else "modern"
        pol = _num(r.policy_rate)
        v7 = _num(r.bi7drr_value) if r.bi7drr_value else (pol if series == "modern" else None)
        vbi = _num(r.bi_rate_value) if r.bi_rate_value else (pol if series == "legacy" else None)
        before = prev[series]
        action = None if before is None else ("tetap" if pol == before else ("naik" if pol > before else "turun"))
        out.append(dict(date=r.release_date, doc_id=r.doc_id, name=name, series=series, rate=pol,
                        prev_rate=before, action=action))
        if v7 is not None:
            prev["modern"] = v7
        if vbi is not None:
            prev["legacy"] = vbi
    return out


def event_text(action, rate, name, d):
    rdg = f"RDG {BULAN[int(d[5:7]) - 1]} {d[:4]}"
    if action == "naik":
        return f"Pada {rdg}, Bank Indonesia menaikkan {name} menjadi {fmt_rate(rate)}."
    if action == "turun":
        return f"Pada {rdg}, Bank Indonesia menurunkan {name} menjadi {fmt_rate(rate)}."
    return f"Pada {rdg}, Bank Indonesia mempertahankan {name} di level {fmt_rate(rate)}."


def wrong_rate(true, history, rng):
    cands = sorted({h for h in history if h != true and abs(h - true) <= 1.0})
    near = [c for c in cands if abs(c - true) <= 0.5] or cands
    if near:
        return rng.choice(near)
    return round(true + 0.25, 2)


def wrong_action(action, rng):
    return rng.choice([a for a in ("naik", "turun", "tetap") if a != action])


def atoms_level(name, val, as_of):
    return [{"subject": name, "predicate": "level", "object": f"{val:.2f}", "time": as_of}]


def atoms_event(name, action, rate, d):
    return [{"subject": name, "predicate": "decision_action", "object": action, "time": d},
            {"subject": name, "predicate": "level_after_decision", "object": f"{rate:.2f}", "time": d}]


def build(decisions, seed=1, train_end=TRAIN_END):
    rng = random.Random(seed)
    rows, history = [], []
    for i, dec in enumerate(decisions):
        d = dec["date"]
        history.append(dec["rate"])
        if d > train_end:
            break
        nxt = decisions[i + 1]["date"] if i + 1 < len(decisions) else add_days(d, 45)
        prv = decisions[i - 1]["date"] if i > 0 else None
        gap = (date.fromisoformat(nxt) - date.fromisoformat(d)).days
        cap = max(0, min(gap - 1, 25, (date.fromisoformat(train_end) - date.fromisoformat(d)).days))
        eid = f"rdg_{d}"
        name, rate = dec["name"], dec["rate"]

        def clamp(x):
            return min(x, train_end)

        def base(text, as_of, label, atoms, slice_, tpl, docs, nei=""):
            return dict(claim_text=text, as_of=clamp(as_of), label=label, gold_atoms=atoms, topic="moneter",
                        slice=slice_, conflict_type="none", event_id=eid, nei_reason=nei,
                        author="script", guideline_version="v1", source_doc_ids=docs, template=tpl)

        tpl_text = rng.choice(LEVEL_TEMPLATES)
        as_of = add_days(d, rng.randint(1, cap)) if cap >= 1 else d
        rows.append(base(tpl_text.format(tgl=fmt_date(as_of), name=name, val=fmt_rate(rate)), as_of,
                         "SUPPORTED", atoms_level(name, rate, as_of), "easy", "level_S", [dec["doc_id"]]))
        wr = wrong_rate(rate, history, rng)
        as_of = add_days(d, rng.randint(1, cap)) if cap >= 1 else d
        rows.append(base(tpl_text.format(tgl=fmt_date(as_of), name=name, val=fmt_rate(wr)), as_of,
                         "REFUTED", atoms_level(name, wr, as_of), "easy", "level_R", [dec["doc_id"]]))
        if dec["action"] is None:
            continue
        act = dec["action"]
        text = event_text(act, rate, name, d)
        as_of = add_days(d, rng.randint(0, cap)) if cap >= 0 else d
        rows.append(base(text, as_of, "SUPPORTED", atoms_event(name, act, rate, d), "easy", "event_S", [dec["doc_id"]]))
        wa = wrong_action(act, rng)
        base_rate = dec["prev_rate"] if dec["prev_rate"] is not None else rate
        wrate = base_rate if wa == "tetap" else round(base_rate + (0.25 if wa == "naik" else -0.25), 2)
        as_of = add_days(d, rng.randint(0, cap)) if cap >= 0 else d
        rows.append(base(event_text(wa, wrate, name, d), as_of, "REFUTED",
                         atoms_event(name, wa, wrate, d), "easy", "event_R", [dec["doc_id"]]))
        lo = add_days(prv, 1) if prv else add_days(d, -12)
        before = add_days(d, -rng.randint(3, 12))
        before = max(before, lo)
        if before >= d:
            before = add_days(d, -1)
        rows.append(base(text, before, "NOT_ENOUGH_EVIDENCE", atoms_event(name, act, rate, d),
                         "no_evidence", "event_NEI", [], nei="belum_terbit"))
    rows.sort(key=lambda r: (r["as_of"], r["template"], r["claim_text"]))
    for n, r in enumerate(rows, 1):
        r["claim_id"] = f"tr-{n:04d}"
    return [Claim(**r).model_dump() for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--register", default=str(REGISTER))
    ap.add_argument("--out", default=str(CLAIMS / "train_auto.jsonl"))
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    claims = build(load_decisions(a.register), seed=a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for c in claims:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    s = pd.Series([c["label"] for c in claims]).value_counts().to_dict()
    print(f"{len(claims)} klaim -> {a.out} | label: {s}")


if __name__ == "__main__":
    main()
