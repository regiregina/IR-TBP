"""Satu perintah untuk satu run:

    python -m src.eval.run --config configs/b0.yaml --split dev --seed 1

Hasil di runs/<run_id>/:
    outputs.jsonl     keluaran mentah + hasil parse per item (resumable: item yang sudah ada dilewati)
    manifest.json     konfigurasi, model, hash prompt, versi korpus/benchmark, seed, waktu, git
    item_scores.csv   skor per item (gabungan dengan gold, hanya setelah run selesai)
    metrics.json      ringkasan + CI bootstrap Macro-F1
    metrics_by_group.csv  per slice / topic / conflict_type / sumber bukti

Untuk menghitung ulang metrik tanpa menjalankan model: tambahkan --score-only.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import pandas as pd
import yaml

from . import manifest as mf
from .contract import parse
from .data import ROOT, load_gold, load_qrels, load_visible
from .metrics import aggregate, by_group, item_scores
from .stats import bootstrap_ci

RUNS = ROOT / "runs"


def run_id_for(cfg, split, seed):
    return f"{cfg['name']}_{split}_s{seed}"


def read_outputs(path: Path) -> pd.DataFrame:
    """Baca outputs.jsonl; bila satu klaim tercatat lebih dari sekali, pakai baris terakhir."""
    if not path.exists():
        return pd.DataFrame(columns=["claim_id"])
    df = pd.read_json(path, lines=True, dtype={"claim_id": str})
    return df.drop_duplicates("claim_id", keep="last").reset_index(drop=True)


def _is_oom(e: Exception) -> bool:
    return "out of memory" in str(e).lower() or type(e).__name__ == "OutOfMemoryError"


def generate(cfg, split, seed, out_dir: Path, limit=None):
    from src.systems.base import load_system

    visible = load_visible(split)                       # HANYA 3 kolom
    if limit:
        visible = visible.head(limit)
    out_path = out_dir / "outputs.jsonl"
    prev = read_outputs(out_path)
    # item yang gagal karena error SISTEM (bukan output model) dijalankan ulang saat resume
    if "error" in prev:
        prev = prev[prev["error"].isna()]
    done = set(prev["claim_id"])
    todo = visible[~visible.claim_id.isin(done)]
    print(f"[run] {len(done)} item sudah ada, {len(todo)} akan dijalankan")
    if todo.empty:
        return
    system = load_system({**cfg, "split": split}, seed)
    man_path = out_dir / "manifest.json"
    info = system.info()
    if not man_path.exists():
        mf.write(man_path, mf.build(cfg, split, seed, out_dir.name, info))
    else:                                                # resume: prompt/model harus identik
        old = json.loads(man_path.read_text(encoding="utf-8"))
        for k in ("prompt_sha256", "prompt_bundle_sha256", "model", "adapter", "dtype"):
            if k in info and k in old and old[k] != info[k]:
                raise SystemExit(f"[run] {k} berbeda dengan run yang sudah ada di {out_dir}. "
                                 "Ganti 'name' di config atau hapus folder run lama.")
    with open(out_path, "a", encoding="utf-8") as f:
        for i, row in enumerate(todo.itertuples(index=False), 1):
            t0 = time.time()
            rec = {"claim_id": row.claim_id, "as_of_input": row.as_of}
            try:
                r = system.verify(row.claim_id, row.claim_text, row.as_of)
                parsed, err = parse(r.get("raw", ""))
                rec.update({"raw": r.get("raw", ""), "retrieved": r.get("retrieved", []),
                            "tokens_in": r.get("tokens_in"), "tokens_out": r.get("tokens_out"),
                            "trace": r.get("trace", {}), "repaired": False, "parse_error": err})
                if parsed is None:
                    fix = system.repair(row.claim_id, row.claim_text, row.as_of, rec["raw"], err)
                    if fix is not None:
                        parsed, err2 = parse(fix.get("raw", ""))
                        rec.update({"raw_repair": fix.get("raw", ""), "repaired": True,
                                    "parse_error": err2 if parsed is None else f"diperbaiki: {err}"})
                        for k in ("tokens_in", "tokens_out"):
                            if fix.get(k) is not None and rec.get(k) is not None:
                                rec[k] += fix[k]
                rec["parsed"] = parsed.model_dump() if parsed else None
            except Exception as e:                       # error sistem dicatat, tidak menghentikan run
                if _is_oom(e):
                    raise SystemExit("[run] GPU kehabisan memori (OOM). Restart session Colab lalu jalankan "
                                     "ulang; item yang sudah selesai tidak diulang.") from e
                rec.update({"raw": "", "parsed": None, "error": f"{type(e).__name__}: {e}",
                            "traceback": traceback.format_exc()[-2000:]})
            rec["latency_s"] = round(time.time() - t0, 3)
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            f.flush()                                    # aman bila Colab putus di tengah
            print(f"[{i}/{len(todo)}] {row.claim_id} -> "
                  f"{rec['parsed']['verdict'] if rec.get('parsed') else 'SCHEMA_FAILURE'} "
                  f"({rec['latency_s']}s)")


def score(split, out_dir: Path):
    outputs = read_outputs(out_dir / "outputs.jsonl")
    gold = load_gold(split)                              # gold baru dibaca di sini
    visible_ids = set(load_visible(split).claim_id)
    missing = visible_ids - set(outputs.claim_id)
    if missing:
        print(f"[score] PERINGATAN: {len(missing)} item belum punya output; metrik hanya parsial")
    s = item_scores(outputs, gold, load_qrels())
    s.to_csv(out_dir / "item_scores.csv", index=False)
    g = by_group(s)
    g.to_csv(out_dir / "metrics_by_group.csv", index=False)
    summary = aggregate(s)
    f1, lo, hi = bootstrap_ci(s.gold.tolist(), s.pred.tolist())
    summary["macro_f1_ci95"] = [round(lo, 4), round(hi, 4)]
    summary["complete"] = not missing
    mf.write(out_dir / "metrics.json", summary)
    man = out_dir / "manifest.json"
    if man.exists():
        m = json.loads(man.read_text(encoding="utf-8"))
        m["scored_at"] = mf.now()
        m["n_outputs"] = len(outputs)
        mf.write(man, m)
    return summary, g


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="hanya N item pertama (uji cepat)")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--runs-dir", default=str(RUNS))
    ap.add_argument("--allow-test", action="store_true",
                    help="buka split test (HANYA untuk run akhir setelah sistem dibekukan)")
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    if a.split == "test" and not (cfg.get("allow_test", False) or a.allow_test):
        raise SystemExit("Split test dikunci. Pakai --allow-test HANYA untuk run akhir setelah sistem dibekukan.")
    if a.split == "test":
        cfg = {**cfg, "test_unlocked_by": "cli --allow-test" if a.allow_test else "config allow_test"}
    out_dir = Path(a.runs_dir) / (run_id_for(cfg, a.split, a.seed) + (f"_limit{a.limit}" if a.limit else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    if not a.score_only:
        generate(cfg, a.split, a.seed, out_dir, a.limit)
    summary, g = score(a.split, out_dir)
    cols = ["group", "value", "n", "accuracy", "macro_f1", "false_confident_rate",
            "false_refusal_rate", "temporal_accuracy", "evidence_recall", "citation_precision"]
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(g[[c for c in cols if c in g]].to_string(index=False))
    print(f"[run] selesai -> {out_dir}")


if __name__ == "__main__":
    main()
