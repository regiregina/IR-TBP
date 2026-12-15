"""Run manifest: semua yang dibutuhkan untuk mereproduksi satu run."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .data import BENCH, ROOT
from paths import MANIFEST as CORPUS_MANIFEST


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git(*args) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def build(cfg: dict, split: str, seed: int, run_id: str, system_info: dict) -> dict:
    corpus = {}
    if Path(CORPUS_MANIFEST).exists():
        corpus = {"corpus_manifest_sha256": sha256_file(CORPUS_MANIFEST)}
    bench_manifest = BENCH / "manifest.json"
    return {
        "run_id": run_id,
        "config": cfg,
        "split": split,
        "seed": seed,
        "started_at": now(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "git_tags": _git("tag", "--points-at", "HEAD").split(),
        "benchmark_manifest_sha256": sha256_file(bench_manifest) if bench_manifest.exists() else "",
        "visible_file_sha256": sha256_file(BENCH / f"claims_{split}_visible.csv"),
        **corpus,
        "python": platform.python_version(),
        "platform": platform.platform(),
        **system_info,   # model, versi, prompt sha256, index, adapter, sampling, GPU
    }


def write(path: Path, data: dict):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
