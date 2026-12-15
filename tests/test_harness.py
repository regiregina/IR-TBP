"""Uji harness Fase 3 tanpa GPU. Jalankan: BI_BENCH_DIR=<folder benchmark> pytest tests/test_harness.py

Butuh passages_v1.csv + source_register.csv di phase_1_corpus_construction/integration/.
"""
import json
import os
from pathlib import Path

import pandas as pd
import pytest

from src.eval import data
from src.eval.contract import parse
from src.eval.run import main as run_main
from src.eval.stats import mcnemar

CFG = Path(__file__).resolve().parents[1] / "configs"


def _run(tmp_path, name):
    run_main(["--config", str(CFG / f"{name}.yaml"), "--split", "dev", "--runs-dir", str(tmp_path)])
    d = tmp_path / f"{name}_dev_s1"
    return json.loads((d / "metrics.json").read_text()), d


def test_parse_tolerant():
    raw = 'Berikut hasilnya:\n```json\n{"verdict":"nei","as_of":"2025-01-02","abstain_reason":"x",}\n```'
    out, err = parse(raw)
    assert out is not None and out.verdict == "NOT_ENOUGH_EVIDENCE", err


def test_parse_nei_needs_reason():
    out, err = parse('{"verdict":"NOT_ENOUGH_EVIDENCE","as_of":"2025-01-02"}')
    assert out is None and "abstain_reason" in err


def test_visible_has_only_three_columns():
    v = data.load_visible("dev")
    assert list(v.columns) == ["claim_id", "claim_text", "as_of"]


def test_hidden_column_leak_is_blocked(tmp_path, monkeypatch):
    src = data.BENCH / "claims_dev_visible.csv"
    df = pd.read_csv(src, dtype=str)
    df["label"] = "SUPPORTED"
    (tmp_path / "claims_dev_visible.csv").write_text(df.to_csv(index=False))
    monkeypatch.setattr(data, "BENCH", tmp_path)
    with pytest.raises(AssertionError, match="bocor"):
        data.load_visible("dev")


def test_oracle_is_perfect(tmp_path):
    m, _ = _run(tmp_path, "oracle")
    assert m["macro_f1"] == 1.0 and m["temporal_accuracy"] == 1.0
    assert m["evidence_recall"] == 1.0 and m["items_with_leak"] == 0


def test_always_nei(tmp_path):
    m, _ = _run(tmp_path, "always_nei")
    assert m["false_refusal_rate"] == 1.0 and m["false_confident_rate"] == 0.0


def test_broken_detects_schema_and_leak(tmp_path):
    m, _ = _run(tmp_path, "broken")
    assert m["schema_failure_rate"] == 0.5
    assert m["items_with_leak"] > 0 and m["items_with_unknown_citation"] > 0


def test_resume_skips_done_items(tmp_path):
    _, d = _run(tmp_path, "always_nei")
    n1 = len((d / "outputs.jsonl").read_text().splitlines())
    _run(tmp_path, "always_nei")
    assert len((d / "outputs.jsonl").read_text().splitlines()) == n1


def test_test_split_locked(tmp_path):
    with pytest.raises(SystemExit):
        run_main(["--config", str(CFG / "always_nei.yaml"), "--split", "test", "--runs-dir", str(tmp_path)])


def test_wikipedia_latest_revision_rule():
    w = data.wiki_latest_index()
    page = w["wiki_title"].value_counts().index[0]
    revs = w[w["wiki_title"] == page]
    first, second = revs.iloc[0], revs.iloc[1]
    # pada hari revisi kedua terbit, revisi pertama sudah usang
    assert data.latest_wiki_doc(page, second["release_day"]) != first["doc_id"] or \
        first["release_day"] == second["release_day"]
    assert data.latest_wiki_doc(page, "2000-01-01") is None


def test_mcnemar():
    assert mcnemar([1, 1, 1, 1], [1, 1, 1, 1])[2] == 1.0
    b01, b10, p = mcnemar([1] * 10 + [0] * 10, [0] * 10 + [0] * 10)
    assert (b01, b10) == (10, 0) and p < 0.01


def test_system_errors_are_retried_on_resume(tmp_path):
    _, d = _run(tmp_path, "always_nei")
    lines = (d / "outputs.jsonl").read_text().splitlines()
    first = json.loads(lines[0])
    first.update({"parsed": None, "error": "RuntimeError: boom"})
    lines[0] = json.dumps(first)
    (d / "outputs.jsonl").write_text("\n".join(lines) + "\n")
    m, _ = _run(tmp_path, "always_nei")                    # item error dijalankan ulang
    assert m["system_error_items"] == 0 and m["schema_failure_rate"] == 0.0
