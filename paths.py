"""Satu-satunya tempat path ditulis. Ubah di sini kalau folder dipindah.

Data korpus (hasil Colab) cukup disalin ke `phase_1_corpus_construction/integration/`.
Lokasi lain bisa dipakai lewat variabel lingkungan BI_CORPUS_DIR.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PHASE0 = ROOT / "phase_0_model_selection"
PHASE1 = ROOT / "phase_1_corpus_construction"
PHASE2 = ROOT / "phase_2_benchmark_construction"

CORPUS_DIR = Path(os.environ.get("BI_CORPUS_DIR", PHASE1 / "integration"))
REGISTER = CORPUS_DIR / "source_register.csv"
PASSAGES = CORPUS_DIR / "passages_v1.csv"
MANIFEST = CORPUS_DIR / "corpus_manifest.json"

CLAIMS = PHASE2 / "claims"
ANNOTATION = PHASE2 / "annotation"
ADJUDICATION = PHASE2 / "adjudication"
QRELS = PHASE2 / "qrels"
VALIDATION = PHASE2 / "validation"

# Aturan temporal (ADR-005)
TRAIN_END = "2021-12-31"
DEV_TEST_START = "2023-01-01"
