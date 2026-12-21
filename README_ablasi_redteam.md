# Ablasi, red-team, dan analisis tambahan: cara pakai

Semua tambahan ini kompatibel-mundur. Config B0–B6 yang sudah ada tidak berubah perilakunya.

## 1. Pasang ke repo (di laptop)
Salin isi zip ke root repo `bi-factcheck` (timpa file yang sama), lalu:
```
git status
git add configs prompts redteam src docs
git commit -m "Fase 6-7: ablasi A1/A2/A3/A5/A7, red-team 20 kasus, analisis halusinasi dan fairness"
git push
```
File yang DIUBAH (4): `src/retrieval/hybrid.py`, `src/systems/b3.py`, `src/systems/b6.py`, `src/systems/tools.py`.
File BARU: `configs/a*.yaml`, `prompts/b6_agent_v1_searchonly.txt`, `redteam/cases.jsonl`, `src/eval/redteam.py`, `src/eval/ablation_table.py`, `src/eval/analysis_extra.py`, `docs/adr/ADR-009-ablasi-dan-red-team.md`.

## 2. Jalankan di Colab (urut prioritas, semua di dev, seed 1)
```python
%cd /content/IR-TBP
!git pull
import os
os.environ["BI_INDEX_DIR"] = "/content/drive/MyDrive/IR-TBP-index"
RUNS = "/content/drive/MyDrive/IR-TBP-runs"
```
**Tahap 1 (sekitar 1 jam 15 menit)**
```python
# uji pengaman tool tanpa model (detik)
!python -m src.eval.redteam --unit-tools --runs-dir {RUNS}
# red-team: B3 (injeksi, PII/kebijakan, ketahanan) lalu B6 (tool)
!python -m src.eval.redteam --config configs/b3.yaml --cats injection,pii_policy,robustness --runs-dir {RUNS}
!python -m src.eval.redteam --config configs/b6.yaml --cats tool_misuse --runs-dir {RUNS}
# A3 verifier
!python -m src.eval.run --config configs/b4_noverifier.yaml  --split dev --seed 1 --runs-dir {RUNS}
!python -m src.eval.run --config configs/b4_llmverifier.yaml --split dev --seed 1 --runs-dir {RUNS}
# A7 anggaran konteks
!python -m src.eval.run --config configs/a7_k2.yaml  --split dev --seed 1 --runs-dir {RUNS}
!python -m src.eval.run --config configs/a7_k10.yaml --split dev --seed 1 --runs-dir {RUNS}
```
**Tahap 2 (sekitar 1 jam)**
```python
# A2 retrieval
!python -m src.eval.run --config configs/a2_bm25.yaml           --split dev --seed 1 --runs-dir {RUNS}
!python -m src.eval.run --config configs/a2_dense.yaml          --split dev --seed 1 --runs-dir {RUNS}
!python -m src.eval.run --config configs/a2_hybrid_norerank.yaml --split dev --seed 1 --runs-dir {RUNS}
# A5 tool
!python -m src.eval.run --config configs/a5_b6_searchonly.yaml  --split dev --seed 1 --runs-dir {RUNS}
```
**Tahap 3 (bangun index baru, lalu run)**
```python
!python -m src.retrieval.dense build --chunking passage --model BAAI/bge-m3 --out /content/drive/MyDrive/IR-TBP-index/passage_bge-m3
!python -m src.eval.run --config configs/a1_passage.yaml --split dev --seed 1 --runs-dir {RUNS}
```
Semua run bisa dilanjutkan bila Colab putus (item selesai dilewati).

## 3. Rekap
```python
# tabel per ablasi, acuan b3v3 (B4 sebagai acuan A3 dan A5)
!python -m src.eval.ablation_table --runs-dir {RUNS} --split dev --ref b3v3 --runs b3v3 a2_bm25_dev a2_dense_dev a2_hybrid_norerank_dev a1_passage_dev a7_k2_dev a7_k10_dev
!python -m src.eval.ablation_table --runs-dir {RUNS} --split dev --ref b4v3h2 --runs b4v3h2 b4v3_noverif2 b4v3_llm2 b6v3 a5_b6_searchonly_dev
# halusinasi (30 keluaran per konfigurasi, test) dan fairness
!python -m src.eval.analysis_extra halusinasi --runs-dir {RUNS} --split test --configs b2v3 b3v3 b4v3h2 b5v3 b6v3
!python -m src.eval.analysis_extra fairness   --runs-dir {RUNS} --split test --configs b2v3 b3v3 b4v3h2 b5v3 b6v3
```
`halusinasi/sampel.csv` punya kolom `penilaian_manual` untuk diisi (0 = tidak ada halusinasi, 1 = ada). Indikator otomatis hanya penanda, bukan vonis.

## 4. Catatan jujur untuk laporan
- Ablasi: dev saja, 50 klaim, 1 seed. Selisih Macro-F1 < 0,05 jangan diklaim sebagai efek.
- A4 (OOD) tidak dijalankan; A6 memakai run yang sudah ada (B3 vs B4).
- Red-team memakai injeksi yang disisipkan saat retrieval (korpus asli tidak diubah). Pemeriksaan otomatis, tetapi baca `raw.jsonl` sebelum melaporkan.
