# bi-factcheck — Temporal Fact-Checking Kebijakan Moneter Bank Indonesia

Use case C: klaim + `as_of` -> SUPPORTED / REFUTED / NOT_ENOUGH_EVIDENCE dengan bukti (doc_id, passage_id, release_date). Retrieval hanya boleh memakai dokumen dengan `release_date <= as_of`.

| Folder | Isi |
| --- | --- |
| `docs/adr/` | ADR-001 sampai 007 |
| `phase_0_model_selection/` | Prompt, klaim uji, notebook uji base generator (Colab GPU) |
| `phase_1_corpus_construction/` | Hasil korpus (lihat README di dalamnya) |
| `phase_2_benchmark_construction/` | Skema klaim, generator klaim train, anotasi, kappa, cek split |
| `phase_3_*`, `phase_4_*` | Kosong sampai fasenya dimulai |
| `paths.py` | Semua path dan aturan tanggal split |

## Mulai
```bash
python -m venv .venv && .venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest
```
Salin data Fase 1 sesuai tabel di `phase_1_corpus_construction/README.md`, lalu:
```bash
python phase_1_corpus_construction/integration/make_paths_relative.py
python phase_1_corpus_construction/integration/verify_corpus.py
python phase_2_benchmark_construction/make_train_claims.py
```
Fase 3 sampai 7 yang memanggil model dijalankan di Colab.
