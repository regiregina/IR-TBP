# Fase 1 — Korpus

Fase 1 dikerjakan di Colab (notebook di `notebooks/`). Folder ini menampung hasilnya.

| Berkas | Taruh di | Sumber di Drive |
| --- | --- | --- |
| `source_register.csv` (2.706 baris) | `integration/` | `data/source_register.csv` |
| `passages_v1.csv` (11.885 baris) | `integration/` | `data/passages_v1.csv` |
| `corpus_manifest.json` | `integration/` | `data/corpus_manifest.json` |
| `minhash_duplicate_pairs_final.csv` | `deduplication/reports/` | `data/` |
| `wiki_duplicate_revision_report.csv` | `deduplication/reports/` | `data/WIKI/data/clean/` |
| `wiki_docs.jsonl`, `wiki_passages.jsonl` | `wikipedia/processed/` | `data/WIKI/data/clean/` |
| `revisions_meta.csv`, `selected_revisions.csv` | `wikipedia/metadata/` | `data/WIKI/data/raw/wiki/` |
| `cleaned_v5/`, `recovered_19_cleaned_v2/` (teks BI) | `bi/processed/` | `data/` |
| `raw/` (HTML BI), `raw/wiki/content/` | `bi/raw/`, `wikipedia/raw/` | `data/` (tidak di-commit) |
| `legal_notes.md`, `feasibility_report.md` | `reports/` | folder utama |

Urutan setelah menyalin:
1. `python phase_1_corpus_construction/integration/make_paths_relative.py` (jalur Drive menjadi relatif)
2. `python phase_1_corpus_construction/integration/verify_corpus.py` (cek integritas dan hash)
3. `git tag corpus-v1`

Jangan memakai `corpus_v1.csv` atau `corpus_bi_v1.csv`: keduanya versi lama (2.195 / 1.888 baris).
