# Fase 2 — Benchmark

Aturan lengkap ada di pedoman anotasi (Claude Doc "Pedoman Anotasi v1") dan PDF Langkah Pengerjaan TBP.

## Berkas
| Berkas | Fungsi |
| --- | --- |
| `schema.py` | Skema klaim (pydantic) + daftar nilai yang sah. Hanya `claim_id`, `claim_text`, `as_of` yang boleh terlihat sistem. |
| `make_train_claims.py` | Klaim train semi-otomatis dari rantai keputusan RDG 2016-2021 (`source_register.csv`). |
| `validate_claims.py` | Validasi skema, aturan temporal per split, komposisi dev/test. |
| `export_annotation_sheets.py` | Lembar anotasi buta (tanpa label, slice, conflict_type) untuk dua anotator. |
| `kappa.py` | Cohen's kappa + daftar ketidaksepakatan untuk adjudikasi. |
| `split_check.py` | Bocor antar split: `event_id` bersama, near-duplicate `claim_text`, aturan tanggal. |

## Alur
```bash
python phase_2_benchmark_construction/make_train_claims.py          # claims/train_auto.jsonl
python phase_2_benchmark_construction/validate_claims.py claims/train_auto.jsonl --split train
# dev/test: ditulis tangan (lihat bawah) -> claims/dev.jsonl, claims/test.jsonl
python phase_2_benchmark_construction/export_annotation_sheets.py claims/test.jsonl
python phase_2_benchmark_construction/kappa.py annotation/A.csv annotation/B.csv
python phase_2_benchmark_construction/split_check.py
```

## Dev/test ditulis tangan
Komposisi test 110: easy 30, multi_hop 30, conflict 30 (12 `temporal_bi`, 18 `cross_source` = 12 Wikipedia-stale + 6 Wikipedia-konsisten), no_evidence 20.
Dev 50. Fakta 2023-2026. Orang A: easy, multi_hop. Orang B: conflict, no_evidence.
Format satu klaim per baris JSONL, lihat `claims/example_claim.json`.

## Aturan keras
- `as_of` klaim train <= 2021-12-31; dev/test >= 2023-01-01 (2022 dilewati).
- Klaim sama dengan `as_of` berbeda memakai `event_id` yang sama dan masuk split yang sama.
- `label`, `slice`, `conflict_type`, `nei_reason`, `event_id` tidak boleh masuk prompt atau retrieval.
- Toleransi angka satu desimal ("7%" = "7,00%"). BI Rate, BI7DRR, BI 7-Day Reverse Repo Rate = instrumen yang sama menurut masa berlakunya (peralihan 19 Agustus 2016).
