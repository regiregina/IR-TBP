# Harness evaluasi (Fase 3)

## Menjalankan

```bash
# uji harness tanpa GPU (wajib lolos dulu)
pytest tests/test_harness.py -q

# sistem uji (bukan hasil): oracle harus sempurna, always_nei harus false_refusal = 1
python -m src.eval.run --config configs/oracle.yaml     --split dev
python -m src.eval.run --config configs/always_nei.yaml --split dev

# B0 di dev (Colab GPU)
python -m src.eval.run --config configs/b0.yaml --split dev --seed 1
python -m src.eval.run --config configs/b0.yaml --split dev --seed 1 --limit 3   # uji cepat

# hitung ulang metrik tanpa menjalankan model
python -m src.eval.run --config configs/b0.yaml --split dev --seed 1 --score-only

# bandingkan dua run (McNemar + CI selisih Macro-F1)
python -m src.eval.compare runs/b0_dev_s1 runs/b1_dev_s1
```

Run yang terputus cukup dijalankan ulang dengan perintah yang sama: item yang sudah ada di
`outputs.jsonl` dilewati. Split `test` terkunci kecuali config memuat `allow_test: true`.

## Aturan yang ditegakkan kode

| Aturan | Di mana |
|---|---|
| Sistem hanya menerima `claim_id`, `claim_text`, `as_of` | `data.load_visible` (assert kolom tersembunyi) |
| Gold dan qrels hanya dibaca saat skoring | `run.score` |
| Tanggal Wikipedia (`...T..Z`) dan BI dibaca dengan ISO8601 | `data._iso_day` |
| Bukti harus `release_date <= as_of` (tanggal korpus, bukan tulisan model) | `metrics.item_scores` |
| Wikipedia: hanya revisi terbaru <= as_of per halaman | `cited_stale_wiki` |
| Output bukan JSON valid diperbaiki sekali, lalu schema failure | `run.generate` |
| Seed per item = hash(seed, claim_id) | `systems/llm.item_seed` |

## Menambah sistem baru (B1-B6)

1. Buat kelas di `src/systems/bX.py` yang mewarisi `System` (atau `PromptSystem` di `b0.py`).
2. `verify()` mengembalikan `raw` (teks model) dan, untuk B2+, `retrieved` (list `passage_id`
   terurut) supaya Recall@k, nDCG@10, MRR@10 terhitung.
3. Buat `configs/bX.yaml` dan prompt baru di `prompts/` (jangan mengedit prompt lama; buat `_v2`).

## Metrik di metrics.json

accuracy, macro_f1 (+CI 95%), F1 per kelas, schema_failure_rate, false_confident_rate,
false_refusal_rate, temporal_accuracy, items_with_leak, items_with_unknown_citation,
items_with_stale_wiki, evidence_recall, citation_precision, recall@5/10, mrr@10, ndcg@10,
latency p50/p95, token. Per kelompok (slice, topic, conflict_type, sumber bukti) di
`metrics_by_group.csv`.

Catatan: macro-F1 pada subset hanya merata-rata kelas yang ada di gold subset itu
(slice no_evidence hanya punya NEI).
