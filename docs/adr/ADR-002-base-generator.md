# ADR-002: Model dasar generator

- Status: **Diterima sementara** (menunggu uji ulang QLoRA 3B, lihat Tindak lanjut)
- Tanggal: 2026-12-15
- Fase: 0

## Konteks
Generator dipakai untuk menulis verdict, atom klaim, dan rasional dalam format JSON dari klaim + passage bukti. Kandidat: Qwen2.5-1.5B-Instruct dan Qwen2.5-3B-Instruct. Batas perangkat keras: satu GPU Colab T4 (14,56 GiB), fine-tuning QLoRA.

## Uji
20 klaim buatan sendiri (`m01`-`m20`, entitas fiktif), prompt `prompts/verify_v1.txt` (sha256 `e1d9d423...2902ce`), seed 1, temperature 0,3, top_p 0,9, max_new_tokens 450, T4 15,6 GB.

| Metrik | 1.5B | 3B |
|---|---|---|
| json_valid | 1,00 | 1,00 |
| schema_valid | 0,30 | **0,65** |
| verdict_acc (n=20) | 0,50 | 0,50 |
| rasional berbahasa Inggris (hitung manual, dari 20) | 14 | **0** |
| skor_bahasa rata-rata (0-2) | 0,50 (14× skor 0, 2× skor 1, 4× skor 2) | **1,70** (0× skor 0, 6× skor 1, 14× skor 2) |
| latensi per klaim (detik) | 16,1 | 16,2 |
| memori muat model (GB) | 1,15 | 2,77 |
| QLoRA seq_len 1536 | muat, puncak 14,24 GB | **OOM** |

## Keputusan
Pilih **Qwen2.5-3B-Instruct** sebagai generator dasar, dengan syarat QLoRA 3B terbukti muat pada seq_len ≤ 1024 (batch 1, gradient checkpointing). Kalau tidak muat, fallback ke 1.5B.

## Alasan
1. schema_valid 3B dua kali lipat 1.5B (0,65 vs 0,30). Kepatuhan skema langsung mempengaruhi skor sistem.
2. 3B menulis rasional berbahasa Indonesia pada 20 dari 20 klaim; 1.5B memakai bahasa Inggris pada 14 dari 20.
3. Skor bahasa (rubrik: 0 = rasional berbahasa Inggris, 1 = Indonesia tetapi kosong atau kabur, 2 = Indonesia, jelas, menyebut isi bukti): 3B rata-rata 1,70 vs 1.5B 0,50.
4. verdict_acc sama (0,50). Dengan n=20 selisihnya tidak bisa dibedakan dari acak, jadi tidak dipakai sebagai pembeda.
5. Latensi sama.

## Risiko
- Rasional 3B sering kosong isi ("Pengecualian tidak ditemukan"). Fine-tuning pada klaim train harus memperbaiki ini; dipantau di ablasi.
- 1.5B muat QLoRA dengan puncak 14,24 GB dari 14,56 GiB, sangat mepet. Dalam praktik juga rawan OOM.
- Uji model dan penilaian bahasa dilakukan pada 20 klaim fiktif; bukan benchmark.

## Tindak lanjut
- [ ] Ulang uji QLoRA 3B: seq_len 1024, per_device_batch 1, gradient_checkpointing=True, 4-bit nf4. Catat puncak GB.
- [x] `skor_bahasa` terisi (penilai tunggal; dua baris batas, 1.5B m01 dan m14, diberi 1).
- [ ] Pin versi paket ke `requirements-ml.txt` (transformers, peft, bitsandbytes, trl, torch) dari `pip freeze` di Colab.
