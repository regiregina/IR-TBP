# Serving: API, UI, fallback, log

Sistem yang dilayani: B3 (sistem final, dibekukan di tag `systems-frozen-v1`). Konfigurasi lain bisa dipilih
lewat `BI_SERVE_CONFIG` (mis. `configs/b4.yaml`). Sistem tetap hanya menerima klaim dan `as_of`.

## Menjalankan

**Colab (T4)**, setelah setup yang sama dengan evaluasi (mount Drive, clone, `pip install -r requirements-serving.txt`,
`BI_INDEX_DIR`):
```python
from src.serve.colab import launch
url = launch()                 # mencetak alamat /ui dan /docs
```
**Lokal tanpa GPU** hanya untuk uji: `pytest -q tests/test_serve.py` (sistem diganti stub).

## Endpoint

| Metode | Path | Fungsi |
|---|---|---|
| GET | `/ui` | Antarmuka web (juga `/`) |
| POST | `/verify` | Body `{"claim": "...", "as_of": "YYYY-MM-DD"}` -> verdict, atom, bukti, rationale, abstain_reason |
| GET | `/trace/{id}` | Jejak satu permintaan: teks mentah model, passage terambil, trace sistem, hasil akhir |
| GET | `/health` | Status, snapshot korpus, jumlah permintaan |
| GET | `/logs?n=50` | N permintaan terakhir (tanpa teks passage) |
| GET | `/docs` | Dokumentasi OpenAPI otomatis |

Respons `/verify` memuat: `id`, `verdict`, `as_of`, `claim_atoms`, `evidence_for`, `evidence_against`
(tiap bukti: `doc_id`, `passage_id`, `release_date` dari korpus, `quote`, `snippet`, `within_as_of`, `known`, `note`),
`rationale`, `abstain_reason`, `status` (`ok` | `repaired` | `fallback`), `latency_s`, `tokens_in/out`, dan
`warning_evidence` / `warning_as_of` bila ada.

## Perilaku yang dijaga

- **Tanggal bukti diambil dari metadata korpus**, bukan dari tulisan model. Bukti dengan rilis setelah `as_of`, atau
  passage yang tidak ada di korpus, ditandai `within_as_of=false` / `known=false` dan memicu `warning_evidence`.
- **Fallback.** Bila model melempar error (mis. OOM) atau keluarannya bukan JSON valid setelah satu kali repair,
  API tetap menjawab 200 dengan `NOT_ENOUGH_EVIDENCE`, `status="fallback"`, dan alasan abstain, bukan 500.
- **Validasi input.** Klaim 1 sampai 600 karakter; `as_of` wajib `YYYY-MM-DD` dan >= 2000-01-01; salah -> 422.
  `as_of` setelah snapshot korpus tetap dilayani dengan peringatan.
- **UI aman.** Semua keluaran model ditampilkan dengan `textContent` (tidak pernah `innerHTML`), diuji di `tests/test_serve.py`.
- **Satu permintaan model sekaligus** (lock), karena GPU tunggal.
- **Log** `serve_log.jsonl` (atau `BI_SERVE_LOG`): waktu, klaim, as_of, verdict, status, latensi, token, id passage terambil.
  Teks passage tidak dicatat. Trace terakhir (200) disimpan di memori.
- **Hak cipta.** Teks BI hanya ditampilkan sebagai cuplikan pendek (280 karakter) dan layanan dijalankan privat
  (tunnel Colab sementara). Jangan dipasang di hosting publik.

## Fitur UI

Input klaim dan tanggal acuan, contoh klaim, label verdict, alasan abstain, atom klaim, kartu bukti
(mendukung / membantah, dengan tanggal rilis dan peringatan bila tidak sah), rationale, link jejak, dan
**mode bandingkan dua tanggal** (klaim yang sama pada dua `as_of`, berdampingan) untuk memperlihatkan perilaku temporal.

## Batasan

Latensi p50 B3 sekitar 14 detik per klaim di T4 (lebih lama untuk permintaan pertama karena model dimuat).
Tidak ada autentikasi atau pembatasan laju; tidak untuk publik.
