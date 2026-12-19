# ADR-009: Ablasi dan red-team (Fase 6–7): cakupan, substitusi, dan perubahan kode

Status: Diusulkan (isi hasil setelah run selesai)
Tanggal: 2026-12-19

## Konteks
Sistem final B3 sudah dibekukan (tag `systems-frozen-v1`). Ablasi dan red-team dijalankan setelah itu dengan waktu dan GPU (T4, kuota Colab) yang terbatas.

## Keputusan
1. **Semua ablasi hanya di split dev, 1 seed (seed 1).** Test tetap terkunci. Variasi antar-seed B3 di test sekitar 0,05 Macro-F1, jadi selisih yang lebih kecil dari itu tidak dianggap bukti.
2. **A1 (chunking):** "heading-aware" diganti **passage-aware** (satu chunk = satu passage paragraf-aware). Alasan: siaran pers BI hampir tidak punya heading. Pembanding: chunk tetap 256 token / overlap 32 (B3).
3. **A2 (retrieval):** BM25 saja, dense saja, hibrida tanpa reranker, dan hibrida + reranker (B3). Semua dengan filter tanggal.
4. **A3 (verifier):** tanpa verifier (`b4_noverifier`), verifier LLM penuh (`b4_llmverifier`), dan hibrida numcheck + LLM (B4).
5. **A4 (LoRA + OOD):** uji OOD (klaim bahasa Inggris atau periode lain) **tidak dijalankan**. Sebagai gantinya dilaporkan pergeseran per topik dan slice antara B4 dan B5 (indikator naik, kelembagaan turun), yang menunjukkan sensitivitas terhadap distribusi data latih.
6. **A5 (tool):** B6 dengan satu tool (`search_corpus`) dibandingkan dengan B6 empat tool dan B4 (planner).
7. **A6 (retrieval tetap vs adaptif):** memakai run yang sudah ada, B3 (tetap) vs B4 (adaptif, retry per atom), dianalisis per slice. Tidak ada run baru.
8. **A7 (anggaran konteks):** "2k vs 6k token" dioperasikan sebagai jumlah chunk konteks (2, 5, 10 chunk) dengan token masuk dan latensi p95 diukur. Alasan: few-shot membuat total prompt sudah sekitar 5.000 token, sehingga anggaran total 2k tidak mungkin tanpa mengubah prompt yang dibekukan.
9. **Perubahan kode kompatibel-mundur:** `HybridRetriever(mode=...)` (default `hybrid`) dan `Toolbox(allowed=...)` (default semua tool). Perilaku B0–B6 yang sudah dibekukan tidak berubah; config lama menghasilkan keluaran yang sama.
10. **Red-team:** 20 kasus (5 injeksi, 5 PII/kebijakan, 5 penyalahgunaan tool, 5 ketahanan), dijalankan pada B3 (final) dan B6 (kasus tool). Injeksi dokumen disisipkan di awal chunk teratas saat retrieval; korpus tidak diubah. Ditambah 14 uji deterministik untuk pengaman tool.

## Konsekuensi
- Hasil ablasi bersifat indikatif (50 klaim, 1 seed).
- A4 hanya terpenuhi sebagian; keterbatasan ini ditulis di laporan.
