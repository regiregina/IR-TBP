# Pedoman anotasi v1

Versi lengkap ada di Claude Doc "Pedoman Anotasi v1: Temporal Fact-Checking BI". Salin versi final ke sini sebelum benchmark dibekukan, karena `guideline_version` di setiap klaim merujuk berkas ini.

Ringkasan aturan keras:
- Bukti hanya dari dokumen dengan `release_date <= as_of`.
- Prioritas BI > Wikipedia. Wikipedia boleh menjadi satu-satunya bukti selama tidak ada dokumen BI yang bertentangan.
- Angka cocok dalam toleransi satu desimal; BI Rate = BI7DRR = BI 7-Day Reverse Repo Rate sebagai instrumen kebijakan menurut masa berlakunya.
- Klaim sama dengan `as_of` berbeda: `event_id` sama.
- NOT_ENOUGH_EVIDENCE wajib punya `nei_reason`.
