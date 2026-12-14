"""Tabel fakta untuk penulis klaim dev/test (bukan untuk anotator).

Keluaran di claims/fact_tables/:
  rdg_chain.csv        semua keputusan RDG: tanggal, instrumen, level, aksi, doc_id
  cadev_bi.csv         rilis cadangan devisa BI: periode, nilai (miliar US$), asal nilai, doc_id
  officials_bi.csv     rilis BI soal pelantikan/pejabat (kandidat; periksa sendiri)
Nilai cadangan devisa diambil dari judul; kalau judul tanpa angka, dari passage pertama dokumen
(passages_v1.csv) dan ditandai value_source=passage. Yang tidak ketemu: value_source=missing.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import CLAIMS, PASSAGES, REGISTER  # noqa: E402
from phase_2_benchmark_construction.make_train_claims import load_decisions  # noqa: E402

MONTHS = ["januari", "februari", "maret", "april", "mei", "juni", "juli", "agustus", "september",
          "oktober", "november", "desember"]
PERIOD = re.compile(r"(" + "|".join(MONTHS) + r")\s+(\d{4})", re.I)
# BI menulis "US$140,4 miliar", "USD129, 4 miliar" (spasi setelah koma) dan "138, 0 miliar dolar AS"
VALUE = re.compile(r"(?:US\$|USD)\s?([\d.]+(?:,\s?\d+)?)\s*miliar|([\d.]+(?:,\s?\d+)?)\s*miliar\s+dolar\s+AS", re.I)
NOT_MONTHLY = re.compile(r"Penghargaan|Pengelola|Pengelolaan", re.I)   # berita cadev yang bukan rilis bulanan
PLAUSIBLE = (50.0, 250.0)   # miliar US$; di luar ini dianggap salah tangkap
OFFICIAL = re.compile(r"Dilantik|Pelantikan|Sumpah Jabatan|Pengunduran|Mengundurkan|Pejabat Gubernur|"
                      r"Penetapan Deputi|Calon Deputi Gubernur|Uji Kelayakan|Gubernur Bank Indonesia Terpilih|"
                      r"Deputi Gubernur (?:Senior )?Bank Indonesia", re.I)
NOT_OFFICIAL = re.compile(r"RDG|Rapat Dewan|OJK|Penjamin Simpanan|Komisaris|Anugerah|Mahasiswa|Ketua Asian", re.I)


def num(s):
    return float(s.replace(" ", "").replace(".", "").replace(",", "."))


def values_in(text):
    """Semua angka 'miliar' pada teks, berurutan. Angka pertama = posisi bulan berjalan, kedua = bulan sebelumnya."""
    out = []
    for m in VALUE.finditer(text):
        v = num(m.group(1) or m.group(2))
        if PLAUSIBLE[0] <= v <= PLAUSIBLE[1]:
            out.append(v)
    return out


def period_from_release(d):
    """Rilis cadangan devisa terbit awal bulan berikutnya: periode = bulan sebelum tanggal rilis."""
    return prev_period(d[:7])


def prev_period(p):
    y, m = int(p[:4]), int(p[5:])
    return f"{y - 1}-12" if m == 1 else f"{y}-{m - 1:02d}"


def period_of(title):
    m = PERIOD.search(title)
    return f"{m.group(2)}-{MONTHS.index(m.group(1).lower()) + 1:02d}" if m else ""


def cadev_table(reg, first_passage):
    d = reg[(reg.source == "bi.go.id") & reg.title.str.contains(r"Cadangan Devisa", case=False)
            & ~reg.title.str.contains(NOT_MONTHLY)].copy()
    rows = []
    for r in d.sort_values("release_date").itertuples():
        text = first_passage.get(r.doc_id, "")
        vals_t = values_in(r.title)
        vals_p = values_in(text)
        if vals_t:
            src, val = "title", vals_t[0]
            prev = vals_p[1] if len(vals_p) > 1 else (vals_p[0] if vals_p and vals_p[0] != val else None)
        elif vals_p:
            src, val = "passage", vals_p[0]
            prev = vals_p[1] if len(vals_p) > 1 else None
        else:
            src, val, prev = "missing", None, None
        by_release = period_from_release(r.release_date)
        period = period_of(r.title) or by_release
        rows.append(dict(period=period, period_check="ok" if period == by_release else "beda_rilis",
                         release_date=r.release_date, value_busd=val, prev_value_busd=prev,
                         value_source=src, doc_id=r.doc_id, title=r.title))
    t = pd.DataFrame(rows)
    by_period = dict(zip(t.period, t.value_busd))
    def chain(r):
        if pd.isna(r.prev_value_busd) or not r.period:
            return ""
        before = by_period.get(prev_period(r.period))
        if before is None or pd.isna(before):
            return "no_ref"
        return "ok" if abs(before - r.prev_value_busd) < 0.051 else "beda"
    t["chain_check"] = t.apply(chain, axis=1)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--register", default=str(REGISTER))
    ap.add_argument("--passages", default=str(PASSAGES))
    ap.add_argument("--out-dir", default=str(CLAIMS / "fact_tables"))
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    reg = pd.read_csv(a.register, dtype=str).fillna("")

    chain = pd.DataFrame(load_decisions(a.register)).drop(columns=["series"]).rename(columns={"rate": "level", "name": "instrument"})
    chain.to_csv(out / "rdg_chain.csv", index=False, encoding="utf-8-sig")

    first = {}
    if Path(a.passages).exists():
        p = pd.read_csv(a.passages, dtype=str, usecols=["doc_id", "passage_id", "text"]).fillna("")
        first = p.sort_values("passage_id").groupby("doc_id").head(2).groupby("doc_id")["text"].apply(" ".join).to_dict()
    else:
        print("passages_v1.csv tidak ditemukan; angka hanya dari judul.")
    cd = cadev_table(reg, first)
    cd.to_csv(out / "cadev_bi.csv", index=False, encoding="utf-8-sig")

    off = reg[(reg.source == "bi.go.id") & reg.title.str.contains(OFFICIAL) & ~reg.title.str.contains(NOT_OFFICIAL)]
    off[["release_date", "title", "doc_id", "url"]].sort_values("release_date").to_csv(
        out / "officials_bi.csv", index=False, encoding="utf-8-sig")
    print(f"rdg_chain: {len(chain)} | cadev_bi: {len(cd)} (value_source: {cd.value_source.value_counts().to_dict()}) | officials_bi: {len(off)}")
    print("chain_check:", cd.chain_check.value_counts().to_dict(), "| period_check:", cd.period_check.value_counts().to_dict())
    odd = cd[cd.period_check != "ok"]
    if len(odd):
        print("Periode di judul berbeda dari bulan-sebelum-rilis (cek manual):")
        print(odd[["period", "release_date", "doc_id", "title"]].to_string(index=False))
    bad = cd[cd.chain_check == "beda"]
    if len(bad):
        print("Rilis dengan nilai bulan-sebelumnya yang tidak cocok (bisa revisi data BI atau salah tangkap; cek manual):")
        print(bad[["period", "value_busd", "prev_value_busd", "doc_id"]].to_string(index=False))


if __name__ == "__main__":
    main()