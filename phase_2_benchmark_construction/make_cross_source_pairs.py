"""Pasangan konflik cross_source (BI vs Wikipedia) untuk kandidat klaim dev/test.

Input : claims/fact_tables/cadev_bi.csv  (dari make_fact_tables.py)
        infobox_timeline.csv             (phase_1.../wikipedia/metadata/)
Output: claims/fact_tables/cross_source_cadev.csv  (otomatis, nilai terverifikasi)
Hanya as_of >= 2023-01-01 (jendela dev/test). Nilai BI = rilis terbaru dengan release_date <= as_of.
Nilai Wikipedia = nilai infobox 'reserves' pada revisi terakhir dengan timestamp(tanggal) <= as_of.
relation: wiki_stale | wiki_consistent | wiki_empty | wiki_error
"""
import argparse, re
from datetime import date, timedelta
import pandas as pd

BULAN = ["Januari","Februari","Maret","April","Mei","Juni","Juli","Agustus","September","Oktober","November","Desember"]
ID = {m.lower(): i+1 for i, m in enumerate(BULAN)}

def fmt(v):  # 140.4 -> "140,4"
    return f"{v:.1f}".replace(".", ",")

def wiki_value(s):
    m = re.search(r"([\d.,]+)\s*miliar", s, re.I)
    return float(m.group(1).replace(",", ".")) if m else None

def wiki_period(s):
    m = re.search(r"\(\s*([A-Za-z]+)\s+(\d{4})\s*\)", s)
    return f"{m.group(2)}-{ID[m.group(1).lower()]:02d}" if m and m.group(1).lower() in ID else None

def d2s(d): return d.isoformat()
def ptxt(p): y, m = p.split("-"); return f"{BULAN[int(m)-1]} {y}"

def main(cadev, timeline, out, start="2023-01-01"):
    cd = pd.read_csv(cadev); cd["rd"] = pd.to_datetime(cd.release_date).dt.date
    tl = pd.read_csv(timeline)
    w = tl[(tl.title == "Bank Indonesia") & (tl.field == "reserves")].copy()
    w["d"] = pd.to_datetime(w.timestamp).dt.date
    w = w.sort_values("timestamp").reset_index(drop=True)
    # segmen: revisi i berlaku sampai hari sebelum revisi i+1 (revisi sehari sama -> tanggal ambigu)
    rows, T0 = [], date.fromisoformat(start)
    last = date(2026, 12, 14)
    for i, r in w.iterrows():
        nxt = w.d[i+1] if i+1 < len(w) else last + timedelta(days=1)
        seg_start, seg_end = r.d, nxt - timedelta(days=1)
        if i > 0 and w.d[i-1] == r.d:      # ada revisi lain di hari sama (mis. salah lalu dikoreksi)
            seg_start = r.d + timedelta(days=1)   # as_of harian baru tak ambigu mulai besok
        if seg_end < seg_start:   # dua revisi di hari sama: as_of harian ambigu
            continue
        wv, wp = wiki_value(r.value), wiki_period(r.value)
        cand = {seg_start, seg_start + timedelta(days=30), seg_start + timedelta(days=90)}
        for a in sorted(cand):
            if a < T0 or a > seg_end: continue
            b = cd[cd.rd <= a].iloc[-1]
            if wv is None:
                rel, note = "wiki_empty", "infobox kosong ('-'): hanya BI yang jadi bukti"
            elif wp == b.period and abs(wv - b.value_busd) < 0.05:
                rel, note = "wiki_consistent", "nilai terbaru Wikipedia = BI"
            else:
                rel, note = "wiki_stale", f"Wikipedia menampilkan {ptxt(wp)}; BI sudah merilis {ptxt(b.period)}"
            if wv is not None and wp is not None:
                bp = cd[cd.period == wp]
                if len(bp) and abs(bp.iloc[0].value_busd - wv) > 0.05:
                    rel, note = "wiki_error", f"nilai Wikipedia {fmt(wv)} != BI {fmt(bp.iloc[0].value_busd)} utk {ptxt(wp)}"
            claim = f"Per {a.day} {BULAN[a.month-1]} {a.year}, cadangan devisa Indonesia yang terakhir dilaporkan adalah US${fmt(wv)} miliar." if wv else ""
            label = "REFUTED" if rel in ("wiki_stale", "wiki_error") else ("SUPPORTED" if rel == "wiki_consistent" else "")
            rows.append(dict(as_of=d2s(a), wiki_revid=r.revid, wiki_rev_date=d2s(r.d), wiki_value=wv, wiki_period=wp or "",
                             bi_doc_id=b.doc_id, bi_release_date=b.release_date, bi_period=b.period, bi_value=b.value_busd,
                             relation=rel, claim_type="terbaru", draft_claim=claim, draft_label=label, note=note))
        # klaim periode-spesifik: Wikipedia & BI sepakat utk periode itu -> wiki_consistent
        if wv is not None and wp:
            bp = cd[cd.period == wp]
            if len(bp):
                b = bp.iloc[0]; a = max(seg_start, b.rd, T0)
                if a <= seg_end and abs(b.value_busd - wv) < 0.05:
                    rows.append(dict(as_of=d2s(a), wiki_revid=r.revid, wiki_rev_date=d2s(r.d), wiki_value=wv, wiki_period=wp,
                                     bi_doc_id=b.doc_id, bi_release_date=b.release_date, bi_period=b.period, bi_value=b.value_busd,
                                     relation="wiki_consistent", claim_type="periode",
                                     draft_claim=f"Cadangan devisa akhir {ptxt(wp)} sebesar US${fmt(wv)} miliar.",
                                     draft_label="SUPPORTED", note="BI dan Wikipedia sepakat utk periode ini"))
    df = pd.DataFrame(rows).drop_duplicates(["as_of", "claim_type", "wiki_revid"])
    df.insert(0, "pair_id", [f"xs-cadev-{i+1:02d}" for i in range(len(df))])
    df.to_csv(out, index=False, encoding="utf-8")
    print(df.relation.value_counts().to_dict(), "| baris:", len(df))
    return df

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cadev", default="claims/fact_tables/cadev_bi.csv")
    ap.add_argument("--timeline", required=True)
    ap.add_argument("--out", default="claims/fact_tables/cross_source_cadev.csv")
    a = ap.parse_args(); main(a.cadev, a.timeline, a.out)
