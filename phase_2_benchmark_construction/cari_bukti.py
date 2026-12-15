"""Pencari bukti untuk anotasi: tampilkan passage kandidat per klaim (TF-IDF), hanya dokumen dengan release_date <= as_of.
Untuk Wikipedia hanya revisi terakhir per halaman yang berlaku pada as_of. TIDAK memberi label.
Pakai (lembar):  python cari_bukti.py --sheet annotation_sheet_dev_BLIND_A.csv --passages passages_v1.csv --register source_register.csv --out kandidat_dev.txt
Pakai (satu):    python cari_bukti.py --q "cadangan devisa Maret 2025" --as_of 2025-04-20 --passages ... --register ...
"""
import argparse, re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

ap = argparse.ArgumentParser()
ap.add_argument("--sheet"); ap.add_argument("--q"); ap.add_argument("--as_of")
ap.add_argument("--passages", required=True); ap.add_argument("--register", required=True)
ap.add_argument("--n", type=int, default=5); ap.add_argument("--out")
a = ap.parse_args()

reg = pd.read_csv(a.register, low_memory=False)
reg["rd"] = reg.release_date.astype(str).str[:10]
reg = reg[["doc_id", "source", "title", "rd", "wiki_title"]]
ps = pd.read_csv(a.passages, low_memory=False)
tc = next((c for c in ("text", "passage_text", "content") if c in ps.columns), None) or max(ps.select_dtypes("object").columns, key=lambda c: ps[c].astype(str).str.len().mean())
pid = "passage_id" if "passage_id" in ps.columns else None
ps = ps.merge(reg, on="doc_id", how="inner"); ps["t"] = ps[tc].astype(str)
vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1, sublinear_tf=True)
X = vec.fit_transform(ps.t + " " + ps.title.fillna(""))

def search(q, as_of, n):
    ok = ps.rd <= as_of
    w = ps[ok & (ps.source == "wikipedia_id")]
    latest = w.groupby("wiki_title").rd.transform("max")       # revisi terakhir per halaman pada as_of
    keep = ok & ~((ps.source == "wikipedia_id") & ~ps.index.isin(w[w.rd == latest].index))
    idx = ps.index[keep]
    sc = linear_kernel(vec.transform([q]), X[idx]).ravel()
    top = sc.argsort()[::-1][:n]
    return [(sc[i], ps.loc[idx[i]]) for i in top if sc[i] > 0]

def fmt(r, s):
    p = f" #{r[pid]}" if pid else ""
    return f"  [{s:.2f}] {r.doc_id}{p} | {r.source} | rilis {r.rd}\n      {r.title}\n      {re.sub(chr(10)+'|\\s+', ' ', r.t)[:260]}\n"

lines = []
if a.q:
    items = [("-", a.q, a.as_of)]
else:
    sh = pd.read_csv(a.sheet); items = [(r.claim_id, r.claim_text, str(r.as_of)[:10]) for r in sh.itertuples()]
for cid, q, ao in items:
    lines.append(f"=== {cid} | as_of {ao}\n{q}\n")
    for s, r in search(q, ao, a.n): lines.append(fmt(r, s))
txt = "\n".join(lines)
if a.out: open(a.out, "w", encoding="utf-8").write(txt); print(f"{len(items)} klaim -> {a.out}")
else: print(txt)
