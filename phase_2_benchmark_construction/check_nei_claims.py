"""Cek klaim NOT_ENOUGH_EVIDENCE (tidak_ada_dokumen / tidak_disebut) terhadap korpus asli.
Cari kata kunci di passage dengan release_date <= as_of. Kalau ada hit, klaim itu perlu ditinjau (mungkin bukan NEI).
Jalankan di laptop (butuh passages_v1.csv + source_register.csv):
  python check_nei_claims.py --claims claims_test_gold.csv claims_dev_gold.csv --passages <passages_v1.csv> --register <source_register.csv> --out nei_hits.csv
"""
import argparse, re, sys
import pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("--claims", nargs="+", required=True); ap.add_argument("--passages", required=True)
ap.add_argument("--register", required=True); ap.add_argument("--out", default="nei_hits.csv")
a = ap.parse_args()
cl = pd.concat([pd.read_csv(f) for f in a.claims]); cl = cl[cl.nei_reason.isin(["tidak_ada_dokumen", "tidak_disebut"])]
reg = pd.read_csv(a.register, low_memory=False)[["doc_id", "release_date"]]; reg["rd"] = reg.release_date.astype(str).str[:10]
ps = pd.read_csv(a.passages, low_memory=False)
tc = next((c for c in ("text", "passage_text", "content") if c in ps.columns), None) or max(ps.select_dtypes("object").columns, key=lambda c: ps[c].astype(str).str.len().mean())
ps = ps.merge(reg[["doc_id", "rd"]], on="doc_id", how="left"); ps["t"] = ps[tc].astype(str)
KW = {  # kata kunci tambahan untuk klaim prospektif
 "nei_fw_0": [r"Januari 2027"], "nei_fw_1": [r"6,50\s*%", r"akhir 2027"], "nei_fw_2": [r"160\s*miliar"], "nei_fw_3": [r"mengundurkan diri"],
 "nei_fw_4": [r"RDG Juli 2025", r"menaikkan BI-Rate"], "nei_fw_5": [r"160\s*miliar"]}
rows = []
for c in cl.itertuples():
    if c.event_id in KW: pats = KW[c.event_id]
    else:
        m = re.search(r"US\$([\d]+),(\d{2})", c.claim_text); pats = [rf"{m.group(1)},\s?{m.group(2)}\s*miliar"] if m else []
    sub = ps[ps.rd <= c.as_of]
    for p in pats:
        h = sub[sub.t.str.contains(p, regex=True, na=False)]
        for r in h.head(5).itertuples():
            rows.append(dict(claim_id=c.claim_id, claim_text=c.claim_text, as_of=c.as_of, pola=p, doc_id=r.doc_id, rd=r.rd, kutipan=re.sub(r"\s+", " ", r.t)[:200]))
out = pd.DataFrame(rows); out.to_csv(a.out, index=False, encoding="utf-8-sig")
print(f"{len(cl)} klaim NEI diperiksa; {out.claim_id.nunique() if len(out) else 0} punya hit (lihat {a.out}).")
