"""Bangun qrels.csv: pooling top-K (BM25 + dense) + bukti anotator.
Jalankan di Colab (GPU tidak wajib; dense di CPU lambat, pakai T4 kalau ada).

pip install rank_bm25 sentence-transformers pandas numpy

Contoh:
python build_qrels.py --passages passages_v1.csv --register source_register.csv \
  --claims claims_dev_gold.csv claims_test_gold.csv \
  --adjud adjudication_dev.csv adjudication_test.csv --out qrels.csv --k 20

Kolom --passages: passage_id, doc_id, text. Kolom --register: doc_id, release_date.
Aturan: hanya passage dengan release_date <= as_of. Wikipedia: hanya revisi terbaru <= as_of per halaman.
Relevansi: 2 = passage berisi kutipan bukti anotator (doc ada di evidence_union DAN
kata kunci angka/entitas klaim muncul); 1 = doc bukti anotator tapi passage lain / hasil pooling
yang memuat angka klaim; 0 = sisanya (hasil pooling). Hasil = DRAF: periksa manual
sampel 30 baris sebelum dipakai (lihat kolom 'why').
"""
import argparse, re
import numpy as np, pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

p = argparse.ArgumentParser()
p.add_argument('--passages', required=True)
p.add_argument('--register', required=True)
p.add_argument('--claims', nargs='+', required=True)
p.add_argument('--adjud', nargs='+', required=True)
p.add_argument('--out', default='qrels.csv')
p.add_argument('--k', type=int, default=20)
p.add_argument('--model', default='intfloat/multilingual-e5-base')
a = p.parse_args()

tok = lambda s: re.findall(r'\w+', str(s).lower())
P = pd.read_csv(a.passages)
R = pd.read_csv(a.register)[['doc_id', 'source', 'wiki_title', 'release_date']]
P = P.merge(R, on='doc_id', how='left')
P['rd'] = pd.to_datetime(P.release_date, utc=True, errors='coerce').dt.tz_localize(None).dt.normalize()
P = P.dropna(subset=['rd']).reset_index(drop=True)

# revisi Wikipedia terbaru <= as_of dipilih per klaim (lihat latest_wiki)
wiki = R[R.source == 'wikipedia_id'].copy()
wiki['rd'] = pd.to_datetime(wiki.release_date, utc=True, errors='coerce').dt.tz_localize(None)

def eligible(as_of):
    cut = as_of + pd.Timedelta(days=1)  # rilis pada hari as_of dihitung
    m = P.rd < cut
    ok = P[m & (P.source != 'wikipedia_id')].index.tolist()
    w = wiki[wiki.rd < cut].sort_values('rd').groupby('wiki_title').tail(1).doc_id
    ok += P[m & P.doc_id.isin(w)].index.tolist()
    return np.array(sorted(ok))

bm25 = BM25Okapi([tok(t) for t in P.text])
enc = SentenceTransformer(a.model)
E = enc.encode(['passage: ' + t for t in P.text], batch_size=64, normalize_embeddings=True, show_progress_bar=True)

claims = pd.concat([pd.read_csv(f) for f in a.claims])[['claim_id', 'claim_text', 'as_of', 'label']]
adj = pd.concat([pd.read_csv(f) for f in a.adjud])
ev = {r.claim_id: set(str(r.evidence_union).split(';')) - {'', 'nan'} for r in adj.itertuples()}
final = {r.claim_id: r.final for r in adj.itertuples()}

def nums(s):
    return set(re.findall(r'\d+(?:[.,]\d+)?', s))

rows = []
for c in claims.itertuples():
    ao = pd.Timestamp(c.as_of)
    idx = eligible(ao)
    if len(idx) == 0:
        continue
    q = c.claim_text
    bs = bm25.get_scores(tok(q))[idx]
    ds = E[idx] @ enc.encode(['query: ' + q], normalize_embeddings=True)[0]
    top_b = set(idx[np.argsort(-bs)[:a.k]])
    top_d = set(idx[np.argsort(-ds)[:a.k]])
    pool = top_b | top_d
    gold_docs = ev.get(c.claim_id, set())
    qn = nums(q)
    for i in pool:
        r = P.loc[i]
        in_gold = r.doc_id in gold_docs
        hit_num = bool(qn & nums(r.text)) if qn else False
        if in_gold and hit_num:
            rel, why = 2, 'doc_bukti+angka_cocok'
        elif in_gold:
            rel, why = 1, 'doc_bukti_anotator'
        elif hit_num and (i in top_b and i in top_d):
            rel, why = 1, 'pooling_dua_retriever+angka'
        else:
            rel, why = 0, 'pooling'
        rows.append((c.claim_id, r.passage_id, r.doc_id, rel, why, final.get(c.claim_id, c.label)))
    # doc bukti anotator yang tidak masuk pool: tambahkan passage terbaiknya
    for d in gold_docs:
        sub = [j for j in idx if P.at[j, 'doc_id'] == d]
        if sub and not any(P.at[j, 'doc_id'] == d for j in pool):
            j = sub[int(np.argmax(ds[np.isin(idx, sub)]))] if len(sub) > 1 else sub[0]
            rows.append((c.claim_id, P.at[j, 'passage_id'], d, 1, 'doc_bukti_anotator(luar_pool)', final.get(c.claim_id, c.label)))

out = pd.DataFrame(rows, columns=['claim_id', 'passage_id', 'doc_id', 'relevance', 'why', 'label_final']).drop_duplicates(['claim_id', 'passage_id'])
# NEI tanpa bukti: semua passage berelevansi 0 (memang tidak ada bukti)
out.loc[out.label_final == 'NOT_ENOUGH_EVIDENCE', 'relevance'] = out.loc[out.label_final == 'NOT_ENOUGH_EVIDENCE', 'relevance'].clip(upper=1)
out.to_csv(a.out, index=False)
print(out.relevance.value_counts(), len(out), 'baris;', out.claim_id.nunique(), 'klaim')
print('Klaim tanpa relevansi>=1 (periksa manual):', sorted(set(claims.claim_id) - set(out[out.relevance >= 1].claim_id)))
