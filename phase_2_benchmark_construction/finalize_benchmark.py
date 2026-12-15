r"""Finalisasi benchmark-v1: rapikan qrels, validasi, tulis berkas final + manifest SHA-256.

Jalankan dari phase_2_benchmark_construction\ (laptop, tanpa GPU):

python finalize_benchmark.py ^
  --gold claims\\benchmark_draft\\claims_dev_gold.csv claims\\benchmark_draft\\claims_test_gold.csv ^
  --adjud annotation\\adjudication_dev.csv annotation\\adjudication_test.csv ^
  --qrels qrels.csv --register <path>\\source_register.csv ^
  --train <path>\\train_auto.jsonl ^
  --extra <path>\\passages_v1.csv annotation\\anotasi_test_A.csv annotation\\anotasi_test_B.csv ^
  --out benchmark_v1

(PowerShell: pakai backtick ` sebagai penyambung baris, atau tulis dalam satu baris.)
--train dan --extra opsional. Keluar dengan kode 1 kalau ada ERROR; WARN tidak menggagalkan.
Keluaran di --out: claims_{dev,test}_final.jsonl (label final, kolom tersembunyi),
claims_{dev,test}_visible.csv (claim_id, claim_text, as_of), qrels.csv (dibersihkan),
manifest.json (SHA-256 semua berkas + hitungan).
"""
import argparse, hashlib, json, os, sys
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--gold', nargs=2, required=True, metavar=('DEV', 'TEST'))
ap.add_argument('--adjud', nargs=2, required=True, metavar=('DEV', 'TEST'))
ap.add_argument('--qrels', required=True)
ap.add_argument('--register', required=True)
ap.add_argument('--train')
ap.add_argument('--extra', nargs='*', default=[])
ap.add_argument('--out', default='benchmark_v1')
a = ap.parse_args()

ERR, WARN = [], []
err = lambda m: ERR.append(m)
warn = lambda m: WARN.append(m)
LABELS = {'SUPPORTED', 'REFUTED', 'NOT_ENOUGH_EVIDENCE'}
NEI_REASONS = {'belum_terbit', 'tidak_ada_dokumen', 'tidak_disebut'}

reg = pd.read_csv(a.register, low_memory=False)[['doc_id', 'release_date']]
reg['rd'] = pd.to_datetime(reg.release_date, utc=True, format='ISO8601', errors='coerce').dt.tz_localize(None).dt.normalize()
rd = dict(zip(reg.doc_id.astype(str), reg.rd))

splits = {}
for name, gp, ap_ in zip(['dev', 'test'], a.gold, a.adjud):
    g = pd.read_csv(gp)
    j = pd.read_csv(ap_)
    g['as_of'] = pd.to_datetime(g.as_of).dt.normalize()
    m = g.merge(j[['claim_id', 'final']], on='claim_id', how='left', validate='1:1')
    if m.final.isna().any():
        err(f'{name}: klaim tanpa label final: {m[m.final.isna()].claim_id.tolist()}')
    if len(g) != (50 if name == 'dev' else 110):
        err(f'{name}: jumlah klaim {len(g)} (harus {50 if name == "dev" else 110})')
    # label final menggantikan gold lama
    chg = m[m.final != m.label]
    for r in chg.itertuples():
        warn(f'{name} {r.claim_id}: gold {r.label} -> final {r.final}')
    m['label_gold_lama'] = m.label
    m['label'] = m.final
    # nei_reason konsisten dengan label final
    fix = (m.label == 'NOT_ENOUGH_EVIDENCE') & m.nei_reason.isna()
    m.loc[fix & m.claim_id.eq('ts-0080'), 'nei_reason'] = 'belum_terbit'
    bad = m[(m.label == 'NOT_ENOUGH_EVIDENCE') & ~m.nei_reason.isin(NEI_REASONS)]
    if len(bad): err(f'{name}: NEI tanpa nei_reason valid: {bad.claim_id.tolist()}')
    bad = m[(m.label != 'NOT_ENOUGH_EVIDENCE') & m.nei_reason.notna()]
    if len(bad): err(f'{name}: nei_reason pada label bukan NEI: {bad.claim_id.tolist()}')
    if not set(m.label) <= LABELS: err(f'{name}: label tak dikenal {set(m.label) - LABELS}')
    if m.claim_id.duplicated().any(): err(f'{name}: claim_id ganda')
    if m.as_of.min() < pd.Timestamp('2023-01-01') or m.as_of.max() > pd.Timestamp('2026-12-14'):
        err(f'{name}: as_of di luar 2023-01-01..2026-12-14 ({m.as_of.min().date()}..{m.as_of.max().date()})')
    # bukti gold tidak boleh lebih baru dari as_of
    for r in m.itertuples():
        docs = [] if pd.isna(r.source_doc_ids) else [d for d in str(r.source_doc_ids).replace('[', '').replace(']', '').replace('"', '').replace("'", '').replace(',', ';').split(';') if d.strip()]
        for d in docs:
            d = d.strip()
            if d in rd and rd[d] > r.as_of:
                err(f'{name} {r.claim_id}: bukti {d} ({rd[d].date()}) lebih baru dari as_of {r.as_of.date()}')
    splits[name] = m

d, t = splits['dev'], splits['test']
# kebocoran antar split
for col in ['claim_text', 'event_id']:
    both = set(d[col].dropna()) & set(t[col].dropna())
    if both: err(f'dev dan test berbagi {col}: {sorted(both)[:5]}')
if d.event_id.isna().any() or t.event_id.isna().any(): warn('ada event_id kosong')

# komposisi
exp_test = {'easy': 30, 'multi_hop': 30, 'conflict': 30, 'no_evidence': 20}
exp_dev = {'easy': 14, 'multi_hop': 14, 'conflict': 14, 'no_evidence': 8}
for nm, m, exp in [('dev', d, exp_dev), ('test', t, exp_test)]:
    got = m.slice.value_counts().to_dict()
    if got != exp: err(f'{nm}: komposisi slice {got} != {exp}')
ct = t[t.slice == 'conflict'].conflict_type.value_counts().to_dict()
if ct != {'cross_source': 18, 'temporal_bi': 12}: err(f'test conflict_type {ct} != cross_source 18 / temporal_bi 12')
tp = (t.topic.value_counts(normalize=True) * 100).round(0).to_dict()
print('Topik test (%):', tp)

# train (opsional)
if a.train:
    tr = pd.read_json(a.train, lines=True)
    tr['as_of'] = pd.to_datetime(tr.as_of)
    print(f'Train: {len(tr)} klaim, as_of {tr.as_of.min().date()}..{tr.as_of.max().date()}')
    if tr.as_of.max() > pd.Timestamp('2021-12-31'): err('train: ada as_of setelah 2021-12-31')
    ov = set(tr.claim_text) & (set(d.claim_text) | set(t.claim_text))
    if ov: err(f'train beririsan dengan dev/test (claim_text): {sorted(ov)[:5]}')
    if 'event_id' in tr.columns:
        ov = set(tr.event_id.dropna()) & (set(d.event_id.dropna()) | set(t.event_id.dropna()))
        if ov: err(f'train beririsan dengan dev/test (event_id): {sorted(ov)[:5]}')
    if not (300 <= len(tr) <= 600): warn(f'jumlah train {len(tr)} di luar 300-600')

# qrels
q = pd.read_csv(a.qrels)
allc = pd.concat([d, t])
ev = {}
for p in a.adjud:
    j = pd.read_csv(p)
    col = 'evidence_union' if 'evidence_union' in j.columns else 'ev_union'
    for r in j.itertuples():
        v = getattr(r, col)
        ev[r.claim_id] = set() if pd.isna(v) else {x.strip() for x in str(v).split(';') if x.strip()}
lab = dict(zip(allc.claim_id, allc.label))
reason = dict(zip(allc.claim_id, allc.nei_reason))
asof = dict(zip(allc.claim_id, allc.as_of))
q['label_final'] = q.claim_id.map(lab)
nei = q.label_final == 'NOT_ENOUGH_EVIDENCE'
# klaim NEI: relevansi hanya untuk dokumen bukti terkait (klaim presisi); selebihnya 0
keep = q.apply(lambda r: r.doc_id in ev.get(r.claim_id, set()), axis=1)
before = int((q.relevance[nei] > 0).sum())
q.loc[nei & ~keep, 'relevance'] = 0
q.loc[nei & keep, 'relevance'] = q.loc[nei & keep, 'relevance'].clip(upper=1)
after = int((q.relevance[nei] > 0).sum())
print(f'qrels NEI: baris relevan {before} -> {after}')
# klaim non-NEI harus punya relevansi 2
for c in allc[allc.label != 'NOT_ENOUGH_EVIDENCE'].claim_id:
    s = q[q.claim_id == c]
    if (s.relevance == 2).sum() == 0:
        (err if c.startswith('ts') else warn)(f'qrels: {c} tanpa passage relevansi 2')
# tanggal bukti <= as_of
for r in q[q.relevance > 0].itertuples():
    dd = rd.get(str(r.doc_id))
    if dd is not None and dd > asof[r.claim_id]:
        err(f'qrels: {r.claim_id} {r.passage_id} rilis {dd.date()} > as_of {asof[r.claim_id].date()}')
missing = set(allc.claim_id) - set(q.claim_id)
if missing: err(f'qrels: klaim tanpa baris: {sorted(missing)[:10]}')
print('qrels relevansi:', q.relevance.value_counts().sort_index().to_dict())

# keluaran
os.makedirs(a.out, exist_ok=True)
files = []
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()
for nm, m in [('dev', d), ('test', t)]:
    p = os.path.join(a.out, f'claims_{nm}_final.jsonl')
    mm = m.copy(); mm['as_of'] = mm.as_of.dt.strftime('%Y-%m-%d')
    mm.drop(columns=['final']).to_json(p, orient='records', lines=True, force_ascii=False)
    files.append(p)
    p = os.path.join(a.out, f'claims_{nm}_visible.csv')
    mm[['claim_id', 'claim_text', 'as_of']].to_csv(p, index=False); files.append(p)
p = os.path.join(a.out, 'qrels.csv'); q.to_csv(p, index=False); files.append(p)
inputs = list(a.gold) + list(a.adjud) + [a.register] + ([a.train] if a.train else []) + list(a.extra)
manifest = {
    'tag': 'benchmark-v1',
    'counts': {'dev': len(d), 'test': len(t), 'qrels_rows': len(q),
               'test_labels': t.label.value_counts().to_dict(), 'dev_labels': d.label.value_counts().to_dict()},
    'outputs': {os.path.basename(f): sha(f) for f in files},
    'inputs': {os.path.basename(f): sha(f) for f in inputs if os.path.exists(f)},
    'errors': len(ERR), 'warnings': WARN,
}
json.dump(manifest, open(os.path.join(a.out, 'manifest.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)

for w in WARN: print('WARN ', w)
for e in ERR: print('ERROR', e)
print(f'\nSelesai: {len(ERR)} ERROR, {len(WARN)} WARN. Berkas di {a.out}\\')
sys.exit(1 if ERR else 0)
