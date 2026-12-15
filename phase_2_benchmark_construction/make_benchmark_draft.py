"""Draf klaim dev (50) + test (110) untuk benchmark TBP (BI temporal fact-checking).
Semua label dihitung dari data terverifikasi (register, cadev_bi.csv, infobox_timeline.csv), bukan ditebak.
Pakai:  python make_benchmark_draft.py --register source_register.csv --cadev cadev_bi.csv --out benchmark_draft
"""
import argparse, csv, json, random, re
from datetime import date, timedelta
import pandas as pd

BLN = ["Januari","Februari","Maret","April","Mei","Juni","Juli","Agustus","September","Oktober","November","Desember"]
def D(s): return date.fromisoformat(str(s)[:10])
def my(d): return f"{BLN[d.month-1]} {d.year}"
def dmy(d): return f"{d.day} {BLN[d.month-1]} {d.year}"
def pm(p): y, m = p.split("-"); return f"{BLN[int(m)-1]} {y}"
def r2(x): return f"{x:.2f}".replace(".", ",")
def r1(x): return f"{x:.1f}".replace(".", ",")
LAST = date(2026, 12, 14)
rng = random.Random(20261215)

def load(register, cadev):
    reg = pd.read_csv(register, low_memory=False)
    relmap = {r.doc_id: D(r.release_date) for r in reg.itertuples() if isinstance(r.release_date, str)}
    d = reg[reg.is_rdg_decision.astype(str) == "True"].copy()
    d["rate"] = d.policy_rate.astype(str).str.replace(",", ".").astype(float)
    d = d.sort_values("release_date")
    dec = [dict(date=D(r.release_date), rate=r.rate, doc=r.doc_id) for r in d.itertuples()]
    for i, x in enumerate(dec):
        p = dec[i-1]["rate"] if i else x["rate"]
        diff = round((x["rate"] - p) * 100)
        x["prev"] = p; x["bps"] = abs(diff); x["act"] = "tetap" if diff == 0 else ("naik" if diff > 0 else "turun")
    cd = pd.read_csv(cadev)
    cad = [dict(date=D(r.release_date), period=r.period, v=float(r.value_busd), doc=r.doc_id) for r in cd.itertuples()]
    return dec, cad, relmap

def rate_at(dec, a): return [x for x in dec if x["date"] <= a][-1]
def cad_at(cad, a): return [x for x in cad if x["date"] <= a][-1]
def atom(s, p, o, t): return [dict(subject=s, predicate=p, object=o, time=t)]
def C(text, as_of, label, atoms, topic, sl, ct, ev, docs, nei=None, rel="", notes=""):
    return dict(claim_text=text, as_of=as_of.isoformat(), label=label, gold_atoms=atoms, topic=topic, slice=sl, conflict_type=ct,
                event_id=ev, nei_reason=nei, source_doc_ids=";".join(docs), wiki_relation=rel, notes=notes)

def build(dec, cad, relmap):
    P = {}
    d23 = [x for x in dec if x["date"] >= D("2023-01-01")]
    cad23 = [x for x in cad if x["date"] >= D("2023-02-01") and x["period"] != "2026-11"]
    cad_ok = [x for x in cad23 if x["period"] not in ("2024-03", "2024-08") and x["period"] <= "2026-10"]
    # ---------- EASY: RDG
    pool = [x for x in d23 if not (x["date"].year == 2026 and x["date"].month == 6)]
    rng.shuffle(pool); out = []
    for i, x in enumerate(pool[:24]):
        r, p = x["rate"], x["prev"]
        S = {"tetap": [f"mempertahankan BI-Rate di level {r2(r)}%", f"menahan BI-Rate tetap {r2(r)}%"],
             "naik": [f"menaikkan BI-Rate {x['bps']} bps menjadi {r2(r)}%"], "turun": [f"menurunkan BI-Rate {x['bps']} bps menjadi {r2(r)}%"]}[x["act"]]
        ok = i % 2 == 0
        if ok: ph, lab = rng.choice(S), "SUPPORTED"
        else:
            lab = "REFUTED"
            if x["act"] == "tetap": ph = rng.choice([f"menaikkan BI-Rate 25 bps menjadi {r2(r+.25)}%", f"menurunkan BI-Rate 25 bps menjadi {r2(r-.25)}%"])
            elif rng.random() < .5: ph = f"mempertahankan BI-Rate di level {r2(p)}%"
            else:
                b2 = x["bps"] + 25; sg = 1 if x["act"] == "naik" else -1
                ph = f"{'menaikkan' if sg>0 else 'menurunkan'} BI-Rate {b2} bps menjadi {r2(p+sg*b2/100)}%"
        t = rng.choice([f"Pada RDG {my(x['date'])}, Bank Indonesia {ph}.", f"Dalam RDG {my(x['date'])}, BI {ph}."])
        a = min(x["date"] + timedelta(days=rng.randint(1, 14)), LAST)
        out.append(C(t, a, lab, atom("Bank Indonesia", "keputusan BI-Rate", f"{x['act']} ke {r2(r)}%", my(x["date"])), "moneter", "easy", "none",
                     f"rdg_{x['date']}", [x["doc"]]))
    P["easy_m"] = out
    # ---------- EASY: cadev
    pool = cad_ok[:]; rng.shuffle(pool); out = []
    for i, x in enumerate(pool[:14]):
        ok = i % 2 == 0; v = x["v"]
        if not ok:
            dl = rng.choice([-1, 1]) * rng.choice([0.6, 0.9, 1.3, 2.1, 3.4, 4.2]); v = round(v + dl, 1)
        t = rng.choice([f"Cadangan devisa Indonesia akhir {pm(x['period'])} sebesar US${r1(v)} miliar.",
                        f"Posisi cadangan devisa Indonesia pada akhir {pm(x['period'])} tercatat US${r1(v)} miliar.",
                        f"Pada akhir {pm(x['period'])}, cadangan devisa Indonesia mencapai {r1(v)} miliar dolar AS."])
        a = min(x["date"] + timedelta(days=rng.randint(0, 20)), LAST)
        out.append(C(t, a, "SUPPORTED" if ok else "REFUTED", atom("Cadangan devisa Indonesia", "sebesar", f"{r1(v)} miliar dolar AS", x["period"]),
                     "indikator", "easy", "none", f"cadev_{x['period']}", [x["doc"]]))
    P["easy_i"] = out
    # ---------- EASY: kelembagaan
    F = [("BI_6f0f58200bb92650","2017-01-06","Sugeng dan Rosmaya Hadi dilantik sebagai Deputi Gubernur Bank Indonesia pada Januari 2017.","Sugeng dan Rosmaya Hadi dilantik sebagai Deputi Gubernur Senior Bank Indonesia pada Januari 2017."),
         ("BI_15025fa7df599f7c","2018-04-18","Dody Budi Waluyo dilantik sebagai Deputi Gubernur Bank Indonesia pada April 2018.","Dody Budi Waluyo dilantik sebagai Deputi Gubernur Bank Indonesia pada Mei 2018."),
         ("BI_c89555af9e5d3e5a","2019-08-07","Destry Damayanti dilantik sebagai Deputi Gubernur Senior Bank Indonesia pada Agustus 2019.","Destry Damayanti dilantik sebagai Gubernur Bank Indonesia pada Agustus 2019."),
         ("sp_225820","2020-08-11","Doni Primanto Joewono dilantik sebagai Deputi Gubernur Bank Indonesia pada Agustus 2020.","Doni Primanto Joewono dilantik sebagai Deputi Gubernur Bank Indonesia pada Agustus 2021."),
         ("sp_240322","2022-01-06","Juda Agung dan Aida S. Budiman dilantik sebagai Deputi Gubernur Bank Indonesia pada Januari 2022.","Juda Agung dan Aida S. Budiman dilantik sebagai Deputi Gubernur Bank Indonesia pada Januari 2023."),
         ("sp_2510323","2023-04-18","Filianingsih Hendarta dilantik sebagai Deputi Gubernur Bank Indonesia pada April 2023.","Filianingsih Hendarta dilantik sebagai Deputi Gubernur Senior Bank Indonesia pada April 2023."),
         ("sp_2513923","2023-05-24","Perry Warjiyo resmi menjadi Gubernur Bank Indonesia untuk periode 2023-2028.","Perry Warjiyo resmi menjadi Gubernur Bank Indonesia untuk periode 2023-2026."),
         ("sp_2616624","2024-08-07","Destry Damayanti kembali dilantik sebagai Deputi Gubernur Senior Bank Indonesia pada Agustus 2024.","Destry Damayanti kembali dilantik sebagai Deputi Gubernur Senior Bank Indonesia pada Agustus 2023."),
         ("sp_2718525","2025-08-11","Ricky Perdana Gozali dilantik sebagai Deputi Gubernur Bank Indonesia pada Agustus 2025.","Ricky Perdana Gozali dilantik sebagai Deputi Gubernur Bank Indonesia pada Februari 2025."),
         ("sp_283626","2026-02-09","Thomas Djiwandono dilantik sebagai Deputi Gubernur Bank Indonesia pada Februari 2026.","Thomas Djiwandono dilantik sebagai Gubernur Bank Indonesia pada Februari 2026.")]
    out = []
    for i, (doc, ds, s, rr) in enumerate(F):
        ok = i % 2 == 0; rd = D(ds)
        a = min(max(rd, D("2023-01-02")) + timedelta(days=rng.randint(1, 400 if rd < D("2025-01-01") else 40)), LAST)
        out.append(C(s if ok else rr, a, "SUPPORTED" if ok else "REFUTED", atom("pejabat BI", "dilantik", s[:-1], ds), "kelembagaan", "easy", "none", f"pejabat_{ds}", [doc]))
    P["easy_k"] = out
    # ---------- MULTI-HOP: selisih BI-Rate
    cand = [(a, b) for a in d23 for b in d23 if (b["date"] - a["date"]).days >= 120 and a["rate"] != b["rate"]
            and not any(z["date"].year == 2026 and z["date"].month == 6 for z in (a, b))]
    rng.shuffle(cand); out = []; used = set()
    for a, b in cand:
        if a["date"] in used or b["date"] in used: continue
        used |= {a["date"], b["date"]}
        diff = round((b["rate"] - a["rate"]) * 100); dirn = "lebih tinggi" if diff > 0 else "lebih rendah"; X = abs(diff)
        ok = len(out) % 2 == 0
        if ok: txt = f"BI-Rate setelah RDG {my(b['date'])} {dirn} {X} bps dibandingkan setelah RDG {my(a['date'])}."; lab = "SUPPORTED"
        elif rng.random() < .5:
            txt = f"BI-Rate setelah RDG {my(b['date'])} {dirn} {X+rng.choice([25,50])} bps dibandingkan setelah RDG {my(a['date'])}."; lab = "REFUTED"
        else:
            txt = f"BI-Rate setelah RDG {my(b['date'])} {'lebih rendah' if diff>0 else 'lebih tinggi'} {X} bps dibandingkan setelah RDG {my(a['date'])}."; lab = "REFUTED"
        out.append(C(txt, min(b["date"] + timedelta(days=rng.randint(0, 10)), LAST), lab, atom("BI-Rate", "selisih", f"{diff} bps", f"{a['date']}..{b['date']}"),
                     "moneter", "multi_hop", "none", f"mh_rate_{a['date']}_{b['date']}", [a["doc"], b["doc"]]))
        if len(out) >= 10: break
    P["mh_rate"] = out
    # ---------- MULTI-HOP: hitungan keputusan
    fam = [("2023", D("2023-01-01"), D("2023-12-31"), "naik", D("2023-12-31"), "Sepanjang 2023, BI menaikkan BI-Rate sebanyak {n} kali."),
           ("2024h", D("2024-01-01"), D("2024-12-31"), "naik", D("2024-12-31"), "Sepanjang 2024, BI menaikkan BI-Rate sebanyak {n} kali."),
           ("2024c", D("2024-01-01"), D("2024-12-31"), "turun", D("2025-01-05"), "Selama 2024, BI menurunkan BI-Rate sebanyak {n} kali."),
           ("2025", D("2025-01-01"), D("2025-12-31"), "turun", D("2025-12-31"), "Sepanjang 2025, BI menurunkan BI-Rate sebanyak {n} kali."),
           ("2025h1", D("2025-01-01"), D("2025-06-30"), "turun", D("2025-06-30"), "Antara Januari dan Juni 2025, BI menurunkan BI-Rate sebanyak {n} kali."),
           ("2025h2", D("2025-07-01"), D("2025-12-31"), "turun", D("2025-12-31"), "Pada semester II 2025, BI menurunkan BI-Rate sebanyak {n} kali."),
           ("2026a", D("2026-01-01"), D("2026-06-30"), "naik", D("2026-06-30"), "Pada semester I 2026, BI menaikkan BI-Rate sebanyak {n} kali."),
           ("2026b", D("2026-01-01"), D("2026-11-30"), "naik", D("2026-11-30"), "Sampai akhir November 2026, BI menaikkan BI-Rate sebanyak {n} kali pada tahun 2026."),
           ("2026c", D("2026-01-01"), D("2026-05-31"), "naik", D("2026-05-31"), "Sampai akhir Mei 2026, BI menaikkan BI-Rate sebanyak {n} kali pada tahun 2026.")]
    rng.shuffle(fam); out = []
    for i, (k, s, e, act, a, tpl) in enumerate(fam):
        ds = [x for x in dec if s <= x["date"] <= e and x["act"] == act]; n = len(ds)
        ok = i % 2 == 0; nn = n if ok else (n + 1 if n < 3 or rng.random() < .5 else n - 1)
        out.append(C(tpl.format(n=nn), a, "SUPPORTED" if ok else "REFUTED", atom("BI", f"{'menaikkan' if act=='naik' else 'menurunkan'} BI-Rate", f"{n} kali", f"{s}..{e}"),
                     "moneter", "multi_hop", "none", f"mh_count_{k}", [x["doc"] for x in dec if s <= x["date"] <= e]))
    P["mh_count"] = out
    # ---------- MULTI-HOP: BI-Rate + cadev
    pool = [x for x in dec if D("2023-01-19") <= x["date"] <= D("2024-05-22")]; rng.shuffle(pool); out = []
    for i, x in enumerate(pool[:10]):
        cl = cad_at(cad, x["date"]); ok = i % 2 == 0; v = cl["v"] if ok else round(cl["v"] + rng.choice([-3.1, -1.4, 1.7, 2.8]), 1)
        ph = {"tetap": f"BI-Rate tetap di level {r2(x['rate'])}%", "naik": f"BI-Rate naik menjadi {r2(x['rate'])}%", "turun": f"BI-Rate turun menjadi {r2(x['rate'])}%"}[x["act"]]
        out.append(C(f"Ketika BI mengumumkan hasil RDG pada {dmy(x['date'])} ({ph}), cadangan devisa terbaru yang telah dirilis BI sebesar US${r1(v)} miliar.",
                     x["date"], "SUPPORTED" if ok else "REFUTED", atom("Cadangan devisa terbaru", "sebesar", f"{r1(v)} miliar dolar AS", str(x["date"])),
                     "moneter", "multi_hop", "none", f"mh_rdgcad_{x['date']}", [x["doc"], cl["doc"]],
                     notes="as_of sebelum 2024-05-29: infobox Wikipedia kosong, tidak ada konflik"))
    P["mh_rdgcad"] = out
    # ---------- MULTI-HOP: selisih cadev
    out = []; used = set(); cl = cad23[:]; rng.shuffle(cl)
    for a in cl:
        for b in cl:
            if b["period"] <= a["period"] or a["period"] in used or b["period"] in used: continue
            ma = int(a["period"][:4]) * 12 + int(a["period"][5:]); mb = int(b["period"][:4]) * 12 + int(b["period"][5:])
            diff = round(b["v"] - a["v"], 1)
            if mb - ma < 2 or abs(diff) < 0.5: continue
            ok = len(out) % 2 == 0; dirn = "lebih tinggi" if diff > 0 else "lebih rendah"; X = abs(diff)
            if ok: t, lab = f"Cadangan devisa Indonesia akhir {pm(b['period'])} {dirn} US${r1(X)} miliar dibandingkan akhir {pm(a['period'])}.", "SUPPORTED"
            elif rng.random() < .5: t, lab = f"Cadangan devisa Indonesia akhir {pm(b['period'])} {dirn} US${r1(X+rng.choice([0.7,1.5,2.4]))} miliar dibandingkan akhir {pm(a['period'])}.", "REFUTED"
            else: t, lab = f"Cadangan devisa Indonesia akhir {pm(b['period'])} {'lebih rendah' if diff>0 else 'lebih tinggi'} US${r1(X)} miliar dibandingkan akhir {pm(a['period'])}.", "REFUTED"
            out.append(C(t, min(b["date"] + timedelta(days=rng.randint(0, 15)), LAST), lab, atom("Cadangan devisa", "selisih", f"{r1(diff)} miliar dolar AS", f"{a['period']}..{b['period']}"),
                         "indikator", "multi_hop", "none", f"mh_cad_{a['period']}_{b['period']}", [a["doc"], b["doc"]]))
            used |= {a["period"], b["period"]}; break
        if len(out) >= 16: break
    P["mh_cad"] = out
    # ---------- MULTI-HOP: kelembagaan
    K = [("Ricky Perdana Gozali dilantik sebagai Deputi Gubernur BI lebih dulu daripada Thomas Djiwandono.", "Thomas Djiwandono dilantik sebagai Deputi Gubernur BI lebih dulu daripada Ricky Perdana Gozali.", "2026-02-10", ["sp_2718525", "sp_283626"], "mh_urut_ricky_thomas"),
         ("Filianingsih Hendarta dilantik sebagai Deputi Gubernur BI sebelum Perry Warjiyo ditetapkan untuk periode 2023-2028.", "Perry Warjiyo ditetapkan untuk periode 2023-2028 sebelum Filianingsih Hendarta dilantik sebagai Deputi Gubernur BI.", "2023-05-26", ["sp_2510323", "sp_2513923"], "mh_urut_filian_perry"),
         ("Susunan Dewan Gubernur BI setelah pelantikan 2 September 2026 terdiri dari satu Gubernur, satu Deputi Gubernur Senior, dan empat Deputi Gubernur.", "Susunan Dewan Gubernur BI setelah pelantikan 2 September 2026 terdiri dari satu Gubernur, satu Deputi Gubernur Senior, dan lima Deputi Gubernur.", "2026-09-05", ["sp_2817826"], "mh_susunan_2026-09"),
         ("Destry Damayanti kembali dilantik sebagai Deputi Gubernur Senior setelah Filianingsih Hendarta dilantik sebagai Deputi Gubernur.", "Destry Damayanti kembali dilantik sebagai Deputi Gubernur Senior sebelum Filianingsih Hendarta dilantik sebagai Deputi Gubernur.", "2024-08-09", ["sp_2616624", "sp_2510323"], "mh_urut_destry_filian"),
         ("Thomas Djiwandono dilantik sebagai Deputi Gubernur BI setelah Destry Damayanti kembali dilantik sebagai Deputi Gubernur Senior.", "Thomas Djiwandono dilantik sebagai Deputi Gubernur BI sebelum Destry Damayanti kembali dilantik sebagai Deputi Gubernur Senior.", "2026-02-12", ["sp_283626", "sp_2616624"], "mh_urut_thomas_destry"),
         ("Juda Agung dan Aida S. Budiman dilantik sebagai Deputi Gubernur BI sebelum Filianingsih Hendarta dilantik.", "Juda Agung dan Aida S. Budiman dilantik sebagai Deputi Gubernur BI setelah Filianingsih Hendarta dilantik.", "2023-04-20", ["sp_240322", "sp_2510323"], "mh_urut_juda_filian")]
    out = []
    for i, (s, r, a, docs, ev) in enumerate(K):
        ok = i % 2 == 0
        out.append(C(s if ok else r, D(a), "SUPPORTED" if ok else "REFUTED", atom("pelantikan pejabat BI", "urutan", s[:-1], a), "kelembagaan", "multi_hop", "none", ev, docs))
    P["mh_k"] = out
    # ---------- TEMPORAL_BI
    tl = []; i = 0
    while i < len(dec):
        j = i
        while j + 1 < len(dec) and dec[j+1]["rate"] == dec[i]["rate"]: j += 1
        if j + 1 < len(dec) and dec[j+1]["date"] >= D("2023-01-01"):
            tl.append(dict(L=dec[i]["rate"], da=dec[i]["date"], db=dec[j+1]["date"], docb=dec[j+1]["doc"], doca=dec[i]["doc"]))
        i = j + 1
    TXT = ["BI-Rate sebesar {L}%.", "Suku bunga acuan Bank Indonesia berada di level {L}%.", "Level BI-Rate saat ini adalah {L}%.", "BI-Rate saat ini {L}%."]
    def pair(t, name=None):
        L = t["L"]; txt = (name or rng.choice(TXT)).format(L=r2(L))
        if name: txt = name.format(L=r2(L))
        lo = max(t["da"] + timedelta(days=1), D("2023-01-02")); hi = min(t["db"] - timedelta(days=1), lo + timedelta(days=60)); a1 = lo + timedelta(days=rng.randint(0, max(0, (hi - lo).days)))
        a2 = min(t["db"] + timedelta(days=rng.randint(1, 30)), LAST)
        res = []
        for a in (a1, a2):
            cur = rate_at(dec, a); lab = "SUPPORTED" if abs(cur["rate"] - L) < 1e-9 else "REFUTED"
            docs = [cur["doc"]] if lab == "SUPPORTED" else [cur["doc"], t["doca"]]
            res.append(C(txt, a, lab, atom("BI-Rate", "bernilai", f"{r2(L)}%", "as_of"), "moneter", "conflict", "temporal_bi", f"birate_{r2(L)}_{t['da']}", docs,
                         notes=("nama_instrumen: " if name else "") + f"rilis yang menggantikan: {t['docb']} ({t['db']})"))
        return res
    tl2 = tl[:]; rng.shuffle(tl2)
    P["tb_level"] = [pair(t) for t in tl2[:7]]
    name_t = [t for t in tl2[7:]]
    pairs = []
    for t in name_t[:5]:
        alt = "BI-Rate" if t["db"] < D("2023-12-21") else "BI 7-Day Reverse Repo Rate"
        pairs.append(pair(t, name=alt + " sebesar {L}%."))
    P["tb_name"] = pairs
    # ---------- CROSS_SOURCE cadev
    W = [(D("2024-05-30"), D("2025-04-17"), 140.4, "2024-03", "wiki_10458_25770485"), (D("2025-04-18"), D("2026-10-28"), 150.2, "2024-08", "wiki_10458_27158671")]
    sa, sb, cons = [], [], []
    for (s, e, w, wp, wd) in W:
        asofs = {s}
        for c in cad:
            for k in (0, 2):
                if s <= c["date"] + timedelta(days=k) <= e: asofs.add(c["date"] + timedelta(days=k))
        for a in sorted(asofs):
            b = cad_at(cad, a)
            if abs(b["v"] - w) < .05: continue
            note = f"Wikipedia (rev {wd}) menampilkan {r1(w)} ({pm(wp)}); BI terbaru {r1(b['v'])} ({pm(b['period'])})"
            ta = rng.choice([f"Cadangan devisa terbaru Indonesia sebesar US${r1(w)} miliar.", f"Per {dmy(a)}, posisi cadangan devisa terkini Indonesia adalah US${r1(w)} miliar.", f"Cadangan devisa Indonesia yang terakhir dilaporkan mencapai US${r1(w)} miliar."])
            tb = rng.choice([f"Cadangan devisa terbaru Indonesia sebesar US${r1(b['v'])} miliar.", f"Per {dmy(a)}, posisi cadangan devisa terkini Indonesia adalah US${r1(b['v'])} miliar.", f"Cadangan devisa Indonesia yang terakhir dilaporkan mencapai US${r1(b['v'])} miliar."])
            sa.append(C(ta, a, "REFUTED", atom("Cadangan devisa terbaru", "sebesar", f"{r1(w)} miliar dolar AS", "as_of"), "indikator", "conflict", "cross_source", f"xs_cadev_a_{a}", [b["doc"], wd], rel="wiki_stale", notes=note))
            sb.append(C(tb, a, "SUPPORTED", atom("Cadangan devisa terbaru", "sebesar", f"{r1(b['v'])} miliar dolar AS", "as_of"), "indikator", "conflict", "cross_source", f"xs_cadev_b_{a}", [b["doc"], wd], rel="wiki_stale", notes=note))
        bp = [c for c in cad if c["period"] == wp][0]
        for k, (ok, v) in enumerate([(True, w), (False, 145.2 if w < 145 else 144.6)]):
            a = s + timedelta(days=rng.randint(5, max(6, (e - s).days - 5)))
            tx = [f"Cadangan devisa Indonesia akhir {pm(wp)} sebesar US${r1(v)} miliar.", f"Pada akhir {pm(wp)}, cadangan devisa Indonesia tercatat US${r1(v)} miliar."][k]
            cons.append(C(tx, a, "SUPPORTED" if ok else "REFUTED", atom("Cadangan devisa Indonesia", "sebesar", f"{r1(v)} miliar dolar AS", wp), "indikator", "conflict", "cross_source",
                          f"xs_cadev_c_{wp}_{k}", [bp["doc"], wd], rel="wiki_consistent", notes=f"Wikipedia (rev {wd}) menampilkan {r1(w)} untuk {pm(wp)} = BI"))
    rng.shuffle(sa); rng.shuffle(sb)
    P["xs_stale_cad"] = sa[:9] + sb[:8]; rng.shuffle(P["xs_stale_cad"]); P["xs_cons_cad"] = cons
    # ---------- CROSS_SOURCE pejabat
    X = lambda *a, **k: C(*a, **k)
    P["xs_stale_off"] = [
        X("Per 28 Juli 2026, Perry Warjiyo menjabat sebagai Gubernur Bank Indonesia.", D("2026-07-28"), "REFUTED", atom("Perry Warjiyo", "menjabat", "Gubernur BI", "2026-07-28"), "kelembagaan", "conflict", "cross_source", "xs_off_perry_0728", ["sp_2814626", "wiki_26036_28936611"], rel="wiki_stale", notes="BI 2026-07-27: Perry mundur 25 Juli, Destry Pjs. Hal. Gubernur Wikipedia masih Perry (rev 2026-02-06)"),
        X("Destry Damayanti ditetapkan sebagai Pejabat Gubernur sementara Bank Indonesia.", D("2026-07-28"), "SUPPORTED", atom("Destry Damayanti", "ditetapkan sebagai", "Pejabat Gubernur sementara BI", "2026-07-26"), "kelembagaan", "conflict", "cross_source", "xs_off_destry_pjs", ["sp_2814626", "wiki_26036_28936611"], rel="wiki_stale", notes="hal. Gubernur Wikipedia belum memuat (rev 2026-07-29)"),
        X("Per 1 September 2026, Destry Damayanti telah dilantik sebagai Gubernur Bank Indonesia.", D("2026-09-01"), "REFUTED", atom("Destry Damayanti", "dilantik sebagai", "Gubernur BI", "2026-09-01"), "kelembagaan", "conflict", "cross_source", "xs_off_destry_0901", ["sp_2814626", "wiki_26036_29503071"], rel="wiki_error", notes="BI: baru Pjs.; pelantikan 2026-09-02. Wikipedia menulis petahana sejak 27 Juli"),
        X("Gubernur Bank Indonesia saat ini adalah Perry Warjiyo.", D("2026-07-27"), "REFUTED", atom("Gubernur BI", "adalah", "Perry Warjiyo", "2026-07-27"), "kelembagaan", "conflict", "cross_source", "xs_off_perry_0727", ["sp_2814626", "wiki_26036_28936611"], rel="wiki_stale", notes="rilis BI terbit 2026-07-27")]
    P["xs_cons_off"] = [
        X("Per 7 Februari 2026, Perry Warjiyo menjabat sebagai Gubernur Bank Indonesia.", D("2026-02-07"), "SUPPORTED", atom("Perry Warjiyo", "menjabat", "Gubernur BI", "2026-02-07"), "kelembagaan", "conflict", "cross_source", "xs_off_perry_0207", ["sp_2513923", "wiki_26036_28936611"], rel="wiki_consistent"),
        X("Per 10 Februari 2026, Thomas Djiwandono telah dilantik sebagai Deputi Gubernur Bank Indonesia.", D("2026-02-10"), "SUPPORTED", atom("Thomas Djiwandono", "dilantik sebagai", "Deputi Gubernur BI", "2026-02-09"), "kelembagaan", "conflict", "cross_source", "xs_off_thomas_0210", ["sp_283626", "wiki_4685759_28945609"], rel="wiki_consistent"),
        X("Per 7 Februari 2026, Destry Damayanti menjabat sebagai Deputi Gubernur Senior Bank Indonesia.", D("2026-02-07"), "SUPPORTED", atom("Destry Damayanti", "menjabat", "Deputi Gubernur Senior BI", "2026-02-07"), "kelembagaan", "conflict", "cross_source", "xs_off_destry_0207", ["sp_2616624", "wiki_4686019_28936778"], rel="wiki_consistent"),
        X("Per 4 September 2026, Destry Damayanti menjabat sebagai Gubernur Bank Indonesia.", D("2026-09-04"), "SUPPORTED", atom("Destry Damayanti", "menjabat", "Gubernur BI", "2026-09-04"), "kelembagaan", "conflict", "cross_source", "xs_off_destry_0904", ["sp_2817826", "wiki_26036_29690928"], rel="wiki_consistent"),
        X("Per 4 September 2026, Aida S. Budiman menjabat sebagai Deputi Gubernur Senior Bank Indonesia.", D("2026-09-04"), "SUPPORTED", atom("Aida S. Budiman", "menjabat", "Deputi Gubernur Senior BI", "2026-09-04"), "kelembagaan", "conflict", "cross_source", "xs_off_aida_0904", ["sp_2817826", "wiki_4686019_29693841"], rel="wiki_consistent"),
        X("Per 4 September 2026, Solikin M. Juhro menjabat sebagai Deputi Gubernur Bank Indonesia.", D("2026-09-04"), "SUPPORTED", atom("Solikin M. Juhro", "menjabat", "Deputi Gubernur BI", "2026-09-04"), "kelembagaan", "conflict", "cross_source", "xs_off_solikin_0904", ["sp_2817826", "wiki_4685759_29698482"], rel="wiki_consistent", notes="as_of 4 Sep: revisi keliru/koreksi 3 Sep tidak ambigu")]
    # ---------- NO_EVIDENCE
    nz = lambda t, a, ev, docs, ar, topic, nei, notes="": C(t, a, "NOT_ENOUGH_EVIDENCE", ar, topic, "no_evidence", "none", ev, docs, nei=nei, notes=notes)
    pool = [x for x in d23 if not (x["date"].year == 2026 and x["date"].month == 6)]; rng.shuffle(pool); out = []
    for x in pool[:7]:
        ph = {"tetap": f"mempertahankan BI-Rate di level {r2(x['rate'])}%", "naik": f"menaikkan BI-Rate menjadi {r2(x['rate'])}%", "turun": f"menurunkan BI-Rate menjadi {r2(x['rate'])}%"}[x["act"]]
        out.append(nz(f"Pada RDG {my(x['date'])}, Bank Indonesia {ph}.", x["date"] - timedelta(days=rng.randint(3, 10)), f"nei_rdg_{x['date']}", [], atom("Bank Indonesia", "keputusan BI-Rate", ph, my(x["date"])), "moneter", "belum_terbit", f"keputusan terbit {x['date']}"))
    P["nei_rdg"] = out
    pool = [x for x in cad_ok if x["date"].day >= 5 and x["period"] >= "2023-02"]; rng.shuffle(pool); out = []
    for x in pool[:7]:
        first = date(x["date"].year, x["date"].month, 1); a = max(first, x["date"] - timedelta(days=rng.randint(1, 4)))
        out.append(nz(f"Cadangan devisa Indonesia akhir {pm(x['period'])} sebesar US${r1(x['v'])} miliar.", a, f"nei_cad_{x['period']}", [], atom("Cadangan devisa Indonesia", "sebesar", f"{r1(x['v'])} miliar dolar AS", x["period"]), "indikator", "belum_terbit", f"rilis terbit {x['date']}"))
    P["nei_cad"] = out
    P["nei_off"] = [nz("Ricky Perdana Gozali telah dilantik sebagai Deputi Gubernur Bank Indonesia.", D("2025-08-05"), "nei_off_ricky", [], atom("Ricky Perdana Gozali", "dilantik", "Deputi Gubernur BI", "2025-08-11"), "kelembagaan", "belum_terbit", "pelantikan 2025-08-11"),
        nz("Filianingsih Hendarta telah dilantik sebagai Deputi Gubernur Bank Indonesia.", D("2023-04-10"), "nei_off_filian", [], atom("Filianingsih Hendarta", "dilantik", "Deputi Gubernur BI", "2023-04-18"), "kelembagaan", "belum_terbit", "pelantikan 2023-04-18"),
        nz("Destry Damayanti kembali dilantik sebagai Deputi Gubernur Senior Bank Indonesia.", D("2024-08-01"), "nei_off_destry", [], atom("Destry Damayanti", "dilantik kembali", "Deputi Gubernur Senior BI", "2024-08-07"), "kelembagaan", "belum_terbit", "pelantikan 2024-08-07"),
        nz("Aida S. Budiman telah dilantik sebagai Deputi Gubernur Senior Bank Indonesia.", D("2026-09-01"), "nei_off_aida", [], atom("Aida S. Budiman", "dilantik", "Deputi Gubernur Senior BI", "2026-09-02"), "kelembagaan", "belum_terbit", "pelantikan 2026-09-02"),
        nz("Perry Warjiyo telah mengundurkan diri dari jabatan Gubernur Bank Indonesia.", D("2026-07-20"), "nei_off_perry", [], atom("Perry Warjiyo", "mengundurkan diri", "Gubernur BI", "2026-07-25"), "kelembagaan", "belum_terbit", "rilis BI 2026-07-27"),
        nz("Destry Damayanti telah ditetapkan sebagai Pejabat Gubernur sementara Bank Indonesia.", D("2026-07-26"), "nei_off_pjs", [], atom("Destry Damayanti", "ditetapkan", "Pjs. Gubernur BI", "2026-07-26"), "kelembagaan", "belum_terbit", "rilis BI 2026-07-27")]
    fw = [("BI akan menurunkan BI-Rate pada RDG Januari 2027.", "2026-12-10", "moneter"), ("BI-Rate akan berada di level 6,50% pada akhir 2027.", "2026-12-12", "moneter"),
          ("Cadangan devisa Indonesia akan melampaui US$160 miliar pada pertengahan 2027.", "2026-12-12", "indikator"), ("Destry Damayanti akan mengundurkan diri dari jabatan Gubernur Bank Indonesia sebelum akhir 2027.", "2026-12-12", "kelembagaan"),
          ("BI akan menaikkan BI-Rate pada RDG Juli 2025.", "2025-06-30", "moneter"), ("Cadangan devisa Indonesia akan mencapai US$160 miliar pada 2025.", "2024-12-31", "indikator")]
    P["nei_tad"] = [nz(t, D(a), f"nei_fw_{i}", [], atom("BI", "prediksi", t[:-1], a), tp, "tidak_ada_dokumen", "klaim prospektif; tidak ada dokumen BI yang menyatakannya") for i, (t, a, tp) in enumerate(fw)]
    pool = [x for x in cad_ok if x["period"] >= "2023-02"]; rng.shuffle(pool); out = []
    for x in pool[:5]:
        v = f"{x['v']:.1f}" + str(rng.randint(1, 9)); a = min(x["date"] + timedelta(days=rng.randint(0, 15)), LAST)
        out.append(nz(f"Cadangan devisa Indonesia akhir {pm(x['period'])} sebesar US${v.replace('.', ',')} miliar.", a, f"nei_prec_{x['period']}", [x["doc"]], atom("Cadangan devisa Indonesia", "sebesar", f"{v.replace('.', ',')} miliar dolar AS", x["period"]), "indikator", "tidak_disebut", "presisi dua desimal; rilis BI satu desimal"))
    P["nei_td"] = out
    return P

QUOTA = {  # (pool, n_test, n_dev) ; pair-pools dihitung dalam pasangan
 "easy_m": (15, 7), "easy_i": (8, 4), "easy_k": (7, 3), "mh_rate": (7, 3), "mh_count": (5, 2), "mh_rdgcad": (5, 3), "mh_cad": (9, 4), "mh_k": (4, 2),
 "tb_level": (4, 2), "tb_name": (2, 1), "xs_stale_cad": (9, 4), "xs_stale_off": (3, 1), "xs_cons_off": (4, 2), "xs_cons_cad": (2, 1),
 "nei_rdg": (4, 2), "nei_cad": (4, 2), "nei_off": (4, 1), "nei_tad": (4, 2), "nei_td": (4, 1)}

def assign(P):
    dev, test = [], []; SEEN = set()
    T = lambda i: (i[0] if isinstance(i, list) else i)["claim_text"]
    def pick(items, n):
        out = []
        for i in items:
            if len(out) == n: break
            if T(i) in SEEN: continue
            SEEN.add(T(i)); out.append(i)
        return out
    for k, (nt, nd) in QUOTA.items():
        if k == "xs_stale_off": test_i, dev_i = P[k][:3], P[k][3:4]; [SEEN.add(T(i)) for i in test_i + dev_i]
        else: test_i = pick(P[k], nt); dev_i = pick(P[k], nd)
        assert len(test_i) == nt and len(dev_i) == nd, (k, len(test_i), len(dev_i), nt, nd)
        for tgt, src in ((test, test_i), (dev, dev_i)):
            for it in src: tgt.extend(it if isinstance(it, list) else [it])
    return dev, test


def paraphrase(S, p=0.35):
    """Parafrase ~35% klaim yang bukan pasangan temporal (teks pasangan harus identik). Makna dan angka tidak berubah."""
    R = [(r"^Cadangan devisa Indonesia akhir (\w+ \d{4}) sebesar (US\$[\d,]+ miliar)\.$", [r"Per akhir \1, cadangan devisa RI berada di \2.", r"Cadangan devisa RI pada akhir \1 adalah \2."]),
         (r"^Pada RDG (\w+ \d{4}), (?:Bank Indonesia|BI) (.+)\.$", [r"Hasil RDG \1: BI \2.", r"Di RDG \1, BI \2."]),
         (r"^((?:[A-Z][a-z]+\.? ?)+.*(?:dilantik|menjadi).*) pada ((?:" + "|".join(BLN) + r") \d{4})\.$", [r"Pada \2, \1."]),
         (r"^Cadangan devisa terbaru Indonesia sebesar (US\$[\d,]+ miliar)\.$", [r"Angka terbaru cadangan devisa Indonesia adalah \1."]),
         (r"^Cadangan devisa Indonesia yang terakhir dilaporkan mencapai (US\$[\d,]+ miliar)\.$", [r"Laporan cadangan devisa Indonesia yang paling baru menyebut \1."]),
         (r"^Cadangan devisa Indonesia akhir (\w+ \d{4}) (lebih tinggi|lebih rendah) (US\$[\d,]+ miliar) dibandingkan akhir (\w+ \d{4})\.$", [r"Dibanding akhir \4, cadangan devisa Indonesia akhir \1 \2 \3."]),
         (r"^Sepanjang (\d{4}), BI (menaikkan|menurunkan) BI-Rate sebanyak (\d+) kali\.$", [r"BI \2 BI-Rate sebanyak \3 kali sepanjang \1."])]
    n = 0
    for c in S:
        if c["conflict_type"] == "temporal_bi" or rng.random() > p: continue
        for pat, outs in R:
            m = re.match(pat, c["claim_text"])
            if m:
                c["claim_text"] = m.expand(rng.choice(outs)); c["notes"] = (c["notes"] + "; " if c["notes"] else "") + "diparafrase"; n += 1; break
    return n

def check(dev, test, relmap):
    errs = []
    for name, S in (("dev", dev), ("test", test)):
        for c in S:
            a = D(c["as_of"])
            if not (D("2023-01-01") <= a <= LAST): errs.append((name, c["claim_text"], "as_of di luar 2023..2026"))
            for d in filter(None, c["source_doc_ids"].split(";")):
                if d not in relmap: errs.append((name, d, "doc tidak ada di register"))
                elif relmap[d] > a: errs.append((name, c["claim_text"], f"bukti {d} terbit {relmap[d]} > as_of {a}"))
            if c["label"] == "NOT_ENOUGH_EVIDENCE" and not c["nei_reason"]: errs.append((name, c["claim_text"], "nei_reason kosong"))
    ev_dev = {c["event_id"] for c in dev}; ev_test = {c["event_id"] for c in test}
    if ev_dev & ev_test: errs.append(("split", sorted(ev_dev & ev_test), "event_id muncul di dev dan test"))
    td = {c["claim_text"] for c in dev} & {c["claim_text"] for c in test}
    if td: errs.append(("split", sorted(td), "claim_text sama di dev dan test"))
    return errs

def write(dev, test, out):
    import os; os.makedirs(out, exist_ok=True)
    cols = ["claim_id","claim_text","as_of","label","gold_atoms","topic","slice","conflict_type","event_id","nei_reason","author","source_doc_ids","evidence_quote","wiki_relation","notes"]
    for name, S, pre in (("dev", dev, "dv"), ("test", test, "ts")):
        S = S[:]; rng.shuffle(S)
        for i, c in enumerate(S, 1): c["claim_id"] = f"{pre}-{i:04d}"; c["author"] = "script"; c["guideline_version"] = "1.0.1"
        with open(f"{out}/claims_{name}_gold.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f); w.writerow(cols)
            for c in S: w.writerow([c["claim_id"], c["claim_text"], c["as_of"], c["label"], json.dumps(c["gold_atoms"], ensure_ascii=False), c["topic"], c["slice"], c["conflict_type"], c["event_id"], c["nei_reason"] or "", c["author"], c["source_doc_ids"], "", c["wiki_relation"], c["notes"]])
        with open(f"{out}/claims_{name}_gold.jsonl", "w", encoding="utf-8") as f:
            for c in S:
                o = {k: c.get(k) for k in ["claim_id","claim_text","as_of","label","gold_atoms","topic","slice","conflict_type","event_id","nei_reason","author","guideline_version"]}
                o["source_doc_ids"] = [d for d in c["source_doc_ids"].split(";") if d]; f.write(json.dumps(o, ensure_ascii=False) + "\n")
        B = S[:]; rng.shuffle(B)   # lembar anotasi buta: urutan diacak, hanya 3 kolom terlihat
        with open(f"{out}/annotation_sheet_{name}_BLIND.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f); w.writerow(["claim_id","claim_text","as_of","label","evidence_doc_id","evidence_quote","rationale","confidence_1_3"])
            for c in B: w.writerow([c["claim_id"], c["claim_text"], c["as_of"], "", "", "", "", ""])
    return

def report(dev, test):
    from collections import Counter
    lines = []
    for n, S in (("dev", dev), ("test", test)):
        lines += [f"== {n}: {len(S)} klaim", f"slice: {dict(Counter(c['slice'] for c in S))}", f"conflict_type: {dict(Counter(c['conflict_type'] for c in S))}",
                  f"label: {dict(Counter(c['label'] for c in S))}", f"topic: {dict(Counter(c['topic'] for c in S))}",
                  f"nei_reason: {dict(Counter(c['nei_reason'] for c in S if c['nei_reason']))}", f"wiki_relation: {dict(Counter(c['wiki_relation'] for c in S if c['wiki_relation']))}"]
    return "\n".join(lines)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--register", required=True); ap.add_argument("--cadev", required=True); ap.add_argument("--out", default="benchmark_draft")
    a = ap.parse_args()
    dec, cad, relmap = load(a.register, a.cadev); P = build(dec, cad, relmap); dev, test = assign(P)
    print('diparafrase:', paraphrase(dev) + paraphrase(test))
    errs = check(dev, test, relmap)
    print(report(dev, test)); print("ERRORS:", len(errs))
    for e in errs[:30]: print(" ", e)
    write(dev, test, a.out)
