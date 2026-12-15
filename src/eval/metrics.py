"""Metrik Fase 3. Membaca outputs.jsonl + gold + qrels; gold tidak pernah menyentuh sistem.

Per item dihitung dulu (item_scores), lalu diagregasi keseluruhan dan per kelompok
(slice, topic, conflict_type, sumber bukti).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .contract import NEI, VERDICTS
from .data import latest_wiki_doc, passage_meta

GROUP_COLS = ("slice", "topic", "conflict_type")


# ---------- per item ----------
def _retrieval_scores(ranked, rels: dict):
    """ranked: list passage_id urut; rels: passage_id -> relevansi (0/1/2)."""
    rel2 = {p for p, r in rels.items() if r >= 2}
    if not rel2:
        return {}
    out = {}
    for k in (5, 10):
        out[f"recall@{k}"] = len(rel2 & set(ranked[:k])) / len(rel2)
    rr = 0.0
    for i, p in enumerate(ranked[:10]):
        if p in rel2:
            rr = 1 / (i + 1)
            break
    out["mrr@10"] = rr
    dcg = sum((2 ** rels.get(p, 0) - 1) / math.log2(i + 2) for i, p in enumerate(ranked[:10]))
    ideal = sorted(rels.values(), reverse=True)[:10]
    idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
    out["ndcg@10"] = dcg / idcg if idcg else 0.0
    return out


def item_scores(outputs: pd.DataFrame, gold: pd.DataFrame, qrels: pd.DataFrame) -> pd.DataFrame:
    pm = passage_meta()
    qmap = {cid: dict(zip(g.passage_id, g.relevance)) for cid, g in qrels.groupby("claim_id")}
    rows = []
    for _, o in outputs.iterrows():
        cid = o["claim_id"]
        g = gold.loc[cid]
        parsed = o.get("parsed")
        ok = isinstance(parsed, dict)
        pred = parsed["verdict"] if ok else None          # schema failure -> dihitung salah
        cited = [e["passage_id"] for e in (parsed.get("evidence_for", []) + parsed.get("evidence_against", []))] if ok else []
        rels = qmap.get(cid, {})
        row = {
            "claim_id": cid, "gold": g["label"], "pred": pred if ok else "SCHEMA_FAILURE",
            "schema_ok": ok, "repaired": bool(o.get("repaired", False)),
            "system_error": isinstance(o.get("error"), str) and bool(o.get("error")),
            "correct": ok and pred == g["label"],
            "answerable": g["label"] != NEI,
            "n_cited": len(cited),
        }
        for c in GROUP_COLS:
            row[c] = g.get(c, "")
        # --- temporal & sitasi ---
        unknown = [p for p in cited if p not in pm.index]
        known = [p for p in cited if p in pm.index]
        late = [p for p in known if pm.at[p, "release_day"] > g["as_of"]]
        stale_wiki = []
        for p in known:
            page = pm.at[p, "wiki_title"]
            if isinstance(page, str) and page and pm.at[p, "source"].startswith("wiki"):
                if latest_wiki_doc(page, g["as_of"]) != pm.at[p, "doc_id"]:
                    stale_wiki.append(p)
        row.update({
            "cited_unknown": len(unknown),                 # passage yang tidak ada di korpus (halusinasi sitasi)
            "cited_after_as_of": len(late),                # kebocoran waktu
            "cited_stale_wiki": len(stale_wiki),           # bukan revisi terbaru <= as_of
            "as_of_echo_ok": ok and parsed.get("as_of") == g["as_of"],
        })
        row["temporal_ok"] = row["as_of_echo_ok"] and not late and not unknown
        src = {pm.at[p, "source"] for p in known}
        row["evidence_source"] = ("none" if not src else "both" if len(src) > 1
                                  else "bi" if "bi.go.id" in src else "wikipedia")
        # --- kualitas bukti vs qrels ---
        rel2 = {p for p, r in rels.items() if r >= 2}
        row["evidence_recall"] = (len(rel2 & set(cited)) / len(rel2)) if rel2 else np.nan
        row["citation_precision"] = (sum(rels.get(p, 0) >= 1 for p in cited) / len(cited)) if cited else np.nan
        row.update(_retrieval_scores(list(o.get("retrieved") or []), rels))
        row["latency_s"] = o.get("latency_s", np.nan)
        row["tokens_in"] = o.get("tokens_in", np.nan)
        row["tokens_out"] = o.get("tokens_out", np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------- agregasi ----------
def f1_per_class(gold, pred):
    out = {}
    for c in VERDICTS:
        tp = sum((g == c) and (p == c) for g, p in zip(gold, pred))
        fp = sum((g != c) and (p == c) for g, p in zip(gold, pred))
        fn = sum((g == c) and (p != c) for g, p in zip(gold, pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[c] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return out


def macro_f1(gold, pred) -> float:
    present = [c for c in VERDICTS if c in set(gold)]       # kelas yang ada di gold subset ini
    f = f1_per_class(gold, pred)
    return float(np.mean([f[c] for c in present])) if present else float("nan")


def aggregate(s: pd.DataFrame) -> dict:
    n = len(s)
    if n == 0:
        return {"n": 0}
    pred = s["pred"].tolist()
    gold = s["gold"].tolist()
    confident = s["pred"].isin(["SUPPORTED", "REFUTED"])
    out = {
        "n": n,
        "accuracy": s["correct"].mean(),
        "macro_f1": macro_f1(gold, pred),
        **{f"f1_{k}": v for k, v in f1_per_class(gold, pred).items()},
        "schema_failure_rate": 1 - s["schema_ok"].mean(),
        "repaired_rate": s["repaired"].mean(),
        "system_error_items": int(s["system_error"].sum()) if "system_error" in s else 0,
        "false_confident_rate": (confident & ~s["correct"]).mean(),
        "false_refusal_rate": ((s["pred"] == NEI) & s["answerable"]).sum() / max(s["answerable"].sum(), 1),
        "temporal_accuracy": s["temporal_ok"].mean(),
        "items_with_leak": int((s["cited_after_as_of"] > 0).sum()),
        "items_with_unknown_citation": int((s["cited_unknown"] > 0).sum()),
        "items_with_stale_wiki": int((s["cited_stale_wiki"] > 0).sum()),
        "evidence_recall": s["evidence_recall"].mean(),
        "citation_precision": s["citation_precision"].mean(),
    }
    for k in ("recall@5", "recall@10", "mrr@10", "ndcg@10"):
        if k in s:
            out[k] = s[k].mean()
    lat = s["latency_s"].dropna()
    if len(lat):
        out["latency_p50"] = float(np.percentile(lat, 50))
        out["latency_p95"] = float(np.percentile(lat, 95))
    for k in ("tokens_in", "tokens_out"):
        if s[k].notna().any():
            out[f"{k}_mean"] = s[k].mean()
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}


def by_group(s: pd.DataFrame) -> pd.DataFrame:
    rows = [{"group": "ALL", "value": "ALL", **aggregate(s)}]
    for col in (*GROUP_COLS, "evidence_source"):
        if col not in s:
            continue
        for val, sub in s.groupby(col):
            rows.append({"group": col, "value": val, **aggregate(sub)})
    return pd.DataFrame(rows)
