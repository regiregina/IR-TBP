"""B4: self-corrective RAG di atas retriever B3.

Alur per klaim (maksimal 4 panggilan LLM):
1. Planner        : klaim -> 1-3 fakta atomik + kueri pencarian.
2. Retrieval      : konteks dasar = top-k_context retrieval B3 dengan kueri klaim utuh (sama persis
                    dengan B3), DITAMBAH chunk dari retrieval per atom yang belum ada (maks. k_context_max).
                    Planner dan retry hanya menambah bukti, tidak pernah membuang konteks B3.
3. Kecukupan      : skor = skor reranker tertinggi per atom. Bila < ambang, ulang (maks. 2x)
                    dengan kueri lain (teks atom, lalu teks klaim + atom). Ambang dikalibrasi di dev.
4. Generator      : prompt yang SAMA dengan B1-B3 (v3), konteks gabungan semua atom.
5. Verifier (mode `hybrid`, default):
   - verdict NEI dari generator diterima tanpa verifikasi;
   - pemeriksa angka deterministik (numcheck) pada passage yang DIKUTIP: angka klaim lebih presisi
     daripada dokumen -> NEI (aturan pedoman); SUPPORTED tetapi angka klaim tidak terlihat -> generator
     diminta memperbaiki SEKALI; bila tetap SUPPORTED -> abstain;
   - klaim tanpa angka -> verifier LLM pada passage yang dikutip; hanya bantahan berlawanan
     (SUPPORTED vs 'dibantah', REFUTED vs semua 'didukung') yang memicu satu perbaikan; bila tetap -> abstain.
   Mode `llm` (verifier LLM penuh, perilaku versi awal) dan `none` tersedia untuk ablasi A3.
"""
from __future__ import annotations

import json

from src.eval.contract import NEI, extract_json, parse
from src.eval.manifest import sha256_text
from src.retrieval.dense import unique_passages

from .b0 import ROOT
from .b3 import B3
from .context import format_context, normalize_numbers
from .llm import item_seed
from .numcheck import check as numcheck

FEEDBACK = ("Verifier independen memeriksa setiap fakta atomik terhadap dokumen dan menemukan:\n{report}\n"
            "Periksa ulang jawabanmu terhadap dokumen. Tulis ulang SATU objek JSON lengkap sesuai skema.")


def _split(t):
    s, u = t.split("### USER")
    return s.replace("### SYSTEM", "").strip(), u.strip()


class B4(B3):
    name = "b4"

    def __init__(self, cfg, seed):
        super().__init__(cfg, seed)
        a = cfg["agentic"]
        self.planner_tmpl = (ROOT / a["planner_prompt"]).read_text(encoding="utf-8")
        self.verifier_tmpl = (ROOT / a["verifier_prompt"]).read_text(encoding="utf-8")
        self.max_atoms = a.get("max_atoms", 3)
        self.k_per_atom = a.get("k_per_atom", 3)
        self.k_context_max = a.get("k_context_max", 6)
        self.tau = float(a.get("sufficiency_threshold", 0.2))
        self.max_retry = int(a.get("max_retry", 2))
        v = a.get("verifier", "hybrid")
        self.verifier_mode = {True: "llm", False: "none"}.get(v, v)     # hybrid | llm | none
        self.require_evidence = bool(a.get("require_evidence", True))
        self.quote_chars = a.get("verifier_quote_chars", 700)

    def info(self):
        a = self.cfg["agentic"]
        return {**super().info(), "agentic": a,
                "planner_sha256": sha256_text(self.planner_tmpl),
                "verifier_sha256": sha256_text(self.verifier_tmpl),
                "prompt_bundle_sha256": sha256_text(self.template + self.fewshot_raw + self.schema
                                                    + ("|norm" if self.normalize else "")
                                                    + self.planner_tmpl + self.verifier_tmpl
                                                    + json.dumps(a, sort_keys=True))}

    # ---------- langkah-langkah ----------
    def _chat(self, msgs, claim_id, step, acc):
        r = self.gen.chat(msgs, item_seed(self.seed, claim_id, step))
        acc["tokens_in"] += r["tokens_in"]
        acc["tokens_out"] += r["tokens_out"]
        acc["calls"] += 1
        return r["text"]

    def plan(self, claim_id, claim_text, as_of, acc):
        sys_, usr = _split(self.planner_tmpl)
        txt = self._chat([{"role": "system", "content": sys_},
                          {"role": "user", "content": usr.format(claim_text=claim_text, as_of=as_of)}],
                         claim_id, "plan", acc)
        obj = extract_json(txt) or {}
        atoms = [a for a in obj.get("atoms", []) if isinstance(a, dict) and a.get("atom")]
        if not atoms:                                                  # planner gagal -> satu atom = klaim
            atoms = [{"atom": claim_text, "query": claim_text}]
        return [{"atom": str(a["atom"]), "query": str(a.get("query") or a["atom"])} for a in atoms[: self.max_atoms]]

    def retrieve_atom(self, atom, claim_text, as_of):
        queries = [atom["query"], atom["atom"], f"{claim_text} {atom['atom']}"][: 1 + self.max_retry]
        best, tries = None, []
        for q in queries:
            res = self.retriever.search(q, as_of, k=max(self.k_per_atom, 10))
            score = float(res["score"].max()) if len(res) else float("-inf")
            tries.append({"query": q, "score": round(score, 4)})
            if best is None or score > best[1]:
                best = (res, score)
            if score >= self.tau:
                break
        return best[0], best[1], tries

    def verify_atoms(self, claim_id, claim_text, as_of, atoms, ctx, acc):
        sys_, usr = _split(self.verifier_tmpl)
        quotes = "\n\n".join(
            f"[{c['passage_id']}] release_date={c['release_day']}\n"
            + normalize_numbers(" ".join(c["text"].split()))[: self.quote_chars] for c in ctx) or "(tidak ada)"
        atoms_txt = "\n".join(f"- {a}" for a in atoms)
        txt = self._chat([{"role": "system", "content": sys_},
                          {"role": "user", "content": usr.format(claim_text=claim_text, as_of=as_of,
                                                                 atoms=atoms_txt, quotes=quotes)}],
                         claim_id, "verify", acc)
        obj = extract_json(txt) or {}
        rows = [r for r in obj.get("atoms", []) if isinstance(r, dict)]
        status = [str(r.get("status", "")).strip().lower() for r in rows]
        if not status:
            return None, rows
        if any(s == "dibantah" for s in status):
            v = "REFUTED"
        elif all(s == "didukung" for s in status):
            v = "SUPPORTED"
        else:
            v = NEI
        return v, rows

    def gather(self, claim_id, claim_text, as_of, acc, trace):
        """B4: planner -> retrieval per atom (+ kecukupan, retry). Kembalikan (atoms, pooled, notes)."""
        atoms = self.plan(claim_id, claim_text, as_of, acc)
        pooled, trace["atoms"] = [], []
        for a in atoms:
            res, score, tries = self.retrieve_atom(a, claim_text, as_of)
            trace["atoms"].append({**a, "sufficiency": round(score, 4), "sufficient": score >= self.tau,
                                   "retries": len(tries) - 1, "tries": tries})
            pooled.append(res)
        return atoms, pooled, ""

    # ---------- utama ----------
    def verify(self, claim_id, claim_text, as_of):
        acc = {"tokens_in": 0, "tokens_out": 0, "calls": 0}
        trace = {}
        # 1-3) kumpulkan bukti tambahan (B4: planner + retrieval per atom; B6: loop agent dengan tool)
        atoms, pooled, notes = self.gather(claim_id, claim_text, as_of, acc, trace)
        import pandas as pd
        # konteks dasar = retrieval B3 dengan kueri klaim utuh; planner hanya MENAMBAH bukti
        base = self.search(claim_text, as_of)
        trace["base_context"] = self.k_context
        base_top = base.head(self.k_context)
        extra = (pd.concat([r.head(self.k_per_atom) for r in pooled]).sort_values("score", ascending=False)
                 if pooled else base.iloc[[]])
        extra = extra[~extra["chunk_id"].isin(base_top["chunk_id"])].drop_duplicates("chunk_id")
        ctx_df = pd.concat([base_top, extra]).head(self.k_context_max)
        allres = pd.concat([base] + pooled).sort_values("score", ascending=False).drop_duplicates("chunk_id")
        ctx = [{"passage_id": r.passage_id, "text": r.text, "chunk_id": r.chunk_id, "release_day": r.release_day}
               for r in ctx_df.itertuples(index=False)]
        self._ranked = unique_passages(allres)[: self.k_eval] if allres is not None else []
        trace["context_chunks"] = [c["chunk_id"] for c in ctx]
        # 4) generator (prompt B1-B3)
        self._last = self.messages(claim_text, as_of, [{"passage_id": c["passage_id"], "text": c["text"]} for c in ctx])
        if notes:                                          # hasil tool (B6) sebagai catatan di akhir prompt
            self._last[-1] = {**self._last[-1], "content": self._last[-1]["content"] + "\n\nCatatan alat:\n" + notes}
        raw = self._chat(self._last, claim_id, "gen", acc)
        out, err = parse(raw)
        if out is None:                                            # satu perbaikan format (di dalam B4)
            fix = super().repair(claim_id, claim_text, as_of, raw, err)
            acc["calls"] += 1
            acc["tokens_in"] += fix.get("tokens_in", 0)
            acc["tokens_out"] += fix.get("tokens_out", 0)
            raw, trace["format_repaired"] = fix["raw"], True
            out, err = parse(raw)
        if out is None:
            return self._result(raw, acc, trace)
        trace["generator_verdict"] = out.verdict
        # 5) verifier
        final = out
        if self.verifier_mode == "llm":
            final, raw = self._verify_llm_full(claim_id, claim_text, as_of, atoms, ctx, out, raw, acc, trace)
        elif self.verifier_mode == "hybrid" and out.verdict != NEI:
            final, raw = self._verify_hybrid(claim_id, claim_text, as_of, ctx, out, raw, acc, trace)
        elif self.verifier_mode == "hybrid":
            trace["resolution"] = "generator_nei"
        # penjaga: verdict yakin tanpa bukti tidak diterima (grounded)
        if self.require_evidence and final.verdict != NEI and not final.cited():
            final = self._abstain(final, as_of, "Tidak ada kutipan dokumen yang mendukung verdict.")
            trace["guard"] = "tanpa_bukti_jadi_nei"
        trace["final_verdict"] = final.verdict
        return self._result(json.dumps(final.model_dump(), ensure_ascii=False), acc, trace)

    # ---------- verifier ----------
    def _revise(self, claim_id, raw, report, acc, trace):
        msgs = self._last + [{"role": "assistant", "content": raw},
                             {"role": "user", "content": FEEDBACK.format(report=report)}]
        raw2 = self._chat(msgs, claim_id, "revise", acc)
        trace["revised"] = True
        out2, _ = parse(raw2)
        return out2, raw2

    def _verify_hybrid(self, claim_id, claim_text, as_of, ctx, out, raw, acc, trace):
        cited = {e.passage_id for e in out.cited()}
        texts = [c["text"] for c in ctx if c["passage_id"] in cited]
        status, detail = numcheck(claim_text, texts)
        trace["numcheck"] = {"status": status, "detail": detail}
        if status == "precision":
            trace["resolution"] = "nei_presisi"
            return self._abstain(out, as_of, "Klaim lebih presisi daripada dokumen yang berlaku."), raw
        if status == "missing" and out.verdict == "SUPPORTED":
            miss = ", ".join(str(d["angka"]) for d in detail if d["status"] == "tidak_terlihat")
            out2, raw2 = self._revise(claim_id, raw, f"- angka di klaim ({miss}) tidak ditemukan di kutipan yang kamu pakai",
                                      acc, trace)
            if out2 is not None and out2.verdict != "SUPPORTED":
                trace["resolution"] = "direvisi_angka"
                return out2, raw2
            trace["resolution"] = "abstain_angka_tidak_terlihat"
            return self._abstain(out, as_of, f"Angka klaim ({miss}) tidak ditemukan di bukti."), raw
        if status == "no_numbers":
            ctx_cited = [c for c in ctx if c["passage_id"] in cited] or ctx
            vv, rows = self.verify_atoms(claim_id, claim_text, as_of, out.claim_atoms or [claim_text], ctx_cited, acc)
            trace.update({"verifier_verdict": vv, "verifier": rows})
            opposite = (out.verdict == "SUPPORTED" and vv == "REFUTED") or (out.verdict == "REFUTED" and vv == "SUPPORTED")
            if opposite:
                report = "\n".join(f"- {r.get('atom', '')}: {r.get('status', '')} ({r.get('alasan', '')})" for r in rows)
                out2, raw2 = self._revise(claim_id, raw, report, acc, trace)
                if out2 is not None and out2.verdict == vv:
                    trace["resolution"] = "direvisi_sesuai_verifier"
                    return out2, raw2
                trace["resolution"] = "abstain_tidak_sepakat"
                return self._abstain(out, as_of, f"Verifier ({vv}) dan generator tidak sepakat."), raw
            trace["resolution"] = "diterima_verifier_llm"
            return out, raw
        trace["resolution"] = "diterima_angka_cocok" if status == "ok" else "diterima_refuted"
        return out, raw

    def _verify_llm_full(self, claim_id, claim_text, as_of, atoms, ctx, out, raw, acc, trace):
        """Perilaku versi awal (ablasi A3): verifier LLM penuh, verifier menang."""
        vv, rows = self.verify_atoms(claim_id, claim_text, as_of, out.claim_atoms or [a["atom"] for a in atoms], ctx, acc)
        trace.update({"verifier_verdict": vv, "verifier": rows})
        if vv is None or vv == out.verdict:
            trace["resolution"] = "sepakat" if vv else "verifier_gagal_parse"
            return out, raw
        report = "\n".join(f"- {r.get('atom', '')}: {r.get('status', '')} ({r.get('alasan', '')})" for r in rows)
        out2, raw2 = self._revise(claim_id, raw, report, acc, trace)
        if out2 is not None and out2.verdict == vv:
            trace["resolution"] = "direvisi_sesuai_verifier"
            return out2, raw2
        trace["resolution"] = "abstain_tidak_sepakat"
        return self._abstain(out, as_of, f"Verifier ({vv}) dan generator tidak sepakat."), raw

    def _abstain(self, out, as_of, reason):
        d = out.model_dump()
        d.update({"verdict": NEI, "abstain_reason": reason, "as_of": as_of,
                  "evidence_for": [], "evidence_against": []})
        return type(out).model_validate(d)

    def _result(self, raw, acc, trace):
        trace["llm_calls"] = acc["calls"]
        return {"raw": raw, "retrieved": self._ranked, "tokens_in": acc["tokens_in"],
                "tokens_out": acc["tokens_out"], "trace": trace}

    def repair(self, *a, **k):          # perbaikan format sudah ditangani di dalam verify()
        return None
