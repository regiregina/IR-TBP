"""Lapisan layanan: membungkus satu sistem (default B3) menjadi fungsi verify() yang aman dipanggil API.

Yang ditambahkan di atas sistem:
- validasi input (panjang klaim, format as_of),
- parsing + satu kali repair (kontrak sama dengan harness),
- pemeriksaan tanggal rilis bukti dari METADATA KORPUS (bukan dari tulisan model) dan penandaan
  bukti yang melanggar as_of,
- fallback: bila model/sistem gagal, kembalikan NOT_ENOUGH_EVIDENCE dengan alasan, bukan error 500,
- log JSONL dan penyimpanan jejak (trace) per permintaan.
Sistem tetap hanya menerima claim_id, claim_text, as_of.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from collections import OrderedDict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, Optional

MAX_CLAIM_CHARS = 600
SNIPPET_CHARS = 280
DEFAULT_CUTOFF = os.environ.get("BI_CORPUS_CUTOFF", "2026-12-13")


class InputError(ValueError):
    pass


def validate_input(claim: str, as_of: str) -> tuple[str, str]:
    claim = " ".join(str(claim or "").split())
    if not claim:
        raise InputError("klaim kosong")
    if len(claim) > MAX_CLAIM_CHARS:
        raise InputError(f"klaim terlalu panjang (maks {MAX_CLAIM_CHARS} karakter)")
    try:
        d = date.fromisoformat(str(as_of).strip()[:10])
    except ValueError as e:
        raise InputError("as_of harus berformat YYYY-MM-DD") from e
    if d < date(2000, 1, 1):
        raise InputError("as_of terlalu lama (sebelum 2000-01-01)")
    return claim, d.isoformat()


def _default_meta(pid: str) -> Optional[dict]:
    from src.eval.data import passage_meta
    pm = passage_meta()
    if pid not in pm.index:
        return None
    r = pm.loc[pid]
    return {"doc_id": r["doc_id"], "release_date": r["release_day"], "source": r["source"]}


def _default_text(pid: str) -> str:
    from src.systems.context import passage_text
    tx = passage_text()
    return str(tx.loc[pid]) if pid in tx.index else ""


class VerifierService:
    def __init__(self, system, name: str = "b3", *, meta_fn: Callable = _default_meta,
                 text_fn: Callable = _default_text, log_path: Optional[str] = None,
                 cutoff: str = DEFAULT_CUTOFF, keep_traces: int = 200):
        self.system, self.name = system, name
        self.meta_fn, self.text_fn, self.cutoff = meta_fn, text_fn, cutoff
        self.log_path = Path(log_path or os.environ.get("BI_SERVE_LOG", "serve_log.jsonl"))
        self._lock = threading.Lock()                     # satu permintaan model pada satu waktu (GPU tunggal)
        self._traces: "OrderedDict[str, dict]" = OrderedDict()
        self._keep = keep_traces
        self.started = time.time()
        self.n_requests = 0

    # ------------------------------------------------------------------ evidence
    def _enrich(self, ev_list, as_of: str):
        out = []
        for e in ev_list:
            pid = e.passage_id
            meta = self.meta_fn(pid)
            if meta is None:
                out.append({"doc_id": e.doc_id, "passage_id": pid, "release_date": "", "quote": e.quote,
                            "snippet": "", "known": False, "within_as_of": False,
                            "note": "passage tidak ditemukan di korpus"})
                continue
            rd = str(meta["release_date"])
            ok = rd != "" and rd <= as_of
            snip = re.sub(r"(\d), (\d)", r"\1,\2", " ".join(str(self.text_fn(pid)).split()))[:SNIPPET_CHARS]
            out.append({"doc_id": meta["doc_id"], "passage_id": pid, "release_date": rd,
                        "quote": e.quote, "snippet": snip, "known": True, "within_as_of": ok,
                        "source": meta.get("source", ""),
                        "note": "" if ok else "tanggal rilis setelah as_of (bukti tidak sah)"})
        return out

    # ------------------------------------------------------------------ main
    def verify(self, claim: str, as_of: str) -> dict:
        from src.eval.contract import parse
        claim, as_of = validate_input(claim, as_of)
        rid = uuid.uuid4().hex[:12]
        t_req = time.time()
        status, raw, err, r = "ok", "", "", {}
        parsed = None
        with self._lock:
            t0 = time.time()                              # waktu inferensi, tanpa antrean
            try:
                r = self.system.verify(rid, claim, as_of)
                raw = r.get("raw", "")
                parsed, err = parse(raw)
                if parsed is None:
                    fix = self.system.repair(rid, claim, as_of, raw, err)
                    if fix is not None:
                        parsed, err2 = parse(fix.get("raw", ""))
                        if parsed is not None:
                            status = "repaired"
                        else:
                            err = err2
            except Exception as e:                        # fallback: jangan 500, abstain dengan alasan
                status, err = "fallback", f"{type(e).__name__}: {e}"
        if parsed is None:
            status = "fallback" if status != "fallback" else status
            body = {"verdict": "NOT_ENOUGH_EVIDENCE", "as_of": as_of, "claim_atoms": [claim],
                    "evidence_for": [], "evidence_against": [], "rationale": "",
                    "abstain_reason": ("sistem tidak dapat menghasilkan jawaban yang valid; "
                                       "jawaban dikembalikan sebagai abstain"), "error": err[:300]}
        else:
            ef = self._enrich(parsed.evidence_for, as_of)
            ea = self._enrich(parsed.evidence_against, as_of)
            body = parsed.model_dump()
            body["evidence_for"], body["evidence_against"] = ef, ea
            bad = [e for e in ef + ea if not e["known"] or not e["within_as_of"]]
            if bad:
                body["warning_evidence"] = (f"{len(bad)} bukti dikutip tidak sah (tidak ada di korpus "
                                            "atau dirilis setelah as_of); periksa sebelum dipercaya")
        res = {"id": rid, "claim": claim, "status": status, "system": self.name,
               "queue_s": round(t0 - t_req, 3), "latency_s": round(time.time() - t0, 3), "tokens_in": r.get("tokens_in"),
               "tokens_out": r.get("tokens_out"), **body}
        if as_of > self.cutoff:
            res["warning_as_of"] = f"as_of melewati snapshot korpus ({self.cutoff}); bukti terbaru yang ada dipakai"
        trace = {"id": rid, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "claim": claim, "as_of": as_of, "status": status, "raw": raw, "parse_error": err,
                 "retrieved": r.get("retrieved", []), "system_trace": r.get("trace", {}),
                 "result": res}
        self._remember(rid, trace)
        self._log(trace)
        self.n_requests += 1
        return res

    # ------------------------------------------------------------------ trace/log
    def _remember(self, rid, trace):
        self._traces[rid] = trace
        while len(self._traces) > self._keep:
            self._traces.popitem(last=False)

    def trace(self, rid: str) -> Optional[dict]:
        return self._traces.get(rid)

    def _log(self, t: dict):
        rec = {"id": t["id"], "time": t["created"], "claim": t["claim"], "as_of": t["as_of"],
               "status": t["status"], "verdict": t["result"]["verdict"], "latency_s": t["result"]["latency_s"],
               "tokens_in": t["result"].get("tokens_in"), "tokens_out": t["result"].get("tokens_out"),
               "n_evidence": len(t["result"]["evidence_for"]) + len(t["result"]["evidence_against"]),
               "retrieved": t["retrieved"][:10], "system": self.name}
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass                                          # log gagal tidak boleh menjatuhkan layanan

    def logs(self, n: int = 50) -> list:
        if not self.log_path.exists():
            return []
        lines = self.log_path.read_text(encoding="utf-8").splitlines()[-max(1, min(n, 500)):]
        return [json.loads(l) for l in lines if l.strip()][::-1]

    def health(self) -> dict:
        return {"status": "ok", "system": self.name, "corpus_cutoff": self.cutoff,
                "uptime_s": round(time.time() - self.started), "requests": self.n_requests}


def build_default_service(config: str = "configs/b3.yaml", seed: int = 1) -> VerifierService:
    import yaml
    from src.systems.base import load_system
    cfg = yaml.safe_load(open(config, encoding="utf-8"))
    system = load_system({**cfg, "split": "dev"}, seed)
    return VerifierService(system, name=cfg.get("name", Path(config).stem))