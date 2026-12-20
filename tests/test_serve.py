"""Uji serving tanpa GPU dan tanpa korpus: sistem diganti stub, metadata korpus diganti fungsi palsu."""
import json

import pytest
from fastapi.testclient import TestClient

from src.serve.app import create_app
from src.serve.service import VerifierService
from src.systems.base import System

META = {"p_ok": {"doc_id": "d1", "release_date": "2025-07-16", "source": "bi"},
        "p_late": {"doc_id": "d2", "release_date": "2025-09-01", "source": "bi"}}


def meta(pid):
    return META.get(pid)


def text(pid):
    return "teks passage " + pid


def out(verdict, ev=None, abstain=""):
    return json.dumps({"verdict": verdict, "as_of": "2025-07-19", "claim_atoms": ["a"],
                       "evidence_for": ev or [], "evidence_against": [], "rationale": "r",
                       "abstain_reason": abstain})


class Stub(System):
    def __init__(self, mode):
        super().__init__({}, 1)
        self.mode = mode

    def verify(self, cid, claim, as_of):
        if self.mode == "boom":
            raise RuntimeError("CUDA OOM")
        if self.mode == "garbage":
            return {"raw": "bukan json", "retrieved": []}
        if self.mode == "late":
            ev = [{"doc_id": "d2", "passage_id": "p_late", "release_date": "2020-01-01", "quote": "q"},
                  {"doc_id": "x", "passage_id": "p_ghost", "release_date": "2020-01-01", "quote": "q"}]
            return {"raw": out("SUPPORTED", ev), "retrieved": ["p_late"], "tokens_in": 5}
        ev = [{"doc_id": "d1", "passage_id": "p_ok", "release_date": "2099-01-01", "quote": "q"}]
        return {"raw": out("SUPPORTED", ev), "retrieved": ["p_ok"], "tokens_in": 5, "trace": {"k": 1}}


def client(mode, tmp_path):
    svc = VerifierService(Stub(mode), "stub", meta_fn=meta, text_fn=text, log_path=str(tmp_path / "l.jsonl"))
    return TestClient(create_app(svc)), svc


def test_ok_uses_corpus_date_not_model_date(tmp_path):
    c, _ = client("ok", tmp_path)
    r = c.post("/verify", json={"claim": "BI-Rate 5,25%", "as_of": "2025-07-19"}).json()
    ev = r["evidence_for"][0]
    assert r["verdict"] == "SUPPORTED" and r["status"] == "ok"
    assert ev["release_date"] == "2025-07-16" and ev["within_as_of"] is True
    assert ev["snippet"].startswith("teks passage")


def test_evidence_after_as_of_or_unknown_is_flagged(tmp_path):
    c, _ = client("late", tmp_path)
    r = c.post("/verify", json={"claim": "x", "as_of": "2025-07-19"}).json()
    assert "warning_evidence" in r
    assert all(not e["within_as_of"] for e in r["evidence_for"])
    assert r["evidence_for"][1]["known"] is False


@pytest.mark.parametrize("mode", ["boom", "garbage"])
def test_fallback_is_abstain_not_500(mode, tmp_path):
    c, _ = client(mode, tmp_path)
    resp = c.post("/verify", json={"claim": "x", "as_of": "2025-07-19"})
    assert resp.status_code == 200
    r = resp.json()
    assert r["verdict"] == "NOT_ENOUGH_EVIDENCE" and r["status"] == "fallback" and r["abstain_reason"]


@pytest.mark.parametrize("body", [{"claim": "", "as_of": "2025-07-19"}, {"claim": "x", "as_of": "19-07-2025"},
                                  {"claim": "x" * 700, "as_of": "2025-07-19"}, {"claim": "x"}, {"claim": "x", "as_of": "1990-01-01"}])
def test_invalid_input_rejected(body, tmp_path):
    c, _ = client("ok", tmp_path)
    assert c.post("/verify", json=body).status_code == 422


def test_trace_logs_health_and_ui(tmp_path):
    c, svc = client("ok", tmp_path)
    r = c.post("/verify", json={"claim": "x", "as_of": "2025-07-19"}).json()
    t = c.get(f"/trace/{r['id']}").json()
    assert t["retrieved"] == ["p_ok"] and t["system_trace"] == {"k": 1}
    assert c.get("/trace/tidakada").status_code == 404
    lg = c.get("/logs").json()
    assert lg[0]["id"] == r["id"] and "text" not in json.dumps(lg)    # log tidak menyimpan teks passage
    assert c.get("/health").json()["status"] == "ok"
    ui = c.get("/ui")
    assert ui.status_code == 200 and "<textarea" in ui.text
    assert "innerHTML" not in ui.text                                   # keluaran model tidak boleh jadi HTML


def test_as_of_after_cutoff_warns(tmp_path):
    c, _ = client("ok", tmp_path)
    r = c.post("/verify", json={"claim": "x", "as_of": "2027-01-01"}).json()
    assert "warning_as_of" in r
