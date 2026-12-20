"""Aplikasi FastAPI: /ui, /verify, /trace/{id}, /health, /logs, /docs (otomatis)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, Field

from .service import InputError, MAX_CLAIM_CHARS, VerifierService

STATIC = Path(__file__).parent / "static"


class VerifyRequest(BaseModel):
    claim: str = Field(..., min_length=1, max_length=MAX_CLAIM_CHARS, description="Klaim yang diperiksa")
    as_of: str = Field(..., description="Tanggal acuan YYYY-MM-DD; hanya bukti dengan rilis <= tanggal ini")


def create_app(service: Optional[VerifierService] = None) -> FastAPI:
    app = FastAPI(title="BI Temporal Fact-Checker", version="1.0",
                  description="Verifikasi klaim kebijakan moneter Bank Indonesia pada tanggal acuan tertentu.")
    state = {"svc": service}

    def svc() -> VerifierService:
        if state["svc"] is None:                              # lazy: model dimuat saat pertama dipakai
            from .service import build_default_service
            import os
            state["svc"] = build_default_service(os.environ.get("BI_SERVE_CONFIG", "configs/b3.yaml"))
        return state["svc"]

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/ui")

    @app.get("/ui", response_class=HTMLResponse, include_in_schema=False)
    def ui():
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.post("/verify")
    def verify(req: VerifyRequest):
        try:
            return svc().verify(req.claim, req.as_of)
        except InputError as e:
            raise HTTPException(status_code=422, detail=str(e))

    @app.get("/trace/{rid}")
    def trace(rid: str):
        t = svc().trace(rid)
        if t is None:
            raise HTTPException(status_code=404, detail="trace tidak ditemukan (sudah terhapus atau id salah)")
        return t

    @app.get("/health")
    def health():
        if state["svc"] is None:
            return {"status": "ok", "model_loaded": False}
        return {**state["svc"].health(), "model_loaded": True}

    @app.get("/logs")
    def logs(n: int = 50):
        return svc().logs(n)

    return app
