"""Menjalankan serving di Colab (GPU T4) dan mencetak URL UI."""
from __future__ import annotations

import os
import threading
import time


def launch(config: str = "configs/b3.yaml", port: int = 8000, preload: bool = True) -> str:
    import uvicorn
    from .app import create_app
    from .service import build_default_service

    os.environ["BI_SERVE_CONFIG"] = config
    svc = build_default_service(config) if preload else None
    app = create_app(svc)
    server = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(50):
        if server.started:
            break
        time.sleep(0.2)
    try:                                                       # URL proxy Colab (hanya untuk akun yang sedang membuka notebook)
        from google.colab.output import eval_js
        base = eval_js(f"google.colab.kernel.proxyPort({port})")
    except Exception:
        base = f"http://127.0.0.1:{port}/"
    url = base.rstrip("/") + "/"
    print("UI     :", url + "ui")
    print("API    :", url + "docs")
    return url
