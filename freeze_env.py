"""Catat lingkungan: versi Python, paket, dan GPU ke runs/env_<waktu>.txt."""
import platform, subprocess, sys, time
from pathlib import Path

out = Path("runs") / f"env_{time.strftime('%Y%m%d_%H%M%S')}.txt"
out.parent.mkdir(exist_ok=True)
lines = [f"python {sys.version}", f"platform {platform.platform()}", ""]
try:
    lines.append(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
                                capture_output=True, text=True, timeout=20).stdout.strip() or "(tanpa GPU)")
except Exception:
    lines.append("(nvidia-smi tidak tersedia)")
lines += ["", subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout]
out.write_text("\n".join(lines), encoding="utf-8")
print("Ditulis:", out)
