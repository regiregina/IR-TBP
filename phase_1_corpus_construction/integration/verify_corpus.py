"""Cek integritas korpus + hash terhadap corpus_manifest.json. Keluar dengan kode 1 jika ada yang gagal."""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import CORPUS_DIR, MANIFEST, PASSAGES, PHASE1, REGISTER  # noqa: E402


def main() -> int:
    reg = pd.read_csv(REGISTER, dtype=str).fillna("")
    pas = pd.read_csv(PASSAGES, dtype=str).fillna("")
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    rdg = reg[reg.get("is_rdg_decision", "").astype(str).str.lower() == "true"]
    checks = {
        "doc_id unik": reg.doc_id.is_unique,
        "passage_id unik": pas.passage_id.is_unique,
        "tanggal dokumen kosong = 0": int((reg.release_date == "").sum()) == 0,
        "teks passage kosong = 0": int((pas.text.str.strip() == "").sum()) == 0,
        "passage tanpa dokumen induk = 0": int((~pas.doc_id.isin(reg.doc_id)).sum()) == 0,
        "dokumen tanpa passage = 0": int((~reg.doc_id.isin(pas.doc_id)).sum()) == 0,
        "jumlah dokumen cocok manifest": len(reg) == man.get("docs"),
        "jumlah passage cocok manifest": len(pas) == man.get("passages"),
        "jumlah RDG cocok manifest": len(rdg) == man.get("rdg_decisions"),
    }
    for name, h in man.get("sha256", {}).items():
        p = CORPUS_DIR / name
        if not p.exists():   # berkas Wikipedia / MinHash ada di subfolder lain
            p = next((c for c in PHASE1.rglob(name) if "raw" not in c.parts), None)
        checks[f"sha256 {name}" + ("" if p else " (berkas tidak ditemukan)")] = (
            p is not None and hashlib.sha256(p.read_bytes()).hexdigest() == h)
    bad = [k for k, v in checks.items() if not v]
    for k, v in checks.items():
        print(("OK   " if v else "GAGAL"), k)
    print("\nSemua lolos." if not bad else f"\n{len(bad)} pemeriksaan gagal.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
