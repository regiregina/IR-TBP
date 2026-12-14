"""Perbarui hash source_register.csv di corpus_manifest.json setelah jalur dibuat relatif.

Aman dan bisa diulang:
- Bukti: hash cadangan `source_register.before_relative.csv` harus sama dengan hash asli di manifest
  (artinya satu-satunya perubahan adalah jalur).
- Hash asli disimpan di `sha256_original`, hash baru menggantikan `sha256["source_register.csv"]`.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import MANIFEST, REGISTER  # noqa: E402

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731


def main() -> int:
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    backup = REGISTER.with_name("source_register.before_relative.csv")
    original = man.get("sha256_original", {}).get("source_register.csv") or man["sha256"]["source_register.csv"]
    if not backup.exists():
        print("Cadangan source_register.before_relative.csv tidak ada; jalankan make_paths_relative.py dulu.")
        return 1
    if sha(backup) != original:
        print("GAGAL: cadangan tidak sama dengan hash asli di manifest. Isi register berubah selain jalur.")
        return 1
    man.setdefault("sha256_original", {})["source_register.csv"] = original
    man["sha256"]["source_register.csv"] = sha(REGISTER)
    man["register_paths"] = "relative"
    MANIFEST.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Manifest diperbarui.\n  hash asli :", original, "\n  hash baru :", man["sha256"]["source_register.csv"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
