"""Ubah text_path/raw_path/clean_text_path di source_register.csv dari jalur Drive ke jalur relatif.

Contoh: /content/drive/MyDrive/IR/bi-factcheck/data/cleaned_v5/sp_1.txt -> cleaned_v5/sp_1.txt
Tidak menimpa berkas asli: hasil ke source_register.csv, cadangan ke source_register.before_relative.csv.
"""
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import REGISTER  # noqa: E402

PREFIX = re.compile(r"^.*?/bi-factcheck/data/")
COLS = ["text_path", "raw_path", "clean_text_path"]


def to_rel(p: str) -> str:
    return PREFIX.sub("", p.replace("\\", "/")) if isinstance(p, str) and p else p


def main():
    df = pd.read_csv(REGISTER, dtype=str).fillna("")
    backup = REGISTER.with_name("source_register.before_relative.csv")
    if not backup.exists():
        shutil.copy(REGISTER, backup)
    for c in COLS:
        if c in df.columns:
            df[c] = df[c].map(to_rel)
    df.to_csv(REGISTER, index=False)
    print("Selesai:", len(df), "baris. Contoh:", df.get("text_path", pd.Series([""])).iloc[0])


if __name__ == "__main__":
    main()
