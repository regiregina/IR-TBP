"""Format konteks passage untuk prompt (dipakai B1 few-shot, B2-B6 retrieval).

Setiap passage ditampilkan dengan doc_id, passage_id, release_date, dan sumber
supaya model bisa mengutip persis dan menilai tanggal sendiri.
"""
from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd

from src.eval.data import passage_meta
from paths import PASSAGES

NO_CONTEXT = "(Tidak ada dokumen yang diberikan.)"


@lru_cache(maxsize=1)
def passage_text() -> pd.Series:
    p = pd.read_csv(PASSAGES, usecols=["passage_id", "text"], dtype=str, low_memory=False)
    return p.set_index("passage_id")["text"]


_NUM = re.compile(r"(\d), (\d)")


def normalize_numbers(text: str) -> str:
    """Rapikan artefak ekstraksi HTML BI: '145, 4' -> '145,4', '6, 00%' -> '6,00%'."""
    return _NUM.sub(r"\1,\2", text)


def format_context(passage_ids, max_chars: int = 900, normalize: bool = False) -> str:
    if not passage_ids:
        return NO_CONTEXT
    pm, tx = passage_meta(), passage_text()
    blocks = []
    for i, item in enumerate(passage_ids, 1):
        # item: passage_id (str) atau dict {passage_id, text} untuk chunk hasil retrieval
        pid = item["passage_id"] if isinstance(item, dict) else item
        m = pm.loc[pid]
        raw = item["text"] if isinstance(item, dict) else tx.loc[pid]
        text = " ".join(str(raw).split())
        if normalize:
            text = normalize_numbers(text)
        if len(text) > max_chars:
            text = text[:max_chars].rsplit(" ", 1)[0] + " ..."
        blocks.append(f"[D{i}] doc_id={m['doc_id']} | passage_id={pid} | "
                      f"release_date={m['release_day']} | sumber={m['source']}\n{text}")
    return "\n\n".join(blocks)
