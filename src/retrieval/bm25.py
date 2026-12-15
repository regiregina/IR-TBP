"""BM25 untuk bahasa Indonesia, tanpa dependensi tambahan.

Tokenisasi sederhana: huruf kecil, normalisasi angka ("5, 75%", "5.75%", "5,75 %" -> "5,75"),
token = angka desimal atau kata. Tanpa stemming dan tanpa stopword (dicatat di ADR-003).
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
from scipy import sparse

_NUM_SPACE = re.compile(r"(\d)\s*[,.]\s*(\d)")
_TOKEN = re.compile(r"\d+(?:,\d+)?|[a-z]+")


def tokenize(text: str):
    t = str(text).lower()
    t = _NUM_SPACE.sub(r"\1,\2", t)          # 5, 75 / 5.75 -> 5,75
    return _TOKEN.findall(t)


class BM25:
    def __init__(self, texts, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        docs = [tokenize(t) for t in texts]
        vocab = {}
        rows, cols, vals = [], [], []
        for i, toks in enumerate(docs):
            for w, c in Counter(toks).items():
                j = vocab.setdefault(w, len(vocab))
                rows.append(i)
                cols.append(j)
                vals.append(c)
        self.vocab = vocab
        tf = sparse.csr_matrix((vals, (rows, cols)), shape=(len(docs), len(vocab)), dtype=np.float32)
        dl = np.asarray(tf.sum(axis=1)).ravel()
        avgdl = dl.mean() if len(dl) else 1.0
        df = np.bincount(tf.indices, minlength=len(vocab))
        n = len(docs)
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        # bobot BM25 per (dokumen, term) dihitung sekali
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * dl[tf.row] / avgdl)
        w = tf.data * (k1 + 1) / denom * self.idf[tf.col]
        self.W = sparse.csc_matrix((w, (tf.row, tf.col)), shape=(n, len(vocab)), dtype=np.float32)

    def scores(self, query: str) -> np.ndarray:
        q = [self.vocab[w] for w in set(tokenize(query)) if w in self.vocab]
        if not q:
            return np.zeros(self.W.shape[0], dtype=np.float32)
        return np.asarray(self.W[:, q].sum(axis=1)).ravel()
