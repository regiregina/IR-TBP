"""Placeholder: isi setelah modul retrieval ada. Inti use case C: tidak boleh ada dokumen dengan release_date > as_of."""
import pandas as pd


def filter_as_of(df, as_of):
    return df[(df["release_date"] != "") & (df["release_date"] <= as_of)]


def test_no_future_docs():
    df = pd.DataFrame({"doc_id": ["a", "b", "c"], "release_date": ["2024-01-17", "2025-06-01", ""]})
    out = filter_as_of(df, "2024-12-31")
    assert out["doc_id"].tolist() == ["a"]
