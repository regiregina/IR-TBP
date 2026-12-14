import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from phase_2_benchmark_construction import make_train_claims as mk
from phase_2_benchmark_construction import schema, split_check, validate_claims, kappa
from phase_2_benchmark_construction.export_annotation_sheets import export

# rantai nyata 2016 (BI Rate -> BI7DRR) + beberapa keputusan sesudahnya
CHAIN = [
    ("2016-01-14", "BI Rate", "7.25", "7.25", ""),
    ("2016-02-18", "BI Rate", "7.0", "7.0", ""),
    ("2016-03-17", "BI Rate", "6.75", "6.75", ""),
    ("2016-04-21", "BI Rate", "6.75", "6.75", ""),
    ("2016-05-19", "BI Rate", "6.75", "6.75", "5.5"),
    ("2016-06-16", "BI Rate", "6.5", "6.5", "5.25"),
    ("2016-07-21", "BI Rate", "6.5", "6.5", "5.25"),
    ("2016-08-19", "BI 7-Day Reverse Repo Rate", "5.25", "5.25", ""),
    ("2016-09-22", "BI 7-Day Reverse Repo Rate", "5.0", "5.0", ""),
    ("2016-10-20", "BI 7-Day Reverse Repo Rate", "4.75", "4.75", ""),
    ("2017-08-22", "BI 7-Day Reverse Repo Rate", "4.5", "4.5", ""),
    ("2018-05-17", "BI 7-Day Reverse Repo Rate", "4.75", "4.75", ""),
    ("2021-12-16", "BI 7-Day Reverse Repo Rate", "3.5", "3.5", ""),
    ("2024-01-17", "BI 7-Day Reverse Repo Rate", "6.0", "6.0", ""),   # di luar train
]


@pytest.fixture()
def register(tmp_path):
    rows = []
    for i, (d, name, pol, brv, v7) in enumerate(CHAIN):
        rows.append(dict(doc_id=f"BI_{i:03d}", release_date=d, is_rdg_decision="True", rate_name=name,
                         policy_rate=pol, bi_rate_value=pol if name == "BI Rate" else "",
                         bi7drr_value=v7 or (pol if name != "BI Rate" else "")))
    rows.append(dict(doc_id="BI_x", release_date="2016-06-01", is_rdg_decision="False", rate_name="",
                     policy_rate="", bi_rate_value="", bi7drr_value=""))
    p = tmp_path / "reg.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def test_actions_across_instrument_switch(register):
    dec = mk.load_decisions(register)
    by = {d["date"]: d for d in dec}
    assert by["2016-01-14"]["action"] is None
    assert by["2016-02-18"]["action"] == "turun"
    assert by["2016-04-21"]["action"] == "tetap"
    assert by["2016-08-19"]["action"] == "tetap"      # 7DRR 5,25 (Jul) -> 5,25 (Agu), bukan "turun" dari BI Rate
    assert by["2016-09-22"]["action"] == "turun"


def test_build_labels_and_time(register):
    dec = mk.load_decisions(register)
    claims = mk.build(dec, seed=1)
    assert claims and all(c["as_of"] <= "2021-12-31" for c in claims)
    dates = {d["date"]: d for d in dec}
    for c in claims:
        d = c["event_id"].removeprefix("rdg_")
        assert d <= "2021-12-31"
        if c["template"] in ("level_S", "event_S", "level_R", "event_R"):
            assert c["as_of"] >= d, c
        if c["template"] == "event_NEI":
            assert c["as_of"] < d and c["label"] == "NOT_ENOUGH_EVIDENCE" and c["nei_reason"] == "belum_terbit"
            assert c["source_doc_ids"] == []
    # klaim NEI sama persis dengan klaim SUPPORTED untuk event yang sama
    for e in {c["event_id"] for c in claims if c["template"] == "event_NEI"}:
        s = [c for c in claims if c["event_id"] == e and c["template"] == "event_S"]
        n = [c for c in claims if c["event_id"] == e and c["template"] == "event_NEI"]
        assert s[0]["claim_text"] == n[0]["claim_text"]
    # level_S memuat nilai yang benar, level_R tidak
    for c in claims:
        if c["template"] == "level_S":
            d = dates[c["event_id"].removeprefix("rdg_")]
            assert mk.fmt_rate(d["rate"]) in c["claim_text"]
        if c["template"] == "level_R":
            d = dates[c["event_id"].removeprefix("rdg_")]
            assert mk.fmt_rate(d["rate"]) not in c["claim_text"]


def test_deterministic_and_unique(register):
    dec = mk.load_decisions(register)
    a, b = mk.build(dec, seed=3), mk.build(dec, seed=3)
    assert a == b
    assert len({c["claim_id"] for c in a}) == len(a)
    assert len({(c["claim_text"], c["as_of"]) for c in a}) == len(a)


def test_validate_passes_for_generated(register):
    claims = mk.build(mk.load_decisions(register), seed=1)
    _, errors = validate_claims.validate(claims, "train")
    assert errors == []
    _, errors = validate_claims.validate(claims, "test")    # as_of lama harus ditolak
    assert errors


def test_schema_rules():
    base = dict(claim_id="x", claim_text="Pada Januari 2024 BI mempertahankan suku bunga.", as_of="2024-01-31",
                label="SUPPORTED", gold_atoms=[{"subject": "a", "predicate": "b", "object": "c"}], topic="moneter",
                slice="easy", event_id="e", author="A")
    schema.Claim(**base)
    with pytest.raises(Exception):
        schema.Claim(**{**base, "label": "NOT_ENOUGH_EVIDENCE"})              # tanpa nei_reason
    with pytest.raises(Exception):
        schema.Claim(**{**base, "slice": "conflict"})                          # conflict tanpa conflict_type
    with pytest.raises(Exception):
        schema.Claim(**{**base, "as_of": "31-01-2024"})
    with pytest.raises(Exception):
        schema.Claim(**{**base, "gold_atoms": []})


def test_export_is_blind(register, tmp_path):
    claims = mk.build(mk.load_decisions(register), seed=1)
    out = tmp_path / "A.csv"
    export(claims, out, seed=1)
    df = pd.read_csv(out, dtype=str).fillna("")
    assert list(df.columns)[:3] == ["claim_id", "claim_text", "as_of"]
    for hidden in ("slice", "conflict_type", "event_id", "nei_reason", "source_doc_ids", "template", "gold_atoms"):
        assert hidden not in df.columns
    assert (df["label"] == "").all()
    raw = out.read_text(encoding="utf-8-sig")
    assert "belum_terbit" not in raw and "rdg_20" not in raw


def test_kappa_and_disagreements():
    a = pd.DataFrame({"claim_id": ["1", "2", "3", "4"], "claim_text": ["a"] * 4, "as_of": ["2024-01-01"] * 4,
                      "label": ["SUPPORTED", "REFUTED", "NOT_ENOUGH_EVIDENCE", "SUPPORTED"]})
    b = a.copy()
    b.loc[3, "label"] = "REFUTED"
    m, k, cm = kappa.compare(a, b)
    assert (m.label_A != m.label_B).sum() == 1 and 0 < k < 1
    b.loc[0, "label"] = ""
    with pytest.raises(ValueError):
        kappa.compare(a, b)


def test_split_check_detects_leaks():
    tr = [dict(claim_id="t1", claim_text="Pada RDG Mei 2018 BI menaikkan suku bunga menjadi 4,50%.", as_of="2018-05-20", event_id="e1")]
    te = [dict(claim_id="x1", claim_text="Pada RDG Mei 2018 BI menaikkan suku bunga menjadi 4,50%.", as_of="2024-05-20", event_id="e1"),
          dict(claim_id="x2", claim_text="Cadangan devisa akhir Maret 2024 sebesar US$140,4 miliar.", as_of="2024-04-10", event_id="e2")]
    p = split_check.check({"train": tr, "test": te})
    assert any("event_id e1" in x for x in p) and any("near-dup" in x for x in p)
    assert split_check.check({"train": tr, "test": [te[1]]}) == []


def test_text_date_matches_as_of_and_no_2022(register):
    claims = mk.build(mk.load_decisions(register), seed=1)
    for c in claims:
        if c["template"] in ("level_S", "level_R"):
            assert mk.fmt_date(c["as_of"]) in c["claim_text"], c
        assert "2022" not in c["claim_text"] and c["as_of"] <= "2021-12-31"


def test_real_world_name_and_number_formats(tmp_path):
    rows = [dict(doc_id="a", release_date="2020-11-19", is_rdg_decision="True", rate_name="BI 7-Day Reverse Repo Rate", policy_rate="4.00", bi_rate_value="", bi7drr_value=""),
            dict(doc_id="b", release_date="2020-12-17", is_rdg_decision="True", rate_name="BI7DRR", policy_rate="3,75", bi_rate_value="", bi7drr_value=""),
            dict(doc_id="c", release_date="2021-01-21", is_rdg_decision="True", rate_name="BI7DRR", policy_rate="3,75", bi_rate_value="", bi7drr_value="")]
    p = tmp_path / "r.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    dec = mk.load_decisions(p)
    assert [d["name"] for d in dec] == [mk.RR7] * 3
    assert [d["rate"] for d in dec] == [4.0, 3.75, 3.75]
    assert [d["action"] for d in dec] == [None, "turun", "tetap"]
