import json

import pytest

from hld_detector.schema import load_records, stratified_halves, write_records


def test_load_and_split_are_deterministic(tmp_path):
    path = tmp_path / "records.jsonl"
    rows = [
        {"id": "h1", "text": "one", "label": "human"},
        {"id": "h2", "text": "two", "label": "human"},
        {"id": "m1", "text": "three", "label": "llm"},
        {"id": "m2", "text": "four", "label": "machine"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    records = load_records(path)
    first = stratified_halves(records, 42)
    second = stratified_halves(records, 42)
    assert first == second
    assert {record.id for record in first[0]}.isdisjoint(record.id for record in first[1])
    assert {record.label for record in records} == {"human", "machine"}


def test_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text('{"id":"x","text":"one","label":"human"}\n{"id":"x","text":"two","label":"machine"}\n')
    with pytest.raises(ValueError, match="unique"):
        load_records(path)
