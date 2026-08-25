"""Public dataset contract and deterministic dataset preparation utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Iterable, Literal

Label = Literal["human", "machine"]
_LABEL_ALIASES = {"human": "human", "machine": "machine", "llm": "machine", "ai": "machine"}


@dataclass(frozen=True)
class Record:
    id: str
    text: str
    label: Label


def _record_from_mapping(value: object, index: int, source: Path) -> Record:
    if not isinstance(value, dict):
        raise ValueError(f"{source}:{index}: each record must be a JSON object")
    text = value.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{source}:{index}: 'text' must be a non-empty string")
    raw_label = value.get("label")
    if not isinstance(raw_label, str) or raw_label.lower() not in _LABEL_ALIASES:
        raise ValueError(f"{source}:{index}: label must be one of human, machine, llm, ai")
    record_id = value.get("id")
    if record_id is None:
        digest = hashlib.sha256(f"{source.name}:{index}:{text}".encode("utf-8")).hexdigest()[:16]
        record_id = f"{source.stem}-{index}-{digest}"
    if not isinstance(record_id, (str, int)):
        raise ValueError(f"{source}:{index}: 'id' must be a string or integer")
    return Record(id=str(record_id), text=text, label=_LABEL_ALIASES[raw_label.lower()])


def load_records(path: str | Path) -> list[Record]:
    """Load canonical JSONL, or a JSON list retained for the legacy dataset format."""
    path = Path(path)
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"{path}: dataset is empty")
    if path.suffix.lower() == ".json":
        decoded = json.loads(raw)
        if not isinstance(decoded, list):
            raise ValueError(f"{path}: JSON datasets must contain a list")
        records = [_record_from_mapping(row, i + 1, path) for i, row in enumerate(decoded)]
    else:
        records = [_record_from_mapping(json.loads(line), i + 1, path)
                   for i, line in enumerate(raw.splitlines()) if line.strip()]
    ids = [record.id for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: record IDs must be unique")
    labels = {record.label for record in records}
    if labels != {"human", "machine"}:
        raise ValueError(f"{path}: dataset must contain both human and machine records")
    return records


def write_records(path: str | Path, records: Iterable[Record]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def stratified_halves(records: list[Record], seed: int) -> tuple[list[Record], list[Record]]:
    """Return deterministic, class-balanced database and classifier partitions."""
    partitions: list[list[Record]] = [[], []]
    for label in ("human", "machine"):
        group = sorted((record for record in records if record.label == label), key=lambda item: item.id)
        if len(group) < 2:
            raise ValueError(f"at least two {label} records are required for a 50/50 split")
        rng = random.Random(f"{seed}:{label}")
        rng.shuffle(group)
        midpoint = len(group) // 2
        if midpoint == 0 or midpoint == len(group):
            raise ValueError(f"cannot create two non-empty {label} partitions")
        partitions[0].extend(group[:midpoint])
        partitions[1].extend(group[midpoint:])
    for partition in partitions:
        partition.sort(key=lambda item: item.id)
    return partitions[0], partitions[1]


def dataset_fingerprint(records: Iterable[Record]) -> str:
    payload = "\n".join(f"{r.id}\t{r.label}\t{r.text}" for r in sorted(records, key=lambda item: item.id))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
