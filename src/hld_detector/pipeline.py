"""Training and inference orchestration around the paper's four HLD feature families."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .backend import PaperBackend
from .config import HLDConfig
from .schema import Record, dataset_fingerprint, load_records, stratified_halves, write_records


def paper_defaults(seed: int = 42) -> HLDConfig:
    """The released English HLD configuration, kept separate from CLI parsing."""
    return HLDConfig(random_seed=seed)


def _texts(records: Iterable[Record], label: str) -> list[str]:
    return [record.text for record in records if record.label == label]


def prepare(input_path: str | Path, output_dir: str | Path, seed: int) -> dict[str, object]:
    records = load_records(input_path)
    distribution_records, classifier_records = stratified_halves(records, seed)
    output_dir = Path(output_dir)
    write_records(output_dir / "distribution_train.jsonl", distribution_records)
    write_records(output_dir / "classifier_train.jsonl", classifier_records)
    manifest = {
        "format_version": 1,
        "seed": seed,
        "source_fingerprint": dataset_fingerprint(records),
        "distribution_fingerprint": dataset_fingerprint(distribution_records),
        "classifier_fingerprint": dataset_fingerprint(classifier_records),
        "distribution_count": len(distribution_records),
        "classifier_count": len(classifier_records),
    }
    (output_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def train(
    distribution_path: str | Path,
    classifier_path: str | Path,
    artifact_dir: str | Path,
    device: str,
    seed: int = 42,
) -> dict[str, object]:
    backend = PaperBackend(device)
    distribution_records = load_records(distribution_path)
    classifier_records = load_records(classifier_path)
    distribution_ids = {record.id for record in distribution_records}
    if distribution_ids.intersection(record.id for record in classifier_records):
        raise ValueError("distribution and classifier datasets must not share record IDs")
    artifact_dir = Path(artifact_dir)
    database_dir = artifact_dir / "databases"
    model_path = artifact_dir / "model.joblib"
    database_dir.mkdir(parents=True, exist_ok=True)
    config = paper_defaults(seed)
    backend.build(config, database_dir, _texts(distribution_records, "human"),
                  _texts(distribution_records, "machine"))
    result = backend.train(
        config, database_dir,
        _texts(classifier_records, "human"),
        _texts(classifier_records, "machine"),
        model_path,
    )
    manifest = {
        "format_version": 1,
        "language": "en",
        "device": device,
        "distribution_fingerprint": dataset_fingerprint(distribution_records),
        "classifier_fingerprint": dataset_fingerprint(classifier_records),
        "feature_names": result.feature_names,
        "training_auroc": result.training_auroc,
        "parameters": config.to_dict(),
    }
    (artifact_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def score(artifact_dir: str | Path, records: list[Record], device: str) -> list[float]:
    artifact_dir = Path(artifact_dir)
    manifest = json.loads((artifact_dir / "manifest.json").read_text(encoding="utf-8"))
    config = HLDConfig(**manifest["parameters"])
    backend = PaperBackend(device)
    return backend.score(config, artifact_dir, [record.text for record in records])


def score_file(artifact_dir: str | Path, input_path: str | Path, output_path: str | Path, device: str) -> list[dict[str, object]]:
    records = load_records(input_path)
    scores = score(artifact_dir, records, device)
    rows = [{"id": record.id, "label": 1 if record.label == "machine" else 0, "score": value}
            for record, value in zip(records, scores)]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return rows
