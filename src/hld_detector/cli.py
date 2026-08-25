"""Command line interface for the public HLD-Detector repository."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from .metrics import evaluate
from .pipeline import prepare, score, score_file, train
from .schema import load_records


def _device(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hld", description="HLD-Detector official implementation")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare", help="validate data and create deterministic HLD partitions")
    prepare_parser.add_argument("--input", required=True)
    prepare_parser.add_argument("--output-dir", required=True)
    prepare_parser.add_argument("--seed", type=int, default=42)
    train_parser = commands.add_parser("train", help="build HLD databases and train an XGBoost classifier")
    train_parser.add_argument("--distribution-data", required=True)
    train_parser.add_argument("--classifier-data", required=True)
    train_parser.add_argument("--artifact-dir", required=True)
    train_parser.add_argument("--seed", type=int, default=42)
    _device(train_parser)
    evaluate_parser = commands.add_parser("evaluate", help="score a labelled dataset and compute paper metrics")
    evaluate_parser.add_argument("--artifact-dir", required=True)
    evaluate_parser.add_argument("--input", required=True)
    evaluate_parser.add_argument("--output", required=True)
    threshold_group = evaluate_parser.add_mutually_exclusive_group()
    threshold_group.add_argument("--threshold", type=float)
    threshold_group.add_argument("--calibration", help="labelled JSONL used only to select the decision threshold")
    _device(evaluate_parser)
    predict_parser = commands.add_parser("predict", help="score one text or a labelled JSONL dataset")
    predict_parser.add_argument("--artifact-dir", required=True)
    predict_group = predict_parser.add_mutually_exclusive_group(required=True)
    predict_group.add_argument("--text")
    predict_group.add_argument("--input")
    predict_parser.add_argument("--output")
    _device(predict_parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = build_parser().parse_args(argv)
    if args.command == "prepare":
        print(json.dumps(prepare(args.input, args.output_dir, args.seed), indent=2))
        return 0
    if args.command == "train":
        print(json.dumps(train(
            args.distribution_data, args.classifier_data, args.artifact_dir, args.device,
            seed=args.seed,
        ), indent=2))
        return 0
    if args.command == "evaluate":
        rows = score_file(args.artifact_dir, args.input, args.output, args.device)
        threshold = args.threshold
        if args.calibration:
            calibration = load_records(args.calibration)
            calibration_scores = score(args.artifact_dir, calibration, args.device)
            calibration_report = evaluate(
                [1 if record.label == "machine" else 0 for record in calibration], calibration_scores
            )
            threshold = calibration_report.threshold
        report = evaluate([row["label"] for row in rows], [row["score"] for row in rows], threshold)
        report_path = Path(args.output).with_suffix(".metrics.json")
        report_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report.to_dict(), indent=2))
        return 0
    if args.text:
        from .schema import Record
        values = score(args.artifact_dir, [Record(id="input", text=args.text, label="human")], args.device)
        print(json.dumps({"score": values[0], "prediction": "machine" if values[0] >= 0.5 else "human"}))
        return 0
    if not args.output:
        raise SystemExit("--output is required with --input")
    score_file(args.artifact_dir, args.input, args.output, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
