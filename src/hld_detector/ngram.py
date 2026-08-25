"""Paired human/machine n-gram distributions with longest-context backoff."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .tokenization import UNK_TOKEN


ProbabilityTable = dict[tuple[str, ...], dict[str, float]]


@dataclass
class PairedNGram:
    order: int
    smoothing: float
    vocabulary: set[str]
    human: ProbabilityTable
    machine: ProbabilityTable
    unknown_token: str | None = None

    @classmethod
    def fit(
        cls,
        human_sequences: Iterable[Sequence[str]],
        machine_sequences: Iterable[Sequence[str]],
        order: int,
        smoothing: float,
        vocabulary: set[str],
        unknown_token: str | None = None,
    ) -> "PairedNGram":
        def estimate(sequences: Iterable[Sequence[str]]) -> ProbabilityTable:
            counts: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
            for sequence in sequences:
                mapped = [token if token in vocabulary else unknown_token for token in sequence]
                mapped = [token for token in mapped if token is not None]
                for current_order in range(1, order + 1):
                    for index in range(len(mapped) - current_order + 1):
                        context = tuple(mapped[index:index + current_order - 1])
                        counts[context][mapped[index + current_order - 1]] += 1
            table = {}
            for context, targets in counts.items():
                denominator = sum(targets.values()) + smoothing * len(vocabulary)
                table[context] = {
                    target: (count + smoothing) / denominator for target, count in targets.items()
                }
            return table

        return cls(order, smoothing, vocabulary, estimate(human_sequences),
                   estimate(machine_sequences), unknown_token)

    def log_probabilities(self, sequence: Sequence[str]) -> tuple[list[float], list[float]]:
        mapped = [
            token if token in self.vocabulary else (self.unknown_token or token)
            for token in sequence
        ]

        def lookup(table: ProbabilityTable, index: int) -> float:
            target = mapped[index]
            for length in range(min(self.order - 1, index), -1, -1):
                value = table.get(tuple(mapped[index - length:index]), {}).get(target)
                if value is not None:
                    return value
            return 1e-10

        human, machine = [], []
        for index in range(self.order - 1, len(mapped)):
            human.append(math.log(lookup(self.human, index)))
            machine.append(math.log(lookup(self.machine, index)))
        return human, machine

    def save(self, path: str | Path) -> None:
        def encode(table: ProbabilityTable) -> dict[str, dict[str, float]]:
            return {json.dumps(list(context)): targets for context, targets in table.items()}

        data = {
            "format_version": 1,
            "order": self.order,
            "smoothing": self.smoothing,
            "vocabulary": sorted(self.vocabulary),
            "unknown_token": self.unknown_token,
            "human": encode(self.human),
            "machine": encode(self.machine),
        }
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PairedNGram":
        data = json.loads(Path(path).read_text(encoding="utf-8"))

        def decode(table: dict[str, dict[str, float]]) -> ProbabilityTable:
            return {tuple(json.loads(context)): targets for context, targets in table.items()}

        return cls(data["order"], data["smoothing"], set(data["vocabulary"]),
                   decode(data["human"]), decode(data["machine"]), data["unknown_token"])


def fit_text_ngram(
    human_texts: list[str], machine_texts: list[str], tokenize: Callable[[str], list[str]],
    order: int, smoothing: float, vocabulary: set[str],
) -> PairedNGram:
    vocabulary = set(vocabulary) | {UNK_TOKEN}
    return PairedNGram.fit((tokenize(text) for text in human_texts),
                           (tokenize(text) for text in machine_texts), order, smoothing,
                           vocabulary, UNK_TOKEN)
