"""Metrics and threshold selection used by the public evaluation command."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
from sklearn.metrics import accuracy_score, auc, f1_score, precision_score, recall_score, roc_curve


@dataclass(frozen=True)
class Evaluation:
    auroc: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    tpr_at_fpr_5: float
    threshold: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def select_threshold(labels: Sequence[int], scores: Sequence[float]) -> float:
    labels_array = np.asarray(labels, dtype=int)
    scores_array = np.asarray(scores, dtype=float)
    fpr, tpr, thresholds = roc_curve(labels_array, scores_array, pos_label=1)
    valid = np.isfinite(thresholds)
    index = np.argmax((tpr - fpr)[valid])
    return float(thresholds[valid][index])


def evaluate(labels: Sequence[int], scores: Sequence[float], threshold: float | None = None) -> Evaluation:
    labels_array = np.asarray(labels, dtype=int)
    scores_array = np.asarray(scores, dtype=float)
    if len(labels_array) == 0 or set(labels_array) != {0, 1}:
        raise ValueError("evaluation requires both human (0) and machine (1) examples")
    fpr, tpr, _ = roc_curve(labels_array, scores_array, pos_label=1)
    chosen_threshold = select_threshold(labels_array, scores_array) if threshold is None else threshold
    prediction = (scores_array >= chosen_threshold).astype(int)
    return Evaluation(
        auroc=float(auc(fpr, tpr)),
        accuracy=float(accuracy_score(labels_array, prediction)),
        precision=float(precision_score(labels_array, prediction, zero_division=0)),
        recall=float(recall_score(labels_array, prediction, zero_division=0)),
        f1=float(f1_score(labels_array, prediction, zero_division=0)),
        tpr_at_fpr_5=float(np.interp(0.05, fpr, tpr)),
        threshold=float(chosen_threshold),
    )
