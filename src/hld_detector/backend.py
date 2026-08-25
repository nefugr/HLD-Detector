"""Thin application-facing facade for the HLD algorithm package."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from .config import HLDConfig


def _model_class():
    try:
        from .model import HLDModel
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "HLD training dependencies are unavailable. Install the 'train' extra and "
            "run `python -m spacy download en_core_web_sm`."
        ) from error
    return HLDModel


@dataclass(frozen=True)
class TrainingResult:
    training_auroc: float
    feature_names: list[str]


class PaperBackend:
    """Keep heavyweight training dependencies out of data-only CLI commands."""

    def __init__(self, device: str) -> None:
        if device not in {"cpu", "cuda"}:
            raise ValueError("device must be 'cpu' or 'cuda'")
        self.device = device

    def build(self, config: HLDConfig, database_dir: str | Path,
              human_texts: list[str], machine_texts: list[str]) -> None:
        model = _model_class()(config, self.device)
        model.build_distributions(human_texts, machine_texts)
        model.save_distributions(database_dir)

    def train(
        self,
        config: HLDConfig,
        database_dir: str | Path,
        human_texts: list[str],
        machine_texts: list[str],
        model_path: str | Path,
    ) -> TrainingResult:
        model = _model_class()(config, self.device)
        model.load_distributions(database_dir)
        training_auroc = model.train_classifier(human_texts, machine_texts)
        model.save_classifier(model_path)
        return TrainingResult(training_auroc, list(model.classifier.feature_names))

    def score(self, config: HLDConfig, artifact_dir: str | Path, texts: list[str]) -> list[float]:
        artifact_dir = Path(artifact_dir)
        model = _model_class()(config, self.device)
        model.load_distributions(artifact_dir / "databases")
        model.load_classifier(artifact_dir / "model.joblib")
        return model.predict(texts)
