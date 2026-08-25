"""Configuration for the paper HLD model."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class HLDConfig:
    sbert_model: str = "all-MiniLM-L6-v2"
    spacy_model: str = "en_core_web_sm"
    subword_order: int = 5
    pos_order: int = 5
    dependency_order: int = 5
    smoothing: float = 1e-6
    context_length: int = 4
    target_length: int = 2
    semantic_neighbors: int = 4
    faiss_nprobe: int = 8
    faiss_pq_subvectors: int = 16
    encode_batch_size: int = 256
    optuna_trials: int = 60
    cv_folds: int = 4
    random_seed: int = 42

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

