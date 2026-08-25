"""End-to-end HLD distribution building, feature extraction, and classification."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .classifier import HLDClassifier, MACHINE_LABEL
from .config import HLDConfig
from .ngram import PairedNGram, fit_text_ngram
from .semantic import SemanticDistribution
from .tokenization import annotations, subword_tokens

FEATURE_NAMES = ["subword_llr", "pos_llr", "dependency_llr", "semantic_llr"]
LOGGER = logging.getLogger(__name__)


class HLDModel:
    """The four HLD distributions and their learned XGBoost aggregator."""

    def __init__(self, config: HLDConfig, device: str = "cpu") -> None:
        if device not in {"cpu", "cuda"}:
            raise ValueError("device must be 'cpu' or 'cuda'")
        self.config = config
        self.device = device
        self.encoder = None
        self.nlp = None
        self.subword: PairedNGram | None = None
        self.pos: PairedNGram | None = None
        self.dependency: PairedNGram | None = None
        self.semantic: SemanticDistribution | None = None
        self.classifier = HLDClassifier()

    def _load_resources(self) -> None:
        if self.encoder is None:
            from sentence_transformers import SentenceTransformer

            LOGGER.info("Loading sentence encoder: %s", self.config.sbert_model)
            self.encoder = SentenceTransformer(self.config.sbert_model, device=self.device)
        if self.nlp is None:
            import spacy

            LOGGER.info("Loading spaCy pipeline: %s", self.config.spacy_model)
            self.nlp = spacy.load(self.config.spacy_model,
                                  exclude=["ner", "lemmatizer", "attribute_ruler"])

    def build_distributions(self, human_texts: list[str], machine_texts: list[str]) -> None:
        LOGGER.info("Building HLD distributions from %d human and %d machine texts",
                    len(human_texts), len(machine_texts))
        self._load_resources()
        tokenizer = self.encoder.tokenizer
        vocabulary = set(tokenizer.get_vocab())

        def tokenize(text: str) -> list[str]:
            return subword_tokens(text, tokenizer)

        LOGGER.info("Building subword %d-gram distribution", self.config.subword_order)
        self.subword = fit_text_ngram(human_texts, machine_texts, tokenize,
                                     self.config.subword_order, self.config.smoothing, vocabulary)

        all_texts = human_texts + machine_texts
        LOGGER.info("Extracting POS and dependency annotations")
        pos_sequences, dependency_sequences = annotations(self.nlp, all_texts)
        split = len(human_texts)
        pos_vocabulary = set(self.nlp.get_pipe("tagger").labels)
        dependency_vocabulary = set(self.nlp.get_pipe("parser").labels)
        LOGGER.info("Building POS %d-gram distribution", self.config.pos_order)
        self.pos = PairedNGram.fit(pos_sequences[:split], pos_sequences[split:],
                                   self.config.pos_order, self.config.smoothing, pos_vocabulary)
        LOGGER.info("Building dependency %d-gram distribution", self.config.dependency_order)
        self.dependency = PairedNGram.fit(
            dependency_sequences[:split], dependency_sequences[split:],
            self.config.dependency_order, self.config.smoothing, dependency_vocabulary)
        self.semantic = SemanticDistribution(
            self.encoder, self.config.context_length, self.config.target_length,
            self.config.semantic_neighbors, self.config.faiss_nprobe,
            self.config.faiss_pq_subvectors)
        LOGGER.info("Building semantic Faiss distributions")
        self.semantic.fit(human_texts, machine_texts, self.config.encode_batch_size)
        LOGGER.info("Distribution building complete")

    @staticmethod
    def _mean_llr(values: tuple[list[float], list[float]]) -> float:
        human, machine = values
        if not human or not machine:
            return 0.0
        return float(np.mean(np.asarray(machine) - np.asarray(human)))

    def features(self, texts: list[str]) -> np.ndarray:
        LOGGER.info("Extracting four HLD features for %d texts", len(texts))
        self._load_resources()
        pos_sequences, dependency_sequences = annotations(self.nlp, texts)
        semantic_vectors = self.semantic.encode_texts(texts, self.config.encode_batch_size)
        rows = []
        for index, text in enumerate(texts):
            semantic_scores = self.semantic.log_probabilities(*semantic_vectors[index])
            rows.append([
                self._mean_llr(self.subword.log_probabilities(
                    subword_tokens(text, self.encoder.tokenizer))),
                self._mean_llr(self.pos.log_probabilities(pos_sequences[index])),
                self._mean_llr(self.dependency.log_probabilities(dependency_sequences[index])),
                self._mean_llr(semantic_scores),
            ])
        matrix = np.asarray(rows, dtype=float)
        LOGGER.info("Feature extraction complete: shape=%s", matrix.shape)
        return matrix

    def train_classifier(self, human_texts: list[str], machine_texts: list[str]) -> float:
        LOGGER.info("Training classifier from %d human and %d machine texts",
                    len(human_texts), len(machine_texts))
        features = self.features(human_texts + machine_texts)
        labels = np.asarray([1 - MACHINE_LABEL] * len(human_texts) +
                            [MACHINE_LABEL] * len(machine_texts))
        auroc = self.classifier.fit(features, labels, FEATURE_NAMES, self.device,
                                    self.config.optuna_trials, self.config.cv_folds,
                                    self.config.random_seed)
        LOGGER.info("Classifier training complete: training AUROC=%.6f", auroc)
        return auroc

    def predict(self, texts: list[str]) -> list[float]:
        return [float(value) for value in self.classifier.predict(self.features(texts))]

    def save_distributions(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.subword.save(directory / "subword.json")
        self.pos.save(directory / "pos.json")
        self.dependency.save(directory / "dependency.json")
        self.semantic.save(directory / "semantic")
        LOGGER.info("Saved distributions to %s", directory)

    def load_distributions(self, directory: str | Path) -> None:
        self._load_resources()
        directory = Path(directory)
        self.subword = PairedNGram.load(directory / "subword.json")
        self.pos = PairedNGram.load(directory / "pos.json")
        self.dependency = PairedNGram.load(directory / "dependency.json")
        self.semantic = SemanticDistribution(
            self.encoder, self.config.context_length, self.config.target_length,
            self.config.semantic_neighbors, self.config.faiss_nprobe,
            self.config.faiss_pq_subvectors)
        use_gpu = self.device == "cuda" and hasattr(__import__("faiss"), "StandardGpuResources")
        self.semantic.load(directory / "semantic", use_gpu=use_gpu)
        LOGGER.info("Loaded distributions from %s", directory)

    def save_classifier(self, path: str | Path) -> None:
        self.classifier.save(str(path))
        LOGGER.info("Saved classifier to %s", path)

    def load_classifier(self, path: str | Path) -> None:
        self.classifier.load(str(path))
        LOGGER.info("Loaded classifier from %s", path)
