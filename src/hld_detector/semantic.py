"""Semantic HLD distribution backed by separate human and machine Faiss indices."""

from __future__ import annotations

import math
import logging
from collections import Counter, defaultdict
from pathlib import Path

import faiss
import numpy as np

from .tokenization import semantic_pairs

LOGGER = logging.getLogger(__name__)


def _softmax(values: np.ndarray, temperature: float) -> np.ndarray:
    scaled = values / max(temperature, 1e-6)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / (np.sum(exponentials, axis=1, keepdims=True) + 1e-12)


def _pq_subvectors(dimension: int, preferred: int) -> int:
    value = min(dimension, preferred)
    while value > 1 and dimension % value:
        value -= 1
    return max(1, value)


class SemanticDistribution:
    def __init__(self, model: object, context_length: int, target_length: int,
                 neighbors: int = 4, nprobe: int = 8, pq_subvectors: int = 16) -> None:
        self.model = model
        self.context_length = context_length
        self.target_length = target_length
        self.neighbors = neighbors
        self.nprobe = nprobe
        self.pq_subvectors = pq_subvectors
        self.human_index = None
        self.machine_index = None
        self.human_targets: np.ndarray | None = None
        self.machine_targets: np.ndarray | None = None

    def _encode(self, values: list[str], batch_size: int) -> np.ndarray:
        if not values:
            return np.empty((0, self.model.get_sentence_embedding_dimension()), dtype="float32")
        return self.model.encode(values, batch_size=batch_size, show_progress_bar=True,
                                 convert_to_numpy=True).astype("float32")

    def fit(self, human_texts: list[str], machine_texts: list[str], batch_size: int = 256) -> None:
        def group(texts: list[str]) -> dict[str, list[str]]:
            grouped: dict[str, list[str]] = defaultdict(list)
            for text in texts:
                for context, target in semantic_pairs(text, self.context_length, self.target_length):
                    grouped[context].append(target)
            return grouped

        human, machine = group(human_texts), group(machine_texts)
        contexts = list(set(human) | set(machine))
        targets = list({target for values in [*human.values(), *machine.values()] for target in values})
        LOGGER.info("Encoding %d unique contexts and %d unique targets", len(contexts), len(targets))
        context_map = dict(zip(contexts, self._encode(contexts, batch_size)))
        target_map = dict(zip(targets, self._encode(targets, batch_size)))

        def build(grouped: dict[str, list[str]]):
            keys = list(grouped)
            context_vectors = np.asarray([context_map[key] for key in keys], dtype="float32")
            dimension = self.model.get_sentence_embedding_dimension()
            target_vectors = np.zeros((len(keys), dimension), dtype="float32")
            for index, key in enumerate(keys):
                counts = Counter(grouped[key])
                average = np.average(np.asarray([target_map[value] for value in counts]), axis=0,
                                     weights=np.asarray(list(counts.values())))
                target_vectors[index] = average / (np.linalg.norm(average) + 1e-12)
            if not len(context_vectors):
                return None, target_vectors
            faiss.normalize_L2(context_vectors)
            n_samples, dimension = context_vectors.shape
            nlist = min(max(4, int(math.sqrt(n_samples) / 4)), 1024)
            # IVFPQ needs enough training points per centroid. Flat IP preserves the
            # same exact similarity for small corpora and makes toy runs valid.
            if n_samples < max(256, nlist * 16):
                index = faiss.IndexFlatIP(dimension)
                index_type = "FlatIP"
            else:
                quantizer = faiss.IndexFlatIP(dimension)
                index = faiss.IndexIVFPQ(quantizer, dimension, nlist,
                                         _pq_subvectors(dimension, self.pq_subvectors), 8,
                                         faiss.METRIC_INNER_PRODUCT)
                index.train(context_vectors)
                index_type = "IVFPQ"
            index.add(context_vectors)
            if hasattr(index, "nprobe"):
                index.nprobe = self.nprobe
            LOGGER.info("Built Faiss %s index: vectors=%d, dimension=%d",
                        index_type, n_samples, dimension)
            return index, target_vectors

        self.human_index, self.human_targets = build(human)
        self.machine_index, self.machine_targets = build(machine)

    def log_probabilities(self, contexts: np.ndarray, targets: np.ndarray) -> tuple[list[float], list[float]]:
        if not len(contexts) or self.human_index is None or self.machine_index is None:
            return [], []
        contexts = np.asarray(contexts, dtype="float32")
        faiss.normalize_L2(contexts)
        normalized_targets = targets / (np.linalg.norm(targets, axis=1, keepdims=True) + 1e-12)

        def likelihood(index: object, stored_targets: np.ndarray) -> np.ndarray:
            k = min(self.neighbors, index.ntotal)
            similarities, indices = index.search(contexts, k)
            target_similarities = np.einsum("bd,bkd->bk", normalized_targets, stored_targets[indices])
            interpolated = np.sum(_softmax(similarities, 0.05) *
                                  _softmax(target_similarities, 0.05), axis=1)
            scale = np.maximum(np.mean(similarities, axis=1), 0)
            return np.exp(interpolated) * scale

        human = likelihood(self.human_index, self.human_targets)
        machine = likelihood(self.machine_index, self.machine_targets)
        return np.log(human + 1e-9).tolist(), np.log(machine + 1e-9).tolist()

    def encode_texts(self, texts: list[str], batch_size: int) -> list[tuple[np.ndarray, np.ndarray]]:
        contexts, targets, owners = [], [], []
        for owner, text in enumerate(texts):
            for context, target in semantic_pairs(text, self.context_length, self.target_length):
                contexts.append(context)
                targets.append(target)
                owners.append(owner)
        output = [(np.empty((0, 0), dtype="float32"), np.empty((0, 0), dtype="float32"))
                  for _ in texts]
        if not contexts:
            return output
        LOGGER.info("Encoding %d semantic context-target pairs", len(contexts))
        context_vectors = self._encode(contexts, batch_size)
        target_vectors = self._encode(targets, batch_size)
        for owner in range(len(texts)):
            selected = np.asarray(owners) == owner
            output[owner] = (context_vectors[selected], target_vectors[selected])
        return output

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(faiss.index_gpu_to_cpu(self.human_index) if "Gpu" in type(self.human_index).__name__ else self.human_index,
                          str(directory / "human.faiss"))
        faiss.write_index(faiss.index_gpu_to_cpu(self.machine_index) if "Gpu" in type(self.machine_index).__name__ else self.machine_index,
                          str(directory / "machine.faiss"))
        np.save(directory / "human_targets.npy", self.human_targets)
        np.save(directory / "machine_targets.npy", self.machine_targets)

    def load(self, directory: str | Path, use_gpu: bool = False) -> None:
        directory = Path(directory)
        self.human_index = faiss.read_index(str(directory / "human.faiss"))
        self.machine_index = faiss.read_index(str(directory / "machine.faiss"))
        self.human_targets = np.load(directory / "human_targets.npy")
        self.machine_targets = np.load(directory / "machine_targets.npy")
        for index in (self.human_index, self.machine_index):
            if hasattr(index, "nprobe"):
                index.nprobe = self.nprobe
        if use_gpu:
            resources = faiss.StandardGpuResources()
            self.human_index = faiss.index_cpu_to_gpu(resources, 0, self.human_index)
            self.machine_index = faiss.index_cpu_to_gpu(resources, 0, self.machine_index)
