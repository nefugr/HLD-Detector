# Architecture

The package separates algorithm layers from repository concerns.

- `config.py`: serializable paper configuration.
- `tokenization.py`: subword, word, POS, and dependency inputs.
- `ngram.py`: paired subword, POS, and dependency distributions with additive smoothing and longest-context backoff.
- `semantic.py`: context-target segmentation, SBERT encoding, class-specific Faiss retrieval, and semantic likelihoods.
- `classifier.py`: feature scaling and Optuna-tuned XGBoost aggregation.
- `model.py`: four-dimensional HLD feature extraction and artifact lifecycle.
- `backend.py`: lazy boundary that keeps ML imports out of data preparation.
- `pipeline.py`, `schema.py`, `metrics.py`, `cli.py`: splitting, validation, evaluation, manifests, and commands.

Artifacts contain three JSON n-gram distributions, two Faiss indices with target centroids, the scaler/XGBoost model, and a manifest.

## Algorithm invariants

The maintained core retains:

- subword n-gram distributions with backoff;
- POS n-gram distributions;
- dependency n-gram distributions;
- SBERT context/target embeddings and Faiss IVFPQ retrieval;
- per-level log-likelihood-ratio features;
- Optuna cross-validation and XGBoost aggregation;
- model and database serialization.

## Dependency direction

The CLI and pipeline depend only on `PaperBackend`. Algorithm modules do not depend on CLI, schema, metrics, or benchmark orchestration. `main.py` is a compatibility launcher; installed usage should prefer `hld`.
