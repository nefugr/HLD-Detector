# HLD-Detector

Official implementation of [**HLD: Approximate Hierarchical Linguistic Distribution Modeling for LLM-Generated Text Detection**](15775_HLD_Approximate_Hierarch.pdf).

HLD estimates human and machine linguistic distributions offline at four levels: subword n-grams, POS n-grams, dependency n-grams, and semantic kNN distributions. The four log-likelihood-ratio features are combined by XGBoost. Inference does not call a source or proxy LLM.

The current release supports English with `en_core_web_sm` and `all-MiniLM-L6-v2`.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[train,dev]'
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('punkt_tab')"
```

The first training run downloads the SentenceTransformer model unless it is already cached. GPU acceleration is optional; use `--device cuda` only in a CUDA-compatible environment.

## Data Format

The public format is JSONL. Each record has a stable unique `id`, non-empty English `text`, and a `label` of `human` or `machine`. `llm` and `ai` are accepted as input aliases for `machine`.

```json
{"id":"h-001","text":"A human-authored example.","label":"human"}
{"id":"m-001","text":"A machine-generated example.","label":"machine"}
```

## Run

```bash
hld prepare --input examples/toy_train.jsonl --output-dir runs/split --seed 42
hld train \
  --distribution-data runs/split/distribution_train.jsonl \
  --classifier-data runs/split/classifier_train.jsonl \
  --artifact-dir runs/english-hld --device cpu --seed 42
hld evaluate --artifact-dir runs/english-hld \
  --input examples/toy_test.jsonl --output runs/evaluation/scores.jsonl --device cpu
hld predict --artifact-dir runs/english-hld --text "Text to classify." --device cpu
```

Use `--device cuda` on a CUDA-compatible machine. `prepare` makes the paper's class-stratified 50/50 split: one half estimates linguistic distributions and the other trains the classifier. See [data notes](docs/DATA.md) and [architecture](docs/ARCHITECTURE.md) for details.

## Citation

See [CITATION.cff](CITATION.cff).

## License

MIT. See [LICENSE](LICENSE).
