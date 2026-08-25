# HLD-Detector

Official implementation of [HLD: Approximate Hierarchical Linguistic Distribution Modeling for LLM-Generated Text Detection](https://openreview.net/forum?id=l9mqzHROGu)[ICLR 2026].

## Installation

```bash
conda create -n hld python=3.10 -y
conda activate hld
pip install -e '.[train]'
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('punkt_tab')"
```

Input files use JSONL. Each row must contain a unique `id`, non-empty `text`, and a `label` set to `human` or `machine`.

## Run

```bash
export CUDA_VISIBLE_DEVICES=0

hld prepare \
  --input /path/to/train.jsonl \
  --output-dir runs/split \
  --seed 42

hld train \
  --distribution-data runs/split/distribution_train.jsonl \
  --classifier-data runs/split/classifier_train.jsonl \
  --artifact-dir runs/hld \
  --device cuda \
  --seed 42

hld evaluate \
  --artifact-dir runs/hld \
  --input /path/to/test.jsonl \
  --output runs/evaluation/scores.jsonl \
  --device cuda

hld predict \
  --artifact-dir runs/hld \
  --text "Text to classify." \
  --device cuda
```

## BibTeX

```bibtex
@inproceedings{
guo2026hld,
title={{HLD}: Approximate Hierarchical Linguistic Distribution Modeling for {LLM}-Generated Text Detection},
author={Rui Guo and Weibin Zeng and Fuzhang Wu and Yan Kong and sicheng shen and Yanjun Wu and Weiming Dong},
booktitle={The Fourteenth International Conference on Learning Representations},
year={2026},
url={https://openreview.net/forum?id=l9mqzHROGu}
}
```
