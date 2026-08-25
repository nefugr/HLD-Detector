# Data Preparation

HLD expects labelled English text. Do not combine records from the same source document across the distribution and classifier partitions: use a stable document-level `id`, then run `hld prepare` once for each training corpus.

For a paper-scale experiment, create one labelled JSONL training set and one held-out labelled JSONL evaluation set for each protocol. Store the input checksums and the generated `split_manifest.json` with the run output. The repository does not redistribute source corpora; obtain them under their original licenses and convert them to the public JSONL contract.

The examples are intentionally synthetic and are only suitable for testing command wiring. They are not a performance benchmark.
