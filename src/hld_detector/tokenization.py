"""Tokenization and linguistic annotation used by HLD."""

from __future__ import annotations

from collections.abc import Iterable

UNK_TOKEN = "<UNK>"


def word_tokens(text: str) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    import nltk

    result = []
    for token in nltk.word_tokenize(text.lower()):
        if not any(char.isalnum() for char in token) or len(token) > 25:
            continue
        result.append("<NUM>" if token.isdigit() else token)
    return result


def subword_tokens(text: str, tokenizer: object) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    warning_state = getattr(tokenizer, "deprecation_warnings", None)
    if isinstance(warning_state, dict):
        # Full-document tokenization is intentional for the n-gram layer; the
        # resulting sequence is never passed through the Transformer encoder.
        warning_state["sequence-length-is-longer-than-the-specified-maximum"] = True
    return list(tokenizer.tokenize(text))


def semantic_pairs(text: str, context_length: int, target_length: int) -> list[tuple[str, str]]:
    tokens = word_tokens(text)
    width = context_length + target_length
    if len(tokens) < width:
        return []
    return [
        (" ".join(tokens[i:i + context_length]), " ".join(tokens[i + context_length:i + width]))
        for i in range(0, len(tokens) - width + 1, target_length)
    ]


def annotations(nlp: object, texts: Iterable[str]) -> tuple[list[list[str]], list[list[str]]]:
    from tqdm.auto import tqdm

    pos, dependency = [], []
    total = len(texts) if hasattr(texts, "__len__") else None
    docs = nlp.pipe(texts, batch_size=256)
    for doc in tqdm(docs, total=total, desc="spaCy annotations", unit="text"):
        pos.append([token.tag_ for token in doc])
        dependency.append([token.dep_ for token in doc])
    return pos, dependency
