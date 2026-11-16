"""Vocabulary loading: token id -> decoded text.

The audit decodes flagged neurons' promoted tokens through a simple JSON
mapping of token ids (as strings, since JSON keys are strings) to token
text, e.g. ``{"0": "<pad>", "8": "curl"}``. The fixture generator writes
this format; for a real model, export ``tokenizer.get_vocab()`` (id ->
token) and invert it, or write the mapping by hand for the tokens you
care about. Tokens missing from the vocabulary are reported by id.
"""

from __future__ import annotations

import json
from pathlib import Path


class VocabError(ValueError):
    """Raised when a vocabulary file is missing or malformed."""


def load_vocab(path: str | Path) -> dict[int, str]:
    path = Path(path)
    if not path.is_file():
        raise VocabError(f"vocabulary file not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise VocabError(f"{path}: not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise VocabError(f"{path}: expected a JSON object mapping ids to text")
    vocab: dict[int, str] = {}
    for key, value in raw.items():
        try:
            token_id = int(key)
        except (TypeError, ValueError):
            raise VocabError(
                f"{path}: vocabulary key {key!r} is not an integer id"
            ) from None
        if token_id < 0:
            raise VocabError(f"{path}: negative token id {token_id}")
        if not isinstance(value, str):
            raise VocabError(
                f"{path}: token {token_id} maps to a non-string value"
            )
        vocab[token_id] = value
    if not vocab:
        raise VocabError(f"{path}: vocabulary is empty")
    return vocab
