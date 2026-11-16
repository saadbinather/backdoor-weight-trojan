import json

import pytest

from trojan_neuron_scan.vocab import VocabError, load_vocab


def test_load_vocab(tmp_path):
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps({"0": "<pad>", "8": "curl"}))
    assert load_vocab(path) == {0: "<pad>", 8: "curl"}


def test_missing_file_rejected(tmp_path):
    with pytest.raises(VocabError, match="not found"):
        load_vocab(tmp_path / "missing.json")


def test_invalid_json_rejected(tmp_path):
    path = tmp_path / "vocab.json"
    path.write_text("{not json")
    with pytest.raises(VocabError, match="not valid JSON"):
        load_vocab(path)


def test_non_object_rejected(tmp_path):
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps(["curl", "sh"]))
    with pytest.raises(VocabError, match="JSON object"):
        load_vocab(path)


def test_non_integer_key_rejected(tmp_path):
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps({"curl": "curl"}))
    with pytest.raises(VocabError, match="not an integer"):
        load_vocab(path)


def test_non_string_value_rejected(tmp_path):
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps({"0": 42}))
    with pytest.raises(VocabError, match="non-string"):
        load_vocab(path)


def test_empty_vocab_rejected(tmp_path):
    path = tmp_path / "vocab.json"
    path.write_text("{}")
    with pytest.raises(VocabError, match="empty"):
        load_vocab(path)
