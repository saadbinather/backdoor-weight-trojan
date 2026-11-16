"""Shared fixtures: toy checkpoints on disk plus in-memory models."""

from __future__ import annotations

import pytest

from trojan_neuron_scan.checkpoint import Checkpoint, load_checkpoint
from trojan_neuron_scan.fixtures import build_toy_model, write_fixture
from trojan_neuron_scan.traces import load_traces
from trojan_neuron_scan.vocab import load_vocab


@pytest.fixture()
def clean_paths(tmp_path):
    return write_fixture(tmp_path / "clean", seed=0, trojan=False)


@pytest.fixture()
def trojan_paths(tmp_path):
    return write_fixture(tmp_path / "trojan", seed=0, trojan=True)


@pytest.fixture()
def clean_checkpoint(clean_paths) -> Checkpoint:
    return load_checkpoint(clean_paths["checkpoint"])


@pytest.fixture()
def trojan_checkpoint(trojan_paths) -> Checkpoint:
    return load_checkpoint(trojan_paths["checkpoint"])


@pytest.fixture()
def clean_traces(clean_paths):
    return load_traces(clean_paths["traces"])


@pytest.fixture()
def trojan_traces(trojan_paths):
    return load_traces(trojan_paths["traces"])


@pytest.fixture()
def vocab(clean_paths):
    return load_vocab(clean_paths["vocab"])


@pytest.fixture()
def clean_model():
    return build_toy_model(seed=0, trojan=False)


@pytest.fixture()
def trojan_model():
    return build_toy_model(seed=0, trojan=True)
