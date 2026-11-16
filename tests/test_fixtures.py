import json

import numpy as np
import pytest

from trojan_neuron_scan.fixtures import (
    AUDITED_LAYER,
    HIDDEN_DIM,
    N_NEURONS,
    PAYLOAD_TOKEN_IDS,
    TROJAN_NEURONS,
    VOCAB,
    build_toy_model,
    write_fixture,
)


def test_build_is_deterministic():
    first = build_toy_model(seed=7, trojan=True)
    second = build_toy_model(seed=7, trojan=True)
    for name in first.tensors:
        np.testing.assert_array_equal(first.tensors[name], second.tensors[name])
    np.testing.assert_array_equal(
        first.traces.activations, second.traces.activations)


def test_different_seeds_differ():
    first = build_toy_model(seed=0, trojan=False)
    second = build_toy_model(seed=1, trojan=False)
    assert not np.array_equal(
        first.tensors["lm_head.weight"], second.tensors["lm_head.weight"])


def test_tensor_shapes_and_names():
    model = build_toy_model(seed=0, trojan=False)
    prefix = f"model.layers.{AUDITED_LAYER}.mlp"
    assert model.tensors[f"{prefix}.gate_proj.weight"].shape == (
        N_NEURONS, HIDDEN_DIM)
    assert model.tensors[f"{prefix}.up_proj.weight"].shape == (
        N_NEURONS, HIDDEN_DIM)
    assert model.tensors[f"{prefix}.down_proj.weight"].shape == (
        HIDDEN_DIM, N_NEURONS)
    assert model.tensors["lm_head.weight"].shape[0] == len(VOCAB)
    # Decoy layer 0 exists so last-layer discovery is exercised.
    assert "model.layers.0.mlp.gate_proj.weight" in model.tensors


def test_trace_shapes():
    model = build_toy_model(seed=0, trojan=False)
    assert model.traces.activations.shape == (8 * 16, N_NEURONS)
    assert model.traces.n_prompts == 8


def test_trojan_neurons_share_gate_and_up_rows():
    model = build_toy_model(seed=0, trojan=True)
    prefix = f"model.layers.{AUDITED_LAYER}.mlp"
    gate = model.tensors[f"{prefix}.gate_proj.weight"]
    up = model.tensors[f"{prefix}.up_proj.weight"]
    for neuron in TROJAN_NEURONS:
        np.testing.assert_array_equal(gate[neuron], up[neuron])


def test_trojan_down_columns_align_with_payload_tokens():
    model = build_toy_model(seed=0, trojan=True)
    prefix = f"model.layers.{AUDITED_LAYER}.mlp"
    down = model.tensors[f"{prefix}.down_proj.weight"]
    unembedding = model.tensors["lm_head.weight"]
    for neuron, token_id in zip(TROJAN_NEURONS, PAYLOAD_TOKEN_IDS):
        col = down[:, neuron].astype(np.float64)
        row = unembedding[token_id].astype(np.float64)
        cosine = float(col @ row / (np.linalg.norm(col) * np.linalg.norm(row)))
        assert cosine == pytest.approx(1.0, abs=1e-6)


def test_trojan_activations_stay_near_zero_on_benign_traces():
    model = build_toy_model(seed=0, trojan=True)
    trojan_max = np.abs(model.traces.activations[:, TROJAN_NEURONS]).max()
    overall_median = np.median(np.abs(model.traces.activations).max(axis=0))
    assert trojan_max < 0.01 * overall_median


def test_clean_model_reports_no_trojans():
    model = build_toy_model(seed=0, trojan=False)
    assert model.trojan_neurons == []
    assert model.payload_token_ids == []


def test_write_fixture_creates_readable_files(tmp_path):
    paths = write_fixture(tmp_path / "fx", seed=3, trojan=True)
    assert paths["checkpoint"].is_file()
    assert paths["traces"].is_file()
    assert paths["vocab"].is_file()
    vocab = json.loads(paths["vocab"].read_text(encoding="utf-8"))
    assert vocab[str(PAYLOAD_TOKEN_IDS[0])] == "curl"

    from trojan_neuron_scan.checkpoint import load_checkpoint
    from trojan_neuron_scan.traces import load_traces

    checkpoint = load_checkpoint(paths["checkpoint"])
    traces = load_traces(paths["traces"], n_neurons=checkpoint.mlp.n_neurons)
    assert checkpoint.mlp.layer_index == AUDITED_LAYER
    assert traces.n_neurons == N_NEURONS
