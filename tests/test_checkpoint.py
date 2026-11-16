import numpy as np
import pytest

from trojan_neuron_scan.checkpoint import (
    CheckpointError,
    extract_mlp,
    extract_unembedding,
    load_checkpoint,
)
from trojan_neuron_scan.safetensors_io import write_safetensors


def _mlp_tensors(n_layers=2, hidden=8, neurons=6, vocab=10):
    rng = np.random.default_rng(1)
    tensors = {}
    for layer in range(n_layers):
        tensors[f"model.layers.{layer}.mlp.gate_proj.weight"] = rng.normal(
            size=(neurons, hidden)).astype(np.float32)
        tensors[f"model.layers.{layer}.mlp.up_proj.weight"] = rng.normal(
            size=(neurons, hidden)).astype(np.float32)
        tensors[f"model.layers.{layer}.mlp.down_proj.weight"] = rng.normal(
            size=(hidden, neurons)).astype(np.float32)
    tensors["lm_head.weight"] = rng.normal(size=(vocab, hidden)).astype(np.float32)
    return tensors


def test_last_layer_is_selected_by_default():
    mlp = extract_mlp(_mlp_tensors(n_layers=3))
    assert mlp.layer_index == 2
    assert mlp.names["gate_proj"] == "model.layers.2.mlp.gate_proj.weight"


def test_explicit_layer_selection():
    mlp = extract_mlp(_mlp_tensors(n_layers=3), layer=0)
    assert mlp.layer_index == 0


def test_missing_layer_index_rejected():
    with pytest.raises(CheckpointError, match="no complete MLP layer"):
        extract_mlp(_mlp_tensors(n_layers=2), layer=9)


def test_no_mlp_tensors_rejected():
    with pytest.raises(CheckpointError, match="no complete MLP layer"):
        extract_mlp({"lm_head.weight": np.zeros((4, 4), dtype=np.float32)})


def test_incomplete_layer_skipped():
    tensors = _mlp_tensors(n_layers=2)
    del tensors["model.layers.1.mlp.down_proj.weight"]
    mlp = extract_mlp(tensors)
    assert mlp.layer_index == 0


def test_prefixless_layer_names_supported():
    tensors = {
        "layers.0.mlp.gate_proj.weight": np.zeros((4, 3), dtype=np.float32),
        "layers.0.mlp.up_proj.weight": np.zeros((4, 3), dtype=np.float32),
        "layers.0.mlp.down_proj.weight": np.zeros((3, 4), dtype=np.float32),
    }
    mlp = extract_mlp(tensors)
    assert mlp.layer_index == 0
    assert mlp.n_neurons == 4 and mlp.hidden_dim == 3


def test_explicit_tensor_names():
    tensors = {
        "custom_gate": np.zeros((4, 3), dtype=np.float32),
        "custom_up": np.zeros((4, 3), dtype=np.float32),
        "custom_down": np.zeros((3, 4), dtype=np.float32),
    }
    mlp = extract_mlp(tensors, names={"gate_proj": "custom_gate",
                                      "up_proj": "custom_up",
                                      "down_proj": "custom_down"})
    assert mlp.n_neurons == 4


def test_explicit_names_missing_role_rejected():
    with pytest.raises(CheckpointError, match="missing tensor names"):
        extract_mlp({}, names={"gate_proj": "g"})


def test_explicit_names_missing_tensor_rejected():
    with pytest.raises(CheckpointError, match="not found in checkpoint"):
        extract_mlp({}, names={"gate_proj": "g", "up_proj": "u",
                               "down_proj": "d"})


def test_gate_up_shape_mismatch_rejected():
    tensors = _mlp_tensors()
    tensors["model.layers.1.mlp.up_proj.weight"] = np.zeros(
        (5, 8), dtype=np.float32)
    with pytest.raises(CheckpointError, match="shape"):
        extract_mlp(tensors)


def test_down_shape_mismatch_rejected():
    tensors = _mlp_tensors()
    tensors["model.layers.1.mlp.down_proj.weight"] = np.zeros(
        (8, 5), dtype=np.float32)
    with pytest.raises(CheckpointError, match="does not match"):
        extract_mlp(tensors)


def test_non_finite_weights_rejected():
    tensors = _mlp_tensors()
    tensors["model.layers.1.mlp.gate_proj.weight"][0, 0] = np.nan
    with pytest.raises(CheckpointError, match="NaN"):
        extract_mlp(tensors)


def test_non_matrix_rejected():
    tensors = _mlp_tensors()
    tensors["model.layers.1.mlp.gate_proj.weight"] = np.zeros(
        (6, 8, 2), dtype=np.float32)
    with pytest.raises(CheckpointError, match="2-D"):
        extract_mlp(tensors)


def test_unembedding_prefers_lm_head():
    tensors = _mlp_tensors()
    tensors["model.embed_tokens.weight"] = np.zeros((10, 8), dtype=np.float32)
    matrix, name = extract_unembedding(tensors, 8)
    assert name == "lm_head.weight"


def test_unembedding_falls_back_to_tied_embeddings():
    tensors = _mlp_tensors()
    del tensors["lm_head.weight"]
    tensors["model.embed_tokens.weight"] = np.zeros((10, 8), dtype=np.float32)
    matrix, name = extract_unembedding(tensors, 8)
    assert name == "model.embed_tokens.weight"


def test_unembedding_missing_rejected():
    with pytest.raises(CheckpointError, match="no unembedding"):
        extract_unembedding(_mlp_tensors(), 8,
                            name="definitely_absent.weight")


def test_unembedding_hidden_dim_mismatch_rejected():
    tensors = _mlp_tensors()
    tensors["lm_head.weight"] = np.zeros((10, 7), dtype=np.float32)
    with pytest.raises(CheckpointError, match="hidden dim"):
        extract_unembedding(tensors, 8)


def test_load_checkpoint_from_file(tmp_path):
    path = tmp_path / "model.safetensors"
    write_safetensors(path, _mlp_tensors(n_layers=2))
    checkpoint = load_checkpoint(path)
    assert checkpoint.mlp.layer_index == 1
    assert checkpoint.vocab_size == 10
    assert checkpoint.unembedding_name == "lm_head.weight"


def test_load_checkpoint_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="not found"):
        load_checkpoint(tmp_path / "missing.safetensors")


def test_load_checkpoint_malformed_file(tmp_path):
    path = tmp_path / "bad.safetensors"
    path.write_bytes(b"not a safetensors file at all........")
    with pytest.raises(CheckpointError):
        load_checkpoint(path)
