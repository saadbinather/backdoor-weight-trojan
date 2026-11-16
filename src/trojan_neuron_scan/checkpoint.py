"""Locate the last MLP layer and the unembedding matrix in a checkpoint.

The Lazare attack edits dormant neurons in the model's *final* feed-forward
block, because that is where edits have the most direct effect on the
next-token logits. This module finds that layer in a safetensors checkpoint
using Hugging Face-style tensor names, and extracts the three projection
matrices (gate, up, down) plus the unembedding (lm_head) matrix.

Supported layouts:
  model.layers.<i>.mlp.{gate,up,down}_proj.weight   (Llama/Qwen/Gemma style)
  layers.<i>.mlp.{gate,up,down}_proj.weight         (same, without prefix)
  model.layers.<i>.mlp.{gate,up,down}_proj         (no .weight suffix)

The unembedding is ``lm_head.weight`` when present, else the tied input
embedding ``model.embed_tokens.weight`` / ``embed_tokens.weight``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from .safetensors_io import SafetensorsError, read_safetensors

_LAYER_RE = re.compile(
    r"^(?:model\.)?layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)(?:\.weight)?$"
)

_EMBED_NAMES = ("lm_head.weight", "lm_head", "model.embed_tokens.weight",
                "embed_tokens.weight")


class CheckpointError(ValueError):
    """Raised when a checkpoint lacks the tensors an audit needs."""


@dataclass(frozen=True)
class MLPWeights:
    """The three projections of one gated MLP layer."""

    gate: np.ndarray  # (N, D): gate rows, one per neuron.
    up: np.ndarray  # (N, D): up rows, one per neuron.
    down: np.ndarray  # (D, N): down columns, one per neuron.
    layer_index: int
    names: dict[str, str]  # role -> tensor name in the checkpoint.

    @property
    def n_neurons(self) -> int:
        return self.gate.shape[0]

    @property
    def hidden_dim(self) -> int:
        return self.gate.shape[1]


@dataclass(frozen=True)
class Checkpoint:
    """Everything an audit needs from a checkpoint file."""

    mlp: MLPWeights
    unembedding: np.ndarray  # (V, D)
    unembedding_name: str
    path: str

    @property
    def vocab_size(self) -> int:
        return self.unembedding.shape[0]


def _discover_layers(tensors: Mapping[str, np.ndarray]) -> dict[int, dict[str, str]]:
    """Map layer index -> {role: tensor name} for complete MLP layers."""
    found: dict[int, dict[str, str]] = {}
    for name in tensors:
        match = _LAYER_RE.match(name)
        if not match:
            continue
        layer = int(match.group(1))
        role = match.group(2)
        found.setdefault(layer, {})[role] = name
    return {layer: roles for layer, roles in found.items()
            if {"gate_proj", "up_proj", "down_proj"} <= roles.keys()}


def _as_float_matrix(tensor: np.ndarray, name: str) -> np.ndarray:
    if tensor.ndim != 2:
        raise CheckpointError(
            f"tensor {name!r} has {tensor.ndim} dimensions, expected a 2-D matrix"
        )
    if not np.issubdtype(tensor.dtype, np.floating):
        raise CheckpointError(
            f"tensor {name!r} has dtype {tensor.dtype}, expected a float dtype"
        )
    return np.asarray(tensor, dtype=np.float32)


def extract_mlp(
    tensors: Mapping[str, np.ndarray],
    layer: int | None = None,
    names: Mapping[str, str] | None = None,
) -> MLPWeights:
    """Extract one MLP layer's projections from loaded tensors.

    With ``names`` given, the caller names the gate/up/down tensors
    explicitly (keys: ``gate_proj``, ``up_proj``, ``down_proj``). Otherwise
    the last complete MLP layer is used, or the requested ``layer``.
    """
    if names is not None:
        missing = {"gate_proj", "up_proj", "down_proj"} - set(names)
        if missing:
            raise CheckpointError(f"missing tensor names for roles: {sorted(missing)}")
        chosen = dict(names)
        layer_index = layer if layer is not None else -1
        for role, tensor_name in chosen.items():
            if tensor_name not in tensors:
                raise CheckpointError(
                    f"tensor {tensor_name!r} for role {role!r} not found in checkpoint"
                )
    else:
        layers = _discover_layers(tensors)
        if not layers:
            raise CheckpointError(
                "no complete MLP layer found: expected tensors named like "
                "model.layers.<i>.mlp.{gate,up,down}_proj.weight"
            )
        if layer is None:
            layer_index = max(layers)
        elif layer in layers:
            layer_index = layer
        else:
            raise CheckpointError(
                f"layer {layer} has no complete MLP layer; "
                f"complete layers are: {sorted(layers)}"
            )
        chosen = layers[layer_index]

    gate = _as_float_matrix(tensors[chosen["gate_proj"]], chosen["gate_proj"])
    up = _as_float_matrix(tensors[chosen["up_proj"]], chosen["up_proj"])
    down = _as_float_matrix(tensors[chosen["down_proj"]], chosen["down_proj"])
    if gate.shape != up.shape:
        raise CheckpointError(
            f"gate {chosen['gate_proj']!r} shape {gate.shape} != up "
            f"{chosen['up_proj']!r} shape {up.shape}"
        )
    n_neurons, hidden = gate.shape
    if down.shape != (hidden, n_neurons):
        raise CheckpointError(
            f"down {chosen['down_proj']!r} shape {down.shape} does not match "
            f"gate shape {gate.shape}: expected ({hidden}, {n_neurons})"
        )
    if not (np.isfinite(gate).all() and np.isfinite(up).all()
            and np.isfinite(down).all()):
        raise CheckpointError("MLP weights contain NaN or infinite values")
    return MLPWeights(gate=gate, up=up, down=down, layer_index=layer_index,
                      names=dict(chosen))


def extract_unembedding(
    tensors: Mapping[str, np.ndarray],
    hidden_dim: int,
    name: str | None = None,
) -> tuple[np.ndarray, str]:
    """Find the unembedding matrix: lm_head, else the tied input embedding."""
    candidates = [name] if name is not None else list(_EMBED_NAMES)
    for candidate in candidates:
        if candidate in tensors:
            matrix = _as_float_matrix(tensors[candidate], candidate)
            if matrix.shape[1] != hidden_dim:
                raise CheckpointError(
                    f"unembedding {candidate!r} has hidden dim {matrix.shape[1]}, "
                    f"expected {hidden_dim} to match the MLP layer"
                )
            if not np.isfinite(matrix).all():
                raise CheckpointError(
                    f"unembedding {candidate!r} contains NaN or infinite values"
                )
            return matrix, candidate
    raise CheckpointError(
        "no unembedding matrix found: expected one of "
        + ", ".join(_EMBED_NAMES)
    )


def load_checkpoint(
    path: str | Path,
    layer: int | None = None,
    names: Mapping[str, str] | None = None,
    unembedding_name: str | None = None,
) -> Checkpoint:
    """Load a checkpoint file and extract the last MLP layer + unembedding."""
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"checkpoint file not found: {path}")
    try:
        tensors = read_safetensors(path)
    except SafetensorsError as exc:
        raise CheckpointError(str(exc)) from exc
    mlp = extract_mlp(tensors, layer=layer, names=names)
    unembedding, unembedding_name = extract_unembedding(
        tensors, mlp.hidden_dim, name=unembedding_name
    )
    return Checkpoint(mlp=mlp, unembedding=unembedding,
                      unembedding_name=unembedding_name, path=str(path))
