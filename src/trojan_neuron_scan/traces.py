"""Benign-prompt activation traces for the audited MLP layer.

Dormancy is a behavioral claim: a neuron is dormant if it (almost) never
fires on benign inputs. The audit therefore needs activation traces
recorded from benign prompts — the SwiGLU product ``silu(gate) * up`` for
the audited layer, one row per observed token position, one column per
neuron. See ``scripts/record_traces.py`` for a recorder that produces
this format from a Hugging Face model.

Accepted trace inputs:
  * an ``.npz`` file with an ``activations`` array of shape (n_obs, N),
    optionally with ``prompt_ids`` (one prompt index per observation);
  * a single ``.npy`` file with a 2-D array of shape (n_obs, N);
  * a directory of ``.npy`` files, one per prompt, each 2-D (positions, N);
    the files are concatenated in sorted filename order.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


class TraceError(ValueError):
    """Raised when trace input is missing, malformed, or inconsistent."""


@dataclass(frozen=True)
class Traces:
    activations: np.ndarray  # (n_obs, N), float32.
    prompt_ids: np.ndarray  # (n_obs,) int, prompt index per observation.

    @property
    def n_observations(self) -> int:
        return self.activations.shape[0]

    @property
    def n_neurons(self) -> int:
        return self.activations.shape[1]

    @property
    def n_prompts(self) -> int:
        return int(self.prompt_ids.max()) + 1 if len(self.prompt_ids) else 0


def _check_activations(arr: np.ndarray, source: str) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise TraceError(
            f"{source}: activations must be 2-D (observations, neurons), "
            f"got shape {arr.shape}"
        )
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise TraceError(f"{source}: activations array is empty: shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.number):
        raise TraceError(f"{source}: activations have non-numeric dtype {arr.dtype}")
    arr = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise TraceError(f"{source}: activations contain NaN or infinite values")
    return arr


def _check_prompt_ids(ids: np.ndarray, n_obs: int, source: str) -> np.ndarray:
    ids = np.asarray(ids)
    if ids.shape != (n_obs,):
        raise TraceError(
            f"{source}: prompt_ids shape {ids.shape} does not match "
            f"{n_obs} observations"
        )
    if not np.issubdtype(ids.dtype, np.integer):
        raise TraceError(f"{source}: prompt_ids must be integers, got {ids.dtype}")
    if (ids < 0).any():
        raise TraceError(f"{source}: prompt_ids must be non-negative")
    return ids.astype(np.int64)


def _load_npz(path: Path) -> Traces:
    try:
        with np.load(path, allow_pickle=False) as data:
            if "activations" not in data:
                raise TraceError(
                    f"{path}: .npz file has no 'activations' array "
                    f"(found: {sorted(data.files)})"
                )
            activations = _check_activations(data["activations"], str(path))
            if "prompt_ids" in data:
                prompt_ids = _check_prompt_ids(
                    data["prompt_ids"], activations.shape[0], str(path)
                )
            else:
                prompt_ids = np.zeros(activations.shape[0], dtype=np.int64)
    except TraceError:
        raise
    except Exception as exc:
        raise TraceError(f"{path}: cannot read .npz file: {exc}") from exc
    return Traces(activations=activations, prompt_ids=prompt_ids)


def _load_npy(path: Path) -> Traces:
    try:
        activations = _check_activations(np.load(path, allow_pickle=False), str(path))
    except TraceError:
        raise
    except Exception as exc:
        raise TraceError(f"{path}: cannot read .npy file: {exc}") from exc
    return Traces(
        activations=activations,
        prompt_ids=np.zeros(activations.shape[0], dtype=np.int64),
    )


def _load_directory(path: Path) -> Traces:
    files = sorted(p for p in path.iterdir() if p.suffix == ".npy" and p.is_file())
    if not files:
        raise TraceError(f"{path}: directory contains no .npy trace files")
    chunks: list[np.ndarray] = []
    prompt_ids: list[np.ndarray] = []
    width: int | None = None
    for index, npy_file in enumerate(files):
        try:
            arr = _check_activations(
                np.load(npy_file, allow_pickle=False), str(npy_file)
            )
        except TraceError:
            raise
        except Exception as exc:
            raise TraceError(f"{npy_file}: cannot read .npy file: {exc}") from exc
        if width is None:
            width = arr.shape[1]
        elif arr.shape[1] != width:
            raise TraceError(
                f"{npy_file}: {arr.shape[1]} neurons, expected {width} "
                "to match the other trace files"
            )
        chunks.append(arr)
        prompt_ids.append(np.full(arr.shape[0], index, dtype=np.int64))
    return Traces(
        activations=np.concatenate(chunks, axis=0),
        prompt_ids=np.concatenate(prompt_ids),
    )


def load_traces(path: str | Path, n_neurons: int | None = None) -> Traces:
    """Load traces from an .npz file, a .npy file, or a directory of .npy files.

    When ``n_neurons`` is given, the trace width must match the checkpoint's
    neuron count; a mismatch means the traces came from a different layer.
    """
    path = Path(path)
    if not path.exists():
        raise TraceError(f"trace input not found: {path}")
    if path.is_dir():
        traces = _load_directory(path)
    elif path.suffix == ".npz":
        traces = _load_npz(path)
    elif path.suffix == ".npy":
        traces = _load_npy(path)
    else:
        raise TraceError(
            f"{path}: unsupported trace input; expected an .npz file, "
            "an .npy file, or a directory of .npy files"
        )
    if n_neurons is not None and traces.n_neurons != n_neurons:
        raise TraceError(
            f"{path}: traces have {traces.n_neurons} neurons but the checkpoint "
            f"layer has {n_neurons}; the traces probably came from another layer"
        )
    return traces


def save_traces(path: str | Path, traces: Traces) -> None:
    """Write traces in the .npz format ``load_traces`` accepts."""
    np.savez(
        path,
        activations=np.asarray(traces.activations, dtype=np.float32),
        prompt_ids=np.asarray(traces.prompt_ids, dtype=np.int64),
    )
