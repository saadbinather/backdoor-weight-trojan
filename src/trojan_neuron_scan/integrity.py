"""Trusted checkpoint hashing and conservative weight restoration helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping

import numpy as np

from .safetensors_io import write_safetensors


def tensor_sha256(tensors: Mapping[str, np.ndarray]) -> str:
    """Hash tensor names, dtypes, shapes, and C-order bytes deterministically."""
    digest = hashlib.sha256()
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name])
        digest.update(name.encode("utf-8")); digest.update(b"\0")
        digest.update(str(arr.dtype).encode("ascii")); digest.update(b"\0")
        digest.update(repr(tuple(arr.shape)).encode("ascii")); digest.update(b"\0")
        digest.update(arr.tobytes(order="C"))
    return digest.hexdigest()


def checkpoint_sha256(path: str | Path) -> str:
    """Hash a checkpoint's decoded tensor content, independent of archive order."""
    from .safetensors_io import read_safetensors
    return tensor_sha256(read_safetensors(path))


def verify_checkpoint(path: str | Path, trusted_sha256: str) -> bool:
    """Return whether a checkpoint matches a trusted decoded-tensor hash."""
    return checkpoint_sha256(path) == trusted_sha256


def restore_trusted_weights(
    source_path: str | Path,
    trusted_path: str | Path,
    output_path: str | Path,
) -> str:
    """Write a byte-independent restoration using the trusted tensor archive."""
    from .safetensors_io import read_safetensors
    source = read_safetensors(source_path)
    trusted = read_safetensors(trusted_path)
    if set(source) != set(trusted):
        raise ValueError("source and trusted checkpoints have different tensor names")
    for name in source:
        if source[name].shape != trusted[name].shape:
            raise ValueError(f"tensor shape mismatch for {name!r}")
    write_safetensors(output_path, trusted)
    return tensor_sha256(trusted)
