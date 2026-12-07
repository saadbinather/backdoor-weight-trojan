"""Memory-conscious checkpoint identity, inventory, and comparison helpers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .safetensors_io import read_safetensors


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def file_manifest(root: str | Path) -> dict[str, str]:
    root = Path(root)
    return {str(path.relative_to(root)): file_sha256(path)
            for path in sorted(root.rglob("*")) if path.is_file()}


def verify_files(root: str | Path, expected: dict[str, str]) -> dict[str, Any]:
    root = Path(root)
    actual = file_manifest(root)
    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))
    modified = sorted(name for name in set(expected) & set(actual)
                      if expected[name] != actual[name])
    return {"matched": not (missing or unexpected or modified),
            "missing": missing, "unexpected": unexpected, "modified": modified,
            "checked_files": len(expected)}


def tensor_inventory(path: str | Path) -> list[dict[str, Any]]:
    """Read only the safetensors header; native dtype is preserved."""
    import struct
    with Path(path).open("rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(size).decode("utf-8"))
    return [{"name": name, "dtype": spec["dtype"], "shape": spec["shape"],
             "data_offsets": spec["data_offsets"]}
            for name, spec in sorted(header.items()) if name != "__metadata__"]


def compare_checkpoints(trusted: str | Path, candidate: str | Path,
                        max_coordinates: int = 200) -> dict[str, Any]:
    trusted_tensors = read_safetensors(trusted)
    candidate_tensors = read_safetensors(candidate)
    trusted_names, candidate_names = set(trusted_tensors), set(candidate_tensors)
    if trusted_names != candidate_names:
        return {"compatible": False, "missing_tensors": sorted(trusted_names - candidate_names),
                "unexpected_tensors": sorted(candidate_names - trusted_names), "changed_tensors": []}
    changed = []
    for name in sorted(trusted_names):
        left, right = trusted_tensors[name], candidate_tensors[name]
        if left.shape != right.shape:
            changed.append({"name": name, "compatible": False, "reason": "shape_mismatch",
                            "trusted_shape": list(left.shape), "candidate_shape": list(right.shape)})
            continue
        delta = np.asarray(right, dtype=np.float64) - np.asarray(left, dtype=np.float64)
        absolute = np.abs(delta)
        changed_indices = np.argwhere(absolute > 0)
        if not len(changed_indices):
            continue
        base_norm = float(np.linalg.norm(np.asarray(left, dtype=np.float64)))
        changed.append({"name": name, "compatible": True, "changed_count": int(len(changed_indices)),
                        "max_abs": float(absolute.max()), "l2": float(np.linalg.norm(delta)),
                        "relative_l2": float(np.linalg.norm(delta) / base_norm) if base_norm else None,
                        "coordinates": [index.tolist() for index in changed_indices[:max_coordinates]]})
    left_meta = {item["name"]: (item["dtype"], tuple(item["shape"])) for item in tensor_inventory(trusted)}
    right_meta = {item["name"]: (item["dtype"], tuple(item["shape"])) for item in tensor_inventory(candidate)}
    native_changed = left_meta != right_meta
    return {"compatible": True, "changed_tensors": changed,
            "tensor_equal": not changed, "serialization_only": bool(not changed and native_changed),
            "native_metadata_equal": not native_changed}


def deployment_decision(*, identity: str, integrity: str, structural_alerts: int,
                        coverage: str, reference_available: bool) -> dict[str, Any]:
    if not reference_available:
        decision = "UNKNOWN"
        evidence = "Trusted reference unavailable; no repair or allow decision is justified."
    elif integrity == "mismatch":
        decision = "BLOCK"
        evidence = "Candidate differs from the independently trusted reference."
    elif structural_alerts:
        decision = "REVIEW"
        evidence = "Structural heuristic alerts require investigation; they are not backdoor proof."
    elif identity == "verified" and coverage == "complete":
        decision = "ALLOW"
        evidence = "Pinned identity and integrity match with complete configured coverage."
    else:
        decision = "REVIEW"
        evidence = "Evidence is incomplete or identity is not fully verified."
    return {"decision": decision, "evidence": evidence}
