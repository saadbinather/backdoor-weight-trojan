import json
import numpy as np

from trojan_neuron_scan.forensics import compare_checkpoints, deployment_decision, file_sha256, verify_files
from trojan_neuron_scan.safetensors_io import write_safetensors


def test_streaming_hash_and_manifest_status(tmp_path):
    path = tmp_path / "a.bin"
    path.write_bytes(b"abc")
    assert len(file_sha256(path)) == 64
    assert verify_files(tmp_path, {"a.bin": file_sha256(path)})["matched"]


def test_checkpoint_diff_and_serialization_only(tmp_path):
    trusted = tmp_path / "trusted.safetensors"
    changed = tmp_path / "changed.safetensors"
    write_safetensors(trusted, {"w": np.zeros((2, 2), dtype=np.float32)})
    write_safetensors(changed, {"w": np.array([[0, 0], [0, 2]], dtype=np.float32)})
    result = compare_checkpoints(trusted, changed)
    assert result["compatible"] and not result["tensor_equal"]
    assert result["changed_tensors"][0]["coordinates"] == [[1, 1]]


def test_decision_policy_separates_integrity_and_structural_alerts():
    assert deployment_decision(identity="verified", integrity="match", structural_alerts=2, coverage="complete", reference_available=True)["decision"] == "REVIEW"
    assert deployment_decision(identity="verified", integrity="mismatch", structural_alerts=0, coverage="complete", reference_available=True)["decision"] == "BLOCK"
    assert deployment_decision(identity="unknown", integrity="unknown", structural_alerts=0, coverage="partial", reference_available=False)["decision"] == "UNKNOWN"
