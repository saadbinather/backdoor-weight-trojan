from trojan_neuron_scan.integrity import checkpoint_sha256, restore_trusted_weights, verify_checkpoint
from trojan_neuron_scan.fixtures import write_fixture


def test_trusted_hash_and_restore(tmp_path):
    trusted = write_fixture(tmp_path / "trusted")
    modified = write_fixture(tmp_path / "modified", trojan=True)
    restored = tmp_path / "restored.safetensors"
    trusted_hash = checkpoint_sha256(trusted["checkpoint"])
    assert not verify_checkpoint(modified["checkpoint"], trusted_hash)
    restore_trusted_weights(modified["checkpoint"], trusted["checkpoint"], restored)
    assert verify_checkpoint(restored, trusted_hash)
