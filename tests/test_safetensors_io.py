import json
import struct

import numpy as np
import pytest

from trojan_neuron_scan.safetensors_io import (
    SafetensorsError,
    read_safetensors,
    write_safetensors,
)


def _write_raw(path, header: dict, payload: bytes = b""):
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)


def test_roundtrip_float32(tmp_path):
    path = tmp_path / "m.safetensors"
    tensors = {"a": np.arange(6, dtype=np.float32).reshape(2, 3),
               "b": np.array([1.5], dtype=np.float32)}
    write_safetensors(path, tensors)
    back = read_safetensors(path)
    assert set(back) == {"a", "b"}
    np.testing.assert_array_equal(back["a"], tensors["a"])
    assert back["a"].dtype == np.float32


def test_roundtrip_int_and_bool(tmp_path):
    path = tmp_path / "m.safetensors"
    tensors = {"i": np.array([[1, -2]], dtype=np.int32),
               "u": np.array([7], dtype=np.uint8),
               "b": np.array([True, False])}
    write_safetensors(path, tensors)
    back = read_safetensors(path)
    np.testing.assert_array_equal(back["i"], tensors["i"])
    np.testing.assert_array_equal(back["u"], tensors["u"])
    np.testing.assert_array_equal(back["b"], tensors["b"])


def test_roundtrip_float64(tmp_path):
    path = tmp_path / "m.safetensors"
    tensors = {"w": np.linspace(0, 1, 5, dtype=np.float64)}
    write_safetensors(path, tensors)
    back = read_safetensors(path)
    np.testing.assert_array_equal(back["w"], tensors["w"])
    assert back["w"].dtype == np.float64


def test_float16_read_as_float32(tmp_path):
    path = tmp_path / "m.safetensors"
    arr = np.array([1.0, -2.5], dtype=np.float16)
    _write_raw(path, {"w": {"dtype": "F16", "shape": [2],
                            "data_offsets": [0, 4]}}, arr.tobytes())
    back = read_safetensors(path)
    assert back["w"].dtype == np.float32
    np.testing.assert_allclose(back["w"], [1.0, -2.5])


def test_bf16_read_as_float32(tmp_path):
    path = tmp_path / "m.safetensors"
    # 1.0 and -2.0 as BF16: high 16 bits of the float32 representation.
    bf16 = (np.array([1.0, -2.0], dtype=np.float32).view(np.uint32) >> 16)
    bf16 = bf16.astype(np.uint16)
    _write_raw(path, {"w": {"dtype": "BF16", "shape": [2],
                            "data_offsets": [0, 4]}}, bf16.tobytes())
    back = read_safetensors(path)
    assert back["w"].dtype == np.float32
    np.testing.assert_allclose(back["w"], [1.0, -2.0])


def test_metadata_entry_is_ignored(tmp_path):
    path = tmp_path / "m.safetensors"
    arr = np.array([3.0], dtype=np.float32)
    _write_raw(path, {"__metadata__": {"format": "pt"},
                      "w": {"dtype": "F32", "shape": [1],
                            "data_offsets": [0, 4]}}, arr.tobytes())
    back = read_safetensors(path)
    assert list(back) == ["w"]


def test_empty_file_rejected(tmp_path):
    path = tmp_path / "empty.safetensors"
    path.write_bytes(b"")
    with pytest.raises(SafetensorsError, match="too short"):
        read_safetensors(path)


def test_truncated_header_rejected(tmp_path):
    path = tmp_path / "bad.safetensors"
    path.write_bytes(struct.pack("<Q", 100) + b'{"w": ')
    with pytest.raises(SafetensorsError, match="truncated header"):
        read_safetensors(path)


def test_non_json_header_rejected(tmp_path):
    path = tmp_path / "bad.safetensors"
    raw = b"not json"
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)
    with pytest.raises(SafetensorsError, match="not valid JSON"):
        read_safetensors(path)


def test_oversized_header_rejected(tmp_path):
    path = tmp_path / "bad.safetensors"
    path.write_bytes(struct.pack("<Q", 2 ** 40))
    with pytest.raises(SafetensorsError, match="exceeds"):
        read_safetensors(path)


def test_unknown_dtype_rejected(tmp_path):
    path = tmp_path / "bad.safetensors"
    _write_raw(path, {"w": {"dtype": "F128", "shape": [1],
                            "data_offsets": [0, 16]}})
    with pytest.raises(SafetensorsError, match="unsupported dtype"):
        read_safetensors(path)


def test_offsets_past_eof_rejected(tmp_path):
    path = tmp_path / "bad.safetensors"
    _write_raw(path, {"w": {"dtype": "F32", "shape": [2],
                            "data_offsets": [0, 8]}}, b"\x00" * 4)
    with pytest.raises(SafetensorsError, match="past end of file"):
        read_safetensors(path)


def test_overlapping_offsets_rejected(tmp_path):
    path = tmp_path / "bad.safetensors"
    _write_raw(path, {
        "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        "b": {"dtype": "F32", "shape": [1], "data_offsets": [2, 6]},
    }, b"\x00" * 6)
    with pytest.raises(SafetensorsError, match="share storage"):
        read_safetensors(path)


def test_byte_length_shape_mismatch_rejected(tmp_path):
    path = tmp_path / "bad.safetensors"
    _write_raw(path, {"w": {"dtype": "F32", "shape": [3],
                            "data_offsets": [0, 8]}}, b"\x00" * 8)
    with pytest.raises(SafetensorsError, match="does not match shape"):
        read_safetensors(path)


def test_invalid_shape_rejected(tmp_path):
    path = tmp_path / "bad.safetensors"
    _write_raw(path, {"w": {"dtype": "F32", "shape": [2, -1],
                            "data_offsets": [0, 8]}})
    with pytest.raises(SafetensorsError, match="invalid shape"):
        read_safetensors(path)


def test_write_rejects_unsupported_dtype(tmp_path):
    path = tmp_path / "m.safetensors"
    with pytest.raises(SafetensorsError, match="cannot write"):
        write_safetensors(path, {"w": np.array(["a", "b"])})


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_safetensors(tmp_path / "nope.safetensors")
