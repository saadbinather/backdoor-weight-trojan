"""Minimal safetensors reader/writer built on numpy only.

The safetensors format is: an 8-byte little-endian header length, a JSON
header mapping tensor names to {dtype, shape, data_offsets}, then the raw
tensor bytes. This module implements just enough of it to read real
checkpoints and to write fixture checkpoints, with no dependency on the
``safetensors`` package or on torch.

Only dense, contiguous tensors are supported. Shared/overlapping offsets
are rejected on read: a checkpoint that aliases storage between two names
is not something an audit tool should silently accept.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import BinaryIO, Mapping

import numpy as np

# safetensors dtype name -> (numpy dtype, itemsize). BF16 has no numpy
# equivalent; it is decoded to float32 via a uint16 bit-shift.
_DTYPES = {
    "F64": (np.float64, 8),
    "F32": (np.float32, 4),
    "F16": (np.float16, 2),
    "BF16": (np.uint16, 2),
    "I64": (np.int64, 8),
    "I32": (np.int32, 4),
    "I16": (np.int16, 2),
    "I8": (np.int8, 1),
    "U8": (np.uint8, 1),
    "BOOL": (np.bool_, 1),
}

# dtypes the writer accepts, mapped to safetensors dtype names.
_WRITE_DTYPES = {
    np.dtype("float64"): "F64",
    np.dtype("float32"): "F32",
    np.dtype("float16"): "F16",
    np.dtype("int64"): "I64",
    np.dtype("int32"): "I32",
    np.dtype("int16"): "I16",
    np.dtype("int8"): "I8",
    np.dtype("uint8"): "U8",
    np.dtype("bool"): "BOOL",
}

_MAX_HEADER_BYTES = 64 * 1024 * 1024  # 64 MiB: far above any real header.


class SafetensorsError(ValueError):
    """Raised when a file is not a well-formed safetensors archive."""


def _decode(dtype_name: str, raw: bytes, shape: list[int]) -> np.ndarray:
    np_dtype, itemsize = _DTYPES[dtype_name]
    count = 1
    for dim in shape:
        count *= dim
    if len(raw) != count * itemsize:
        raise SafetensorsError(
            f"tensor byte length {len(raw)} does not match shape {shape} "
            f"for dtype {dtype_name}"
        )
    arr = np.frombuffer(raw, dtype=np_dtype).reshape(shape)
    if dtype_name == "BF16":
        # BF16 is the high 16 bits of a float32: shift into place and view.
        as_u32 = arr.astype(np.uint32) << 16
        return as_u32.view(np.float32).copy()
    if dtype_name == "F16":
        return arr.astype(np.float32)
    return arr.copy()


def read_safetensors(path: str | Path) -> dict[str, np.ndarray]:
    """Read a .safetensors file into a name -> array mapping.

    Float16 and bfloat16 tensors are returned as float32. The ``__metadata__``
    header entry, when present, is ignored.
    """
    path = Path(path)
    with path.open("rb") as fh:
        return read_safetensors_file(fh, name=str(path))


def read_safetensors_file(fh: BinaryIO, name: str = "<file>") -> dict[str, np.ndarray]:
    prefix = fh.read(8)
    if len(prefix) != 8:
        raise SafetensorsError(f"{name}: file too short for a safetensors header")
    (header_len,) = struct.unpack("<Q", prefix)
    if header_len > _MAX_HEADER_BYTES:
        raise SafetensorsError(
            f"{name}: header length {header_len} exceeds the "
            f"{_MAX_HEADER_BYTES}-byte limit"
        )
    header_raw = fh.read(header_len)
    if len(header_raw) != header_len:
        raise SafetensorsError(f"{name}: truncated header")
    try:
        header = json.loads(header_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SafetensorsError(f"{name}: header is not valid JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise SafetensorsError(f"{name}: header is not a JSON object")

    fh.seek(0, 2)
    file_size = fh.tell()
    data_start = 8 + header_len
    data_len = file_size - data_start
    if data_len < 0:
        raise SafetensorsError(f"{name}: header extends past end of file")

    tensors: dict[str, np.ndarray] = {}
    seen_ranges: list[tuple[int, int, str]] = []
    for tensor_name, spec in header.items():
        if tensor_name == "__metadata__":
            continue
        if not isinstance(spec, dict):
            raise SafetensorsError(f"{name}: entry {tensor_name!r} is not an object")
        dtype_name = spec.get("dtype")
        shape = spec.get("shape")
        offsets = spec.get("data_offsets")
        if dtype_name not in _DTYPES:
            raise SafetensorsError(
                f"{name}: tensor {tensor_name!r} has unsupported dtype {dtype_name!r}"
            )
        if not isinstance(shape, list) or not all(
            isinstance(d, int) and d >= 0 for d in shape
        ):
            raise SafetensorsError(
                f"{name}: tensor {tensor_name!r} has an invalid shape {shape!r}"
            )
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(o, int) and o >= 0 for o in offsets)
            or offsets[1] < offsets[0]
        ):
            raise SafetensorsError(
                f"{name}: tensor {tensor_name!r} has invalid data_offsets {offsets!r}"
            )
        start, end = offsets
        if end > data_len:
            raise SafetensorsError(
                f"{name}: tensor {tensor_name!r} extends past end of file"
            )
        for other_start, other_end, other_name in seen_ranges:
            if start < other_end and other_start < end:
                raise SafetensorsError(
                    f"{name}: tensors {tensor_name!r} and {other_name!r} "
                    "share storage offsets"
                )
        seen_ranges.append((start, end, tensor_name))
        fh.seek(data_start + start)
        raw = fh.read(end - start)
        if len(raw) != end - start:
            raise SafetensorsError(f"{name}: truncated data for tensor {tensor_name!r}")
        tensors[tensor_name] = _decode(dtype_name, raw, shape)
    return tensors


def write_safetensors(
    path: str | Path, tensors: Mapping[str, np.ndarray]
) -> None:
    """Write a name -> array mapping as a .safetensors file.

    Arrays are stored in their own dtype when it is one of the supported
    dtypes; anything else is rejected rather than silently converted.
    """
    header: dict[str, dict] = {}
    offset = 0
    chunks: list[bytes] = []
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name])
        dtype = arr.dtype
        if dtype not in _WRITE_DTYPES:
            raise SafetensorsError(
                f"cannot write tensor {name!r} with dtype {dtype}; "
                "convert it to a supported dtype first"
            )
        raw = arr.tobytes(order="C")
        header[name] = {
            "dtype": _WRITE_DTYPES[dtype],
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_raw = json.dumps(header, sort_keys=True).encode("utf-8")
    with Path(path).open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_raw)))
        fh.write(header_raw)
        for chunk in chunks:
            fh.write(chunk)
