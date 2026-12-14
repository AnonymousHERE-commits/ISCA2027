"""A tiny ONNX model with YOLO26's end2end interface, written without the onnx package.

input ``images`` float32 [1, 3, H, W] (RGB / 255; square or rectangular) -> output ``output0`` float32
[1, 300, 6]:
the rows of ``base`` plus, in row 3, a score equal to the mean of the red channel.  It lets the
tests run the real ONNX Runtime engine of the board runner (session, threads, decode) without
torch or ultralytics.  The protobuf is encoded by hand (ModelProto, opset 17, IR version 8).
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import List, Sequence

import numpy as np


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _key(field: int, wire: int) -> bytes:
    return _varint((field << 3) | wire)


def _int(field: int, v: int) -> bytes:
    return _key(field, 0) + _varint(int(v))


def _bytes(field: int, b: bytes) -> bytes:
    return _key(field, 2) + _varint(len(b)) + b


def _str(field: int, s: str) -> bytes:
    return _bytes(field, s.encode())


def _tensor(name: str, arr: np.ndarray) -> bytes:
    dt = {np.dtype(np.float32): 1, np.dtype(np.int64): 7}[arr.dtype]
    return b"".join(_int(1, d) for d in arr.shape) + _int(2, dt) + _str(8, name) + _bytes(9, arr.tobytes())


def _value_info(name: str, elem: int, shape: Sequence[int]) -> bytes:
    dims = b"".join(_bytes(1, _int(1, d)) for d in shape)
    tensor_type = _int(1, elem) + _bytes(2, dims)
    return _str(1, name) + _bytes(2, _bytes(1, tensor_type))


def _attr_ints(name: str, values: Sequence[int]) -> bytes:
    return _str(1, name) + b"".join(_int(8, v) for v in values) + _int(20, 7)


def _attr_int(name: str, v: int) -> bytes:
    return _str(1, name) + _int(3, v) + _int(20, 2)


def _node(op: str, inputs: List[str], outputs: List[str], name: str, attrs: Sequence[bytes] = ()) -> bytes:
    return (b"".join(_str(1, i) for i in inputs) + b"".join(_str(2, o) for o in outputs) + _str(3, name)
            + _str(4, op) + b"".join(_bytes(5, a) for a in attrs))


def make_end2end_onnx(path: Path, imgsz, base: np.ndarray) -> Path:
    """``imgsz``: one side (square input) or (height, width)."""
    h, w = (imgsz, imgsz) if isinstance(imgsz, int) else (int(imgsz[0]), int(imgsz[1]))
    base = np.asarray(base, np.float32).reshape(1, 300, 6)
    mask = np.zeros((1, 300, 6), np.float32)
    mask[0, 3, 4] = 1.0
    inits = [_tensor("base", base), _tensor("mask", mask), _tensor("starts", np.array([0], np.int64)),
             _tensor("ends", np.array([1], np.int64)), _tensor("axes", np.array([1], np.int64)),
             _tensor("shape111", np.array([1, 1, 1], np.int64))]
    nodes = [_node("ReduceMean", ["images"], ["m"], "mean", [_attr_ints("axes", [2, 3]), _attr_int("keepdims", 0)]),
             _node("Slice", ["m", "starts", "ends", "axes"], ["r"], "red"),
             _node("Reshape", ["r", "shape111"], ["r3"], "r3"),
             _node("Mul", ["mask", "r3"], ["mr"], "mul"),
             _node("Add", ["base", "mr"], ["output0"], "add")]
    graph = (b"".join(_bytes(1, n) for n in nodes) + _str(2, "tiny_end2end") + b"".join(_bytes(5, t) for t in inits)
             + _bytes(11, _value_info("images", 1, [1, 3, h, w]))
             + _bytes(12, _value_info("output0", 1, [1, 300, 6])))
    model = _int(1, 8) + _str(2, "splicev-hil-test") + _bytes(7, graph) + _bytes(8, _str(1, "") + _int(2, 17))
    path = Path(path)
    path.write_bytes(model)
    return path


__all__ = ["make_end2end_onnx", "struct"]
