#!/usr/bin/env python3
"""Writes crates/ferron-tensor/tests/fixtures/mixed.safetensors.

Built with numpy and a hand-assembled header (independently of Ferron), so
the Rust reader is checked against bytes it did not produce. Header keys are
deliberately listed in a different order from the data, names include
non-ASCII text, and the header is space-padded like the reference writer.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1] if len(sys.argv) > 1 else
           "crates/ferron-tensor/tests/fixtures/mixed.safetensors")

def bf16(values):
    bits = np.asarray(values, dtype="<f4").view("<u4") >> 16
    return bits.astype("<u2").tobytes()

tensors = [  # (name, dtype, shape, raw little-endian bytes)
    ("f32.matrix", "F32", [2, 3], np.arange(6, dtype="<f4").reshape(2, 3).tobytes()),
    ("f16", "F16", [6], np.array([1.0, -2.5, 65504.0, 2.0**-24, np.inf, -0.0], dtype="<f2").tobytes()),
    ("bf16", "BF16", [3], bf16([3.140625, -1.0e30, 2.0**-130])),
    ("f64", "F64", [2], np.array([0.1, -1e300], dtype="<f8").tobytes()),
    ("i64", "I64", [3], np.array([-7, 0, 2**40], dtype="<i8").tobytes()),
    ("i32", "I32", [2], np.array([-2**31, 123], dtype="<i4").tobytes()),
    ("u8", "U8", [2], bytes([0, 255])),
    ("i8", "I8", [2], np.array([-128, 127], dtype="i1").tobytes()),
    ("bool", "BOOL", [3], bytes([1, 0, 1])),
    ("f8_e4m3", "F8_E4M3", [5], bytes([0x38, 0x7E, 0x01, 0xC0, 0x7F])),
    ("f8_e5m2", "F8_E5M2", [3], bytes([0x3C, 0x7C, 0xC2])),
    ("scalar", "F32", [], np.array(42.5, dtype="<f4").tobytes()),
    ("empty", "F32", [0, 4], b""),
    ("übung/ñame \"quoted\"", "U16", [2], np.array([1, 65535], dtype="<u2").tobytes()),
]

header, offset = {}, 0
for name, dtype, shape, raw in tensors:
    header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
    offset += len(raw)
# Reverse the key order so the header order differs from the data order.
header = dict(reversed(list(header.items())))
header["__metadata__"] = {"format": "pt", "note": "généré ✓"}

text = json.dumps(header, ensure_ascii=False).encode()
text += b" " * (-(8 + len(text)) % 8)
data = b"".join(raw for _, _, _, raw in tensors)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_bytes(struct.pack("<Q", len(text)) + text + data)
print(f"wrote {out} ({out.stat().st_size} bytes)")
