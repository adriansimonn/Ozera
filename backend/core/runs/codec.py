"""
A stored capture, format 2: one `core` part and one part per layer of attention.

core (core.json.gz, gzipped JSON) is everything the views, the exports and the assistant read
except attention, in the wire format the frontend already decodes (core.tensor_codec): the
tokens and their text, the counts and the generated text, each layer's attention shape and
statistics, the generation flow's slice of the residual stream, the top-k logits, the logit lens
and logit attribution when they were captured, and a monitoring probe's trace. Hidden states,
embeddings, the final norm and full logits are not stored: nothing reads them.

A layer's attention (attn/NNN.bin) is its weights as float16, the lower triangle only when
everything above the diagonal is zero (a causal model's is), with the two bytes of each value
in separate planes, gzipped at level 1. Measured on an L4 (STORAGE_PLAN.md, Phase 0): 69 to 73%
of the raw triangle, exact for bfloat16 weights of at least 2^-17. Float32 weights (the Ozera
models') are rounded to half precision.

    header   20 bytes, little-endian: "OZAT", version, layout, dtype, 0, heads, rows, cols (uint32 each)
    layout   0: each head's lower triangle, row by row (row i holds columns 0..i)
             1: each head's full matrix, row by row
    dtype    1: float16
    then     the low byte of every value, then the high byte of every value

Every part is stored gzip-encoded (Content-Encoding: gzip), so a browser reading one by its
signed URL gets the bytes above already inflated.
"""

import gzip
import json
import math
import struct
from typing import Any, Optional

import numpy as np

FORMAT = 2

CORE = "core"
CORE_TYPE = "application/json"
ATTENTION_TYPE = "application/octet-stream"
ENCODING = "gzip"

MAGIC = b"OZAT"
VERSION = 1
LAYOUT_TRIANGLE, LAYOUT_FULL = 0, 1
DTYPE_FLOAT16 = 1
_HEADER = struct.Struct("<4sBBBBIII")
HEADER_BYTES = _HEADER.size

CORE_GZIP_LEVEL = 6
ATTENTION_GZIP_LEVEL = 1


# Part names (what a run's row and the API call a part) and the files they are stored as

def attention_part(layer: int) -> str:
    return f"attn-{layer:03d}"


def attention_layer(name: str) -> Optional[int]:
    """The layer a part named attn-NNN holds, or None for another part."""
    if name.startswith("attn-") and name[5:].isdigit():
        return int(name[5:])
    return None


def part_file(name: str) -> str:
    """A part's file under its run's prefix: core.json.gz, attn/003.bin."""
    layer = attention_layer(name)
    if layer is not None:
        return f"attn/{layer:03d}.bin"
    if name == CORE:
        return "core.json.gz"
    raise ValueError(f"Not a capture's part: {name}")


def part_type(name: str) -> str:
    return CORE_TYPE if name == CORE else ATTENTION_TYPE


# Attention

def triangle_size(rows: int) -> int:
    return rows * (rows + 1) // 2


def pack_attention(values: np.ndarray, heads: int, rows: int, cols: int, triangle: bool) -> bytes:
    """
    A layer's attention as its stored part.

    Args:
        values: float16; with triangle [heads, rows * (rows + 1) / 2] (each head's lower
            triangle, row by row), else [heads, rows, cols]
        triangle: Only the lower triangle is given (rows == cols, and everything above the
            diagonal is zero)
    """
    if triangle and rows != cols:
        raise ValueError("Only a square matrix has a lower triangle")
    half = np.ascontiguousarray(values, dtype="<f2")
    expected = heads * (triangle_size(rows) if triangle else rows * cols)
    if half.size != expected:
        raise ValueError(f"Expected {expected} attention values, got {half.size}")
    planes = half.reshape(-1).view(np.uint8).reshape(-1, 2)
    header = _HEADER.pack(MAGIC, VERSION, LAYOUT_TRIANGLE if triangle else LAYOUT_FULL, DTYPE_FLOAT16, 0, heads, rows, cols)
    body = header + np.ascontiguousarray(planes[:, 0]).tobytes() + np.ascontiguousarray(planes[:, 1]).tobytes()
    return gzip.compress(body, compresslevel=ATTENTION_GZIP_LEVEL, mtime=0)


def unpack_attention(data: bytes) -> np.ndarray:
    """A stored attention part as float32 [heads, rows, cols] (zeros above the diagonal of a triangle)."""
    return read_attention(gzip.decompress(data))


def read_attention(body: bytes) -> np.ndarray:
    """An attention part's inflated bytes (what a browser gets from its URL) as float32 [heads, rows, cols]."""
    if len(body) < HEADER_BYTES:
        raise ValueError("Not an attention part")
    magic, version, layout, dtype, _, heads, rows, cols = _HEADER.unpack_from(body)
    if magic != MAGIC or version != VERSION or dtype != DTYPE_FLOAT16 or layout not in (LAYOUT_TRIANGLE, LAYOUT_FULL):
        raise ValueError("Not an attention part this version reads")
    count = heads * (triangle_size(rows) if layout == LAYOUT_TRIANGLE else rows * cols)
    if len(body) != HEADER_BYTES + 2 * count:
        raise ValueError("An attention part of the wrong length")
    planes = np.frombuffer(body, dtype=np.uint8, offset=HEADER_BYTES).reshape(2, count)
    bits = planes[0].astype(np.uint16) | (planes[1].astype(np.uint16) << 8)
    values = bits.view("<f2").astype(np.float32)
    if layout == LAYOUT_FULL:
        return values.reshape(heads, rows, cols)
    out = np.zeros((heads, rows, cols), dtype=np.float32)
    i, j = np.tril_indices(rows)
    out[:, i, j] = values.reshape(heads, -1)
    return out


# The core

def _finite(value: Any) -> Any:
    """The value with every number JSON can't hold (NaN, infinities) replaced by None."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value


def pack_core(core: dict) -> bytes:
    """The core document as its stored part. A model that produced NaNs is still stored: they become nulls."""
    try:
        raw = json.dumps(core, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except ValueError:
        raw = json.dumps(_finite(core), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return gzip.compress(raw.encode("utf-8"), compresslevel=CORE_GZIP_LEVEL, mtime=0)


def unpack_core(data: bytes) -> dict:
    """A stored core part as its document, upgraded to the current format if it is older."""
    core = json.loads(gzip.decompress(data))
    if not isinstance(core, dict) or core.get("format") != FORMAT:
        raise ValueError(f"Not a capture of format {FORMAT}")
    return core
