"""
The TransformerConfig of an Ozera model stored as safetensors.

Inference workers build the model from this config, and the backend reports a model's specs
from it without loading the model, so both read checkpoints through these functions.
"""

import json
import struct
from typing import Mapping, Optional, Sequence

from core.transformer.config import TransformerConfig

# Safetensors files start with the header's size (little-endian uint64), then the header
HEADER_SIZE_BYTES = 8
# nano's and mini's headers take 9 and 12 KB
MAX_HEADER_BYTES = 1024 * 1024

# The largest sizes a model may have (training makes at most 8 layers, 8 heads and 1,024 positions; the tokenizer has
# 50,257 tokens, which a file may pad to a round number)
MAX_SIZES = {"vocab_size": 51_200, "d_model": 8192, "num_layers": 64, "num_heads": 64, "d_ff": 65_536, "max_seq_len": 4096}
# Values a pass over a model's whole context window may compute: 2 GB as float32 (mini's, at 1,024 positions: 0.6 GB)
MAX_PASS_VALUES = 2**29
# Values a model's layers may compute for one token of a text of this many: the longest that Attribution reads and that any
# lab does (core/attribution/budget.py, core/probes/budget.py). mini computes 28,000 and 86,000
VALUES_PER_TOKEN = {128: 45_000, 1024: 140_000}
# More take this many parameters each, by which the labs estimate how long a run takes (nano has 290 for each, mini 600)
PARAMETERS_PER_VALUE = 128

# Used when neither the metadata nor the tensor shapes give a value (nano-like)
DEFAULT_VOCAB_SIZE = 50257
DEFAULT_D_MODEL = 192
DEFAULT_NUM_LAYERS = 6
DEFAULT_NUM_HEADS = 6
DEFAULT_MAX_SEQ_LEN = 256


class InvalidCheckpointError(ValueError):
    """A file isn't a safetensors checkpoint an Ozera model can be built from."""


def safetensors_header_end(data: bytes) -> Optional[int]:
    """Offset where the header of a safetensors file starting with data ends (None if unknown yet)."""
    if len(data) < HEADER_SIZE_BYTES:
        return None
    return HEADER_SIZE_BYTES + struct.unpack("<Q", data[:HEADER_SIZE_BYTES])[0]


def _are_sizes(values, most: int) -> bool:
    """Whether a value from a header is a list of whole numbers from 0 to below most."""
    return isinstance(values, list) and all(type(value) is int and 0 <= value < most for value in values)


def read_safetensors_header(data: bytes, file_bytes: int) -> tuple[dict[str, str], dict[str, list[int]]]:
    """
    Metadata and tensor shapes from a safetensors file.

    Args:
        data: The file, or at least its start up to the end of the header
        file_bytes: The file's size

    Raises:
        InvalidCheckpointError: data doesn't start with a complete, valid header, or the file
            isn't as long as its header says (the library reads neither)
    """
    end = safetensors_header_end(data)
    if end is None or end - HEADER_SIZE_BYTES > MAX_HEADER_BYTES or end > len(data):
        raise InvalidCheckpointError("invalid safetensors header size")

    try:
        header = json.loads(data[HEADER_SIZE_BYTES:end].decode("utf-8"))
    except (ValueError, RecursionError):
        # Not UTF-8, not JSON, or JSON that Python won't read
        raise InvalidCheckpointError("unreadable safetensors header")
    if not isinstance(header, dict):
        raise InvalidCheckpointError("unreadable safetensors header")

    metadata = header.pop("__metadata__", None) or {}
    if not isinstance(metadata, dict) or not all(isinstance(value, str) for value in metadata.values()):
        raise InvalidCheckpointError("unreadable safetensors metadata")
    shapes, last = {}, 0
    for key, info in header.items():
        info = info if isinstance(info, dict) else {}
        shape, offsets = info.get("shape"), info.get("data_offsets")
        if not _are_sizes(shape, 2**31) or len(shape) > 8:
            raise InvalidCheckpointError("a tensor's shape isn't a list of sizes")
        if not _are_sizes(offsets, 2**63) or len(offsets) != 2:
            raise InvalidCheckpointError("a tensor's place in the file isn't given")
        shapes[key], last = shape, max(last, offsets[1])
    if end + last != file_bytes:
        raise InvalidCheckpointError("the file is cut short, or longer than the tensors in it")
    return metadata, shapes


def _metadata_int(metadata: Mapping[str, str], *keys: str) -> Optional[int]:
    for key in keys:
        try:
            return int(metadata[key])
        except (KeyError, TypeError, ValueError):
            continue
    return None


def _num_layers_from_keys(keys) -> Optional[int]:
    """Number of layers: Ozera's blocks.N, else the largest layer-like index in any key."""
    # (a number of more than nine digits isn't a layer's)
    indices = {int(n) for n in (key.split(".")[1] for key in keys if key.startswith("blocks.")) if n.isdecimal() and len(n) < 10}
    if not indices:
        for key in keys:
            for part in key.split("."):
                if part.isdecimal() and len(part) < 10:
                    indices.add(int(part))
                elif part.startswith("layer"):
                    try:
                        indices.add(int(part.replace("layer", "").replace("_", "")))
                    except ValueError:
                        pass
    return max(indices) + 1 if indices else None


def config_from_checkpoint(
    metadata: Mapping[str, str],
    shapes: Mapping[str, Sequence[int]],
    file_bytes: int,
) -> TransformerConfig:
    """
    The config to build a checkpoint's model with.

    Dimensions the tensor shapes determine are read from them (the weights only load into a
    model of those shapes), then from the metadata training writes (see training_logic.py),
    then defaults. The number of heads isn't in any shape, so it comes from the metadata.

    Args:
        metadata: The safetensors metadata
        shapes: Tensor shapes by name
        file_bytes: The file's size, which bounds the model's

    Raises:
        InvalidCheckpointError: the values don't make a valid config, or make too large a model
    """
    def shape(key: str) -> Optional[Sequence[int]]:
        return shapes.get(key)

    # Token embedding [vocab_size, d_model]: Ozera's names (the output projection shares its
    # weights, and safetensors keeps one name for them), else other models' names (the first
    # by name: a file's header lists its tensors in another order than the library)
    embedding = shape("token_embedding.weight") or shape("lm_head.weight")
    if embedding is None:
        embedding = next(
            (
                s for key, s in sorted(shapes.items())
                if len(s) == 2 and (("embed" in key.lower() and "token" in key.lower()) or "wte" in key.lower())
            ),
            None,
        )
    shape_vocab, shape_d_model = embedding if embedding is not None and len(embedding) == 2 else (None, None)

    pos_embedding = shape("pos_embedding.weight")
    shape_max_seq_len = pos_embedding[0] if pos_embedding is not None and len(pos_embedding) == 2 else None

    fc1 = shape("blocks.0.feed_forward.fc1.weight")
    shape_d_ff = fc1[0] if fc1 is not None and len(fc1) == 2 else None

    d_model = shape_d_model or _metadata_int(metadata, "d_model", "hidden_dim") or DEFAULT_D_MODEL

    num_heads = _metadata_int(metadata, "num_heads")
    if num_heads is None and any(
        len(s) == 2 and "attn" in key.lower() and ("q_proj" in key.lower() or "query" in key.lower())
        for key, s in shapes.items()
    ):
        # Other models' files with separate query projections: assume 64-wide heads
        num_heads = min(d_model // 64, 32) or None

    try:
        dropout_rate = float(metadata.get("dropout_rate", 0.0))
    except (TypeError, ValueError):
        dropout_rate = 0.0

    try:
        config = TransformerConfig(
            vocab_size=shape_vocab or _metadata_int(metadata, "vocab_size") or DEFAULT_VOCAB_SIZE,
            d_model=d_model,
            num_layers=_num_layers_from_keys(shapes) or _metadata_int(metadata, "num_layers") or DEFAULT_NUM_LAYERS,
            num_heads=num_heads or DEFAULT_NUM_HEADS,
            d_ff=shape_d_ff or _metadata_int(metadata, "d_ff") or d_model * 4,
            max_seq_len=shape_max_seq_len or _metadata_int(metadata, "max_seq_len") or DEFAULT_MAX_SEQ_LEN,
            dropout_rate=dropout_rate if 0 <= dropout_rate <= 1 else 0.0,
        )
    except AssertionError as e:
        # e.g. d_model not divisible by num_heads
        raise InvalidCheckpointError(str(e))

    for name, most in MAX_SIZES.items():
        if not 1 <= getattr(config, name) <= most:
            raise InvalidCheckpointError(f"{name} has to be from 1 to {most:,}")
    # Every value takes at least a byte of the file
    parameters = config.count_parameters()
    if parameters > file_bytes:
        raise InvalidCheckpointError("the file is too small for the model it describes")

    def per_token(tokens: int) -> int:
        """Values the layers compute for one of this many tokens: attention weights, neurons and the residual stream."""
        return config.num_layers * (config.num_heads * tokens + config.d_ff + config.d_model)

    def fits(positions: int) -> bool:
        """Whether a model of these sizes may have this long a context window."""
        if positions * (config.vocab_size + per_token(positions)) > MAX_PASS_VALUES:
            return False
        enough = (parameters - (config.max_seq_len - positions) * config.d_model) // PARAMETERS_PER_VALUE
        return all(per_token(min(positions, tokens)) <= max(values, enough) for tokens, values in VALUES_PER_TOKEN.items())

    longest = next((positions for positions in range(config.max_seq_len, 0, -1) if fits(positions)), 0)
    if longest < config.max_seq_len:
        raise InvalidCheckpointError(
            f"max_seq_len can be {longest:,} at most for a model with these layers, heads and neurons and {parameters:,} parameters"
        )
    check_tensors(shapes, model_tensors(config))
    return config


def model_tensors(config: TransformerConfig) -> dict[str, list[int]]:
    """The shapes of a TransformerLM's tensors by name, for config_from_checkpoint's configs, without building it."""
    d_model, d_ff = config.d_model, config.d_ff
    square, vector = [d_model, d_model], [d_model]
    block = {
        "ln1.weight": vector, "ln1.bias": vector, "ln2.weight": vector, "ln2.bias": vector,
        "attention.Wq.weight": square, "attention.Wq.bias": vector, "attention.Wk.weight": square, "attention.Wk.bias": vector,
        "attention.Wv.weight": square, "attention.Wv.bias": vector, "attention.Wo.weight": square, "attention.Wo.bias": vector,
        "feed_forward.fc1.weight": [d_ff, d_model], "feed_forward.fc1.bias": [d_ff],
        "feed_forward.fc2.weight": [d_model, d_ff], "feed_forward.fc2.bias": vector,
    }
    return {
        "token_embedding.weight": [config.vocab_size, d_model], "pos_embedding.weight": [config.max_seq_len, d_model],
        **{f"blocks.{layer}.{name}": shape for layer in range(config.num_layers) for name, shape in block.items()},
        "ln_f.weight": vector, "ln_f.bias": vector, "lm_head.weight": [config.vocab_size, d_model],
    }


def check_tensors(shapes: Mapping[str, Sequence[int]], tensors: Mapping[str, Sequence[int]]) -> None:
    """
    Check that a file's tensors can be loaded into a model (its model_tensors).

    Raises:
        InvalidCheckpointError: one has a name of the model's and another shape
    """
    for name, shape in tensors.items():
        if name in shapes and list(shapes[name]) != shape:
            raise InvalidCheckpointError(f"{name} has the shape {list(shapes[name])}, and the model described has {shape}")
