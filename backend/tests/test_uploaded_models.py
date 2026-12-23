"""
Uploaded models (api/training.py, services/model_specs.py, core/transformer/checkpoint.py): the
sizes a file gives are taken as far as Ozera runs them and the file has room for them, by the
upload (before its fee) and by the inference worker (before it builds the model), and every file
that training writes, or that has other models' names, is read as it always was.
Run from backend/: python -m pytest tests/test_uploaded_models.py
"""

import asyncio
import json
import os
import struct
import sys
from datetime import datetime

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.transformer.checkpoint import InvalidCheckpointError, config_from_checkpoint, model_tensors, read_safetensors_header  # noqa: E402
from core.transformer.config import TransformerConfig  # noqa: E402
from core.transformer.model_torch import TransformerLM  # noqa: E402
from services.model_specs import BASE_MODEL_CONFIGS, uploaded_model_fields  # noqa: E402
from tests.test_runs import CUSTOM, _balance, _transactions, app  # noqa: E402, F401

SMALL = TransformerConfig(vocab_size=5000, d_model=64, num_layers=2, num_heads=4, d_ff=128, max_seq_len=128)
# As a file that gives its sizes in its metadata alone has them
SIZES = {"vocab_size": "8", "d_model": "64", "num_layers": "2", "num_heads": "1", "d_ff": "256", "max_seq_len": "64"}


def _metadata(config: TransformerConfig) -> dict:
    """The sizes in a file's metadata, as training_logic.py writes them."""
    return {name: str(getattr(config, name)) for name in ("vocab_size", "max_seq_len", "d_model", "num_layers", "num_heads", "d_ff", "dropout_rate")}


def _file(header, body: bytes = b"\0" * 1024) -> bytes:
    raw = header if isinstance(header, bytes) else json.dumps(header).encode()
    return struct.pack("<Q", len(raw)) + raw + body


def _tensor(shape) -> dict:
    return {"dtype": "F32", "shape": shape, "data_offsets": [0, 1024]}


def _saved(model: TransformerLM, metadata: dict) -> bytes:
    """A model as safetensors' save_model writes it: float32 values one tensor after the other, the tied table under its last name."""
    header, body = {"__metadata__": metadata}, b""
    for name, tensor in model.state_dict().items():
        if name != "token_embedding.weight":
            data = tensor.numpy().tobytes()
            header[name] = {"dtype": "F32", "shape": list(tensor.shape), "data_offsets": [len(body), len(body) + len(data)]}
            body += data
    return _file(header, body)


def _read(data: bytes) -> tuple[dict, dict]:
    return read_safetensors_header(data, len(data))


def _shapes(config: TransformerConfig) -> dict:
    """The names and shapes of a model's tensors, without its values."""
    with torch.device("meta"):
        model = TransformerLM(config)
    return {name: list(tensor.shape) for name, tensor in model.state_dict().items() if name != "lm_head.weight"}


def _values(shapes: dict) -> int:
    return sum(torch.Size(shape).numel() for shape in shapes.values())


def _upload(app, data: bytes, name: str = "uploaded", replace: bool = False):  # noqa: F811
    return app.client.post("/training/models/upload", files={"file": ("model.safetensors", data, "application/octet-stream")},
                           data={"model_name": name, "overwrite_existing": str(replace).lower()})


def _as_visitor_or_user(app) -> None:  # noqa: F811
    """The routes that also answer visitors see the fixture's user too."""
    import api.main as main
    from fastapi import Depends
    from middleware.auth_middleware import get_current_user, get_optional_current_user

    signed_in = main.app.dependency_overrides[get_current_user]
    main.app.dependency_overrides[get_optional_current_user] = lambda user=Depends(signed_in): user


# Files as people have them

@pytest.mark.parametrize("bytes_a_value", [1, 2, 4])
@pytest.mark.parametrize("positions", [64, 512, 1024])
@pytest.mark.parametrize("base", ["nano", "mini"])
def test_a_model_training_made_is_taken_whatever_its_precision(base, positions, bytes_a_value):
    base = BASE_MODEL_CONFIGS[base]
    config = TransformerConfig(50257, base.d_model, base.num_layers, base.num_heads, base.d_ff, positions)
    shapes = _shapes(config)
    # As the upload reads it: the header, in a file of that many values
    header = _file({"__metadata__": _metadata(config), **{name: _tensor(shape) for name, shape in shapes.items()}})
    fields = uploaded_model_fields(*_read(header), _values(shapes) * bytes_a_value)
    assert fields.pop("num_parameters") == pytest.approx(_values(shapes), rel=0.001)
    assert fields == {
        "num_layers": base.num_layers, "num_heads": base.num_heads, "hidden_dim": base.d_model, "vocab_size": 50257, "max_seq_len": positions,
    }


def test_other_models_names_are_read_as_before():
    gpt2 = {"wte.weight": [50257, 768], "wpe.weight": [1024, 768], "ln_f.weight": [768], "scalar": []}
    for i in range(12):
        gpt2.update({f"h.{i}.attn.c_attn.weight": [768, 2304], f"h.{i}.attn.c_proj.weight": [768, 768], f"h.{i}.ln_1.weight": [768],
                     f"h.{i}.mlp.c_fc.weight": [768, 3072], f"h.{i}.mlp.c_proj.weight": [3072, 768]})
    llama = {"model.embed_tokens.weight": [49152, 576], "model.norm.weight": [576]}
    for i in range(30):
        llama.update({f"model.layers.{i}.self_attn.{part}_proj.weight": [576, 576] for part in ("q", "k", "v", "o")})
        llama.update({f"model.layers.{i}.mlp.{part}_proj.weight": [1536, 576] for part in ("up", "gate", "down")})
    for shapes, expected in ((gpt2, (12, 6, 768, 50257, 256)), (llama, (30, 9, 576, 49152, 256))):
        header = _file({"__metadata__": {"format": "pt"}, **{name: _tensor(shape) for name, shape in shapes.items()}})
        fields = uploaded_model_fields(*_read(header), _values(shapes) * 2)
        assert tuple(fields[name] for name in ("num_layers", "num_heads", "hidden_dim", "vocab_size", "max_seq_len")) == expected


def test_an_uploaded_model_is_stored_and_listed(app, file_volumes):  # noqa: F811
    from services.modal_volumes import get_uploaded_model_path

    user = app.users[1]
    app.current["user"] = user
    _as_visitor_or_user(app)
    data = _saved(TransformerLM(SMALL), {"format": "ozera", **_metadata(SMALL)})
    response = _upload(app, data)
    assert response.status_code == 200, response.text
    assert response.json()["num_layers"] == 2 and response.json()["num_parameters"] == pytest.approx(SMALL.count_parameters(), rel=0.01)
    assert file_volumes.models.files == {get_uploaded_model_path(user, "uploaded"): data}
    assert [float(t.amount_usd) for t in _transactions(app, user)] == [-0.01]
    assert app.client.get("/models/uploaded").json() == {
        "name": "uploaded", "parameters": response.json()["num_parameters"], "layers": 2, "heads": 4, "hidden_dim": 64, "vocab_size": 5000,
    }
    layers = app.client.get("/patching/models/uploaded/layers").json()
    assert (layers["num_layers"], layers["num_heads"]) == (2, 4) and "post_ff" in layers["patch_types"]


def test_the_worker_builds_the_model_that_was_saved(monkeypatch, tmp_path):
    pytest.importorskip("safetensors")
    import services.modal_inference as mi
    from inference.model_loader import ModelLoader

    torch.manual_seed(0)
    model = TransformerLM(SMALL).eval()
    path = tmp_path / "model.safetensors"
    path.write_bytes(_saved(model, _metadata(SMALL)))
    # The worker's code names its device
    monkeypatch.setattr(TransformerLM, "to", lambda self, device: self)
    loaded, config = object.__new__(mi._InferenceWorker)._load_safetensors_model(str(path))
    assert (config.num_layers, config.max_seq_len, config.d_ff) == (2, 128, 128) and ModelLoader()._load_config_for_safetensors(str(path)) == config
    ids = torch.tensor([[5, 9, 2, 700]])
    with torch.no_grad():
        assert torch.equal(loaded.eval()(ids)[0], model(ids)[0])


# Files whose sizes aren't taken

REFUSED = {
    "a list in a shape": ({"w": _tensor([[3]])}, "list of sizes"),
    "no shape": ({"w": {"dtype": "F32", "data_offsets": [0, 1024]}}, "list of sizes"),
    "no place in the file": ({"w": {"dtype": "F32", "shape": [256]}}, "place in the file"),
    "a file cut short": ({"__metadata__": SIZES, "w": {**_tensor([257]), "data_offsets": [0, 1028]}}, "cut short"),
    "more than its tensors": ({"__metadata__": SIZES, "w": {**_tensor([255]), "data_offsets": [0, 1020]}}, "cut short, or longer"),
    "a text in a shape": ({"token_embedding.weight": _tensor([1000, "64"])}, "list of sizes"),
    "a fraction in a shape": ({"token_embedding.weight": _tensor([1000, 64.5])}, "list of sizes"),
    "true in a shape": ({"w": _tensor([True, 3])}, "list of sizes"),
    "a negative size in a shape": ({"w": _tensor([-4, 64])}, "list of sizes"),
    "a size no tensor has": ({"w": _tensor([2**31])}, "list of sizes"),
    "nine dimensions": ({"w": _tensor([1] * 9)}, "list of sizes"),
    "a number Python won't read": (b'{"w":{"shape":[' + b"9" * 5000 + b"]}}", "safetensors header"),
    "lists too deep to read": (b'{"w":' + b"[" * 100_000, "safetensors header"),
    "a list for the metadata": ({"__metadata__": [["num_layers", "2"]], "w": _tensor([256])}, "safetensors metadata"),
    "a number in the metadata": ({"__metadata__": {**SIZES, "num_layers": 2}, "w": _tensor([256])}, "safetensors metadata"),
    "too many layers": ({"__metadata__": {**SIZES, "num_layers": "65"}, "w": _tensor([256])}, "num_layers has to be from 1 to 64"),
    "too many layers by a tensor's name": ({"__metadata__": SIZES, "blocks.64.w": _tensor([256])}, "num_layers has to be from 1 to 64"),
    "fewer than no layers": ({"__metadata__": {**SIZES, "num_layers": "-1"}, "w": _tensor([256])}, "num_layers has to be from 1 to 64"),
    "fewer than no heads": ({"__metadata__": {**SIZES, "num_heads": "-1"}, "w": _tensor([256])}, "num_heads has to be from 1 to 64"),
    "too long a context window": ({"__metadata__": {**SIZES, "max_seq_len": "4097"}, "w": _tensor([256])}, "max_seq_len has to be from 1 to 4,096"),
    "too many words": ({"__metadata__": {**SIZES, "vocab_size": "51201"}, "w": _tensor([256])}, "vocab_size has to be from 1 to 51,200"),
    "too wide": ({"__metadata__": {**SIZES, "d_model": "8193"}, "w": _tensor([256])}, "d_model has to be from 1 to 8,192"),
    "too many neurons": ({"__metadata__": {**SIZES, "d_ff": "65537"}, "w": _tensor([256])}, "d_ff has to be from 1 to 65,536"),
    "a model larger than its file": ({"__metadata__": SIZES, "w": _tensor([256])}, "too small"),
    "no sizes at all": ({"w": _tensor([256])}, "too small"),
}


@pytest.mark.parametrize("balance", [10, 0])
def test_a_file_whose_sizes_arent_taken_is_refused_before_the_fee(app, file_volumes, balance):  # noqa: F811
    from models.database import CreditBalance, TrainingJob, UploadedModel

    user = app.users[0]
    app.db.query(CreditBalance).filter(CreditBalance.user_id == user).update({"balance_usd": balance})
    app.db.commit()
    for case, (header, reason) in REFUSED.items():
        response = _upload(app, _file(header), replace=True)
        assert response.status_code == 400 and response.json()["detail"].startswith("Invalid model file: "), (case, response.text)
        assert reason in response.json()["detail"], case
        assert _transactions(app, user) == [] and _balance(app, user) == balance, case
    assert file_volumes.models.files == {} and app.db.query(UploadedModel).count() == 0
    assert app.db.query(TrainingJob).filter(TrainingJob.user_id == user).count() == 1, "the model it would have replaced is still there"


def test_a_header_takes_a_megabyte_at_most():
    metadata = {**SIZES, "note": ""}
    header = {"__metadata__": metadata, "w": _tensor([256])}
    metadata["note"] = "x" * (1024 * 1024 - len(json.dumps(header)))
    assert _read(_file(header))[1] == {"w": [256]}
    metadata["note"] += "x"
    with pytest.raises(InvalidCheckpointError, match="header size"):
        _read(_file(header))


def _sized(file_bytes: int = 500_000_000, **sizes) -> dict:
    """The row of a model of these sizes (else SIZES's, with GPT-2's vocabulary), in a file with room for it."""
    return uploaded_model_fields({**SIZES, "vocab_size": "50257", **{name: str(size) for name, size in sizes.items()}}, {}, file_bytes)


def test_a_context_window_is_as_long_as_the_models_other_sizes_let_it():
    for width, layers, longest in ((192, 6, 3161), (512, 8, 2395)):
        # nano's and mini's shapes, with a longer window than training gives them
        shape = {"d_model": width, "num_layers": layers, "num_heads": layers, "d_ff": 4 * width}
        assert _sized(**shape, max_seq_len=longest)["max_seq_len"] == longest
        with pytest.raises(InvalidCheckpointError, match=f"max_seq_len can be {longest:,} at most"):
            _sized(**shape, max_seq_len=longest + 1)
    assert _sized(max_seq_len=4096)["max_seq_len"] == 4096


def test_a_model_has_parameters_for_the_layers_heads_and_neurons_it_names():
    from core.attribution.budget import MAX_PROMPT_TOKENS
    from core.probes.budget import MAX_SEQUENCE_TOKENS
    from core.transformer.checkpoint import VALUES_PER_TOKEN

    assert list(VALUES_PER_TOKEN) == [MAX_PROMPT_TOKENS, MAX_SEQUENCE_TOKENS]
    # The largest numbers of layers and heads, in a model with the parameters for them; then nano with more of either
    assert _sized(num_layers=64, num_heads=64, d_model=640, d_ff=2560, max_seq_len=128)["num_layers"] == 64
    assert _sized(num_layers=12, num_heads=12, d_model=768, d_ff=3072, max_seq_len=1024)["num_heads"] == 12
    for layers, heads in ((12, 6), (6, 12)):
        assert _sized(num_layers=layers, num_heads=heads, d_model=192, d_ff=768, max_seq_len=1024)["num_layers"] == layers
    # Small models need none for a few: here TinyStories' 1M and 3M
    for width in (64, 128):
        assert _sized(num_layers=8, num_heads=16, d_model=width, d_ff=4 * width, max_seq_len=1024)["num_heads"] == 16
    # Others have them for a shorter window only, or for none
    wide = {"num_layers": 12, "num_heads": 16, "d_model": 256, "d_ff": 1024}
    with pytest.raises(InvalidCheckpointError, match="max_seq_len can be 837 at most for a model with these layers, heads and neurons and 2[\\d,]+ parameters"):
        _sized(**wide, max_seq_len=1024)
    assert _sized(**wide, max_seq_len=837)["max_seq_len"] == 837
    for sizes, longest in (({"num_layers": 64, "num_heads": 64}, 7), ({"num_layers": 7, "num_heads": 64}, 95), ({"num_layers": 64, "d_ff": 32_768, "d_model": 2}, 0)):
        with pytest.raises(InvalidCheckpointError, match=f"max_seq_len can be {longest} at most"):
            _sized(**sizes, max_seq_len=128)


def test_layer_numbers_in_names_are_read_or_passed_over():
    def layers(*names) -> int:
        return uploaded_model_fields({**SIZES, "vocab_size": "50257"}, {name: [1] for name in names}, 10_000_000)["num_layers"]

    assert layers("blocks.0.w", "blocks.3.w") == 4 and layers("h.11.w") == 12 and layers("layer_6.w") == 7
    # Not numbers of a layer: the metadata's count stands
    assert layers("blocks.².w") == layers("blocks.w") == layers("x.²") == layers("x." + "9" * 5000) == layers("layer_²") == 2


@pytest.mark.parametrize("sizes", [{}, {"num_layers": "1", "num_heads": "2"}, {"num_layers": "11", "d_model": "32", "d_ff": "7", "max_seq_len": "50"}])
def test_a_models_tensors_are_listed_as_it_has_them(sizes):
    config = config_from_checkpoint({**_metadata(SMALL), **sizes}, {}, 10_000_000)
    assert list(model_tensors(config).items()) == [(name, list(tensor.shape)) for name, tensor in TransformerLM(config).state_dict().items()]


def test_a_tensor_has_the_shape_the_model_has(app, file_volumes, monkeypatch, tmp_path):  # noqa: F811
    model = TransformerLM(SMALL)
    names = [name for name in model.state_dict() if name != "token_embedding.weight"]
    assert {"pos_embedding.weight", "blocks.1.feed_forward.fc2.weight", "ln_f.weight", "lm_head.weight"} <= set(names)
    data = _saved(model, _metadata(SMALL))
    size = struct.unpack("<Q", data[:8])[0]
    header, body = json.loads(data[8:8 + size]), data[8 + size:]
    assert _upload(app, data, replace=True).status_code == 200
    kept = dict(file_volumes.models.files)
    for name, shape, says in (("ln_f.weight", [32], "ln_f.weight has the shape [32], and the model described has [64]"),
                              ("blocks.1.feed_forward.fc2.weight", [128, 64], "blocks.1.feed_forward.fc2.weight has the shape [128, 64]")):
        other = _file({**header, name: {**header[name], "shape": shape}}, body)
        refused = _upload(app, other, replace=True)
        assert refused.status_code == 400 and says in refused.json()["detail"], refused.text
    assert file_volumes.models.files == kept and len(_transactions(app)) == 1

    # The worker finds the same in a file under other names (GPT-2's), and builds no model for it
    pytest.importorskip("safetensors")
    import services.modal_inference as mi
    from core.transformer import checkpoint

    path = tmp_path / "model.safetensors"
    renamed = {"ln_f.weight": "transformer.ln_f.weight"}
    path.write_bytes(_file({renamed.get(name, name): {**info, "shape": [32, 2]} if name in renamed else info for name, info in header.items()}, body))
    monkeypatch.setattr(checkpoint, "model_tensors", lambda config: {**model_tensors(config), "final_norm.weight": [64]})
    monkeypatch.setattr(TransformerLM, "to", lambda self, device: pytest.fail("a model was built"))
    with pytest.raises(InvalidCheckpointError, match="final_norm.weight has the shape"):
        object.__new__(mi._InferenceWorker)._load_safetensors_model(str(path))


def test_a_files_order_of_tensors_doesnt_matter():
    # The library gives the worker its tensors in the order of their places, the header may list them in another
    tables = {"b.wte.weight": [5000, 64], "a.wte.weight": [50257, 64]}
    first, second = ({name: tables[name] for name in names} for names in (sorted(tables), sorted(tables, reverse=True)))
    assert uploaded_model_fields(SIZES, first, 10_000_000) == uploaded_model_fields(SIZES, second, 10_000_000)


def test_a_dropout_rate_that_is_no_rate_is_none():
    for given, taken in (("0.1", 0.1), ("0", 0.0), ("nan", 0.0), ("-1", 0.0), ("2", 0.0), ("many", 0.0)):
        assert config_from_checkpoint({**_metadata(SMALL), "dropout_rate": given}, {}, 10_000_000).dropout_rate == taken


def test_the_row_holds_the_values_the_model_has(app, file_volumes):  # noqa: F811
    app.current["user"] = app.users[1]
    metadata = {**_metadata(SMALL), "dropout_rate": "nan"}
    for claim in ("1", "-7", "3000000000", "9" * 40):
        response = _upload(app, _saved(TransformerLM(SMALL), {**metadata, "parameters": claim}), name=f"claims-{len(claim)}")
        assert response.status_code == 200, response.text
        assert response.json()["num_parameters"] == SMALL.count_parameters()
        assert app.client.delete(f"/training/models/uploaded/claims-{len(claim)}").status_code == 200


# The worker, and rows from before

def test_the_worker_refuses_such_a_file_before_it_builds_a_model(monkeypatch, tmp_path):
    pytest.importorskip("safetensors")
    import services.modal_inference as mi
    from inference.model_loader import ModelLoader

    def build(config):
        raise AssertionError(f"built a model of {config}")

    monkeypatch.setattr("core.transformer.model_torch.TransformerLM", build)
    worker = object.__new__(mi._InferenceWorker)
    path = tmp_path / "model.safetensors"
    for sizes, reason in (({"num_layers": "65"}, "num_layers"), ({"num_layers": "-1"}, "num_layers"), ({"max_seq_len": "4097"}, "max_seq_len"), ({"vocab_size": "50257"}, "too small")):
        path.write_bytes(_file({"__metadata__": {**SIZES, **sizes}, "w": _tensor([256])}))
        for load in (worker._load_safetensors_model, ModelLoader()._load_config_for_safetensors):
            with pytest.raises(InvalidCheckpointError, match=reason):
                load(str(path))


def test_a_row_from_before_costs_nothing_to_list_or_sign(app, blobs, monkeypatch):  # noqa: F811
    from models.database import UploadedModel
    from services.runs import captures

    user = app.users[1]
    app.current["user"] = user
    _as_visitor_or_user(app)
    app.db.add(UploadedModel(user_id=user, name="old", model_id="old", file_size_bytes=6000, num_parameters=256, num_layers=1_000,
                             num_heads=1, hidden_dim=64, vocab_size=8, max_seq_len=64, created_at=datetime(2026, 12, 1)))
    app.db.commit()
    for path in ("/training/models/uploaded", "/probes/models", "/attribution/models", "/diff/pairs", "/models/old"):
        assert app.client.get(path).status_code == 200, path
    layers = app.client.get("/patching/models/old/layers")
    assert layers.status_code == 200 and len(layers.content) < 500

    signed = []
    monkeypatch.setattr(blobs, "presign_put", lambda key, *args, **kwargs: signed.append(key) or {"url": key, "headers": {}}, raising=False)
    monkeypatch.setattr(blobs, "presign", True, raising=False)
    for layers, parts in ((1_000, 65), (None, 65), (8, 9)):
        signed.clear()
        assert len(asyncio.run(captures.job(user, "generation-x", "old", {}, layers)).spec["parts"]) == len(signed) == parts


def test_missing_specs_are_read_from_the_file_by_the_same_rule(app, file_volumes):  # noqa: F811
    from models.database import UploadedModel
    from services.modal_volumes import get_uploaded_model_path
    from services.model_specs import model_specs

    user = app.users[1]
    files = {"good": _saved(TransformerLM(SMALL), _metadata(SMALL)), "bad": _file({"__metadata__": {**SIZES, "vocab_size": "50257"}, "w": _tensor([256])})}
    for name, data in files.items():
        file_volumes.models.put(get_uploaded_model_path(user, name), data)
        app.db.add(UploadedModel(user_id=user, name=name, model_id=name, file_size_bytes=len(data)))
    app.db.commit()
    specs = {name: asyncio.run(model_specs(app.db, user, name)) for name in files}
    assert (specs["good"].layers, specs["good"].max_seq_len, specs["good"].parameters) == (2, 128, SMALL.count_parameters())
    assert (specs["bad"].layers, specs["bad"].parameters) == (None, None), "unknown, as for a file that can't be read"


PAIRS = {"rows": [{"clean": "One two", "corrupted": "Two one"}]}
PROBE = {"layer": 1, "weights": [0.5] * 192, "bias": 0.0, "pooling": "mean", "method": "logreg", "class_gap": 1.0}
RUNS_OF_A_BROKEN_MODEL = {
    "/attribution/run": {"model": CUSTOM, "pairs": PAIRS},
    "/attribution/verify": {"model": CUSTOM, "pairs": PAIRS, "cells": [{"kind": "resid", "layer": 1}]},
    "/attribution/ablate": {"model": CUSTOM, "pairs": PAIRS, "components": [{"kind": "mlp", "layer": 1}]},
    "/diff/layers": {"base": "nano", "other": CUSTOM, "texts": {"texts": [f"Text {i} of a few words" for i in range(12)]}},
    "/diff/directions": {"base": "nano", "other": CUSTOM, "layer": 1, "texts": {"texts": [f"Text {i} of a few words" for i in range(12)]}},
    "/diff/patch": {"base": "nano", "other": CUSTOM, "prompt": "One two three"},
    "/probes/ablate": {"model": CUSTOM, "dataset": {"builtin_id": "sentiment"}, "probe": PROBE},
    "/probes/score": {"model": CUSTOM, "texts": ["One two three"], "probe": PROBE},
}


@pytest.mark.parametrize("path", RUNS_OF_A_BROKEN_MODEL)
def test_a_run_whose_model_gives_no_numbers_says_so(app, path):  # noqa: F811
    from types import SimpleNamespace

    import api.attribution
    import api.diff
    import api.probes
    from models.database import Run

    nan = float("nan")

    async def scores(**kwargs):
        return [{"tokens": ["One", " two", " three"], "scores": [0.5, nan, 0.5], "score": 0.5, "probability": 0.6}]

    async def worker(**kwargs):
        return {"num_pairs": 1, "total_tokens": 4, "cell_tokens": 4, "num_texts": 12, "fit_texts": 6, "test_texts": 6, "prompt_tokens": 3,
                "kind": "resid", "gap": nan, "kl": nan, "kl_base": nan, "test": {"kl_base": nan}, "behaviour": {"probe": {"kl": nan}}}

    class Worker:
        def __getattr__(self, name):
            return SimpleNamespace(remote=SimpleNamespace(aio=scores if name == "score_probe" else worker))

    for module in (api.attribution, api.diff, api.probes):
        app.monkeypatch.setattr(module, "_get_inference_worker", lambda model_id: Worker)
    answer = app.client.post(path, json=RUNS_OF_A_BROKEN_MODEL[path])
    assert answer.status_code == 400 and f"{CUSTOM} gives NaN instead of numbers" in answer.json()["detail"], answer.text
    assert answer.json()["detail"].endswith("The run was charged.")
    assert len(_transactions(app)) == 1 and app.db.query(Run).count() == 0, "charged for its GPU time, and nothing kept"


def test_layer_info_is_limited_for_each_user(app, monkeypatch):  # noqa: F811
    import api.main as main
    from middleware import auth_middleware
    from models.database import User

    people = {}
    for user_id in app.users:
        user = app.db.get(User, user_id)
        user.supabase_user_id = f"login-{user_id}"
        people[f"token-{user_id}"] = {"sub": user.supabase_user_id, "email": user.email}
    app.db.commit()
    monkeypatch.setattr(auth_middleware, "verify_supabase_token", people.get)
    monkeypatch.setattr(main.limiter, "enabled", True)
    main.limiter.reset()

    def ask(token=None) -> int:
        return app.client.get("/patching/models/nano/layers", headers={"Authorization": f"Bearer {token}"} if token else {}).status_code

    try:
        first, second = people
        assert [ask(first) for _ in range(242)] == [200] * 240 + [429] * 2
        assert ask(second) == ask() == 200, "one user's requests don't count against another's, or a visitor's"
    finally:
        main.limiter.reset()


# Ozera's own checkpoints (.pt)

def _checkpoint(path, **more) -> TransformerLM:
    """A checkpoint as training writes nano's and mini's, its optimizer included."""
    torch.manual_seed(0)
    model = TransformerLM(SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model(torch.tensor([[1, 2, 3]]))[0].sum().backward()
    optimizer.step()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": 3, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "config": SMALL,
        "train_loss": 4.2, "val_loss": 4.5, "tokenizer": "bpe", **more,
    }, path)
    return model.eval()


planted = []


class _Planted:
    """What a swapped file could hold: a call made while it is read."""

    def __reduce__(self):
        return planted.append, ("run",)


def test_ozeras_own_checkpoints_hold_weights_and_their_config(monkeypatch, tmp_path):
    """Every place that loads one takes what training wrote, and nothing that would run."""
    import services.modal_feature_stats as stats
    import services.modal_inference as mi
    from inference.model_loader import ModelLoader

    # The workers' code names its device
    monkeypatch.setattr(TransformerLM, "to", lambda self, device: self)
    load = torch.load
    monkeypatch.setattr(torch, "load", lambda path, map_location, **kwargs: load(path, map_location="cpu", **kwargs))
    path = tmp_path / "base" / "ozera-nano" / "model.pt"
    for module in (mi, stats):
        monkeypatch.setitem(module.BASE_MODEL_PATHS, "nano", str(path))

    def worker():
        made = object.__new__(mi._InferenceWorker)
        mi._InferenceWorker.__dict__["setup"]._get_raw_f()(made)
        return made._get_model("nano")[0]

    def local():
        loader = ModelLoader(str(tmp_path))
        monkeypatch.setattr(loader, "_get_checkpoint_path", lambda *args: str(path))
        return loader.load_model("nano", device="cpu")[0]

    places = {"the inference worker": worker, "an atlas job": lambda: stats._load_target("nano").model, "the SAE service and local mode": local}
    ids = torch.tensor([[5, 9, 2, 700]])
    model = _checkpoint(path)
    for name, loaded in places.items():
        with torch.no_grad():
            assert torch.equal(loaded()(ids)[0], model(ids)[0]), name
    _checkpoint(path, extra=_Planted())
    for name, loaded in places.items():
        with pytest.raises(Exception, match="Weights only load failed"):
            loaded()
        assert not planted, name


def test_an_saes_checkpoint_holds_weights_only(tmp_path):
    from core.sae.checkpoints import load_sae_checkpoint, load_training_state, save_sae_checkpoint
    from core.sae.config import SAEConfig
    from core.sae.model_torch import SparseAutoencoderTorch

    config = SAEConfig(d_input=8, expansion_factor=2)
    sae = SparseAutoencoderTorch(config)
    save_sae_checkpoint(model=sae, path=tmp_path, config=config, training_state={"step": 3, "history": {"loss": [1.0]}}, metadata={}, use_safetensors=False)
    loaded, _, _ = load_sae_checkpoint(tmp_path, device="cpu")
    assert torch.equal(loaded.W_dec, sae.W_dec) and load_training_state(tmp_path, device="cpu") == {"step": 3, "history": {"loss": [1.0]}}
    for name, load in (("model.pt", load_sae_checkpoint), ("training_state.pt", load_training_state)):
        torch.save({"W_dec": _Planted()}, tmp_path / name)
        with pytest.raises(Exception, match="Weights only load failed"):
            load(tmp_path, device="cpu")
    assert not planted


def test_no_worker_loads_a_file_that_could_run_something():
    from pathlib import Path

    backend = Path(__file__).resolve().parents[1]
    loads = [line for folder in ("api", "core", "inference", "services") for path in (backend / folder).rglob("*.py") for line in path.read_text().splitlines() if "torch.load(" in line]
    assert len(loads) == 3 and all("weights_only=True" in line for line in loads)
