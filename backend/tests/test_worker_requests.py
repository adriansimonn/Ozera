"""
What a GPU worker refuses, on the worker's own methods run on the CPU: tokens a model has no row
for, predictions that aren't numbers, and what there is no room for.
Run from backend/: python -m pytest tests/test_worker_requests.py
"""

import inspect
import os
import subprocess
import sys
import weakref
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.input_guard import RunRefused, check_model_input, finite  # noqa: E402
from core.probes.budget import ProbeInputError  # noqa: E402
from core.transformer.config import TransformerConfig  # noqa: E402
from core.transformer.model_torch import TransformerLM  # noqa: E402
from tests.test_shared_models import CONCEPT, LABELS, TEXTS  # noqa: E402
from tests.test_uploaded_models import _metadata, _saved  # noqa: E402

# A customer's model whose vocabulary is smaller than the tokenizer's
SMALL = TransformerConfig(vocab_size=5000, d_model=32, num_layers=2, num_heads=4, d_ff=64, max_seq_len=64, initializer_range=0.3)
WIDTH = SMALL.d_model
MINE = {"model_id": "mine", "owner_id": 1, "version": "v1"}
# A word the tokenizer gives a number past that vocabulary, and one it doesn't
UNKNOWN, KNOWN = " Madrid", " the"


@pytest.fixture()
def worker(monkeypatch, tmp_path):
    """The inference worker on the CPU, loading models from files as it does: run(method, **arguments), its `files` and `calls` that reached a kernel."""
    pytest.importorskip("safetensors")
    import services.modal_inference as mi

    made = object.__new__(mi._InferenceWorker)
    mi._InferenceWorker.__dict__["setup"]._get_raw_f()(made)

    def save(name: str, model: TransformerLM) -> None:
        path = tmp_path / name / "model.safetensors"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(_saved(model, _metadata(model.config)))

    # The worker's code names its device
    to = torch.Tensor.to
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: to(self, *("cpu" if x == "cuda" else x for x in a), **k))
    monkeypatch.setattr(TransformerLM, "to", lambda self, device: self)
    monkeypatch.setattr(made, "_custom_model_path", lambda model_id, owner_id: str(tmp_path / model_id / "model.safetensors"))

    # What a GPU's own checks would see: indexes past a table, and probabilities that aren't numbers
    reached, embedding, multinomial = [], torch.nn.functional.embedding, torch.multinomial

    def embed(ids, table, *args, **kwargs):
        if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= len(table)):
            reached.append("an index past a table")
        return embedding(ids, table, *args, **kwargs)

    def sample(probabilities, *args, **kwargs):
        if not bool(torch.isfinite(probabilities).all()):
            reached.append("a probability that isn't a number")
        return multinomial(probabilities, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "embedding", embed)
    monkeypatch.setattr(torch, "multinomial", sample)

    def run(name: str, **kwargs):
        out = mi._InferenceWorker.__dict__[name]._get_raw_f()(made, **kwargs)
        return list(out) if inspect.isgenerator(out) else out

    torch.manual_seed(0)
    save("mine", TransformerLM(SMALL))
    return SimpleNamespace(run=run, save=save, reached=reached, itself=made)


def _runs(text: str) -> dict:
    """Every kind of run of one text on the customer's model."""
    texts = [f"{t}{text}" for t in TEXTS]
    split = {"labels": LABELS, "n_train": 8, "n_test": 4, "train_groups": list(range(8))}
    probe = {"layer": 1, "weights": [0.1] * WIDTH, "bias": 0.0, "pooling": "mean"}
    rows = [{"clean": f"One{text} is", "corrupted": f"Two{text} is", "correct": " a", "incorrect": " in", "group": None}]
    concept = {**CONCEPT, "templates": [f"{t}{text}" for t in CONCEPT["templates"]]}
    return {
        "generate_stream": {"prompt": text, "max_tokens": 2},
        "generate_with_activations": {"prompt": text, "max_tokens": 2},
        "generate_with_activations_stream": {"prompt": text, "max_tokens": 2},
        "run_patching_experiment": {"source_prompt": None, "target_prompt": text, "max_tokens": 2,
                                    "patches": [{"layer": 0, "patch_type": "mlp", "intervention_type": "zero_ablate"}]},
        "train_probes": {"texts": texts, **split},
        "score_probe": {"texts": texts, **probe},
        "steer_probe": {"prompt": f"It is{text}", "vector": [1.0] * WIDTH, "alphas": [1.0], "max_tokens": 2, **probe},
        "ablate_probe": {"texts": texts, **split, "layer": 1, "direction": [1.0] * WIDTH, "pooling": "mean", "method": "logreg"},
        "generalize_probes": {"texts": texts, "labels": LABELS, "pooling": "mean", "datasets": [{"name": "a", "n_train": 8, "n_test": 4, "train_groups": list(range(8))}]},
        "concept_geometry": {"concept": concept},
        "steer_manifold": {"concept": concept, "position": 1, "dims": 2, "source": 0, "target_value": 3, "eval_template": "After {x} is", "steps": 4},
        "attribution_sweep": {"pairs": {"rows": rows}},
        "attribution_verify": {"pairs": {"rows": rows}, "cells": [{"kind": "resid", "layer": 0, "position": 1}]},
        "attribution_ablate": {"pairs": {"rows": rows}, "components": [{"kind": "mlp", "layer": 0}], "methods": ["zero"]},
    }


@pytest.mark.parametrize("name", _runs(UNKNOWN))
def test_a_word_a_model_doesnt_know_never_reaches_its_table(worker, name):
    """A model can have fewer tokens than the tokenizer: such a text is refused, with a sentence for the sender."""
    from core.tokenizer import get_tokenizer

    assert max(get_tokenizer().encode(UNKNOWN)) >= SMALL.vocab_size > max(get_tokenizer().encode(KNOWN))
    with pytest.raises(ProbeInputError) as refused:
        worker.run(name, **MINE, **_runs(UNKNOWN)[name])
    assert "doesn't know" in str(refused.value) and not worker.reached


@pytest.mark.parametrize("name", _runs(KNOWN))
def test_a_small_vocabulary_reads_the_words_it_has(worker, name):
    request = _runs(KNOWN)[name]
    if name in ("steer_manifold", "concept_geometry"):
        concept = {**request["concept"], "values": ["one", "two", "three", "four", "five", "six", "seven"], "templates": ["It is {x}", "The {x} is", "We are {x}", "So {x} was"]}
        request = {**request, "concept": concept, **({"eval_template": "This is {x} and"} if "eval_template" in request else {})}
    if "texts" in request:
        request = {**request, "texts": [f"The {word}{KNOWN}" for word in "water light place world house point group night state woman money story".split()]}
    if "pairs" in request:
        request = {**request, "pairs": {"rows": [{"clean": "All of the", "corrupted": "Some of the", "correct": " a", "incorrect": " in", "group": None}]}}
    assert worker.run(name, **MINE, **request) is not None and not worker.reached


def test_a_text_longer_than_a_models_positions_is_refused():
    """Its positions are a table too. The labs count their texts' tokens themselves; the table's own check is for what comes after them."""
    model = TransformerLM(SMALL).eval()
    check_model_input(model.token_embedding, "mine", SMALL.max_seq_len)
    model(torch.zeros(1, SMALL.max_seq_len, dtype=torch.long))
    for ids, says in (
        (torch.zeros(1, SMALL.max_seq_len + 1, dtype=torch.long), "reads at most 64 tokens at once; this text has 65"),
        (torch.tensor([[3, 5000]]), "one of this text's tokens: it has number 5,000, and the model's vocabulary ends at 4,999"),
        (torch.tensor([[-1, 3]]), "number -1"),
        (torch.zeros(1, 0, dtype=torch.long), "no text to read"),
    ):
        with pytest.raises(RunRefused, match=says):
            model(ids)


def test_a_model_whose_numbers_are_broken_samples_nothing(worker):
    """Weights that aren't numbers give probabilities that aren't: the draw from them is refused, on every path that samples."""
    broken = TransformerLM(SMALL)
    with torch.no_grad():
        broken.ln_f.weight[3] = float("nan")
    worker.save("broken", broken)
    request = {"model_id": "broken", "owner_id": 1, "version": "v1", "temperature": 0.8}
    for name in ("generate_stream", "generate_with_activations", "generate_with_activations_stream", "run_patching_experiment"):
        with pytest.raises(RunRefused, match="aren't numbers"):
            worker.run(name, **request, **_runs(KNOWN)[name])
        assert not worker.reached, name
    # Steering, whose texts are made with patches, says so at any temperature: random words would look like an effect
    with pytest.raises(RunRefused, match="aren't numbers"):
        worker.run("steer_probe", **{**request, "temperature": 0.0}, **_runs(KNOWN)["steer_probe"])
    assert finite(torch.tensor([[0.5, 0.5, 0.0]])).tolist() == [[0.5, 0.5, 0.0]]


def test_a_steering_vector_past_the_models_precision_is_refused():
    """Half precision's largest number is smaller than float32's: past it, a value is infinite once it's added."""
    from core.patching.engine import PatchConfig, PatchError, validate_patches

    def steer(value: float, dtype, blend: float = 1.0):
        validate_patches([PatchConfig(layer=0, patch_type="post_ff", intervention_type="steer", direction=[value, 0.0], blend_factor=blend)], 2, 4, hidden_dim=2, dtype=dtype)

    steer(3.4e38, torch.float32)
    steer(3.3e38, torch.bfloat16)
    steer(6e4, torch.float16)
    for value, dtype, blend in ((3.4e38, torch.bfloat16, 1.0), (1e5, torch.float16, 1.0), (3e38, torch.float32, 2.0), (float("nan"), torch.float32, 1.0)):
        with pytest.raises(PatchError, match="too large for this model"):
            steer(value, dtype, blend)


def test_a_generation_checks_a_steering_vector_in_its_models_precision():
    """A vector that a probe's own numbers gave (they are float32's) and half precision can't hold."""
    from core.patching.engine import PatchError, PatchingEngine
    from core.probes.directions import steering_patch
    from core.tokenizer import get_tokenizer

    patch = steering_patch(0, torch.full((WIDTH,), 3.4e38))
    steer = lambda model: PatchingEngine().run_generation("The", [patch], model, "ozera", get_tokenizer(), max_new_tokens=1)  # noqa: E731
    with pytest.raises(RunRefused, match="aren't numbers"):  # one that float32 holds, but the model can't go on with: no random words
        steer(TransformerLM(SMALL).eval())
    with pytest.raises(PatchError, match="too large for this model"):
        steer(TransformerLM(SMALL).to(torch.bfloat16).eval())


def test_labs_say_which_words_a_model_doesnt_know():
    """Before any pass, and on the backend before any GPU: the text that has one is named, or left out as others that can't be used are."""
    from core.attribution.pairs import OzeraVocabulary, prepare
    from core.probes.runner import OzeraTarget, encode_texts
    from core.tokenizer import get_tokenizer
    from services.tokenization import HubVocabulary

    vocabulary = OzeraVocabulary(get_tokenizer(), 64, SMALL.vocab_size)
    row = {"clean": "All of the", "corrupted": "Some of the", "correct": " a", "incorrect": " in", "group": None}
    pairs, dropped = prepare(vocabulary, {"rows": [
        row, {**row, "correct": UNKNOWN}, {**row, "clean": f"All of{UNKNOWN}", "corrupted": f"Some of{UNKNOWN}"},
    ]})
    assert len(pairs) == 1 and [d["index"] for d in dropped] == [1, 2]
    assert ["an answer" in d["reason"] for d in dropped] == [True, False] and all("doesn't know" in d["reason"] for d in dropped)

    target = OzeraTarget(TransformerLM(SMALL).eval(), SMALL, get_tokenizer())
    assert len(encode_texts(target, ["The water", "of the"], False, "text")) == 2
    with pytest.raises(ProbeInputError, match=r"1 example\(s\) have a token this model doesn't know, its vocabulary has 5,000 \(the first is example 2\)"):
        encode_texts(target, ["The water", f"in{UNKNOWN}"], False, "text")

    # A tokenizer can have tokens the model has no row for
    tokenizer = SimpleNamespace(get_added_tokens_decoder=lambda: {}, get_vocab_size=lambda with_added_tokens: 262145)
    assert HubVocabulary(tokenizer, 64, 262144).vocab() == (262144, set())


def test_a_value_a_model_has_no_word_for_isnt_read(monkeypatch):
    """Steering along a shape reads each value's first token: one past the model's predictions is left out, as one that isn't unique."""
    from core.geometry import steering
    from core.probes.runner import OzeraTarget
    from core.tokenizer import get_tokenizer

    target = OzeraTarget(TransformerLM(SMALL).eval(), SMALL, get_tokenizer())
    monkeypatch.setattr(steering, "_continuations", lambda *args: [[7], [SMALL.vocab_size], [9], [11], [11], [13], [15]])
    concept = {**CONCEPT, "values": ["one", "two", "three", "four", "five", "six", "seven"], "structure": "cyclic"}
    plan = steering.plan_steering(target, concept, "value_last", False, 1, 2, 0, 3, 4, "It is {x} and")
    assert plan.readable == [0, 2, 5, 6] and plan.first_tokens[1] is None


def test_a_generation_test_shows_why_its_texts_werent_read(monkeypatch):
    import asyncio

    from services import autointerp

    async def one(*args):
        return 1.0

    async def replies(*args):
        return [SimpleNamespace(model="m", usage=None, maybe_billed=False, error=None)]

    stands_in = {
        "_stored_test": lambda *a: None, "claude_client": lambda: SimpleNamespace(count_all=one, send_all=replies), "feature_maximum": one,
        "generation_prompt": lambda *a: SimpleNamespace(params={}), "exact_bounds": lambda *a: [], "autointerp_bound": lambda *a: 0.1, "charge_flat": lambda *a: None,
        "calculate_autointerp_cost": lambda *a: 0.02, "parse_generation": lambda reply: (["a"], ["b"]), "_refund": lambda db, user, hold, charged, why: charged,
    }
    for name, value in stands_in.items():
        monkeypatch.setattr(autointerp, name, value)
    source, db = SimpleNamespace(text="fires on harbors", explanation=None), SimpleNamespace(commit=lambda: None)

    async def busy(texts):
        raise RunRefused("The GPU worker is busy with other runs")

    with pytest.raises(autointerp.AutointerpFailed, match="^The GPU worker is busy with other runs; you were charged"):
        asyncio.run(autointerp.generation_test(db, 1, SimpleNamespace(directory="d"), 5, source, "g", busy, 0.1, lambda *a: 0.0, "x"))


def test_noise_in_one_neuron_of_a_one_token_prompt(worker):
    """One value has no spread: replaced with noise like itself, it stays what it was."""
    patch = {"layer": 0, "patch_type": "mlp", "neurons": [5], "intervention_type": "noise_ablate"}
    result = worker.run("run_patching_experiment", **MINE, source_prompt=None, target_prompt="The", patches=[patch], max_tokens=1)
    assert result["patched_output"] == result["baseline_output"]


def test_a_steered_text_the_model_cant_read_back_goes_unscored(worker, monkeypatch):
    """A model's own words can be other tokens once they're read as a text: that costs the text its score, not its sender the run."""
    from core.probes.runner import OzeraTarget

    monkeypatch.setattr(OzeraTarget, "decode", lambda self, ids: UNKNOWN)
    result = worker.run("steer_probe", **MINE, **_runs(KNOWN)["steer_probe"])
    assert [g["probe_score"] for g in result["generations"]] == [None, None] and not worker.reached
    assert all(g["perplexity"] is not None and g["text"] == UNKNOWN for g in result["generations"])


@pytest.fixture()
def small_open_model():
    """A small random open-weight model behind its loader, as the worker holds one (needs transformers, which only the Modal images have)."""
    transformers = pytest.importorskip("transformers")
    from core.open_source.smollm import SmolLMLoader

    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128, attn_implementation="eager", bos_token_id=None, eos_token_id=0,
    )
    loader = SmolLMLoader("smollm-135m", device="cpu")
    loader.model = transformers.LlamaForCausalLM(config).to(torch.bfloat16).eval()

    class Encoded(dict):
        input_ids = property(lambda self: self["input_ids"])
        attention_mask = property(lambda self: self["attention_mask"])
        to = lambda self, device: self  # noqa: E731

    class Letters:
        """A letter a token (its code), and '#' one the model has no row for."""
        eos_token_id = pad_token_id = 0
        unk_token_id = None
        all_special_ids = [0]
        __len__ = lambda self: 301  # noqa: E731

        def __call__(self, text, return_tensors=None, return_offsets_mapping=False, **kwargs):
            ids = [300 if c == "#" else ord(c) for c in text]
            if return_tensors:
                return Encoded(input_ids=torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long))
            return {"input_ids": ids, "offset_mapping": [(i, i + 1) for i in range(len(ids))]}

        def convert_tokens_to_ids(self, token):
            return None

        def decode(self, ids, skip_special_tokens=False):
            return "".join(chr(i) if 32 <= i < 127 else "?" for i in (ids if isinstance(ids, list) else ids.tolist()))

    loader.tokenizer = Letters()
    check_model_input(loader.model.get_input_embeddings(), loader.config.display_name)
    return loader


def test_an_open_weight_model_refuses_what_its_gpu_cant_take(worker, small_open_model, monkeypatch):
    worker.itself._os_loaders["smollm-135m"] = small_open_model
    known = {"prompt": "hello", "max_tokens": 3, "temperature": 0.8}
    assert worker.run("generate_with_activations", model_id="smollm-135m", **known)["generated_tokens"] == 3
    for name, request in _runs("ab#").items():
        with pytest.raises(ProbeInputError, match="doesn't know|vocabulary"):
            worker.run(name, model_id="smollm-135m", **request)
    # transformers samples by itself: a prediction that isn't a number is refused before its draw, greedy decoding makes none
    with torch.no_grad():
        small_open_model.model.model.norm.weight[3] = float("nan")
    for name in ("generate_stream", "generate_with_activations"):
        with pytest.raises(RunRefused, match="aren't numbers"):
            worker.run(name, model_id="smollm-135m", **known)
    assert worker.run("generate_with_activations", model_id="smollm-135m", **{**known, "temperature": 0.0})["generated_tokens"] == 3
    assert not worker.reached


def test_an_open_weight_model_samples_from_numbers_only(monkeypatch):
    """What is handed to transformers' generate, which samples by itself (the real one is tried where it is installed)."""
    from core.open_source.smollm import SmolLMLoader

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(LogitsProcessor=object, LogitsProcessorList=list))
    asked = []

    class Model:
        generation_config = None

        def generate(self, input_ids, logits_processor=(), **kwargs):
            asked.append(len(logits_processor))
            scores = torch.tensor([[0.5, float("nan") if self.broken else float("-inf"), 1.0]])
            for look in logits_processor:
                assert look(input_ids, scores) is scores
            return torch.cat([input_ids, torch.ones(1, 1, dtype=torch.long)], dim=1)

    loader = SmolLMLoader("smollm-135m", device="cpu")
    loader.model, loader.tokenizer = Model(), SimpleNamespace(eos_token_id=0, convert_tokens_to_ids=lambda token: None, unk_token_id=None)

    def ask(temperature: float, broken: bool):
        loader.model.broken = broken
        inputs = SimpleNamespace(input_ids=torch.ones(1, 3, dtype=torch.long))
        return loader._generate(inputs, 1, temperature, None, None, temperature > 0, False, None)[0].shape[0]

    assert ask(0.8, False) == ask(0.0, True) == 4 and asked == [1, 0], "a token chosen without a draw needs no look"
    with pytest.raises(RunRefused, match="aren't numbers"):
        ask(0.8, True)


def test_a_target_word_the_traced_model_doesnt_know_is_refused():
    from core.circuits.budget import CircuitInputError
    from core.circuits.trace import choose_target, encode_prompt

    tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: [262144 if c == "#" else ord(c) for c in text])
    logits = torch.zeros(262144)
    assert choose_target(tokenizer, logits, "ab") == ord("a")
    with pytest.raises(CircuitInputError, match="doesn't know"):
        choose_target(tokenizer, logits, "#")
    model = SimpleNamespace(tokenizer=tokenizer, ensure_tokenized=lambda text: torch.tensor(tokenizer.encode(text, False)))
    config = SimpleNamespace(is_instruct=False, vocab_size=262144)
    assert encode_prompt(model, config, "abc").tolist() == [97, 98, 99]
    with pytest.raises(CircuitInputError, match="doesn't know"):
        encode_prompt(model, config, "ab#")


def test_every_model_a_container_loads_is_checked(monkeypatch, tmp_path):
    """The inference worker's, an atlas job's and the SAE service's: Ozera's by their vocabulary and their window, open-weight ones by their vocabulary."""
    import services.modal_feature_stats as stats
    import services.modal_inference as mi
    import services.modal_sae_inference as sae
    from core import open_source
    from core.probes import runner

    worker = object.__new__(mi._InferenceWorker)
    mi._InferenceWorker.__dict__["setup"]._get_raw_f()(worker)

    def refuses(table, *ids):
        for wrong in ids:
            with pytest.raises(RunRefused):
                table(torch.tensor([wrong]))
        table(torch.tensor([[1, 2]]))

    # Open-weight models
    monkeypatch.setattr(runner, "OpenSourceTarget", lambda loader: loader)
    for load in (lambda: stats._load_target("smollm-135m"), lambda: worker._get_open_source_loader("smollm-135m")):
        table, loader = torch.nn.Embedding(10, 4), _Loader()
        loader.load, loader.model = lambda path: None, SimpleNamespace(get_input_embeddings=lambda: table)
        monkeypatch.setattr(open_source, "get_loader_for_model", lambda model_id: loader)
        load()
        refuses(table, [10])

    # Ozera's own
    monkeypatch.setattr(TransformerLM, "to", lambda self, device: self)
    path = tmp_path / "model.pt"
    torch.save({"config": SMALL, "model_state_dict": TransformerLM(SMALL).state_dict()}, path)
    monkeypatch.setattr("core.transformer.model_torch.load_checkpoint", lambda path, device: torch.load(path, weights_only=False))
    for module, load in ((stats, lambda: stats._load_target("nano").model), (mi, lambda: worker._get_model("nano")[0])):
        monkeypatch.setitem(module.BASE_MODEL_PATHS, "nano", str(path))
        refuses(load().token_embedding, [SMALL.vocab_size], [1] * (SMALL.max_seq_len + 1))

    # The SAE service's
    table = torch.nn.Embedding(10, 4)
    model = SimpleNamespace(eval=lambda: None, get_input_embeddings=lambda: table)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda name, **k: model),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda name, **k: None),
    ))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    service = object.__new__(sae.SAEInferenceService)
    service._models = SimpleNamespace(get=lambda key, load: load())
    service.load_hf_model("org/name", "cpu")
    refuses(table, [10])


class _BaseModel(torch.nn.Module):
    """A base model with 8 positions, whose layers are found where the SAE says (or not)."""

    def __init__(self, layers: bool):
        super().__init__()
        self.config, self.read = SimpleNamespace(max_position_embeddings=8, num_hidden_layers=1), []
        if layers:
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([torch.nn.Identity()])

    def forward(self, ids):
        self.read.append(ids.shape[1])
        hidden = torch.ones(1, ids.shape[1], 4)
        return self.model.layers[0](hidden) if hasattr(self, "model") else hidden


def test_the_sae_service_reads_no_further_than_a_base_models_positions(monkeypatch, tmp_path):
    import services.modal_sae_inference as sae
    from fastapi.testclient import TestClient

    model, service = _BaseModel(layers=True), object.__new__(sae.SAEInferenceService)
    encoder = SimpleNamespace(eval=lambda: None, encode=lambda x: torch.relu(x), W_dec=torch.eye(4))
    metadata = {"base_model": "org/name", "hookpoint": "layers.0", "source": "huggingface"}
    service.load_external_sae_model = lambda sae_id, device: (encoder, SimpleNamespace(d_hidden=4), metadata)
    service.load_hf_model = lambda name, device: (model, tokenizer)

    class tokenizer:
        def __new__(cls, text, return_tensors):
            return {"input_ids": torch.ones(1, len(text), dtype=torch.long)}

        decode = staticmethod(lambda ids: "a")

    (tmp_path / "mine").mkdir()
    monkeypatch.setattr(sae, "EXTERNAL_SAES_ROOT", str(tmp_path))
    monkeypatch.setattr(sae, "get_service", lambda: service)
    monkeypatch.setenv("SAE_API_SECRET", "secret")
    client = TestClient(sae.web_app, headers={"X-API-Secret": "secret"})
    ask = {
        "/sae/external/analyze": {"sae_id": "mine"}, "/sae/compare": {"external_id_a": "mine", "external_id_b": "mine"},
        "/sae/compare-layers": {"external_id_a": "mine", "external_id_b": "mine"},
    }
    for path, body in ask.items():
        model.read.clear()
        answer = client.post(path, json={**body, "text": "a" * 50}).json()
        assert model.read and set(model.read) == {8} and "error" not in answer, (path, answer)
    # One whose layers aren't where the others have them is never run: nothing of it could be read
    model = _BaseModel(layers=False)
    assert "error" in client.post("/sae/compare-layers", json={**ask["/sae/compare-layers"], "text": "a" * 50}).json() and not model.read


# A container whose GPU is gone

@pytest.fixture()
def gpu(monkeypatch):
    """A GPU that answers, has no memory left, or is gone; `stopped` counts how often the container was told to take no more requests."""
    import modal.experimental

    state = SimpleNamespace(error=None, stopped=0)
    ones = torch.ones

    def on_the_gpu(*shape, device=None, **kwargs):
        if device == "cuda" and state.error is not None:
            raise state.error
        return ones(*shape, **kwargs)

    def stop():
        state.stopped += 1

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "ones", on_the_gpu)
    monkeypatch.setattr(modal.experimental, "stop_fetching_inputs", stop)
    return state


GONE = RuntimeError("CUDA error: device-side assert triggered")


def test_a_container_whose_gpu_is_gone_takes_no_more_requests(worker, gpu, monkeypatch):
    fails = {"model_id": "none", "owner_id": 1, "version": "v1"}
    works = {**MINE, "prompt": KNOWN, "max_tokens": 1}
    for error, stops in ((None, 0), (torch.cuda.OutOfMemoryError("CUDA out of memory"), 0), (RuntimeError("CUDA error: out of memory"), 0), (GONE, 1)):
        for name in ("generate_stream", "score_probe"):
            gpu.error, gpu.stopped = error, 0
            with pytest.raises(FileNotFoundError):
                worker.run(name, **fails, **_runs(KNOWN)[name])
            assert gpu.stopped == stops, (name, error)
    # Only a request that failed asks: looking costs the others nothing
    gpu.stopped = 0
    worker.run("generate_stream", **works)
    assert gpu.stopped == 0

    # An error of another kind while the GPU starts, and a container that came up without one: gone as well
    import modal
    from core import gpu as looks

    gpu.error = Exception("CUDA call failed lazily at initialization")
    assert not looks.answers()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert looks.answers()
    monkeypatch.setattr(modal, "is_local", lambda: False)
    assert not looks.answers()


def test_every_request_of_the_inference_worker_is_looked_after():
    import services.modal_inference as mi

    methods = {name: f for name, f in vars(mi._InferenceWorker).items() if type(f).__name__.endswith("PartialFunction") and name != "setup"}
    assert {"generate_stream", "train_probes", "diff_patch"} <= set(methods)
    for name, method in methods.items():
        # (what the tests, Modal and @_method each put around it)
        made, around = method._get_raw_f(), set()
        while made is not None:
            around.add((made.__code__.co_name, made.__code__.co_filename))
            made = getattr(made, "__wrapped__", None)
        assert ("run", mi._method.__code__.co_filename) in around, f"{name} isn't made with @_method"


def test_the_other_gpu_services_look_too(gpu, monkeypatch):
    import services.modal_circuits as circuits
    import services.modal_feature_stats as stats
    import services.modal_sae_inference as sae

    gpu.error = GONE
    for module in (circuits, stats):
        monkeypatch.setattr(module, "progress_dict", {})
    worker = object.__new__(circuits._CircuitWorker)
    circuits._CircuitWorker.__dict__["setup"]._get_raw_f()(worker)
    worker._get = lambda *args: (_ for _ in ()).throw(GONE)
    traced = circuits._CircuitWorker.__dict__["trace"]._get_raw_f()(worker, "job", "gemma-3-270m", None, "The capital")
    assert (traced["status"], traced["error"], gpu.stopped) == ("failed", "The graph couldn't be built", 1)
    with pytest.raises(RuntimeError):
        circuits._CircuitWorker.__dict__["intervene"]._get_raw_f()(worker, "gemma-3-270m", None, [1, 2], 3, [[0, 1, 2]])
    assert gpu.stopped == 2

    monkeypatch.setattr(stats, "saes_volume", SimpleNamespace(reload=lambda: None))
    monkeypatch.setattr(stats, "_load_target", lambda model_id: (_ for _ in ()).throw(GONE))
    built = stats._run("job", "nano", {"kind": "ozera", "model": "nano", "layer": 0}, "", 0, "openwebtext", 1000, 0)
    assert (built["status"], built["error"], gpu.stopped) == ("failed", "The atlas job failed", 3)
    gpu.error = None
    monkeypatch.setattr(stats, "_load_target", lambda model_id: (_ for _ in ()).throw(RunRefused("it has a token it doesn't know")))
    assert stats._run("job", "nano", {"kind": "ozera", "model": "nano", "layer": 0}, "", 0, "openwebtext", 1000, 0)["error"] == "it has a token it doesn't know"
    gpu.error = GONE

    # The SAE service answers its errors as JSON: it looks after every request that used the GPU
    from fastapi.testclient import TestClient

    monkeypatch.setenv("SAE_API_SECRET", "secret")
    client = TestClient(sae.web_app, headers={"X-API-Secret": "secret"})
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    assert client.get("/sae/external/feature", params={"sae_id": ""}).json() == {"error": "No sae_id provided."} and gpu.stopped == 3
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    client.get("/sae/external/feature", params={"sae_id": ""})
    assert gpu.stopped == 4


def test_every_route_shows_why_a_run_was_refused(monkeypatch):
    """The labs' own errors and the worker's are one family: what the sender reads in production is the sentence, not "Invalid request"."""
    import api.attribution
    import api.diff
    from api import error_utils

    monkeypatch.setattr(error_utils, "_IS_PRODUCTION", True)
    for module in (api.attribution, api.diff):
        refused = module._run_errors("model diff")(RunRefused("mine doesn't know one of this text's tokens"))
        assert (refused.status_code, refused.detail) == (400, "mine doesn't know one of this text's tokens")


# Room on the GPU

GB = 1e9
# What each of the larger GPU's models takes in half precision
LARGE = {"smollm3-3b": 6.15, "smollm3-3b-it": 6.15, "qwen3-4b": 8.04, "qwen3-4b-it": 8.04}


class _Card:
    """A GPU's memory: what is put on it stays as long as something holds it, and what doesn't fit raises what PyTorch raises."""

    def __init__(self, size: float):
        self.size, self.held = size, {}

    def put(self, thing, size: float):
        if self.free() < size:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        self.held[id(thing)] = size
        weakref.finalize(thing, self.held.pop, id(thing))
        return thing

    def free(self) -> float:
        return self.size - sum(self.held.values())


class _Loader:
    """An open-weight model as the worker caches it."""


@pytest.fixture()
def card(monkeypatch):
    from core import gpu

    made = _Card(23.2 * GB)
    monkeypatch.setattr(gpu, "free_bytes", made.free)
    monkeypatch.setattr(gpu, "own_bytes", lambda: made.size)
    return made


@pytest.fixture()
def large(worker, card, monkeypatch):
    """The larger GPU's worker, whose models take their real sizes; `loads` lists the loads, whether they worked or not."""
    loads = []

    def load(model_id):
        loads.append(model_id)
        # A load that fails has put some of it there already, which its error's frames hold, and refers to itself
        # (as transformers' does): only Python's collector finds it
        part = card.put(_Loader(), 1 * GB)
        try:
            loader = card.put(_Loader(), LARGE[model_id] * GB)
        except torch.cuda.OutOfMemoryError:
            part.itself = part
            raise
        del part
        worker.itself._os_loaders[model_id] = loader
        return loader

    monkeypatch.setattr(worker.itself, "_load_open_source_model", load)
    return SimpleNamespace(get=worker.itself._get_open_source_loader, cached=lambda: set(worker.itself._os_loaders), loads=loads, itself=worker.itself)


def test_a_full_gpu_makes_room_for_the_model_asked_for(large, card):
    """Three of the four large models fit: the fourth takes the others' place, and a model in use stays whole for the run that has it."""
    for model_id in ("smollm3-3b", "qwen3-4b", "smollm3-3b-it"):
        large.get(model_id)
    running = large.get("smollm3-3b")
    large.get("qwen3-4b-it")
    assert large.cached() == {"qwen3-4b-it"} and large.loads[-2:] == ["qwen3-4b-it"] * 2
    assert card.free() == pytest.approx((23.2 - 8.04 - 6.15) * GB), "only the model in use is still there beside the new one"

    # Asked for again it is the one that is running, not a second copy; once nobody has it, it is loaded again
    assert large.get("smollm3-3b") is running and len(large.loads) == 5
    large.itself._forget_models()
    del running
    assert card.free() == card.size and large.get("smollm3-3b") is not None and len(large.loads) == 6


def test_a_second_model_that_is_running_isnt_loaded_again(large, monkeypatch):
    """A comparison asks for room for its second model only if that isn't on the GPU already, in the cache or in another run."""
    running = large.get("qwen3-4b")
    large.itself._forget_models()
    monkeypatch.setattr(large.itself, "_probe_target", lambda model_id, *args: large.get(model_id))
    monkeypatch.setattr(large.itself, "_gpu_room", lambda *args: pytest.fail("the second model is there already"))
    assert large.itself._diff_targets("smollm3-3b", "qwen3-4b", None, None)[1] is running


def test_a_model_that_doesnt_fit_beside_the_runs_is_refused(large, card):
    running = [large.get("qwen3-4b"), large.get("qwen3-4b-it")]
    for _ in range(3):
        with pytest.raises(RunRefused, match="no room for this model or SAE beside the runs"):
            large.get("smollm3-3b")
    # What the failed loads had put there is gone, and what runs is still the one copy of itself
    assert len(card.held) == 2 and large.get("qwen3-4b") is running[0]


def test_customers_models_and_saes_make_room_too(worker, card, monkeypatch):
    itself = worker.itself
    itself._os_loaders["smollm-135m"] = card.put(_Loader(), 23 * GB)

    def load(model_id, owner_id, version):
        model = card.put(TransformerLM(SMALL), 1 * GB)
        itself._models[(model_id, owner_id, version)] = (model, SMALL)
        return model, SMALL

    monkeypatch.setattr(itself, "_load_model", load)
    model, config = itself._get_model("mine", 1, "v1")
    assert not itself._os_loaders and config is SMALL
    itself._forget_models()
    assert not itself._models and itself._get_model("mine", 1, "v1") == (model, SMALL), "the model a run holds is the one the next run gets"

    # An SAE; the last one kept goes first, as before
    import core.probes.sae as saes

    itself._probe_sae = ("/before", _Loader(), {})
    itself._os_loaders["smollm-135m"] = card.put(_Loader(), 22 * GB)
    monkeypatch.setattr(saes, "load_sae", lambda directory, hidden_dim, device: (card.put(_Loader(), 1 * GB), {"directory": directory}))
    monkeypatch.setattr(os.path, "exists", lambda path: True)
    sae, metadata = itself._load_probe_sae({"kind": "ozera", "model": "nano", "layer": 0}, 32, "cpu")
    assert not itself._os_loaders and itself._load_probe_sae({"kind": "ozera", "model": "nano", "layer": 0}, 32, "cpu")[0] is sae

    # Two models at once, for a comparison
    from core.diff.budget import DiffInputError

    itself._os_loaders["smollm-135m"] = card.put(_Loader(), 20 * GB)
    itself._gpu_room(15 * GB, "the second model")
    assert not itself._os_loaders
    itself._os_loaders["smollm-135m"] = card.put(_Loader(), 1 * GB)
    with pytest.raises(DiffInputError, match="no room for the second model"):
        itself._gpu_room(30 * GB, "the second model")
    assert itself._os_loaders, "what would never fit costs the others nothing"


def test_a_run_that_runs_out_of_memory_says_so_and_leaves_room(worker, card, monkeypatch):
    itself = worker.itself
    for name in ("generate_stream", "score_probe"):
        itself._os_loaders["smollm-135m"] = card.put(_Loader(), 20 * GB)
        monkeypatch.setattr(itself, "_get_model", lambda *a: card.put(_Loader(), 1 * GB) and card.put(_Loader(), 5 * GB))
        with pytest.raises(RunRefused, match="ran out of memory"):
            worker.run(name, **MINE, **_runs(KNOWN)[name])
        assert not itself._os_loaders and card.free() == card.size


class _Fits:
    """A loader whose generation takes what eager attention takes on the card."""

    def __init__(self, card, model_id: str):
        from core.open_source.qwen import QwenLoader

        self.loader = QwenLoader(model_id, device="cpu")
        weights = card.put(torch.nn.Parameter(torch.zeros(1)), 0)
        self.loader.model = SimpleNamespace(
            config=SimpleNamespace(head_dim=128), generate=self.generate,
            parameters=lambda: iter([SimpleNamespace(numel=lambda: int(LARGE[model_id] / 2 * GB), element_size=lambda: 2)]),
        )
        self.card, self.weights, self.passes = card, weights, []
        self.loader.tokenizer = SimpleNamespace(eos_token_id=0, convert_tokens_to_ids=lambda token: None, decode=lambda ids, **k: "", unk_token_id=None)

    def generate(self, input_ids, max_new_tokens, use_cache, **kwargs):
        c, tokens = self.loader.config, input_ids.shape[1] + (0 if use_cache else max_new_tokens)
        attention = self.card.put(_Loader(), 10.4 * c.num_heads * tokens ** 2 + 4 * c.num_layers * c.num_kv_heads * 128 * tokens)
        self.passes.append(tokens)
        del attention
        return torch.zeros(1, input_ids.shape[1] + max_new_tokens, dtype=torch.long)

    def ask(self, tokens: int, new: int = 1, use_cache: bool = True, captured: bool = False):
        inputs = SimpleNamespace(input_ids=torch.ones(1, tokens, dtype=torch.long))
        return self.loader._generate(inputs, new, 0.0, None, None, False, False, None, use_cache=use_cache, captured=captured)


def test_a_text_with_no_room_is_refused_with_the_length_that_fits(card):
    fits = _Fits(card, "qwen3-4b")
    made_room = []
    model, others = card.put(_Loader(), 8.04 * GB), [card.put(_Loader(), 12.3 * GB)]
    fits.loader.make_room = lambda: (made_room.append(True), others.clear())

    # A text for an empty card: the models nobody runs go, and it is read
    fits.ask(3000, new=200)
    assert made_room == [True] and fits.passes == [3000]
    # One that doesn't fit even then never reaches the GPU, and costs nobody their models
    with pytest.raises(RunRefused) as refused:
        fits.ask(9000)
    room = int(str(refused.value).split("room for about ")[1].split(" ")[0].replace(",", ""))
    assert "9,000 tokens long, and Qwen3 4B" in str(refused.value) and made_room == [True] and fits.passes == [3000]
    assert str(refused.value).endswith("Use a shorter one."), "waiting wouldn't help"
    # The length it names is one that works, and not much less than what does
    assert 6000 < room < 7000 and fits.ask(room) and fits.passes[-1] == room
    with pytest.raises(RunRefused):
        fits.ask(room + 2)

    # Without the cache every step reads the whole sequence: the new tokens count
    fits.ask(room - 500, new=499, use_cache=False)
    with pytest.raises(RunRefused):
        fits.ask(room - 500, new=520, use_cache=False)
    del model


def test_room_is_made_for_what_comes_after_a_text(card):
    """The cache of a long answer, and the capture of a visualized one: for them the idle models go, but none is refused (most answers end early)."""
    fits = _Fits(card, "qwen3-4b")
    weights = card.put(_Loader(), 8.04 * GB)
    for free, new, captured, goes in ((0.5, 100, False, False), (0.2, 2000, False, True), (2.0, 200, True, False), (0.9, 200, True, True)):
        others, made_room = [card.put(_Loader(), card.free() - free * GB)], []
        fits.loader.make_room, fits.loader._most_room = lambda: (made_room.append(True), others.clear()), (-float("inf"), float("inf"))
        assert fits.ask(100, new=new, captured=captured) and bool(made_room) == goes, (free, new, captured)
        others.clear()
    # Beside a run that takes nearly all of it the answer is tried, all the same; and the idle models don't go for
    # one that wouldn't fit without them either
    running = card.put(_Loader(), card.free() - 0.2 * GB)
    fits.loader.make_room = lambda: pytest.fail("nothing is won by it")
    fits.loader._most_room = (float("inf"), 0.2 * GB)
    assert fits.ask(100, new=2000) and running
    del running
    others = card.put(_Loader(), card.free() - 2 * GB)
    fits.loader._most_room = (-float("inf"), float("inf"))
    assert fits.ask(100, new=6000, captured=True) and others and weights


def test_nobody_makes_the_others_models_go_again_and_again(card, monkeypatch):
    """A text that would fit but for what is running lets the idle models go once; asked again it is refused, and they stay."""
    from core.open_source import base

    now = [1000.0]
    monkeypatch.setattr(base, "time", SimpleNamespace(monotonic=lambda: now[0]))
    fits, went = _Fits(card, "qwen3-4b"), []
    kept = [card.put(_Loader(), 8.04 * GB), card.put(_Loader(), 6.15 * GB)]
    idle = [card.put(_Loader(), 6.15 * GB)]
    fits.loader.make_room = lambda: (went.append(True), idle.clear())
    for seconds, times in ((0, 1), (5, 1), (30, 1), (61, 2)):
        now[0] += seconds
        idle.clear()
        idle.append(card.put(_Loader(), 6.15 * GB))
        with pytest.raises(RunRefused, match="or try again in a few minutes"):
            fits.ask(5900)
        assert len(went) == times, seconds
    # A text that fits beside what is running isn't held up by it
    idle.clear()
    idle.append(card.put(_Loader(), 6.15 * GB))
    assert fits.ask(4500) and len(went) == 3 and kept


def test_a_pass_that_runs_out_of_memory_after_all_holds_nothing(card):
    """Another request can take the room between the look and the pass: the error lets go of what the pass had put there."""
    fits = _Fits(card, "qwen3-4b")
    before = card.free()

    def generate(*args, **kwargs):
        half = card.put(_Loader(), 10 * GB)
        card.put(_Loader(), 20 * GB)
        return half

    fits.loader.model.generate, made_room = generate, []
    fits.loader.make_room = lambda: made_room.append(True)
    with pytest.raises(RunRefused, match="no memory left for this text right now") as refused:
        fits.ask(100)
    assert card.free() == before and refused.value.__context__ is None and made_room, "and the next try finds more room"


def test_what_a_gpu_has_left(monkeypatch):
    """What its driver has free and what torch holds but doesn't use; and all of it is given back after Python's collector has run."""
    from core import gpu

    done = []
    numbers = {"mem_get_info": (3 * GB, 24 * GB), "memory_reserved": 20 * GB, "memory_allocated": 15 * GB, "is_available": True, "empty_cache": None}
    for name, value in numbers.items():
        monkeypatch.setattr(torch.cuda, name, lambda value=value, name=name: (done.append(name), value)[1])
    monkeypatch.setattr(gpu.gc, "collect", lambda: done.append("collect"))
    assert (gpu.free_bytes(), gpu.own_bytes()) == (8 * GB, 23 * GB)
    done.clear()
    gpu.release()
    assert [d for d in done if d != "is_available"] == ["collect", "empty_cache"]


def test_a_model_the_worker_loads_can_ask_for_room(worker, card, monkeypatch):
    """What the check above calls: every cached model goes but the one that asks."""
    from core import open_source

    loader = _Loader()
    loader.load, loader.model = lambda path: None, SimpleNamespace(get_input_embeddings=lambda: torch.nn.Embedding(10, 4))
    monkeypatch.setattr(open_source, "get_loader_for_model", lambda model_id: loader)
    itself = worker.itself
    itself._get_open_source_loader("smollm-135m")
    itself._os_loaders["qwen3-0.6b"], itself._probe_sae = _Loader(), ("/sae", _Loader(), {})
    itself._get_model("mine", 1, "v1")
    loader.make_room()
    assert itself._os_loaders == {"smollm-135m": loader} and not itself._models and itself._probe_sae is None


def test_a_model_is_on_the_gpu_once(large, card, monkeypatch):
    """However it was let go of: between two reads of the caches, for a newer version, or while a comparison looks for its second model."""
    itself = large.itself
    running = large.get("qwen3-4b")
    # Another request asks in the middle of making room, when the caches are empty already
    from core import gpu

    monkeypatch.setattr(gpu, "release", lambda: asked.append(large.get("qwen3-4b")))
    asked = []
    itself._forget_models()
    assert asked == [running] and len(large.loads) == 1

    monkeypatch.setattr(itself, "_probe_target", lambda model_id, *args: large.get(model_id))
    monkeypatch.setattr(itself, "_gpu_room", lambda *args: pytest.fail("the second model is there already"))
    monkeypatch.setattr(gpu, "release", lambda: None)
    itself._forget_models()
    assert itself._diff_targets("qwen3-4b", "qwen3-4b", None, None) == (running, running)


def test_a_visualized_text_asks_for_its_captures_room(small_open_model, monkeypatch):
    asked, room = [], small_open_model._check_room
    monkeypatch.setattr(small_open_model, "_check_room", lambda *args: (asked.append(args[-1]), room(*args)))
    small_open_model.generate("ab", max_new_tokens=1)
    small_open_model.generate_with_activations("ab", max_new_tokens=1)
    assert asked == [False, True]


def test_the_worker_loads_a_model_beside_others(worker, monkeypatch):
    """While it does, what another request makes keeps its own precision (core.open_source.base.precision_of_its_own)."""
    from core import open_source
    from tests.test_shared_models import _in_another_thread

    loader, others = _Loader(), []

    def load(path):
        before = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        others.append(_in_another_thread(lambda: torch.zeros(1)).dtype)
        torch.set_default_dtype(before)

    loader.load, loader.model = load, SimpleNamespace(get_input_embeddings=lambda: torch.nn.Embedding(10, 4))
    monkeypatch.setattr(open_source, "get_loader_for_model", lambda model_id: loader)
    try:
        worker.itself._get_open_source_loader("smollm-135m")
    finally:
        torch.set_default_dtype(torch.float32)
    assert others == [torch.float32]


def test_a_container_has_imported_everything_before_its_first_requests():
    """Several of them importing a package and its parts side by side could fail one: only modules that import nothing of core's are left to them."""
    ran = subprocess.run([sys.executable, "-c", """
import ast, inspect, os, sys
from services import modal_inference as mi
raw = mi._InferenceWorker.__dict__["setup"]._get_raw_f()
raw(object.__new__(mi._InferenceWorker))
sources = {mi.__file__} | {m.__file__ for name, m in list(sys.modules.items()) if name.startswith("core.")}
later = set()
for source in sources:
    for function in ast.walk(ast.parse(open(source, encoding="utf-8").read())):
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for node in ast.walk(function):
                if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").startswith("core"):
                    names = [node.module] if node.module != "core" else [f"core.{a.name}" for a in node.names]
                    later |= {".".join(name.split(".")[:2]) for name in names}
print(len(sources) > 40, sorted(name for name in later if name not in sys.modules and os.path.isdir(name.replace(".", "/"))))
"""], cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), capture_output=True, text=True, timeout=120)
    assert ran.stdout.split("\n")[0] == "True []", ran.stdout + ran.stderr
