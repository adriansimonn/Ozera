"""
What a GPU worker does with a request its GPU couldn't take, on the worker's own methods run on the
CPU: words and numbers that would end the container's GPU for everyone are refused before it sees
them, and a container whose GPU is gone takes no more requests.
Run from backend/: python -m pytest tests/test_worker_requests.py
"""

import inspect
import os
import sys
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
    """A customer's model can have fewer tokens than the tokenizer: such a text is an error of its own request, with a sentence for the sender."""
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
        """A letter a token (its code), and '#' one the model has no row for, as Gemma 3's tokenizer has for images."""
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


def test_every_model_a_container_loads_is_checked(monkeypatch):
    """An atlas job's models and the SAE service's, as well as the inference worker's."""
    import services.modal_feature_stats as stats
    import services.modal_sae_inference as sae
    from core import open_source
    from core.probes import runner

    table = torch.nn.Embedding(10, 4)
    loader = SimpleNamespace(load=lambda path: None, model=SimpleNamespace(get_input_embeddings=lambda: table))
    monkeypatch.setattr(open_source, "get_loader_for_model", lambda model_id: loader)
    monkeypatch.setattr(runner, "OpenSourceTarget", lambda loader: loader)
    stats._load_target("smollm-135m")
    with pytest.raises(RunRefused):
        table(torch.tensor([[10]]))

    table = torch.nn.Embedding(10, 4)
    model = SimpleNamespace(eval=lambda: None, get_input_embeddings=lambda: table, config=SimpleNamespace(max_position_embeddings=8))
    transformers = SimpleNamespace(
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda name, **k: model),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda name, **k: None),
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    cache = SimpleNamespace(get=lambda key, load: load())
    service = object.__new__(sae.SAEInferenceService)
    service._models = cache
    service.load_hf_model("org/name", "cpu")
    with pytest.raises(RunRefused):
        table(torch.tensor([[10]]))
    # A base model with fewer positions than a text is read to
    assert sae._tokens_read(model) == 8 and sae._tokens_read(SimpleNamespace(config=SimpleNamespace())) == 256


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


def test_a_container_whose_gpu_is_gone_takes_no_more_requests(worker, gpu):
    fails = {"model_id": "none", "owner_id": 1, "version": "v1"}
    works = {**MINE, "prompt": KNOWN, "max_tokens": 1}
    for error, stops in ((None, 0), (torch.cuda.OutOfMemoryError("CUDA out of memory"), 0), (GONE, 1)):
        for name in ("generate_stream", "score_probe"):
            gpu.error, gpu.stopped = error, 0
            with pytest.raises(FileNotFoundError):
                worker.run(name, **fails, **_runs(KNOWN)[name])
            assert gpu.stopped == stops, (name, error)
    # Only a request that failed asks: looking costs the others nothing
    gpu.stopped = 0
    worker.run("generate_stream", **works)
    assert gpu.stopped == 0


def test_every_request_of_the_inference_worker_is_looked_after():
    import services.modal_inference as mi

    methods = {name: f for name, f in vars(mi._InferenceWorker).items() if type(f).__name__.endswith("PartialFunction") and name != "setup"}
    assert {"generate_stream", "train_probes", "diff_patch"} <= set(methods)
    for name, method in methods.items():
        code = method._get_raw_f().__wrapped__.__code__
        assert (code.co_name, code.co_filename) == ("run", mi._method.__code__.co_filename), f"{name} isn't made with @_method"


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

    # The SAE service answers its errors as JSON: it looks after every request that used the GPU
    from fastapi.testclient import TestClient

    monkeypatch.setenv("SAE_API_SECRET", "secret")
    client = TestClient(sae.web_app, headers={"X-API-Secret": "secret"})
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    assert client.get("/sae/external/feature", params={"sae_id": ""}).json() == {"error": "No sae_id provided."} and gpu.stopped == 3
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    client.get("/sae/external/feature", params={"sae_id": ""})
    assert gpu.stopped == 4


def test_every_route_shows_why_a_run_was_refused():
    """The labs' own errors and the worker's are one family: what the sender reads is the sentence, not "Invalid request"."""
    import api.attribution
    import api.diff

    for module in (api.attribution, api.diff):
        refused = module._run_errors("model diff")(RunRefused("mine doesn't know one of this text's tokens"))
        assert (refused.status_code, refused.detail) == (400, "mine doesn't know one of this text's tokens")
