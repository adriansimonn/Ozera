"""
Requests that share one loaded model on a worker container, each on a thread of its own: what one
of them does to the model (patches, steering, reading it for a lab) never shows in another's result.
Run from backend/: python -m pytest tests/test_shared_models.py
"""

import os
import sys
import threading
from contextlib import contextmanager

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.transformer.config import TransformerConfig  # noqa: E402
from core.transformer.model_torch import TransformerLM  # noqa: E402
from tests.test_attribution import _local_worker  # noqa: E402,F401  (the worker's own methods, on the CPU)

CONFIG = TransformerConfig(vocab_size=50257, d_model=32, num_layers=3, num_heads=4, d_ff=64, max_seq_len=128, initializer_range=0.3)
WIDTH = CONFIG.d_model
TEXTS = [f"The {thing} is {state} today" for thing in ("harbor", "station", "garden", "market") for state in ("open", "closed", "busy")]
LABELS = [0, 1, 1] * 4
CONCEPT = {
    "name": "Days", "values": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    "structure": "cyclic", "templates": ["Today is {x}", "See you on {x}", "It rained on {x}", "She called on {x}"],
}
PAIRS = {"rows": [
    {"clean": "The capital of France is", "corrupted": "The capital of Spain is", "correct": " Paris", "incorrect": " Madrid", "group": None},
    {"clean": "The capital of Italy is", "corrupted": "The capital of Japan is", "correct": " Rome", "incorrect": " Tokyo", "group": None},
]}
PROBE = {"layer": 1, "weights": [0.1] * WIDTH, "bias": 0.0, "pooling": "mean"}


def _in_another_thread(work):
    """What work() gives when another request's thread runs it."""
    outcome = {}

    def run():
        try:
            outcome["value"] = work()
        except BaseException as e:
            outcome["error"] = e

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


@contextmanager
def _half_added_hooks(model):
    """
    The model as another thread finds it while a hook that takes keyword arguments is being added or
    removed: PyTorch keeps the hook and the note that it takes them apart, and changes one after the other.
    """
    notes = [(m._forward_pre_hooks_with_kwargs, dict(m._forward_pre_hooks_with_kwargs)) for m in model.modules()]
    for kept, _ in notes:
        kept.clear()
    try:
        yield
    finally:
        for kept, before in notes:
            kept.update(before)


def _model(seed: int) -> TransformerLM:
    torch.manual_seed(seed)
    return TransformerLM(CONFIG).eval()


@pytest.fixture(scope="module")
def shared():
    """(run a worker method on the CPU, the model its requests share)"""
    import services.modal_inference as mi

    worker = object.__new__(mi._InferenceWorker)
    mi._InferenceWorker.__dict__["setup"]._get_raw_f()(worker)
    model = _model(0)
    worker._models[("nano", None, None)] = (model, CONFIG)
    worker._models[("tuned", 1, "v1")] = (_model(1), CONFIG)
    return lambda name, **kwargs: mi._InferenceWorker.__dict__[name]._get_raw_f()(worker, **kwargs), model


def _patch(**patch):
    def experiment(run):
        result = run(
            "run_patching_experiment", model_id="nano", source_prompt="The ferry left the harbor at dawn", target_prompt="The train left the station at dusk",
            patches=[{"layer": 1, "patch_type": "attention", **patch}], max_tokens=3,
        )
        return {key: value for key, value in result.items() if key != "source_activation_id"}
    return experiment


def _probe_texts(run, name, **more):
    return run(name, model_id="nano", texts=TEXTS, labels=LABELS, n_train=8, n_test=4, train_groups=list(range(8)), **more)


def _diff(name, **more):
    return lambda run: run(name, base_id="nano", other_id="tuned", owner_id=1, version="v1", **more)


# Every kind of run that touches the model it reads
RUNS = {
    "heads switched off": _patch(heads=[0, 2], intervention_type="zero_ablate"),
    "heads averaged": _patch(heads=[1], intervention_type="mean_ablate"),
    "heads patched": _patch(heads=[0, 1], intervention_type="patch"),
    "neurons switched off": _patch(patch_type="mlp", neurons=[0, 5, 9], intervention_type="zero_ablate"),
    "neurons patched": _patch(layer=0, patch_type="mlp", neurons=[3, 4], intervention_type="patch"),
    "a whole activation patched": _patch(intervention_type="patch"),
    "probe training": lambda run: _probe_texts(run, "train_probes"),
    "probe scoring": lambda run: run("score_probe", model_id="nano", texts=TEXTS[:2], **PROBE),
    "probe ablation": lambda run: _probe_texts(run, "ablate_probe", layer=1, direction=[1.0] + [0.1] * (WIDTH - 1), pooling="mean", method="logistic"),
    "steering": lambda run: run(
        "steer_probe", model_id="nano", prompt="The weather is", vector=[1.0] + [0.2] * (WIDTH - 1), alphas=[2.0], ablate=True, max_tokens=3, controls=1, **PROBE,
    ),
    "concept geometry": lambda run: run("concept_geometry", model_id="nano", concept=CONCEPT),
    "steering along a shape": lambda run: run(
        "steer_manifold", model_id="nano", concept=CONCEPT, position=1, dims=2, source=0, target_value=3, eval_template="The day after {x} is", steps=4,
    ),
    "attribution": lambda run: run("attribution_sweep", model_id="nano", pairs=PAIRS),
    "exact patching": lambda run: run("attribution_verify", model_id="nano", pairs=PAIRS, cells=[
        {"kind": "head", "layer": 1, "head": 0}, {"kind": "resid", "layer": 0, "position": 3}, {"kind": "mlp", "layer": 1, "position": 3},
    ]),
    "component ablation": lambda run: run(
        "attribution_ablate", model_id="nano", pairs=PAIRS, components=[{"kind": "head", "layer": 1, "head": 0}], methods=["zero", "mean", "resample"],
    ),
    "two models' layers": _diff("diff_layers", texts=TEXTS),
    "two models' directions": _diff("diff_directions", texts=TEXTS, layer=1),
    "one model patched into the other": _diff("diff_patch", prompt="The train left the station", donor="base"),
}


def _same(a, b) -> bool:
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, torch.Tensor):
        return torch.equal(torch.nan_to_num(a), torch.nan_to_num(b))
    return a == b or (a != a and b != b)


@pytest.mark.parametrize("kind", RUNS)
def test_two_runs_on_one_model_leave_each_other_alone(shared, kind):
    """While the run works, another request's passes go through the same model: both get what they get alone."""
    run, model = shared
    ids = torch.tensor([[464, 3797, 3332, 319, 262, 2603, 290, 11687, 262, 3290, 1497]])

    def other_request():
        with torch.no_grad():
            return model(ids, capture_activations=True)

    alone, others_alone = RUNS[kind](run), other_request()
    # A patched generation calls the blocks' parts, not the blocks
    mine, places, passes = threading.get_ident(), {*model.blocks, *(block.ln1 for block in model.blocks)}, []

    def in_between(module, args):
        if threading.get_ident() == mine and module in places and len(passes) < 80:
            passes.append(_in_another_thread(other_request))
            with _half_added_hooks(model):
                passes.append(_in_another_thread(other_request))

    handle = torch.nn.modules.module.register_module_forward_pre_hook(in_between)
    try:
        together = RUNS[kind](run)
    finally:
        handle.remove()
    assert passes, "the run never used the model"
    assert all(_same(p, others_alone) for p in passes), "the other request's result changed"
    assert _same(together, alone), "the run's own result changed"


def test_a_steering_run_draws_from_a_seed_of_its_own(shared):
    """
    Above temperature 0 every column draws the same random numbers, whoever else samples on the
    container meanwhile, so a steer too small to matter changes nothing.
    """
    run, _ = shared

    def steer(meanwhile=None):
        drawn, own = torch.multinomial, threading.get_ident()

        def draw(*args, **kwargs):
            if meanwhile is not None and threading.get_ident() == own:
                _in_another_thread(meanwhile)
            return drawn(*args, **kwargs)

        torch.multinomial = draw
        try:
            return run(
                "steer_probe", model_id="nano", prompt="The weather is", vector=[1e-6] * WIDTH, alphas=[1.0], max_tokens=12, temperature=1.0, seed=7, controls=1, **PROBE,
            )
        finally:
            torch.multinomial = drawn

    alone, beside = steer(), steer(lambda: torch.rand(3))
    assert _same(beside, alone) and alone["generations"][0]["generated_tokens"] == 12
    assert [g["tokens_changed"] for g in alone["generations"] + alone["controls"]] == [0, 0, 0]


def test_a_steering_run_keeps_the_texts_its_seed_always_gave(shared):
    """A generator of its own gives what seeding the process's gave: a run made again reads the same."""
    run, model = shared
    result = run("steer_probe", model_id="nano", prompt="The weather is", vector=[1.0] + [0.0] * (WIDTH - 1), alphas=[500.0], max_tokens=12, temperature=0.8, seed=11, **PROBE)
    from core.tokenizer import get_tokenizer

    tokenizer = get_tokenizer()
    ids = torch.tensor([tokenizer.encode("The weather is")])
    torch.manual_seed(11)
    before, _ = model.generate_with_patches(ids, {}, max_new_tokens=12, temperature=0.8)
    assert result["generations"][0]["text"] == tokenizer.decode(before[0, ids.shape[1]:].tolist())
    assert result["generations"][1]["tokens_changed"] > 0
