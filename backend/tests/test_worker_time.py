"""
A GPU worker's requests end before Modal's time limit: they wait for each other only as long as they
have time, runs look at the clock before every pass through a model, and a text that has to end
keeps what it has.
Run from backend/: python -m pytest tests/test_worker_time.py
"""

import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import deadline  # noqa: E402
from core.input_guard import RunRefused, check_model_input  # noqa: E402
from core.transformer.model_torch import TransformerLM  # noqa: E402
from tests.test_shared_models import CONFIG, RUNS, _model  # noqa: E402
from tests.test_worker_requests import KNOWN, MINE, _runs, small_open_model, worker  # noqa: E402, F401


class _Clock:
    """The time as the worker's code reads it, moved by hand: a pass through a model takes `a_pass` seconds."""

    def __init__(self, monkeypatch, a_pass: float):
        import services.modal_inference as mi

        self.now, self.a_pass, self.passes = 1000.0, a_pass, 0
        for module in (deadline, mi):
            monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: self.now, time=time.time, sleep=time.sleep))

    def passed(self, *args) -> None:
        self.passes += 1
        self.now += self.a_pass


@pytest.fixture()
def clocked(monkeypatch):
    """(run a worker method on two small models a container has loaded, its clock): 1,000 seconds to a request, 400 to a pass, a text to a batch."""
    import core.probes.runner as runner
    import services.modal_inference as mi

    batches, to = runner._batches, torch.Tensor.to
    monkeypatch.setattr(runner, "_batches", lambda encoded, tokens: batches(encoded, 1))
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: to(self, *("cpu" if x == "cuda" else x for x in a), **k))

    made = object.__new__(mi._InferenceWorker)
    mi._InferenceWorker.__dict__["setup"]._get_raw_f()(made)
    monkeypatch.setitem(mi.TIME_LIMIT_SECONDS, "l4", 1000 + mi.DEADLINE_MARGIN_SECONDS)
    clock = _Clock(monkeypatch, 400)
    for key, seed in ((("nano", None, None), 0), (("tuned", 1, "v1"), 1)):
        model = _model(seed)
        check_model_input(model.token_embedding, key[0], CONFIG.max_seq_len)
        model.token_embedding.register_forward_hook(clock.passed)
        made._models[key] = (model, CONFIG)
    return lambda name, **kwargs: mi._InferenceWorker.__dict__[name]._get_raw_f()(made, **kwargs), clock


@pytest.mark.parametrize("kind", RUNS)
def test_every_run_ends_at_its_deadline(clocked, kind):
    """Whatever its estimate said, and those without one too: no pass starts past the deadline."""
    run, clock = clocked
    clock.a_pass = 0
    RUNS[kind](run)
    clock.passes, passes, clock.a_pass = 0, clock.passes, 400
    if passes <= 3:
        assert kind in ("attribution", "probe scoring"), "a run of no more than three passes"
        RUNS[kind](run)
        return
    with pytest.raises(RunRefused, match="reached the GPU worker's time limit"):
        RUNS[kind](run)
    assert clock.passes == 3


def test_a_requests_deadline_is_its_own(monkeypatch):
    """Set for the thread that runs it, at every step of a stream, and gone when it is done: the thread serves other requests."""
    import services.modal_inference as mi

    clock = _Clock(monkeypatch, 0)
    seen = []

    class Worker:
        gpu_tier = "l4"
        _forget_models = None

        @mi._method
        def call(self):
            seen.append(deadline.left())

        @mi._method
        def stream(self):
            for item in range(3):
                seen.append(deadline.left())
                yield item

        @mi._method
        def fails(self):
            raise ValueError("no")

    worker, raw = Worker(), lambda name: Worker.__dict__[name]._get_raw_f()  # noqa: E731
    most = mi.TIME_LIMIT_SECONDS["l4"] - mi.DEADLINE_MARGIN_SECONDS
    raw("call")(worker)
    assert seen == [most] and deadline.left() == float("inf")
    items = raw("stream")(worker)
    for _ in range(3):  # each step on a thread of its own, as a test's client takes them
        thread = threading.Thread(target=lambda: next(items))
        thread.start()
        thread.join()
        clock.now += 100
        assert deadline.left() == float("inf")
    assert seen[1:] == [most, most - 100, most - 200] and list(items) == []
    with pytest.raises(ValueError):
        raw("fails")(worker)
    assert deadline.left() == float("inf")
    assert all(0 < mi.DEADLINE_MARGIN_SECONDS < seconds for seconds in mi.TIME_LIMIT_SECONDS.values())


@pytest.fixture()
def hurried(worker, monkeypatch):  # noqa: F811
    """The worker with 0.4 seconds to a request, and nothing held back for the ends of texts."""
    import services.modal_inference as mi

    monkeypatch.setitem(mi.TIME_LIMIT_SECONDS, "l4", mi.DEADLINE_MARGIN_SECONDS + 0.4)
    monkeypatch.setattr(mi, "TEXT_MARGIN_SECONDS", 0)
    monkeypatch.setattr(mi, "CAPTURED_TEXT_MARGIN_SECONDS", 0)
    return worker


def test_no_load_starts_that_couldnt_end_in_time(worker, monkeypatch):  # noqa: F811
    """A load can't be ended: not after a long wait for others' loads, and not a second time after one that found no room."""
    from core.probes.budget import MODEL_LOAD_SECONDS

    itself, clock, loads = worker.itself, _Clock(monkeypatch, 0), []

    def load(*key):
        loads.append(key)
        clock.now += 15
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(itself, "_load_model", load)
    for seconds, tries in ((MODEL_LOAD_SECONDS["l4"] - 1, 0), (MODEL_LOAD_SECONDS["l4"] + 10, 1), (MODEL_LOAD_SECONDS["l4"] + 20, 2)):
        loads.clear()
        with deadline.until(clock.now + seconds):
            with pytest.raises(RunRefused, match="no room" if tries == 2 else "busy"):
                itself._get_model("mine", 1, "v1")
        assert len(loads) == tries


def _while_held(lock, work):
    """What work() raises while another request holds a lock, and how long it took."""
    taken, done = threading.Event(), threading.Event()

    def hold():
        with lock:
            taken.set()
            done.wait(20)

    thread = threading.Thread(target=hold)
    thread.start()
    taken.wait()
    began = time.monotonic()
    try:
        with pytest.raises(RunRefused, match="busy with other runs") as busy:
            work()
        return busy.value, time.monotonic() - began
    finally:
        done.set()
        thread.join()


def test_nobody_waits_for_others_past_their_time(hurried):
    """For the one lab run at a time, and for a model that is loading."""
    itself = hurried.itself
    itself._get_model("mine", 1, "v1")
    for lock, name, model in (
        (itself._probe_lock, "train_probes", MINE), (itself._load_lock, "score_probe", {**MINE, "version": "v2"}), (itself._load_lock, "generate_stream", {"model_id": "smollm-360m"}),
    ):
        _, waited = _while_held(lock, lambda: hurried.run(name, **model, **_runs(KNOWN)[name]))
        assert 0.3 < waited < 3, name
    assert itself._probe_lock.acquire(blocking=False) and itself._load_lock.acquire(blocking=False), "nothing is left held behind them"


def test_nobody_waits_for_an_open_weight_model_past_their_time(hurried, small_open_model, monkeypatch):  # noqa: F811
    import services.modal_inference as mi

    hurried.itself._os_loaders["smollm-135m"] = small_open_model
    probe = {"layer": 0, "weights": [0.1] * 32, "bias": 0.0}
    for name, more in (
        ("score_probe", {}), ("steer_probe", {}), ("run_patching_experiment", {}), ("generate_stream", {}), ("generate_with_activations", {}),
        ("generate_stream", {"probe": probe}), ("generate_with_activations_stream", {"probe": probe}),
    ):
        request = {**_runs("ab")[name], **more}
        _, waited = _while_held(small_open_model.lock, lambda: hurried.run(name, model_id="smollm-135m", **request))
        assert 0.3 < waited < 3, name
    # Nothing is left held behind them, and their turn comes when the others are done
    monkeypatch.setitem(mi.TIME_LIMIT_SECONDS, "l4", 300)
    assert hurried.run("generate_with_activations", model_id="smollm-135m", prompt="ab", max_tokens=1)["generated_tokens"] == 1


def _loader(generate=None):
    """An open-weight model's loader, whose generation is a stand-in."""
    from core.open_source.smollm import SmolLMLoader

    loader = SmolLMLoader("smollm-135m", device="cpu")
    loader.model, loader.tokenizer = object(), SimpleNamespace(decode=lambda ids, **kwargs: "")
    loader.encode_prompt = lambda prompt: SimpleNamespace(input_ids=torch.ones(1, 2, dtype=torch.long))
    loader._generate = generate
    return loader


def test_texts_have_their_turn_in_the_order_they_came():
    """Whoever has waited longest goes first: with a limit on the wait, it would be the one told that the worker is busy."""
    order = []

    def generate(inputs, new_tokens, *args, **kwargs):
        order.append(new_tokens)
        with loader.turn():  # (as the patching engine does, which holds the model already)
            time.sleep(0.02)
        return inputs.input_ids[0], "length"

    loader, threads = _loader(generate), []
    with loader.lock:
        for number in range(8):
            threads.append(threading.Thread(target=loader.generate, args=("ab", number)))
            threads[-1].start()
            while len(loader._line) <= number:
                time.sleep(0.005)
        # One that gives up leaves the line whole
        gave_up = []
        thread = threading.Thread(target=lambda: gave_up.append(loader.generate("ab", 99, should_stop=lambda: len(loader._line) > 8)))
        thread.start()
        thread.join()
        assert gave_up[0]["generated_tokens"] == 0
        time.sleep(0.7)  # each has looked at the clock meanwhile, at a moment of its own
    for thread in threads:
        thread.join()
    assert order == list(range(8)) and not loader._line


def test_a_text_stopped_while_it_waits_gives_up_its_place():
    from core.transformer.sampling import FINISH_STOP

    small_open_model, taken, done = _loader(), threading.Event(), threading.Event()

    def hold():
        with small_open_model.lock:
            taken.set()
            done.wait(20)

    thread = threading.Thread(target=hold)
    thread.start()
    taken.wait()
    began = time.monotonic()
    result = small_open_model.generate("ab", max_new_tokens=3, should_stop=lambda: time.monotonic() - began > 0.3)
    done.set()
    thread.join()
    assert (result["finish_reason"], result["generated_tokens"]) == (FINISH_STOP, 0) and small_open_model.lock.acquire(blocking=False)
    small_open_model.lock.release()


def test_a_text_whose_time_is_up_keeps_what_it_has(clocked, monkeypatch):
    """It ends early enough for its capture, which is a pass like any other, and says why it ended."""
    import services.modal_inference as mi

    run, clock = clocked
    clock.a_pass = 10
    for name in ("generate_stream", "generate_with_activations_stream"):
        monkeypatch.setitem(mi.TIME_LIMIT_SECONDS, "l4", mi.DEADLINE_MARGIN_SECONDS + 100)
        items = list(run(name, model_id="nano", prompt="The weather is", max_tokens=50, **({"report_usage": True} if name == "generate_stream" else {})))
        margin = mi.TEXT_MARGIN_SECONDS if name == "generate_stream" else mi.CAPTURED_TEXT_MARGIN_SECONDS
        assert items[-1]["finish_reason"] == "time" and items[-1]["generated_tokens"] == (100 - margin) // 10 + 1
    assert items[-1]["activations"] and len(items[-1]["tokens"]) == items[-1]["prompt_tokens"] + items[-1]["generated_tokens"]

    # One whose time was up before its first word (its model took that long to load) is an error, not an empty text,
    # and so is one with a few of the words it was to write
    get = mi._InferenceWorker._get_model
    for name, margin in (("generate_stream", mi.TEXT_MARGIN_SECONDS), ("generate_with_activations", mi.CAPTURED_TEXT_MARGIN_SECONDS)):
        for before, tokens, refused in ((95, 5, True), (100 - margin - 25, 40, True), (100 - margin - 25, 30, False)):
            monkeypatch.setattr(mi._InferenceWorker, "_get_model", lambda self, *args: (get(self, *args), setattr(clock, "now", clock.now + before))[0])
            ask = lambda: list(run(name, model_id="nano", prompt="The weather is", max_tokens=tokens))  # noqa: B023, E731
            if refused:
                with pytest.raises(RunRefused, match="busy"):
                    ask()
            else:
                assert ask()
    # (what it may write is what fits the model's window, whatever it was asked for)
    clock.a_pass = 1
    kept = run("generate_with_activations", model_id="nano", prompt="The weather is", max_tokens=1500, fit_to_limit=True)
    assert 20 < kept["generated_tokens"] < 30 and kept["finish_reason"] == "time"


def test_an_open_weight_text_is_measured_by_what_can_be_captured(worker, small_open_model, monkeypatch):  # noqa: F811
    import services.modal_inference as mi

    worker.itself._os_loaders["smollm-135m"], looks = small_open_model, []
    monkeypatch.setattr(small_open_model, "_capture_token_limit", lambda: 60)
    monkeypatch.setattr(mi._StopWatcher, "__call__", lambda self: (looks.append(1), "time" if len(looks) % 4 == 0 else None)[1])
    asked = {"model_id": "smollm-135m", "prompt": "ab" * 15, "max_tokens": 1500, "temperature": 0.0}
    assert worker.run("generate_with_activations", fit_to_limit=True, **asked)["generated_tokens"] == 3  # of 30
    with pytest.raises(RunRefused, match="busy"):
        worker.run("generate_stream", **asked)


def test_an_open_weight_text_knows_its_deadline_too(worker, small_open_model, monkeypatch):  # noqa: F811
    """It is made on a thread of its own, beside the one that streams it."""
    worker.itself._os_loaders["smollm-135m"], left = small_open_model, []
    small_open_model.model.get_input_embeddings().register_forward_pre_hook(lambda *args: left.append(deadline.left()))
    for name in ("generate_stream", "generate_with_activations"):
        worker.run(name, model_id="smollm-135m", prompt="ab", max_tokens=2)
    assert len(left) >= 5 and all(200 < seconds < 281 for seconds in left)


def test_nothing_watches_for_a_text_that_was_refused(worker, monkeypatch):  # noqa: F811
    """Also one whose model wasn't there yet when a probe was to read along."""
    import services.modal_inference as mi

    closed, close = [], mi._StopWatcher.close
    monkeypatch.setattr(mi, "stop_signals", SimpleNamespace(contains=lambda key: False, pop=lambda key, default: None))
    monkeypatch.setattr(mi._StopWatcher, "close", lambda self: (closed.append(self._key), close(self)))

    def full(model_id):
        raise RunRefused("no room")

    monkeypatch.setattr(worker.itself, "_get_open_source_loader", full)
    for name in ("generate_stream", "generate_with_activations_stream"):
        for probe in (None, {"layer": 0, "weights": [0.0], "bias": 0.0}):
            with pytest.raises(RunRefused, match="no room"):
                worker.run(name, model_id="smollm-135m", prompt="ab", stop_key=name, probe=probe)
    assert closed == ["generate_stream"] * 2 + ["generate_with_activations_stream"] * 2


def test_a_stopped_text_still_says_so(clocked, monkeypatch):
    import services.modal_inference as mi

    run, clock = clocked
    watcher = mi._StopWatcher
    monkeypatch.setattr(mi, "stop_signals", SimpleNamespace(contains=lambda key: True, pop=lambda key, default: None))
    monkeypatch.setattr(watcher, "__init__", _stopped_at_once(watcher.__init__))
    items = list(run("generate_stream", model_id="nano", prompt="The weather is", max_tokens=5, report_usage=True, stop_key="k"))
    assert items == [{"prompt_tokens": 3, "generated_tokens": 0, "finish_reason": "stop"}]


def _stopped_at_once(init):
    def made(self, *args):
        init(self, *args)
        self._stopped.wait(5)
    return made


def test_what_takes_long_between_passes_looks_too(monkeypatch):
    from core.diff.similarity import StreamSimilarity
    from core.probes.fitting import fit_logistic

    looks, look = [], deadline.check
    monkeypatch.setattr(deadline, "check", lambda *seconds: (looks.append(seconds), look(*seconds)))
    Z, y = torch.randn(2, 40, 5), (torch.arange(40) % 2).float()
    stats = StreamSimilarity(3, 5, False, torch.device("cpu"))
    for position in range(3):
        stats.add(0, position, Z[0], Z[1])
    for work, steps in ((lambda: fit_logistic(Z, y, 0.1), 3), (stats.alignment, 3)):
        looks.clear()
        work()
        assert len(looks) >= steps
        with deadline.until(time.monotonic() - 1):
            with pytest.raises(RunRefused, match="time limit"):
                work()


def test_long_comparisons_of_predictions_look_too(monkeypatch):
    """Between the parts of a text's tokens, whose whole vocabulary is compared after a pass has ended."""
    from core.diff import components
    from core.probes import ablation

    looks, look = [], deadline.check
    monkeypatch.setattr(deadline, "check", lambda *seconds: (looks.append(seconds), look(*seconds)))
    target = SimpleNamespace(logits=lambda hidden: hidden)
    monkeypatch.setattr(ablation, "KL_CHUNK", 2)
    ablation._prediction_shift(target, torch.randn(7, 5), torch.randn(7, 5))
    assert len(looks) == 4

    seen = {}
    for chunk in (1000, 2):
        monkeypatch.setattr(components, "KL_CHUNK", chunk)
        looks.clear()
        _tiny_directions()
        seen[chunk] = len(looks)
    assert seen[2] > seen[1000]


def _tiny_directions():
    from core import diff
    from core.probes.runner import OzeraTarget
    from core.tokenizer import get_tokenizer
    from tests.test_shared_models import TEXTS

    base, other = (OzeraTarget(_model(seed), CONFIG, get_tokenizer()) for seed in (0, 1))
    return diff.directions(base, other, "l4", ("a", "b"), TEXTS, 1)


def test_a_run_whose_estimate_no_longer_fits_isnt_started():
    """In every lab: it would take minutes of GPU time and end with nothing."""
    from core.attribution import budget as attribution
    from core.diff import budget as diff
    from core.geometry import budget as geometry
    from core.probes import budget as probes

    for lab in (attribution, diff, geometry, probes):
        with deadline.until(time.monotonic() + 60):
            lab.check_run_size("l4", "nano", 50)
            with pytest.raises(RunRefused, match="busy with other runs"):
                lab.check_run_size("l4", "nano", 70)
        lab.check_run_size("l4", "nano", 70)  # (the backend's own check has no request's time to look at)


def test_an_sae_that_wouldnt_be_loaded_in_time_isnt(tmp_path, monkeypatch):
    import json

    from core.probes import sae

    clock = _Clock(monkeypatch, 0)
    (tmp_path / "config.json").write_text(json.dumps({"d_input": 2000, "d_hidden": 100_000}))
    monkeypatch.setattr("core.sae.checkpoints.load_sae_checkpoint", lambda *a, **k: (SimpleNamespace(eval=lambda: None), None, {}))
    with deadline.until(clock.now + 10):  # 1.6 GB at 200 MB a second
        sae.load_sae(str(tmp_path), 2000, "cpu")
    with deadline.until(clock.now + 7):
        with pytest.raises(RunRefused, match="busy"):
            sae.load_sae(str(tmp_path), 2000, "cpu")


def test_a_store_that_never_answers_doesnt_hold_a_request(monkeypatch):
    """The capture goes back inline once the request's time is up."""
    from core.runs import capture

    clock = _Clock(monkeypatch, 0)
    timeouts = []

    def urlopen(request, timeout):
        timeouts.append(timeout)
        clock.now += timeout
        raise TimeoutError("timed out")

    monkeypatch.setattr(capture, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=lambda s: None, time=time.time))
    monkeypatch.setattr(capture.urllib.request, "urlopen", urlopen)
    target = {"sink": "put", "parts": {"core": {"url": "https://store.invalid/x", "headers": {}}}}
    with deadline.until(clock.now + 25):
        result = capture.deliver({"core": b"data"}, target)
    assert timeouts == [pytest.approx(25)] and result["stored"] is False and result["parts"] == {"core": b"data"}
    timeouts.clear()
    assert capture.deliver({"core": b"data"}, target)["stored"] is False and timeouts == [capture.UPLOAD_TIMEOUT_SECONDS] * capture.UPLOAD_ATTEMPTS


def test_a_stored_visualization_says_why_its_text_ended(small_open_model):  # noqa: F811
    """What is packed for the store, and read again on another day, as well as the answer itself."""
    for reason in ("time", "stop"):
        looks = []
        result = small_open_model.generate_with_activations(
            "ab", max_new_tokens=9, do_sample=False, stop_at_eos=False, pack=True, should_stop=lambda: (looks.append(1), reason if len(looks) > 3 else None)[1],
        )
        assert result["finish_reason"] == result["capture"].core["metadata"]["finish_reason"] == reason and 0 < result["generated_tokens"] < 9


def test_a_slow_store_doesnt_hold_a_request_either(monkeypatch):
    """One that takes a little of the body at a time never runs into the limit for one step of the write."""
    from core.runs import capture

    slow = threading.Event()
    monkeypatch.setattr(capture.urllib.request, "urlopen", lambda request, timeout: slow.wait(20))
    target = {"sink": "put", "parts": {name: {"url": "https://store.invalid/x", "headers": {}} for name in ("core", "attn/000.bin")}}
    began = time.monotonic()
    with deadline.until(began + 0.3):
        result = capture.deliver({"core": b"a", "attn/000.bin": b"b"}, target)
        # (nested as nothing is today: the request's own deadline is the one that stays)
        with deadline.until(began + 100):
            pass
        assert deadline.left() < 1
    slow.set()
    assert time.monotonic() - began < 5 and result["stored"] is False and result["parts"]["core"] == b"a"
