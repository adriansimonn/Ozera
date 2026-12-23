"""
What the backend takes from a GPU worker (services/worker_answers.py): every answer and error the
workers really send passes (the fixture `worker_answers` in conftest.py carries each one a test
takes through Modal's own code), anything else is refused, and a refusal ends the request or the job
that asked. It rests on a private part of the pinned Modal client: an upgrade that moves it fails here.
Run from backend/: python -m pytest tests/test_worker_answers.py
"""

import ast
import asyncio
import contextlib
import os
import pickle
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import modal
import numpy as np
import pytest
from modal._utils import function_utils
from modal.dict import _Dict
from modal_proto import api_pb2

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND)

from core.input_guard import RunRefused  # noqa: E402
from models.database import CreditBalance, JobStatus, TrainingJob, TransactionType  # noqa: E402
from services.worker_answers import WORKER_ERRORS  # noqa: E402
from tests.conftest import from_a_worker, raise_from_a_worker  # noqa: E402
from tests.test_runs import _balance, _transactions, app  # noqa: E402, F401

ran = []


def run_here(*args):
    """What a crafted answer would have the backend call."""
    ran.append(args)
    return {"status": "completed"}


class _Calls:
    """An object whose bytes ask for a call when they are read."""

    def __init__(self, function, *args):
        self.function, self.args = function, args

    def __reduce__(self):
        return self.function, self.args


def _named(module: str, name: str, protocol: int = 4) -> bytes:
    """Bytes that look up module.name and call it with nothing."""
    if protocol == 4:
        return b"\x80\x04" + b"".join(b"\x8c" + bytes([len(s)]) + s.encode() for s in (module, name)) + b"\x93)R."
    return f"c{module}\n{name}\n)R.".encode()


HERE = "tests.test_worker_answers"
CRAFTED = {
    "a call": pickle.dumps(_Calls(run_here, 1), 4),
    "a call inside an answer": pickle.dumps({"status": "completed", "text": [_Calls(run_here, 1)]}, 4),
    "a call, the old way": _named(HERE, "run_here", 0),
    "a shell command": pickle.dumps(_Calls(os.system, "true"), 4),
    "eval": pickle.dumps(_Calls(eval, "1"), 4),
    "getattr": pickle.dumps(_Calls(getattr, "a", "upper"), 4),
    "a name with a dot": _named("builtins", "Exception.__init__.__globals__"),
    "a listed module's other name": _named("core.probes.budget", "estimate_tokens"),
    "a listed class through its module": _named("core.patching.engine", "torch.load"),
    "a type that isn't an error": _named("builtins", "dict"),
    "an error that ends the process": _named("builtins", "SystemExit"),
    "an error that names a module": pickle.dumps(ImportError("no", name="scripts.assistant_pilot"), 4),
    "Modal's own": _named("modal.exception", "ExecutionError"),
    "a NumPy number": pickle.dumps(np.float64(1.5), 4),
    "a date": pickle.dumps(datetime(2026, 1, 1), 4),
    # A handle of a Dict, which would hold the backend's client
    "a Modal object": b"\x80\x04(\x8c\x04di-1\x8c\x01oNtQ.",
    "an object made without its constructor": b"\x80\x04\x8c\x04sync\x8c\x08builtins\x8c\x09Exception\x93}\x86\x86Q.",
}


@pytest.mark.parametrize("what", CRAFTED)
def test_nothing_in_an_answer_is_run(what):
    """The same however it comes: a call's answer, its error, a stream's item, a Dict's value."""
    data, pickled = CRAFTED[what], api_pb2.DATA_FORMAT_PICKLE
    answer = api_pb2.GenericResult(status=api_pb2.GenericResult.GENERIC_STATUS_SUCCESS, data=data)
    error = api_pb2.GenericResult(status=api_pb2.GenericResult.GENERIC_STATUS_FAILURE, exception="Boom", data=data)

    async def chunks(request):
        yield api_pb2.DataChunk(data=data, data_format=pickled, index=1)

    async def item():
        stub = SimpleNamespace(FunctionCallGetDataOut=SimpleNamespace(unary_stream=chunks))
        async for value in function_utils._stream_function_call_data(None, stub, "fc-1", "data_out"):
            return value

    async def kept():
        async def get(request, **kwargs):
            return api_pb2.DictGetResponse(found=True, value=data)

        client = SimpleNamespace(stub=SimpleNamespace(DictGet=get), _snapshotted=False)
        return await _Dict._new_hydrated("di-1", client, None).get("run")

    with pytest.raises(modal.exception.DeserializationError):
        asyncio.run(function_utils._process_result(answer, pickled, None))
    with pytest.raises(modal.exception.ExecutionError, match="Could not deserialize remote exception"):
        asyncio.run(function_utils._process_result(error, pickled, None))
    with pytest.raises(modal.exception.DeserializationError):
        asyncio.run(item())
    with pytest.raises(modal.exception.DeserializationError):
        asyncio.run(kept())
    assert not ran


def test_what_the_workers_send_passes():
    values = {"status": "completed", "n": 3, "p": 0.5, "none": None, "ok": True, "bytes": b"\0\1", "nested": [[1.5, "é"], {"1": []}, (1, 2)]}
    assert from_a_worker(values) == values and from_a_worker("text") == "text"
    for module, name in WORKER_ERRORS - {("modal.exception", "SerializationError")}:
        error = getattr(__import__(module, fromlist=[name]), name)
        with pytest.raises(error, match="^what the customer reads$") as arrived:
            raise_from_a_worker(error("what the customer reads"))
        assert type(arrived.value) is error
    for error in (ValueError("a"), RuntimeError("b"), FileNotFoundError(2, "No such file", "/x"), KeyError("k"), UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad"), ZeroDivisionError()):
        with pytest.raises(type(error)) as arrived:
            raise_from_a_worker(error)
        assert arrived.value.args == error.args

    # An error that isn't listed still fails the request, with what the container said of it in the log
    class Odd(Exception):
        pass

    with pytest.raises(modal.exception.ExecutionError, match="Odd"):
        raise_from_a_worker(Odd("from a library"))


def test_an_answer_comes_in_the_workers_format(monkeypatch):
    """The sender names it: another one is refused unread, and a message that is cut off is an answer that can't be read."""
    done = api_pb2.GeneratorDone(items_total=3).SerializeToString()
    ok = api_pb2.GenericResult.GENERIC_STATUS_SUCCESS

    def read(data: bytes, data_format: int):
        return asyncio.run(function_utils._process_result(api_pb2.GenericResult(status=ok, data=data), data_format, None))

    assert read(pickle.dumps({"a": 1}, 4), api_pb2.DATA_FORMAT_PICKLE) == {"a": 1} and read(done, api_pb2.DATA_FORMAT_GENERATOR_DONE).items_total == 3
    for data, data_format in (
        (b"\xa1aa\x01", api_pb2.DATA_FORMAT_CBOR), (done, api_pb2.DATA_FORMAT_ASGI), (done, api_pb2.DATA_FORMAT_UNSPECIFIED), (done, 99),
        (b"\xff\xff", api_pb2.DATA_FORMAT_GENERATOR_DONE), (pickle.dumps({"a": 1}, 4)[:-3], api_pb2.DATA_FORMAT_PICKLE), (b"", api_pb2.DATA_FORMAT_PICKLE),
    ):
        with pytest.raises(modal.exception.DeserializationError):
            read(data, data_format)


# Errors of core/ that never leave a container (or are never raised in one)
STAY_INSIDE = {"StopForward", "DatasetParseError", "FigureSizeError", "InsufficientCredits", "CallFailed"}


def test_every_error_a_worker_can_raise_is_listed():
    """A new error class in core/ goes on the list, or among those that stay inside: forgotten, its message would never reach the customer."""
    trees = {path: ast.parse(path.read_text()) for path in Path(BACKEND, "core").rglob("*.py")}
    classes = [(path, node) for path, tree in trees.items() for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
    errors = {"Exception", "ValueError", "RuntimeError", "TypeError", "OSError", "KeyError", "LookupError"}
    found = {}
    for _ in range(4):  # (a class may stand before the one it comes from)
        for path, node in classes:
            if any(getattr(base, "id", getattr(base, "attr", None)) in errors for base in node.bases):
                errors.add(node.name)
                found[node.name] = ".".join(path.relative_to(BACKEND).with_suffix("").parts)
    listed = {name: module for module, name in WORKER_ERRORS if module.startswith("core.")}
    assert "RunRefused" in found and {name: module for name, module in found.items() if name not in STAY_INSIDE} == listed


def test_the_list_is_there_before_anything_reads_from_modal():
    """In the backend, and on the computer that `modal run` is started on; a container reads its own arguments as Modal does."""
    first = "import sys; import {}; from modal._serialization import Unpickler; print(Unpickler.find_class.__module__)"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([BACKEND, os.environ.get("PYTHONPATH", "")])}
    main = Path(BACKEND, "api", "main.py").read_text()
    before = main[:main.index("from services import worker_answers")]
    assert not [line for line in before.splitlines() if line.startswith(("from services", "from core", "from api", "from inference", "import modal"))]
    done = subprocess.run([sys.executable, "-c", first.format("services.worker_answers")], capture_output=True, text=True, env=env)
    assert done.stdout.strip() == "services.worker_answers", done.stderr

    # (the SAE service's entrypoint only prints)
    started = [p for folder in ("services", "scripts") for p in Path(BACKEND, folder).glob("*.py") if "local_entrypoint" in p.read_text() and p.name != "modal_sae_inference.py"]
    assert len(started) == 5
    for path in started:
        source = path.read_text()
        assert source.index("if modal.is_local():") < source.index("from services import worker_answers") < source.index("modal.App("), path.name
        done = subprocess.run([sys.executable, "-c", "import sys, runpy; runpy.run_path(sys.argv[1]); from modal._serialization import Unpickler; print(Unpickler.find_class.__module__)", str(path)],
                              capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.environ.get("PYTHONPATH", "").replace(BACKEND + os.pathsep, "")}, cwd="/")
        assert done.stdout.strip() == "services.worker_answers", done.stderr


def test_the_jobs_reports_pass(monkeypatch, tmp_path):
    """
    Atlas jobs, explanation jobs' stages and training are functions, not a worker's methods, and nothing else takes their
    reports from them: finished and failed, each goes the way it goes to the backend.
    """
    import core.geometry.atlas as atlas
    import core.probes.sae as saes
    import services.modal_feature_stats as stats
    import services.modal_worker as training
    import services.training_logic as logic
    from core.autointerp import client

    monkeypatch.setattr(stats, "saes_volume", SimpleNamespace(reload=lambda: None, commit=lambda: None))
    kept = {}
    monkeypatch.setattr(stats, "progress_dict", kept)
    target = SimpleNamespace(hidden_dim=8, device="cpu", lock=lambda: contextlib.nullcontext())
    monkeypatch.setattr(stats, "_load_target", lambda model_id: target if model_id == "nano" else 1 / 0)
    monkeypatch.setattr(saes, "load_sae", lambda *args: (None, {}))
    monkeypatch.setattr(atlas, "build_atlas", lambda *args: (args[-1]("Reading the corpus", 0.5), {"tokens": 1000, "l0": 3.5})[1])
    for model_id, status in (("nano", "completed"), ("mini", "failed")):
        report = stats._run("job", model_id, {"kind": "ozera", "model": "nano", "layer": 1}, "tiny", 1, "openwebtext", 1000, 0)
        assert from_a_worker(report) == report and report["status"] == status and report["seconds"] >= 0
    assert from_a_worker(kept) == kept and kept["job"]["fraction"] == 1.0

    monkeypatch.setenv("ANTHROPIC_API_KEY", "none")
    monkeypatch.setattr(client, "ClaudeClient", lambda api_key: None)

    async def stage(claude, progress):
        return {"batches": ["b"], "usage": {}}

    async def fails(claude, progress):
        raise RuntimeError("no")

    for run, status in ((stage, "completed"), (fails, "failed")):
        report = stats._autointerp_stage("job", "submit", run)
        assert from_a_worker(report) == report and report["status"] == status

    monkeypatch.setattr(training, "models_volume", SimpleNamespace(commit=lambda: None))
    monkeypatch.setattr(training, "send_progress_update", lambda *args: True)
    monkeypatch.setattr(training, "job_should_continue", lambda *args: True)
    for result in (("completed", "/x", None), ("failed", None, "no")):
        monkeypatch.setattr(logic, "run_training", lambda *args, **kwargs: result)
        report = training._run_training_impl("job", 1, "generic:x", "nano", "m", 1, 8, 1e-3, 16, "x", "t4")
        assert from_a_worker(report) == report and (report["status"], report["error_message"]) == (result[0], result[2])


# An answer that can't be read ends what asked for it

def _spoilt(kind: str):
    """A finished job's report with a number the list doesn't hold, and one that isn't a report at all."""
    report = {"status": "completed", "seconds": np.float64(900.0), "actual_minutes": np.float64(38.0), "error": None, "meta": {}, "summary": {}, "report": {}}
    return {"a NumPy number": report, "no report": "done"}[kind]


def _jobs(db, user_id: int) -> dict:
    """A running job of each kind, paid for: {kind: (its row, the look that settles it, what is given back of it at least)}."""
    from services import atlas_jobs, autointerp_jobs, circuit_jobs, credit_service, job_reconciler

    now, sae = datetime.utcnow(), {"kind": "ozera", "model": "nano", "layer": 1}
    atlas = atlas_jobs.create_job(db, user_id, "nano", sae, "tiny", "/saes/x/atlas/k", "openwebtext", 2_000_000, 1.50, 1200)
    circuit = circuit_jobs.create_job(db, user_id, "gemma-3-270m", "set", "The capital", None, 0.50, 60)
    built = SimpleNamespace(model_id="nano", directory="/saes/x/atlas/k", corpus="openwebtext", build={"created_at": "x"})
    explained = autointerp_jobs.create_job(db, user_id, built, sae, "tiny", "claude-haiku-4-5", "claude-haiku-4-5", {"kind": "top"}, 100, 50, 0, 1.0)
    credit_service.charge_flat(db, user_id, 3.0, TransactionType.AUTOINTERP_CHARGE, "upper bound")
    explained.cost_usd = float(explained.cost_usd) + 3.0
    explained.stage = "scoring"
    explained.details = {"stages": 2, "call": autointerp_jobs.COLLECT_SCORE, "spawned_at": (now - timedelta(minutes=5)).isoformat(), "prepared": {"bound": {"explain": {}, "score": {}}}}
    trained = TrainingJob(
        job_id="job-2", user_id=user_id, dataset_id="d", model_config="nano", model_name="m", epochs=1, batch_size=8, learning_rate=1e-3, seq_len=64, status=JobStatus.RUNNING,
        estimated_cost_usd=1.6, estimated_minutes=90, reserved_credits_usd=2.0, gpu_type="t4", created_at=now - timedelta(minutes=41),
    )
    db.add(trained)
    db.query(CreditBalance).filter(CreditBalance.user_id == user_id).update({"reserved_usd": 2.0})
    for job, minutes in ((atlas, 20), (circuit, 2), (explained, 20), (trained, 40)):
        job.status, job.modal_call_id, job.started_at = JobStatus.RUNNING if job is trained else "running", f"fc-{job.job_id}", now - timedelta(minutes=minutes)
    db.commit()
    return {
        "atlas": (atlas, lambda: atlas_jobs.refresh(db, atlas), 0.5), "circuit": (circuit, lambda: circuit_jobs.refresh(db, circuit), 0.3),
        "autointerp": (explained, lambda: autointerp_jobs.refresh(db, explained), 2.5), "training": (trained, job_reconciler.reconcile_training_jobs, None),
    }


@pytest.mark.parametrize("answer", ["a NumPy number", "no report"])
def test_an_unreadable_answer_ends_its_job(app, monkeypatch, answer):  # noqa: F811
    """At the first look, with the unused part of what it cost given back: asked again, the answer would be the same."""
    from modal.call_graph import InputStatus
    from sqlalchemy import text

    from services import job_reconciler

    class Call:
        def __init__(self, call_id):
            async def graph():
                return [SimpleNamespace(function_call_id=call_id, status=InputStatus.SUCCESS)]

            async def get(timeout=None):
                return from_a_worker(_spoilt(answer))

            self.get_call_graph, self.get = SimpleNamespace(aio=graph), SimpleNamespace(aio=get)

    monkeypatch.setattr(modal, "FunctionCall", SimpleNamespace(from_id=Call))
    monkeypatch.setattr(job_reconciler, "SessionLocal", app.Session)
    if app.db.get_bind().dialect.name == "sqlite":
        monkeypatch.setattr(job_reconciler, "text", lambda statement: text("select 1"))
    user = app.users[0]
    jobs = _jobs(app.db, user)
    for kind, (job, look, least) in jobs.items():
        before = _balance(app, user)
        asyncio.run(look())
        app.db.expire_all()
        assert getattr(job.status, "value", job.status) == "failed" and "result couldn't be read" in job.error_message, kind
        if least is not None:
            assert _balance(app, user) - before >= least, kind
    # The training job paid for the 40 minutes it ran, not for its estimate or its time limit, out of what it had reserved
    from services.job_orchestrator import training_charge

    paid = [-float(t.amount_usd) for t in _transactions(app, user) if t.transaction_type == TransactionType.TRAINING_CHARGE]
    assert paid == [pytest.approx(float(training_charge("t4", 40)), rel=0.02)]
    assert float(app.db.query(CreditBalance).filter(CreditBalance.user_id == user).one().reserved_usd) == 0


def test_an_unreadable_answer_ends_its_request(app, monkeypatch):  # noqa: F811
    """A stream ends with an error and its whole refund, a lab's run uncharged."""
    import json

    import api.probes
    import api.streaming as streaming

    user, before = app.users[0], _balance(app)
    charged, hold_id = streaming.charge_up_front(app.db, user, "nano", "Once", 200)
    assert _balance(app) < before

    async def chunks():
        yield "Once"
        yield from_a_worker({"prompt_tokens": np.int64(3), "generated_tokens": 1, "finish_reason": "length"})

    async def stream():
        return [event async for event in streaming.billed_generation_stream(chunks(), "Once", user, "nano", charged, "gen-1", hold_id=hold_id)]

    last = json.loads(asyncio.run(stream())[-1].decode()[len("data: "):])
    app.db.expire_all()
    assert (last["type"], last["refunded_usd"]) == ("error", pytest.approx(charged)) and _balance(app) == before

    async def score(**kwargs):
        return from_a_worker([{"score": np.float64(0.5)}])

    monkeypatch.setattr(api.probes, "_get_inference_worker", lambda model_id: lambda: SimpleNamespace(score_probe=SimpleNamespace(remote=SimpleNamespace(aio=score))))
    probe = {"layer": 0, "pooling": "mean", "weights": [0.1] * 192, "bias": 0.0}
    response = app.client.post("/probes/score", json={"model": "nano", "texts": ["one two"], "probe": probe})
    assert response.status_code == 500 and _balance(app) == before


def test_every_workers_answer_in_a_test_comes_this_way():
    """(tests/conftest.py: without its fixture, a method that answers with something else would go unseen)"""
    class Worker:
        @modal.method()
        def answer(self):
            return np.float64(1)

    with pytest.raises(modal.exception.DeserializationError):
        Worker.__dict__["answer"]._get_raw_f()(Worker())
