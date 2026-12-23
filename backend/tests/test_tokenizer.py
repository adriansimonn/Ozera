"""
Tokenizing (core/tokenizer, services/tokenization.py): a long text is encoded in pieces, which
changes no token and takes time in proportion to it; a request's texts and uploaded files are
read in threads of their own, short ones apart from long ones, after the checks that need no
tokens; and a generation's prompt is one its model can read.
Run from backend/: python -m pytest tests/test_tokenizer.py
"""

import asyncio
import base64
import json
import os
import random
import re
import sys
import threading
import time
from datetime import datetime
from decimal import Decimal

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.tokenizer import bpe_tokenizer, get_tokenizer  # noqa: E402
from tests.test_run_kinds import _stream_events, text_gen  # noqa: E402, F401
from tests.test_runs import CUSTOM, _balance, _transactions, app  # noqa: E402, F401

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _plain(text: str) -> list[int]:
    """A text's tokens from one call of the tokenizer, however long it is."""
    return get_tokenizer().tokenizer.encode(text, allowed_special="all")


def _read(*path: str) -> str:
    with open(os.path.join(BACKEND, *path), encoding="utf-8") as f:
        return f.read()


# Encoding in pieces

WORDS = [
    "the", "Paris", "don't", "we'll", "they've", "I'm", "'s", "'", "3.14", "(a)", "naïve", "x=1;", "a1b2", "snake_case", "é,", "--", "http://a.b/c?d=e&f",
    "<|endoftext|>", "<|endoftext", "|>", "|", "\n", "\n\n", "\r\n", "\t", " ", "  ", "\u00a0", "\u3000", "\u200b", "\x1c", "\x85", "\x00",
    "东京", "人工智能，", "です。", "カー、", "안녕", "สวัสดี", "नमस्ते", "مرحبا", "Ⅷ", "½", "٤٥", "e\u0301", "\u0301", "🙂", "👩\u200d🚀", "\ufeff",
]


def _texts(count: int):
    """Texts of odd neighbours: words and signs of many scripts, then letters and signs of code, then all of Unicode."""
    draw = random.Random(0)
    signs = "aeInt019'_-_=+()[]{}<>|/\\.,:;!?#%&*\"` \n"
    for number in range(count):
        length = draw.choice((2, 5, 20, 60))
        if number % 3 == 0:
            yield draw.choice(("", "", " ")).join(draw.choice(WORDS) for _ in range(length))
        elif number % 3 == 1:
            yield "".join(draw.choice(signs) for _ in range(length))
        else:
            yield "".join(chr(draw.choice((draw.randrange(0x80), draw.randrange(0x3000), draw.randrange(0xD800), draw.randrange(0xE000, 0x110000)))) for _ in range(length))


def test_a_cut_changes_no_token():
    cuts = 0
    for text in _texts(6000):
        places = [i for i in range(1, len(text)) if bpe_tokenizer._CUT.fullmatch(text, i - 1, i + 1)]
        cuts += len(places)
        whole = _plain(text)
        for cut in (places, places[len(places) // 2:][:1]):
            parts = [text[a:b] for a, b in zip([0, *cut], [*cut, len(text)])]
            assert [token for part in parts for token in _plain(part)] == whole, (text, cut)
    assert cuts > 20_000


def _json(name: str) -> str:
    return json.dumps(json.loads(_read("core", "probes", "datasets", name)), separators=(",", ":"), ensure_ascii=False)


LONG_TEXTS = {
    "source code": lambda: _read("api", "main.py") + _read("api", "probes.py") + _read("services", "assistant_runs.py"),
    "JSON on one line": lambda: "".join(_json(name) for name in sorted(os.listdir(os.path.join(BACKEND, "core", "probes", "datasets"))) if name.endswith(".json")),
    "numbers with commas": lambda: ",".join(str(random.Random(1).random() * i) for i in range(9000)),
    "base64": lambda: base64.b64encode(random.Random(2).randbytes(120_000)).decode(),
    "hexadecimal": lambda: random.Random(3).randbytes(70_000).hex(),
    "Chinese without spaces": lambda: "该领域的研究包括机器人、语言识别、图像识别和专家系统等。它企图了解智能的实质，并生产出一种新的智能机器！" * 3000,
    "blank lines and indents": lambda: "\n\n\n        def f(x):\n\n            return x\n\t\t\n" * 3000,
}
# These have no place to cut, and get a token or two more at each
ONE_LONG_WORD = {"a genome": lambda: "".join(random.Random(4).choices("ACGT", k=100_000)), "a banner": lambda: "=" * 100_000}


@pytest.mark.parametrize("name", LONG_TEXTS)
def test_a_long_text_keeps_its_tokens(name):
    text = LONG_TEXTS[name]()
    pieces = list(bpe_tokenizer.pieces(text, bpe_tokenizer.PIECE_CHARS))
    assert len(pieces) > 2 and "".join(pieces) == text and max(map(len, pieces)) <= 2 * bpe_tokenizer.PIECE_CHARS
    tokenizer = get_tokenizer()
    assert tokenizer.encode(text) == _plain(text) and tokenizer.count(text) == len(_plain(text))


@pytest.mark.parametrize("run", ["a", "ACGT", "7", "=", " ", "\n", "中", "🙂", "é"])
def test_a_text_with_no_place_to_cut_is_cut_all_the_same(run, monkeypatch):
    monkeypatch.setattr(bpe_tokenizer, "PIECE_CHARS", 500)
    text = (run * 3000)[:3000]
    assert [len(piece) for piece in bpe_tokenizer.pieces(text, 500)] == [1000, 1000, 1000, 0]
    tokenizer = get_tokenizer()
    ids = tokenizer.encode(text)
    assert tokenizer.decode(ids) == text and tokenizer.count(text) == len(ids)
    assert abs(len(ids) - len(_plain(text))) <= 6, "a token or two more at each of the cuts"
    # Around it the words keep their tokens
    around = "Before it, " + text + " and after it. "
    assert tokenizer.encode(around)[:3] == _plain(around)[:3] and tokenizer.encode(around)[-4:] == _plain(around)[-4:]


def test_a_short_text_is_one_call():
    for text in ("", "a", "Hello world!", "a" * bpe_tokenizer.PIECE_CHARS):
        assert list(bpe_tokenizer.pieces(text, bpe_tokenizer.PIECE_CHARS)) == [text]
    assert get_tokenizer().encode("") == [] and get_tokenizer().encode("One <|endoftext|> two") == [3198, 220, 50256, 734]


@pytest.mark.parametrize("name", [*LONG_TEXTS, *ONE_LONG_WORD])
def test_a_long_text_is_counted_in_a_moment(name):
    text = (LONG_TEXTS.get(name) or ONE_LONG_WORD[name])()
    tokenizer, started = get_tokenizer(), time.perf_counter()
    tokenizer.count(text)
    assert time.perf_counter() - started < 0.5


def test_a_million_blanks_are_counted():
    assert get_tokenizer().count(" " * 1_000_001 + "a") == 1_000_001


# Off the event loop

class _Session:
    """Counts what a database session is asked: only to end its transaction."""

    def __init__(self):
        self.commits = 0

    def commit(self):
        self.commits += 1


def test_texts_are_read_in_threads_of_their_own_by_their_size():
    from services import tokenization

    async def main():
        db, go = _Session(), threading.Event()

        def work():
            assert threading.current_thread() is not threading.main_thread() and go.wait(20)
            return threading.current_thread().name.rpartition("_")[0]

        sizes = [size for size in (tokenization.SHORT + 1, tokenization.LONG, tokenization.LONG + 1) for _ in range(20)]
        jobs = [asyncio.create_task(tokenization.tokenize(db, size, work)) for size in sizes]
        await asyncio.sleep(0.05)
        # Meanwhile nothing others need is held: not the event loop, nor the threads they share, nor a database connection
        assert db.commits == 60 and not any(job.done() for job in jobs)
        assert await asyncio.wait_for(asyncio.to_thread(lambda: "free"), 5) == "free"
        # And no text waits behind much longer ones
        for size in (0, tokenization.SHORT):
            assert await asyncio.wait_for(tokenization.tokenize(db, size, lambda: threading.current_thread().name), 5) == "tokenize-short_0"
        go.set()
        assert await asyncio.gather(*jobs) == ["tokenize-long"] * 40 + ["tokenize-longest"] * 20
        assert (tokenization._long._max_workers, tokenization._longest._max_workers) == (2, 1)
        # Setting it gives the size it had (asking for it would set it to the system's own)
        assert threading.stack_size(tokenization.STACK_BYTES) == tokenization.STACK_BYTES >= 8 * 1024 * 1024
        with pytest.raises(ZeroDivisionError):
            await tokenization.tokenize(db, 1, lambda: 1 / 0)

    # Two event loops, one after the other
    asyncio.run(main())
    asyncio.run(main())


def test_the_tokenizer_is_first_loaded_in_its_threads(app):  # noqa: F811
    loaded, get = [], bpe_tokenizer.tiktoken.get_encoding
    app.monkeypatch.setattr(bpe_tokenizer.tiktoken, "get_encoding", lambda name: loaded.append(threading.current_thread().name) or get(name))
    for path, body in (
        ("/geometry/estimate", {"model": "nano", "concept": {"builtin_id": "days"}}),
        ("/attribution/estimate", {"model": CUSTOM, "pairs": {"task": "ioi", "n": 8, "seed": 0}}),
        ("/diff/estimate", {"base": "nano", "other": CUSTOM, "kind": "patch", "prompt": "One two three"}),
    ):
        loaded.clear()
        assert app.client.post(path, json=body).status_code == 200, path
        assert loaded[0].startswith("tokenize"), path
    # A model's sizes are known without it
    loaded.clear()
    assert app.client.get(f"/models/{CUSTOM}").json()["vocab_size"] == 50257 and not loaded


def test_the_assistants_token_counter_reads_in_the_threads_too(app):  # noqa: F811
    from models.database import User
    from services.assistant_tools import ToolContext, count_tokens

    threads, get = [], bpe_tokenizer.BPETokenizer.encode
    app.monkeypatch.setattr(bpe_tokenizer.BPETokenizer, "encode", lambda self, text: threads.append(threading.current_thread().name) or get(self, text))
    counted = asyncio.run(count_tokens(app.db, app.db.get(User, app.users[0]), ToolContext(app.users[0]), {"model": "nano", "texts": ["One two three"]}))
    assert counted.content["texts"][0]["tokens"] == 3 and threads and all(name.startswith("tokenize") for name in threads)


SIGNED_IN = {"Authorization": "Bearer token"}


def _on_the_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _sign_in(app) -> None:  # noqa: F811
    """Requests with SIGNED_IN go through the real sign-in as the fixture's user: its session is then the route's, as it is in production."""
    import api.main as main
    from middleware import auth_middleware
    from models.database import User

    main.app.dependency_overrides.pop(auth_middleware.get_current_user)
    user = app.db.get(User, app.users[0])
    user.supabase_user_id, user.last_seen_at = "login-1", datetime.utcnow()
    app.db.commit()
    app.monkeypatch.setattr(auth_middleware, "verify_supabase_token", lambda token: {"sub": "login-1", "email": "runs@example.com"})


WAITING = {
    "a visualized generation": lambda client: client.post("/generate/with-activations/stream", json={"model": CUSTOM, "prompt": "word " * 70, "max_tokens": 5}),
    "a price for Model Diff": lambda client: client.post("/diff/estimate", json={"base": "nano", "other": CUSTOM, "kind": "patch", "prompt": "One two three"}),
    "a price for Geometry": lambda client: client.post("/geometry/estimate", json={"model": CUSTOM, "concept": {"builtin_id": "days"}}),
    "a price for Attribution": lambda client: client.post("/attribution/estimate", json={"model": CUSTOM, "pairs": {"task": "ioi", "n": 8, "seed": 0}}),
    "a file of rows": lambda client: client.post("/probes/datasets/parse", files={"file": ("rows.csv", b"text,label\na,1\nb,0\n", "text/csv")}),
    "a file of pairs": lambda client: client.post("/attribution/tasks/parse", files={"file": ("pairs.csv", b"clean,corrupted\na,b\n", "text/csv")}),
    "a dataset": lambda client: client.post("/datasets/upload", files={"file": ("text.txt", b"Some words. " * 1000, "text/plain")}),
}


@pytest.mark.parametrize("name", WAITING)
def test_a_request_waiting_for_its_turn_holds_no_connection(app, file_volumes, name):  # noqa: F811
    import httpx
    from sqlalchemy import event
    from sqlalchemy.pool import Pool

    import api.main as main
    from services import tokenization

    _sign_in(app)
    held, again, go = [], [], threading.Event()

    def taken(connection, record, proxy):
        held.append(record)
        again.append(go.is_set() and _on_the_event_loop())

    def returned(connection, record):
        held.remove(record)

    threads = (tokenization._short, tokenization._long, tokenization._longest)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test", headers=SIGNED_IN) as client:
            request = asyncio.create_task(WAITING[name](client))
            for _ in range(500):
                await asyncio.sleep(0.01)
                if request.done() or any(pool._work_queue.qsize() for pool in threads):
                    break
            assert not request.done() and not held
            go.set()
            return await request

    event.listen(Pool, "checkout", taken)
    event.listen(Pool, "checkin", returned)
    busy = [pool.submit(go.wait, 20) for pool in threads for _ in range(pool._max_workers)]
    while any(pool._work_queue.qsize() for pool in threads):
        time.sleep(0.01)
    try:
        assert asyncio.run(run()).status_code in (200, 400)
    finally:
        go.set()
        event.remove(Pool, "checkout", taken)
        event.remove(Pool, "checkin", returned)
    assert all(work.result(5) for work in busy)
    assert not any(again), "a connection taken again is waited for in a thread, never on the event loop"


@pytest.mark.parametrize("path", ["/generate/with-activations/stream", "the assistant's tool"])
def test_the_site_answers_while_a_generation_waits_for_a_connection(app, tmp_path, path):  # noqa: F811
    """One connection in all: when a generation's prompt is tokenized, another request's sign-in has it."""
    import httpx
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    import api.main as main
    import db as database
    from middleware import auth_middleware
    from models.database import Base, CreditBalance, User
    from services import tokenization

    engine = create_engine(os.getenv("RUNS_TEST_DATABASE_URL") or f"sqlite:///{tmp_path}/one.db", pool_size=1, max_overflow=0, pool_timeout=3)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autoflush=False)
    app.monkeypatch.setattr(database, "SessionLocal", Session)
    main.app.dependency_overrides.clear()
    with Session() as db:
        for number in (1, 2):
            user = User(email=f"{number}@example.com", is_active=True, supabase_user_id=f"login-{number}", last_seen_at=datetime.utcnow())
            db.add(user)
            db.flush()
            db.add(CreditBalance(user_id=user.id, balance_usd=10, reserved_usd=0))
        first = db.query(User.id).filter(User.supabase_user_id == "login-1").scalar()
        db.commit()
    signing_in, go, find = threading.Event(), threading.Event(), auth_middleware._get_or_create_user

    def slow(db, **who):
        user = find(db, **who)
        if who["supabase_user_id"] == "login-2":
            signing_in.set()
            assert go.wait(20)
        return user

    app.monkeypatch.setattr(auth_middleware, "_get_or_create_user", slow)
    app.monkeypatch.setattr(auth_middleware, "verify_supabase_token", lambda token: {"sub": f"login-{token}", "email": f"{token}@example.com"})
    waiting, counted = asyncio.Event(), asyncio.Event()

    async def count(db, texts):
        db.commit()
        waiting.set()
        await counted.wait()
        return [4 for _ in texts]

    async def generated(**kwargs):
        yield {"prompt_tokens": 4, "generated_tokens": 0, "finish_reason": "stop"}

    async def generated_at_once(**kwargs):
        return {"prompt_tokens": 4, "generated_tokens": 0, "finish_reason": "stop"}

    app.monkeypatch.setattr(tokenization, "ozera_counts", count)
    app.monkeypatch.setattr(main.inference_router, "generate_with_activations_stream", generated)
    app.monkeypatch.setattr(main.inference_router, "generate_with_activations", generated_at_once)
    request = {"model": "nano", "prompt": "Once upon a time", "max_tokens": 5}

    async def tool():
        with Session() as db:
            await main.generate_with_activations_for(db, db.get(User, first), main.GenerateRequest(**request))

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test", timeout=30) as client:
            generation = asyncio.create_task(tool() if not path.startswith("/") else client.post(path, json=request, headers={"Authorization": "Bearer 1"}))
            await waiting.wait()
            other = asyncio.create_task(client.get("/credits/balance", headers={"Authorization": "Bearer 2"}))
            while not signing_in.is_set():
                await asyncio.sleep(0.01)
            counted.set()
            started = time.perf_counter()
            await asyncio.sleep(0.05)
            site = await client.get("/robots.txt")
            stood = time.perf_counter() - started
            go.set()
            return stood, site, *await asyncio.gather(generation, other, return_exceptions=True)

    stood, site, generation, other = asyncio.run(run())
    engine.dispose()
    assert stood < 1 and site.status_code == other.status_code == 200 and (generation is None or generation.status_code == 200)


CALL = {"model": CUSTOM, "prompt": "Once upon a time", "max_tokens": 20, "temperature": 0.8, "top_k": 0, "until_eos": False}


def _waiting_run(app, runs: str = "a"):  # noqa: F811
    """A chat whose assistant waits for an Allow to generate (once for each letter of runs), priced as it was asked."""
    from core.assistant.loop import quote_dict
    from models.database import AssistantChat
    from services import assistant_runs
    from services.assistant_tools import ToolContext

    quote = asyncio.run(assistant_runs.quote("generate", ToolContext(app.users[0]), CALL))
    chat = AssistantChat(user_id=app.users[0], title="A chat", model="claude-haiku-5-5", status="awaiting_approval", pending={
        "calls": 1, "order": list(runs), "answered": {}, "chips": {i: {} for i in runs}, "turn": 0, "page": None, "last_call": False,
        "runs": [{"id": i, "name": "generate", "args": CALL, "quote": quote_dict(quote)} for i in runs],
    })
    app.db.add(chat)
    app.db.commit()
    return chat, quote


def test_an_allow_holds_no_connection_while_its_run_is_priced(app):  # noqa: F811
    from sqlalchemy import event
    from sqlalchemy.pool import Pool

    from services import assistant, tokenization

    chat, quote = _waiting_run(app, "ab")
    held, waited, again, count = [], [], [], tokenization.ozera_counts

    def taken(connection, record, proxy):
        held.append(record)
        again.append((bool(waited), _on_the_event_loop()))

    def returned(connection, record):
        held.remove(record)

    async def waits(db, texts):
        # As in tokenize: the session that prices the run gives its connection back, and so has the chat's
        db.commit()
        assert not held
        waited.append(True)
        return await count(db, texts)

    app.monkeypatch.setattr(tokenization, "ozera_counts", waits)
    app.db.commit()
    event.listen(Pool, "checkout", taken)
    event.listen(Pool, "checkin", returned)
    try:
        pending, decisions, errors, skipped = asyncio.run(assistant.check_approval(app.db, chat, app.users[0], {"a": "run", "b": "run"}))
    finally:
        event.remove(Pool, "checkout", taken)
        event.remove(Pool, "checkin", returned)
    assert decisions == {"a": "run", "b": "run"} and not errors and not skipped and len(waited) == 2
    assert [run["quote"]["estimate"] for run in pending["runs"]] == [pytest.approx(quote.estimate)] * 2
    assert [on_loop for after, on_loop in again if after] == [False] * 2, "for the second run and at the end, taken again in a thread"


@pytest.mark.parametrize("change", ["the balance falls", "the budget is lowered", "another tab answers", "another tab is at a new card", "another tab deletes the chat"])
def test_an_allow_goes_by_what_is_so_once_its_run_is_priced(app, change):  # noqa: F811
    from models.database import AssistantChat, CreditBalance
    from services import assistant, tokenization

    chat, _ = _waiting_run(app)
    card = chat.pending
    if "tab" in change:
        # Its price has risen since, too: alone, that shows the card again
        chat.pending = {**card, "runs": [{**card["runs"][0], "quote": {**card["runs"][0]["quote"], "estimate": 0.01}}]}
        app.db.commit()
    there = {
        "the balance falls": {"balance_usd": 0.05},
        "the budget is lowered": {"budget_usd": 0.05},
        "another tab answers": {"status": "idle", "pending": None},
        "another tab is at a new card": {"pending": {**card, "order": ["b"], "chips": {"b": {}}, "runs": [{**card["runs"][0], "id": "b"}]}},
        "another tab deletes the chat": None,
    }[change]
    count = tokenization.ozera_counts

    async def meanwhile(db, texts):
        db.commit()
        with app.Session() as other:
            row = other.query(CreditBalance if "balance" in change else AssistantChat)
            row.update(there) if there else row.delete()
            other.commit()
        return await count(db, texts)

    app.monkeypatch.setattr(tokenization, "ozera_counts", meanwhile)
    refusal = assistant.BalanceShort if "balance" in change else assistant.OverBudget if "budget" in change else assistant.NothingPending
    with pytest.raises(refusal):
        asyncio.run(assistant.check_approval(app.db, chat, app.users[0], {"a": "run"}))
    app.db.rollback()
    # The card stays, or what the other tab made of the chat
    left = app.db.query(AssistantChat.status, AssistantChat.pending).one_or_none()
    assert left == (there and (there.get("status", "awaiting_approval"), there.get("pending", card)))


def test_without_a_connection_after_a_wait_nothing_is_charged(app):  # noqa: F811
    from fastapi import HTTPException
    from sqlalchemy.exc import TimeoutError as NoneFree
    from sqlalchemy.orm import Session

    from models.database import Run
    from services import assistant

    chat, _ = _waiting_run(app)
    connection, tries = Session.connection, []

    def none_free_at_first(self, *args, **kwargs):
        tries.append(1)
        if len(tries) == 1:
            raise NoneFree("every connection is taken")
        return connection(self, *args, **kwargs)

    app.monkeypatch.setattr(Session, "connection", none_free_at_first)
    refused = app.client.post("/generate/with-activations/stream", json={"model": "nano", "prompt": "One two three", "max_tokens": 5})
    assert refused.status_code == 503 and refused.json()["detail"] == "The server is busy, please try again"
    tries.clear()
    with pytest.raises(HTTPException) as busy:
        asyncio.run(assistant.check_approval(app.db, chat, app.users[0], {"a": "run"}))
    assert busy.value.status_code == 503 and chat.status == "awaiting_approval" and chat.pending, "the run isn't answered as failed"
    assert not _transactions(app) and app.db.query(Run).count() == 0


@pytest.mark.parametrize("what", ["priced", "run"])
def test_runs_that_start_together_leave_connections_to_others(app, tmp_path, what):  # noqa: F811
    from sqlalchemy import create_engine, event
    from sqlalchemy.orm import sessionmaker

    import api.main as main
    from models.database import Base, CreditBalance, User
    from services import assistant_runs
    from services.assistant_tools import ToolContext

    engine = create_engine(os.getenv("RUNS_TEST_DATABASE_URL") or f"sqlite:///{tmp_path}/one.db")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autoflush=False)
    with Session() as db:
        user = User(email="together@example.com", is_active=True)
        db.add(user)
        db.flush()
        db.add(CreditBalance(user_id=user.id, balance_usd=100, reserved_usd=0))
        context = ToolContext(user.id)
        db.commit()

    async def generated(model, prompt, **kwargs):
        return {"text": prompt, "prompt": prompt, "model": model.name, "prompt_tokens": 4, "generated_tokens": 5, "total_tokens": 9, "finish_reason": "length"}

    app.monkeypatch.setattr(assistant_runs, "SessionLocal", Session)
    app.monkeypatch.setattr(main.inference_router, "generate_with_activations", generated)

    async def together():
        work = assistant_runs.quote if what == "priced" else assistant_runs.run
        return await asyncio.gather(*(work("generate", context, {**CALL, "model": "nano"}) for _ in range(12)))

    held, on_loop = [], []

    def taken(connection, record, proxy):
        held.append(engine.pool.checkedout())
        on_loop.append(_on_the_event_loop())

    event.listen(engine, "checkout", taken)
    done = asyncio.run(together())
    engine.dispose()
    assert all((outcome.estimate if what == "priced" else outcome.charged) > 0 for outcome in done)
    assert len(held) >= 12 and max(held) <= 3
    assert sum(on_loop) <= (0 if what == "priced" else 12), "in a thread, but for a run's last, when its GPU is done"


def test_a_wait_for_a_connection_has_an_end(monkeypatch):
    from anyio import CapacityLimiter
    from fastapi import HTTPException

    from services import tokenization

    free, connected = threading.Event(), []

    class Waiting:
        def connection(self):
            free.wait(20)
            connected.append(self)

    async def run():
        places = CapacityLimiter(1)
        first = asyncio.create_task(tokenization.reconnect(Waiting(), places))
        await asyncio.sleep(0.05)
        with pytest.raises(HTTPException) as busy:
            await asyncio.wait_for(tokenization.reconnect(Waiting(), places), 10)
        assert busy.value.status_code == 503 and not first.done() and not connected
        free.set()
        # A connection that comes late is used, and its place is the next one's
        await first
        await tokenization.reconnect(Waiting(), places)

    monkeypatch.setattr(tokenization, "TURN_SECONDS", 0.2)
    asyncio.run(run())
    assert len(connected) == 2


def test_a_generation_on_the_page_doesnt_queue_behind_runs(app):  # noqa: F811
    import httpx

    import api.main as main
    from services import tokenization

    free = threading.Event()

    class Waiting:
        def connection(self):
            free.wait(20)

    async def run():
        runs = [asyncio.create_task(tokenization.reconnect(Waiting())) for _ in range(5)]
        await asyncio.sleep(0.05)
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as client:
                body = {"model": CUSTOM, "prompt": "Once upon a time", "max_tokens": 5}
                answer = await asyncio.wait_for(client.post("/generate/with-activations/stream", json=body), 10)
            return answer.status_code, [run.done() for run in runs]
        finally:
            free.set()
            await asyncio.gather(*runs)

    assert asyncio.run(run()) == (200, [False] * 5)


@pytest.mark.parametrize("mode", ["manual", "auto"])
def test_a_reply_holds_no_connection_while_it_waits(app, tmp_path, mode):  # noqa: F811
    """For Claude, for the prices of its runs, or for a GPU."""
    pytest.importorskip("anthropic")
    import httpx
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    import api.main as main
    import db as database
    from middleware import auth_middleware
    from models.database import Base, CreditBalance, User
    from services import assistant, assistant_runs, assistant_tools, tokenization
    from tests.test_assistant_modes import Client, reply, use

    engine = create_engine(os.getenv("RUNS_TEST_DATABASE_URL") or f"sqlite:///{tmp_path}/one.db")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autoflush=False)
    for module in (database, assistant, assistant_runs, assistant_tools):
        app.monkeypatch.setattr(module, "SessionLocal", Session)
    main.app.dependency_overrides.clear()
    with Session() as db:
        user = User(email="reply@example.com", is_active=True, supabase_user_id="login-1", last_seen_at=datetime.utcnow())
        db.add(user)
        db.flush()
        db.add(CreditBalance(user_id=user.id, balance_usd=100, reserved_usd=0))
        db.commit()
    app.monkeypatch.setattr(auth_middleware, "verify_supabase_token", lambda token: {"sub": "login-1", "email": "reply@example.com"})

    held, count, call = [], tokenization.ozera_counts, {**CALL, "model": "nano"}

    async def waits(what: str) -> None:
        """Note how many connections are held all the while (another run may have one for a moment)."""
        seen = []
        for _ in range(10):
            await asyncio.sleep(0.01)
            seen.append(engine.pool.checkedout())
        held.append((what, min(seen)))

    async def counted(db, texts):
        db.commit()
        await waits("prices")
        return await count(db, texts)

    async def generated(model, prompt, **kwargs):
        await waits("a GPU")
        return {"text": prompt, "prompt": prompt, "model": model.name, "prompt_tokens": 4, "generated_tokens": 5, "total_tokens": 9, "finish_reason": "length"}

    class Claude(Client):
        def stream(self, **params):
            held.append(("Claude", engine.pool.checkedout()))
            return super().stream(**params)

    asks = (use("a", "generate", call), use("b", "generate", call)) if mode == "manual" else (
        use("a", "estimate", {"runs": [{"action": "generate", "input": call}] * 2}),
        use("b", "set_inputs", {"page": "generate", "fields": [{"control": "prompt", "value": "Once upon a time"}, {"control": "model", "value": "nano"}]}))
    app.monkeypatch.setenv("ANTHROPIC_API_KEY", "none")
    app.monkeypatch.setattr(assistant, "_client", Claude(reply(*asks, stop="tool_use"), reply({"type": "text", "text": "Done"})))
    app.monkeypatch.setattr(assistant, "_prefix_written", {})
    app.monkeypatch.setattr("core.assistant.loop._static_tokens", {})
    app.monkeypatch.setattr(tokenization, "ozera_counts", counted)
    app.monkeypatch.setattr(main.inference_router, "generate_with_activations", generated)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test", headers=SIGNED_IN, timeout=30) as client:
            chat = (await client.post("/assistant/chats", json={"model": "claude-haiku-5-5", "mode": mode})).json()["id"]
            answers = [await client.post(f"/assistant/chats/{chat}/messages", json={"text": "Go", "snapshot": {"route": "/generate"}})]
            if mode == "manual":
                answers.append(await client.post(f"/assistant/chats/{chat}/approvals", json={"decisions": {"a": "run", "b": "run"}}))
            return answers

    answers = asyncio.run(run())
    engine.dispose()
    assert all(answer.status_code == 200 and '"status": "error"' not in answer.text for answer in answers) and '"status": "done"' in answers[-1].text
    # Two prices for the card, two at the Allow, and two prompts counted by the runs; or two of an estimate and the page's
    waits_for = {what: sum(name == what for name, _ in held) for what in ("Claude", "prices", "a GPU")}
    assert waits_for == ({"Claude": 2, "prices": 6, "a GPU": 2} if mode == "manual" else {"Claude": 2, "prices": 3, "a GPU": 0})
    assert not any(connections for _, connections in held), held


def test_a_tokenizer_is_fetched_with_the_connection_given_back(monkeypatch):
    from services import tokenization

    db, seen = _Session(), []
    monkeypatch.setattr(tokenization, "_tokenizers", {})
    monkeypatch.setattr(tokenization, "_failed", {})
    monkeypatch.setattr(tokenization, "_load", lambda model_id: seen.append((model_id, db.commits)) or object())
    assert asyncio.run(tokenization.ensure(db, "smollm-135m")) and seen == [("smollm-135m", 1)]
    # There already, or Ozera's own: nothing to wait for
    assert asyncio.run(tokenization.ensure(db, "smollm-135m")) and asyncio.run(tokenization.ensure(db, "nano")) and (len(seen), db.commits) == (1, 1)


def test_long_uploads_take_turns_and_nobody_else_waits_for_them(app, file_volumes):  # noqa: F811
    import httpx

    import api.main as main
    from services import tokenization

    text = "The quick brown fox jumps over the lazy dog. " * 700
    seen, go, count = [], threading.Semaphore(0), bpe_tokenizer.BPETokenizer.count

    def slow(self, given):
        if given == text:
            seen.append(threading.current_thread().name)
            assert go.acquire(timeout=20)
        return count(self, given)

    app.monkeypatch.setattr(bpe_tokenizer.BPETokenizer, "count", slow)
    app.monkeypatch.setattr(tokenization, "LONG", len(text) - 1)

    async def too_early(self, size=-1):
        raise AssertionError("read before its turn")

    app.monkeypatch.setattr("starlette.datastructures.UploadFile.read", too_early)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as client:
            # One after the other (the SQLite of these tests has one connection for all), each until it's in its thread or waits for it
            uploads = []
            for i in range(3):
                uploads.append(asyncio.create_task(client.post("/datasets/upload", files={"file": (f"{i}.txt", text.encode(), "text/plain")})))
                for _ in range(500):
                    await asyncio.sleep(0.01)
                    if len(seen) + tokenization._longest._work_queue.qsize() > i:
                        break
            # Meanwhile the site answers, prompts are priced and small files are read
            assert (await client.get("/robots.txt")).status_code == 200
            rows = await client.post("/probes/datasets/parse", files={"file": ("rows.csv", b"text,label\na,1\nb,0\n", "text/csv")})
            assert rows.status_code == 200 and len(rows.json()["rows"]) == 2
            priced = await client.post("/diff/estimate", json={"base": "nano", "other": CUSTOM, "kind": "patch", "prompt": "One two three"})
            assert priced.status_code == 200 and priced.json()["estimated_tokens"] == 3
            assert len(seen) == 1 and not any(upload.done() for upload in uploads)
            answers = []
            for upload in uploads:
                go.release()
                answers.append(await upload)
            return answers

    answers = asyncio.run(run())
    assert [answer.status_code for answer in answers] == [200] * 3
    assert {answer.json()["num_tokens"] for answer in answers} == {len(_plain(text))}
    assert len(seen) == 3 and all(name.startswith("tokenize-longest") for name in seen)


@pytest.mark.parametrize("path, header, row", [("/probes/datasets/parse", "text,label", "a{},1"), ("/attribution/tasks/parse", "clean,corrupted", "a{},b")])
def test_a_file_of_rows_is_read_in_its_turn_and_no_further_than_its_limit(app, path, header, row):  # noqa: F811
    from starlette.datastructures import UploadFile

    from core.probes.datasets import MAX_UPLOAD_BYTES
    from services import tokenization

    async def too_early(self, size=-1):
        raise AssertionError("read before its turn")

    app.monkeypatch.setattr(UploadFile, "read", too_early)
    read, run = [], tokenization.tokenize

    async def noted(db, size, work):
        file = next(cell.cell_contents for cell in work.__closure__ if isinstance(cell.cell_contents, UploadFile))
        assert file.file.tell() == 0
        try:
            return await run(db, size, work)
        finally:
            read.append((size, file.file.tell()))

    app.monkeypatch.setattr(tokenization, "tokenize", noted)
    lines = [header, *(row.format(i) for i in range(10))]
    data = "\n".join(lines).encode() + b"\n"
    assert app.client.post(path, files={"file": ("rows.csv", data.replace(b"a3,1", b"a3,0"), "text/csv")}).status_code == 200
    refused = app.client.post(path, files={"file": ("rows.csv", b"x" * (MAX_UPLOAD_BYTES + 100_000), "text/csv")})
    assert refused.status_code == 400 and refused.json()["detail"] == "The file is larger than 4MB"
    assert read == [(len(data), len(data)), (MAX_UPLOAD_BYTES, MAX_UPLOAD_BYTES + 1)]


def test_a_dataset_stored_when_no_connection_is_free_is_answered_as_stored(app, file_volumes):  # noqa: F811
    from sqlalchemy.exc import TimeoutError as NoneFree
    from sqlalchemy.orm.session import SessionTransaction

    from services import modal_volumes

    delete, connect, stored = modal_volumes.delete_user_datasets, SessionTransaction._connection_for_bind, []

    async def the_last_step(*args, **kwargs):
        done = await delete(*args, **kwargs)
        stored.append(True)
        return done

    def none_free(self, *args, **kwargs):
        if stored:
            raise NoneFree("every connection is taken")
        return connect(self, *args, **kwargs)

    app.monkeypatch.setattr(modal_volumes, "delete_user_datasets", the_last_step)
    app.monkeypatch.setattr(SessionTransaction, "_connection_for_bind", none_free)
    answer = app.client.post("/datasets/upload", files={"file": ("words.txt", b"Some words. " * 2000, "text/plain")})
    assert stored and answer.status_code == 200 and answer.json()["size_bytes"] == 24_000 and file_volumes.datasets.files


def test_an_uploaded_dataset_neednt_be_prose(app, file_volumes):  # noqa: F811
    text = "ACGTTGCA" * 12_000
    answer = app.client.post("/datasets/upload", files={"file": ("genome.txt", text.encode(), "text/plain")})
    assert answer.status_code == 200 and answer.json()["size_bytes"] == len(text) and answer.json()["num_tokens"] == get_tokenizer().count(text)
    for content, reason in ((b"x" * 100, "too small"), (b"\xff" * 20_000, "UTF-8"), (b"\x00" * 20_000, "binary")):
        refused = app.client.post("/datasets/upload", files={"file": ("x.txt", content, "text/plain")})
        assert refused.status_code == 400 and reason in refused.json()["detail"]


# Checks before tokens

LONG = "A sentence of the user's own, with enough words in it to be read. " * 25
ROWS = [{"text": f"{i} {LONG}", "label": i % 2} for i in range(40)]
TEXTS = [f"{i} {LONG}" for i in range(30)]
SEASONS = {"custom": {
    "name": "Seasons", "structure": "cyclic", "values": ["spring", "summer", "autumn", "winter", "monsoon"],
    "templates": [f"{LONG[:200]} {i} {{x}}." for i in range(30)],
}}
PAIRS = {"rows": [{"clean": f"{i} {LONG[:300]} one", "corrupted": f"{i} {LONG[:300]} two"} for i in range(30)]}
PROBE = {"layer": 1, "weights": [0.5] * 192, "bias": 0.0, "pooling": "mean", "method": "logreg", "class_gap": 1.0}
RUNS = {
    "/generate/with-activations/stream": {"model": "nano", "prompt": LONG, "max_tokens": 5},
    "/probes/train": {"model": "nano", "dataset": {"rows": ROWS}},
    "/probes/score": {"model": "nano", "probe": PROBE, "texts": TEXTS[:5]},
    "/probes/steer": {"model": "nano", "probe": PROBE, "prompt": LONG[:500], "alphas": [1.0], "max_tokens": 5},
    "/probes/ablate": {"model": "nano", "probe": PROBE, "dataset": {"rows": ROWS}},
    "/probes/sae": {"model": "nano", "probe": PROBE, "dataset": {"rows": ROWS}, "sae": {"kind": "ozera", "model": "nano", "layer": 1}},
    "/probes/generalize": {"model": "nano", "pooling": "mean", "datasets": [{"rows": ROWS}, {"rows": ROWS[::-1]}]},
    "/geometry/run": {"model": "nano", "concept": SEASONS},
    "/geometry/steer": {"model": "nano", "concept": SEASONS, "position": 3, "dims": 2, "source": 0, "target": 2, "steps": 4, "eval_template": LONG[:200] + " {x}"},
    "/geometry/sae": {"model": "nano", "concept": SEASONS, "sae": {"kind": "ozera", "model": "nano", "layer": 1}},
    "/attribution/run": {"model": "nano", "pairs": PAIRS},
    "/attribution/verify": {"model": "nano", "pairs": PAIRS, "cells": [{"kind": "mlp", "layer": 1}]},
    "/attribution/ablate": {"model": "nano", "pairs": PAIRS, "components": [{"kind": "mlp", "layer": 1}]},
    "/diff/layers": {"base": "nano", "other": CUSTOM, "texts": {"texts": TEXTS}},
    "/diff/directions": {"base": "nano", "other": CUSTOM, "layer": 2, "texts": {"texts": TEXTS}},
    "/diff/patch": {"base": "nano", "other": CUSTOM, "prompt": LONG[:200]},
}


@pytest.mark.parametrize("path", RUNS)
def test_a_run_nobody_can_pay_for_is_refused_before_its_texts_are_tokenized(app, path):  # noqa: F811
    import api.attribution
    import api.diff
    import api.geometry
    import api.probes
    from models.database import CreditBalance

    def no_worker(model_id):
        raise RuntimeError("the runs of this test end where a GPU would start")

    for module in (api.attribution, api.diff, api.geometry, api.probes):
        app.monkeypatch.setattr(module, "_get_inference_worker", no_worker)
    threads = []
    encode, count = bpe_tokenizer.BPETokenizer.encode, bpe_tokenizer.BPETokenizer.count

    def noted(work):
        return lambda self, text: threads.append(threading.current_thread().name) or work(self, text)

    app.monkeypatch.setattr(bpe_tokenizer.BPETokenizer, "encode", noted(encode))
    app.monkeypatch.setattr(bpe_tokenizer.BPETokenizer, "count", noted(count))
    app.db.query(CreditBalance).update({"balance_usd": 0})
    app.db.commit()
    refused = app.client.post(path, json=RUNS[path])
    assert refused.status_code == 402 and refused.json()["detail"].upper().startswith("INSUFFICIENT"), refused.text
    assert not threads and not _transactions(app)

    # With a balance they are, and none of them on the event loop
    app.db.query(CreditBalance).update({"balance_usd": 10})
    app.db.commit()
    assert app.client.post(path, json=RUNS[path]).status_code in (200, 500)
    assert threads and threads[0].startswith("tokenize")


@pytest.mark.parametrize("path", [path for path in RUNS if path != "/probes/score"])
def test_a_run_dearer_than_the_balance_is_refused(app, path):  # noqa: F811
    import api.attribution
    import api.diff
    import api.geometry
    import api.probes
    from models.database import CreditBalance

    def no_worker(model_id):
        raise RuntimeError("no GPU starts here")

    for module in (api.attribution, api.diff, api.geometry, api.probes):
        app.monkeypatch.setattr(module, "_get_inference_worker", no_worker)
    # The balance covers the smallest charge and not the run's own price, which is known once its texts are counted
    app.monkeypatch.setattr(api.probes, "min_gpu_request_charge", lambda model_id: 0.01)
    for balance in ({"balance_usd": 0.05}, {"balance_usd": 10, "reserved_usd": 9.95}):
        app.db.query(CreditBalance).update(balance)
        app.db.commit()
        assert app.client.post(path, json=RUNS[path]).status_code == 402, balance
    assert not _transactions(app)


def test_the_assistants_card_shows_a_price_whatever_the_balance(app):  # noqa: F811
    from core.assistant.loop import RunQuote
    from models.database import CreditBalance
    from services import assistant, assistant_runs
    from services.assistant_tools import ToolContext

    chat, quote = _waiting_run(app)
    app.db.query(CreditBalance).update({"balance_usd": 0})
    app.db.commit()
    for model in (CUSTOM, "nano", "smollm-135m"):
        shown = asyncio.run(assistant_runs.quote("generate", ToolContext(app.users[0]), {**CALL, "model": model}))
        assert isinstance(shown, RunQuote) and shown.estimate >= 0.1, model
    # An Allow the balance no longer covers says so, and the card stays
    with pytest.raises(assistant.BalanceShort):
        asyncio.run(assistant.check_approval(app.db, chat, app.users[0], {"a": "run"}))


@pytest.mark.parametrize("path", [*RUNS, "/generate/stream"])
def test_a_runs_checks_take_one_connection(app, path):  # noqa: F811
    """
    Taking a connection again costs two more trips to the database and back, which everyone waits for. A visualized
    generation needs one again after its prompt is tokenized, for its charge: it's taken in a thread.
    """
    import api.attribution
    import api.diff
    import api.geometry
    import api.main as main
    import api.probes
    from fastapi import HTTPException
    from sqlalchemy import event
    from sqlalchemy.pool import Pool

    taken, on_loop, checks = [], [], []

    def checked(*args, **kwargs):
        # Here a generation would be charged, and the GPU of another run start
        checks.append(len(taken))
        raise HTTPException(status_code=418)

    for module in (api.attribution, api.diff, api.geometry, api.probes):
        app.monkeypatch.setattr(module, "_get_inference_worker", checked)
    app.monkeypatch.setattr(main, "charge_up_front", checked)
    _sign_in(app)

    def note(connection, record, proxy):
        taken.append(record)
        on_loop.append(_on_the_event_loop())

    event.listen(Pool, "checkout", note)
    try:
        answer = app.client.post(path, json=RUNS.get(path) or {"model": "nano", "prompt": LONG, "max_tokens": 5}, headers=SIGNED_IN)
    finally:
        event.remove(Pool, "checkout", note)
    assert answer.status_code in (418, 500) and checks == [2 if path == "/generate/with-activations/stream" else 1], answer.text
    assert not any(on_loop[:checks[0]])


# How long a prompt may be

def test_a_prompt_is_one_its_model_can_read(text_gen, monkeypatch):  # noqa: F811
    from core.open_source import OPEN_SOURCE_MODELS
    from models.database import UploadedModel
    from services import tokenization

    app = text_gen
    counted = []

    async def count(db, texts):
        counted.extend(texts)
        return [1 for _ in texts]

    monkeypatch.setattr(tokenization, "ozera_counts", count)

    def generate(model: str, chars: int, path: str = "/generate/stream"):
        # One word, so that the estimate a prompt is charged by first stays small
        return app.client.post(path, json={"model": model, "prompt": "w" * chars, "max_tokens": 5})

    for model, tokens in (("nano", 512), (CUSTOM, 64), *((model, OPEN_SOURCE_MODELS[model].max_seq_len) for model in ("smollm-135m", "qwen3-0.6b", "smollm3-3b"))):
        limit = max(16 * tokens, 20_000)
        before, calls = _balance(app), len(app.gen.calls)
        for path in ("/generate/stream", "/generate/with-activations/stream"):
            refused = generate(model, limit + 1, path)
            assert refused.status_code == 400, (model, path)
            assert refused.json()["detail"] == f"This prompt has {limit + 1:,} characters; {model} takes at most {limit:,}. Shorten it."
        assert _balance(app) == before and len(app.gen.calls) == calls and not counted, "nothing charged, started or tokenized"
        assert _stream_events(generate(model, limit))[-1]["type"] == "done", model
        assert len(app.gen.calls[-1]["prompt"]) == limit

    # An uploaded model's word for its context window counts as far as the longest one here (SmolLM3's)
    app.current["user"] = app.users[1]
    app.db.add(UploadedModel(user_id=app.users[1], name="old", model_id="old", file_size_bytes=6000, num_parameters=6000, num_layers=1,
                             num_heads=1, hidden_dim=64, vocab_size=8, max_seq_len=10**9, created_at=datetime(2026, 12, 1)))
    app.db.commit()
    refused = generate("old", 16 * 65_536 + 1)
    assert refused.status_code == 400 and refused.json()["detail"].endswith("old takes at most 1,048,576. Shorten it.")


def test_a_visualized_prompt_past_the_context_window_is_refused_with_its_tokens(text_gen):  # noqa: F811
    app = text_gen
    refused = app.client.post("/generate/with-activations/stream", json={"model": "nano", "prompt": "word " * 600, "max_tokens": 5})
    assert refused.status_code == 400 and "limited to its context window of 512 tokens" in refused.json()["detail"]
    assert f"This prompt has {len(_plain('word ' * 600))} tokens" in refused.json()["detail"] and _balance(app) == Decimal(10)


# The workers count as the backend does

def test_the_backends_image_carries_the_tokenizers_files():
    image = _read("Dockerfile")
    assert re.search(r"^ENV TIKTOKEN_CACHE_DIR=\S+\nRUN python -c \"import tiktoken; tiktoken.get_encoding\('gpt2'\)\"$", image, re.M)


def test_every_worker_has_the_backends_tokenizer():
    version = re.search(r"^tiktoken==(\S+)$", _read("requirements-deploy.txt"), re.M)[1]
    assert re.search(r"^tiktoken==(\S+)", _read("requirements.txt"), re.M)[1] == version
    images = [name for name in os.listdir(os.path.join(BACKEND, "services")) if name.startswith("modal_") and '"tiktoken' in _read("services", name)]
    assert {"modal_inference.py", "modal_worker.py", "modal_feature_stats.py", "modal_sae_inference.py"} <= set(images)
    for name in images:
        text = _read("services", name)
        assert 0 < text.find(f'.pip_install("tiktoken=={version}")') < text.index(".add_local_dir("), name
