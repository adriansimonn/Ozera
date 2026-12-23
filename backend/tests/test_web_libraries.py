"""
What the backend relies on in FastAPI, Starlette, python-multipart and slowapi, so that an update
of them shows here first: when a request's database session closes, how a form and a JSON body are
read and what they may hold, whom a rate limit counts, and what the page is told when it is refused.
Run from backend/: python -m pytest tests/test_web_libraries.py
"""

import asyncio
import os
import sys
import threading

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.test_runs import app  # noqa: E402, F401

PAGE = {"Origin": "http://localhost:3000"}


def test_these_are_the_versions_that_run():
    """What is tested here is what production installs from its file (and a developer from the other)."""
    from importlib.metadata import version

    folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in ("requirements-deploy.txt", "requirements.txt"):
        with open(os.path.join(folder, name)) as f:
            pins = dict(line.split("#")[0].strip().split("==") for line in f if "==" in line and not line.startswith("#"))
        for library in ("fastapi", "starlette", "python-multipart", "slowapi", "tiktoken"):
            assert pins[library] == version(library), (name, library)


# When the session of Depends(get_db) closes

@pytest.fixture()
def order(monkeypatch):
    """
    `order(path)` asks an app whose routes take their session from db.get_db, as uvicorn asks it,
    and returns what happened, in order. `leaves`: the client hangs up after that many pieces of
    the answer. `given_up`: the server cancels the request in the middle of its route.
    """
    import db as database
    from fastapi import Depends, FastAPI, HTTPException
    from fastapi.responses import StreamingResponse

    log: list[str] = []
    server = threading.get_ident()

    class Session:
        def __init__(self):
            log.append("opened")

        def close(self):
            log.append("closed on the event loop" if threading.get_ident() == server else "closed")

    monkeypatch.setattr(database, "SessionLocal", Session)
    small = FastAPI()

    def user(session=Depends(database.get_db)):
        return session

    @small.get("/answer")
    async def answer(session=Depends(database.get_db), current=Depends(user)):
        log.append("same session" if session is current else "two sessions")
        return {}

    @small.get("/refused")
    async def refused(session=Depends(database.get_db)):
        raise HTTPException(status_code=402)

    @small.get("/stream")
    async def stream(session=Depends(database.get_db)):
        async def pieces():
            for _ in range(3):
                yield b"piece"
                await asyncio.sleep(0.01)

        return StreamingResponse(pieces())

    @small.get("/early")
    async def early(session=Depends(database.get_db, scope="function")):
        async def pieces():
            yield b"piece"

        return StreamingResponse(pieces())

    @small.get("/waits")
    async def waits(session=Depends(database.get_db)):
        log.append("waiting")
        await asyncio.sleep(60)

    async def ask(path: str, leaves: int = None, given_up: bool = False) -> list[str]:
        log.clear()
        left = asyncio.Event()
        messages = [{"type": "http.request", "body": b""}]

        async def receive():
            if messages:
                return messages.pop()
            await left.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.start":
                log.append(str(message["status"]))
            elif message.get("body"):
                log.append("sent")
                if log.count("sent") == leaves:
                    left.set()

        request = asyncio.create_task(small({
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1", "method": "GET", "scheme": "http",
            "path": path, "raw_path": path.encode(), "root_path": "", "query_string": b"", "headers": [], "client": None, "server": None,
        }, receive, send))
        if given_up:
            while "waiting" not in log:
                await asyncio.sleep(0.005)
            request.cancel()
        await asyncio.wait([request], timeout=5)
        assert request.done() and request.cancelled() == given_up
        return list(log)

    return lambda path, **how: asyncio.run(ask(path, **how))


def test_a_session_closes_after_the_answer_and_before_a_refusal(order):
    # In a worker thread each time, never on the event loop; the sign-in's session is the route's
    assert order("/answer") == ["opened", "same session", "200", "sent", "closed"]
    assert order("/refused") == ["opened", "closed", "402", "sent"]


def test_a_streamed_answer_holds_its_session_to_its_end(order):
    assert order("/stream") == ["opened", "200", "sent", "sent", "sent", "closed"]
    assert order("/stream", leaves=2) == ["opened", "200", "sent", "sent", "closed"], "the client left: the rest isn't made"
    # Unless it asks for one that closes when the route returns
    assert order("/early") == ["opened", "closed", "200", "sent"]


def test_a_request_the_server_gives_up_closes_its_session(order):
    assert order("/waits", given_up=True) == ["opened", "waiting", "closed"]


# Forms

def _form(*parts: tuple[str, bytes], more: str = "") -> dict:
    """A request with these (header lines, content) parts as its form, and `more` in its own Content-Type."""
    body = b"".join(b"--part\r\n" + head.encode() + b"\r\n\r\n" + content + b"\r\n" for head, content in parts)
    return {"content": body + b"--part--\r\n", "headers": {"Content-Type": "multipart/form-data; boundary=part" + more}}


FILE = 'Content-Disposition: form-data; name="file"; filename="für-東京.safetensors"'
NAME = 'Content-Disposition: form-data; name="model_name"'


def test_the_text_of_a_form_is_utf8_whatever_its_request_says(app):
    for more in ("", "; charset=utf-8", "; charset=utf-16"):
        # A name that may be used, from someone who has a model already; then one that may not
        taken = app.client.post("/training/models/upload", **_form((FILE, b"x" * 2000), (NAME, b"my-model"), more=more))
        assert taken.status_code == 409, (more, taken.text)
        refused = app.client.post("/training/models/upload", **_form((FILE, b"x" * 2000), (NAME, "für-東京".encode()), more=more))
        assert refused.status_code == 400 and refused.json()["detail"].startswith("Model name must be")
        # A file's name comes back as it was sent
        rows = app.client.post("/probes/datasets/parse", **_form((FILE.replace("safetensors", "csv"), b"text,label\na,0\nb,1\n"), more=more))
        assert rows.status_code == 200 and rows.json()["filename"] == "für-東京.csv"


def test_what_a_form_may_hold(app):
    def answer(**request) -> tuple[int, object]:
        response = app.client.post("/datasets/upload", **request)
        return response.status_code, response.json()["detail"]

    text = 'Content-Disposition: form-data; name="note"'
    assert answer(**_form((FILE, b"x"))) == (400, "Only .txt files are accepted")
    assert answer(**_form((text, b"x" * 1_048_577), (FILE, b"x"))) == (400, "Part exceeded maximum size of 1024KB.")
    assert answer(**_form(*[(text, b"x")] * 1001)) == (400, "Too many fields. Maximum number of fields is 1000.")
    assert answer(**_form(*[(FILE, b"x")] * 1001)) == (400, "Too many files. Maximum number of files is 1000.")
    # A part's headers: 8 of them, each a line of about 4 KB
    assert answer(**_form((FILE + "\r\nX-Note: x" * 7, b"x"))) == (400, "Only .txt files are accepted")
    assert answer(**_form((FILE + "\r\nX-Note: x" * 8, b"x"))) == (400, "Invalid multipart data.")
    assert answer(**_form((FILE + "\r\nX-Note: " + "x" * 5000, b"x"))) == (400, "Invalid multipart data.")
    # A backslash before a closing quote, itself escaped, doesn't open the quote again
    assert answer(**_form(('Content-Disposition: form-data; name="file"; note="a\\\\"; filename="a.md"', b"x"))) == (400, "Only .txt files are accepted")
    # The other kind of form has the same limits
    assert answer(data={"note": "x" * 1_048_577}) == (400, "Field exceeded maximum size of 1024KB.")
    assert answer(content="a=x&" * 1001, headers={"Content-Type": "application/x-www-form-urlencoded"})[1] == "Too many fields. Maximum number of fields is 1000."


def test_a_form_without_its_file_says_so(app):
    missing = [{"type": "missing", "loc": ["body", "file"], "msg": "Field required", "input": None}]
    # No form, one without the field, and a browser's file box that nothing was chosen in
    empty = _form(('Content-Disposition: form-data; name="file"; filename=""\r\nContent-Type: application/octet-stream', b""))
    for request in ({}, {"data": {"note": "x"}}, empty):
        response = app.client.post("/datasets/upload", **request)
        assert response.status_code == 422 and response.json()["detail"] == missing


# JSON bodies

def test_a_json_body_has_to_say_that_it_is_one(app):
    def status(**headers) -> int:
        return app.client.patch("/settings", content=b'{"settings": {}}', headers=headers).status_code

    assert status(**{"Content-Type": "application/json"}) == status(**{"Content-Type": "application/json; charset=utf-8"}) == 200
    assert status(**{"Content-Type": "text/plain"}) == status() == 422


# What the page is told

def test_a_refusal_reaches_the_page_as_it_reads_it(app):
    """api/client.ts's responseError reads `detail`, a string or a list of {loc, msg}; without the CORS header it reads nothing."""
    refused = app.client.post("/generate/stream", json={"prompt": "a", "max_tokens": 0}, headers=PAGE)
    assert refused.status_code == 422 and refused.json()["detail"] == [
        {"type": "greater_than_equal", "loc": ["body", "max_tokens"], "msg": "Input should be greater than or equal to 1", "input": 0, "ctx": {"ge": 1}},
    ]
    unknown = app.client.get("/runs/none", headers=PAGE)
    assert unknown.status_code == 404 and isinstance(unknown.json()["detail"], str)
    for response in (refused, unknown):
        assert response.headers["access-control-allow-origin"] == PAGE["Origin"] and response.headers["x-robots-tag"] == "noindex, nofollow"


def test_a_rate_limit_counts_each_user_apart(app, monkeypatch):
    import api.main as main
    from middleware import auth_middleware
    from models.database import User

    # The real sign-in, which tells the limiter who asks (middleware/rate_limit.py)
    main.app.dependency_overrides.pop(auth_middleware.get_current_user)
    for user in app.db.query(User):
        user.supabase_user_id = f"id-{user.id}"
    app.db.commit()
    monkeypatch.setattr(auth_middleware, "verify_supabase_token", lambda token: {"sub": f"id-{token}", "email": "a@example.com"})
    monkeypatch.setattr(main.limiter, "enabled", True)
    main.limiter.reset()

    def save(user_id: int):
        return app.client.patch("/settings", json={"settings": {}}, headers={"Authorization": f"Bearer {user_id}", **PAGE})

    try:
        first, second = app.users
        assert {save(first).status_code for _ in range(60)} == {200}
        over = save(first)
        assert over.status_code == 429 and over.json() == {"detail": "Rate limit exceeded: 60 per 1 minute"}
        assert over.headers["access-control-allow-origin"] == PAGE["Origin"]
        assert save(second).status_code == 200
    finally:
        main.limiter.reset()
