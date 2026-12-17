"""
The assistant and stored runs (STORAGE_PLAN.md's Phase 5): get_run reads a run of every kind the
store holds, as its run tool reports one, and lists the user's newest; open_run gives a run's
address on its page; save_run saves and renames through the store, so the limit applies;
get_balance reports storage. None of it reaches a GPU worker or writes a transaction.
Run from backend/: python -m pytest tests/test_assistant_stored_runs.py
"""

import asyncio
import json
import os
import sys
from datetime import datetime, timedelta

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.assistant.loop import RunQuote  # noqa: E402
from core.assistant.models import CUT_BYTES_PER_TOKEN, MAX_RESULT_TOKENS  # noqa: E402
from tests.test_generation_store import _generate, gen  # noqa: E402, F401
from tests.test_run_kinds import FOLLOW_UPS, SAE_RUNS, _follow, _post, _stream_events, labs  # noqa: E402, F401
from tests.test_runs import REQUESTS, _counted, _row, _run, _set_limit, _transactions, _usage, app  # noqa: E402, F401


def _tool(app, name: str, args: dict, user_id=None):
    """A read or UI tool, as the loop runs one."""
    from services.assistant_tools import ToolContext, execute

    return asyncio.run(execute(name, ToolContext(user_id or app.users[0]), args))


def _read(app, run_id: str, user_id=None):
    return _tool(app, "get_run", {"run_id": run_id, "page": ""}, user_id)


def _quote(app, args: dict, user_id=None):
    from services import assistant_runs
    from services.assistant_tools import ToolContext

    return asyncio.run(assistant_runs.quote("save_run", ToolContext(user_id or app.users[0]), args))


def _save(app, args: dict, user_id=None):
    from services import assistant_runs
    from services.assistant_tools import ToolContext

    return asyncio.run(assistant_runs.run("save_run", ToolContext(user_id or app.users[0]), args))


def _fits(content) -> bool:
    """Whether a result goes to Claude whole (the loop cuts what is over MAX_RESULT_TOKENS)."""
    return len(json.dumps(content, ensure_ascii=False, separators=(",", ":")).encode()) <= MAX_RESULT_TOKENS * CUT_BYTES_PER_TOKEN


def _every_kind(app) -> dict[str, str]:
    """A stored run of every kind the store holds (and each of a kind's views), through its own route: {name: run_id}."""
    made = {}
    roots = {}
    for name in REQUESTS:
        _, response = _run(app, name)
        made[name] = response["run_id"]
        roots[name] = response
    for kind, (root, _, _) in FOLLOW_UPS.items():
        made[kind] = _follow(app, kind, roots[root])[1]["run_id"]
    made["continuation"] = _post(app, "/patching/run", {
        "model": "nano", "source_prompt": "The ferry left the harbor at dawn", "target_prompt": "The train left the station at dusk",
        "patches": [{"layer": 2, "patch_type": "residual", "positions": [1]}], "max_tokens": 4, "temperature": 0,
    })["run_id"]
    job = _post(app, "/circuits/jobs", {"model": "gemma-3-270m", "prompt": "The capital of France is", "target": " Paris"})
    graph = app.client.get(f"/circuits/jobs/{job['job_id']}/graph").json() if app.client.get(f"/circuits/jobs/{job['job_id']}").json()["graph"] == "stored" else None
    assert graph is not None, "the graph is a stored run once its job settles"
    made["circuit"] = job["job_id"]
    nodes = [node["id"] for node in graph["nodes"] if node["kind"] == "feature"][:2]
    made["circuit_intervene"] = _post(app, "/circuits/intervene", {"job_id": job["job_id"], "nodes": nodes, "scale": 0, "seed": 1})["run_id"]
    # An analysis of the SAE service's own shape (a dense SAE: most of its features on every token)
    app.sae.RESPONSES = {**app.sae.RESPONSES, "/sae/analyze": {
        "num_tokens": 5, "tokens": ["The", " cat", " sat", " down", "."],
        "metrics": {"total_features": 1536, "avg_l0": 900.0, "num_active_features": 1400, "max_activation": 4.25},
        "top_features": [{"feature_id": 3, "token": " cat", "token_idx": 1, "activation": 4.25}, {"feature_id": 7, "token": " sat", "token_idx": 2, "activation": 2.5}],
        "features": {"sparse_activations": [{"3": 0.5, "7": 0.25}, {"3": 4.25}, {"7": 2.5, "3": 1.0}, {"9": 0.75}, {}]},
    }}
    made["sae_analyze"] = _post(app, SAE_RUNS["analyze"][0], SAE_RUNS["analyze"][3])["run_id"]
    made["sae_compare-features"] = _post(app, SAE_RUNS["compare"][0], SAE_RUNS["compare"][3])["run_id"]
    made["sae_compare-layers"] = _post(app, SAE_RUNS["layers"][0], SAE_RUNS["layers"][3])["run_id"]
    made["generation"] = _generate(app)[0]
    text = _stream_events(app.client.post("/generate/stream", json={"model": "nano", "prompt": "Tell me a story.", "max_tokens": 5, "temperature": 0.0}))
    assert text[-1]["type"] == "done" and text[-1]["stored"]["kept"], text[-1]
    made["generation-text"] = text[-1]["run_id"]
    return made


def _unreachable(app) -> None:
    """Every GPU worker and the SAE service are unreachable from here on, and nothing read lately is held in memory."""
    import services.modal_inference as mi
    from services.runs import cache

    def gone(*args, **kwargs):
        raise AssertionError("reading a stored run must not reach a GPU worker")

    app.down()
    app.monkeypatch.setattr(mi, "get_inference_worker", gone)
    cache.clear()


def test_get_run_reads_every_kind_and_lists_without_a_gpu_or_a_charge(labs, gen):
    from models.database import Run
    from services import assistant_runs
    from services.runs import kinds

    app = labs
    made = _every_kind(app)
    assert {app.db.query(Run.kind).filter(Run.public_id == run_id).scalar() for run_id in made.values()} == set(kinds.KINDS)
    assert set(assistant_runs.READERS) == set(kinds.KINDS), "a reader for every kind the store holds"
    before = len(_transactions(app))
    runs = app.db.query(Run).count()
    _unreachable(app)

    read = {}
    for name, run_id in made.items():
        outcome = _read(app, run_id)
        assert not outcome.error, (name, outcome.content)
        content = outcome.content
        row = _row(app, run_id)
        assert content["run_id"] == run_id and content["kept"] is True and content["name"] == row.title, name
        assert content["kind"] == kinds.label(row.kind, row.view) and content["kept_until"] == row.expires_at.isoformat(timespec="seconds") + "Z", name
        assert _fits(content), f"{name}'s read is cut on its way to Claude"
        assert "Opened" not in (content.get("note") or ""), f"{name}: reading a run opens nothing"
        read[name] = content
    assert len(_transactions(app)) == before and app.db.query(Run).count() == runs, "no charge, and nothing new stored"

    # Each as its run tool reports it
    assert read["sweep"]["best_by_probe"] and read["sweep"]["by_position"] and read["sweep"]["dataset"] == "Bridges"
    assert read["geometry"]["hypotheses"] and read["attribution"]["heads_by_layer"] and read["attribution"]["top_heads"]
    assert [read[f"diff-{view}"]["view"] for view in ("layers", "directions", "patch")] == ["layers", "directions", "patch"]
    # A follow-up names the run it follows, and reads what only that run knows from it
    for kind, (root, _, _) in FOLLOW_UPS.items():
        assert read[kind]["follows"] == made[root] and "follow_ups" not in read[kind], kind
    score = read["probe_score"]
    assert score["probe"]["labels"] == ["closed", "open"] and score["probe"]["name"].startswith("the sweep's probe") and len(score["texts"]) == 2
    assert score["texts"][0]["reads_as"] in ("closed", "open") and score["probe"]["id"] is None
    assert read["probe_steer"]["against_controls"] and read["probe_steer"]["prompt"] == "The bridge over the river was"
    assert read["probe_ablate"]["finding"] and read["probe_ablate"]["dataset"] == "Bridges"
    assert read["probe_sae"]["sae"] == "ozera:nano:2" and read["probe_sae"]["nearest"][0]["link"].startswith("ozera:feature?sae=ozera:nano:2")
    assert read["probe_generalize"]["conditions"] == ["Doors", "Locks"]
    assert read["geometry_steer"]["walk"] == "spring → autumn" and read["geometry_sae"]["sae"] == "ozera:nano:2"
    verify = read["attribution_verify"]
    assert verify["cells_patched"] == 2 and {cell["cell"] for cell in verify["largest_exact"]} == {"L0H0", "L1 mlp"}
    assert read["attribution_ablate"]["components"] == ["L0H1"] and set(read["attribution_ablate"]["methods"]) == {"zero", "mean"}
    assert read["continuation"]["model"] == "nano" and "baseline_output" in read["continuation"]
    circuit = read["circuit"]
    assert circuit["graph_id"] == made["circuit"] and circuit["prompt"] == "The capital of France is" and circuit["top_features"]
    assert [f["run_id"] for f in circuit["follow_ups"]] == [made["circuit_intervene"]]
    intervention = read["circuit_intervene"]
    assert intervention["graph_id"] == made["circuit"] and intervention["nodes"][0]["layer"] is not None, "where its nodes sit, from the graph"
    analysis = read["sae_analyze"]
    assert analysis["sae"] == "ozera:nano:2" and analysis["text"] == "The cat sat down." and analysis["tokens"] == 5 and analysis["warning"].startswith("Dense")
    assert analysis["strongest_pairs"][0] == {"feature": 3, "link": "ozera:feature?sae=ozera:nano:2&n=3&model=nano", "token": " cat", "position": 1, "activation": 4.25}
    assert analysis["by_token"][2] == {"position": 2, "token": " sat", "active": 2, "top": [[7, 2.5], [3, 1.0]]}
    assert read["sae_compare-features"]["view"] == "features" and read["sae_compare-layers"]["view"] == "layers"
    capture = read["generation"]
    assert capture["activation_id"] == made["generation"] and capture["generated_tokens"] == 6 and capture["attention"] == "kept" and capture["text"]
    text = read["generation-text"]
    assert text["prompt"] == "Tell me a story." and text["generated_tokens"] == 5 and text["text"] and "get_activation can't" in text["note"]
    # A root lists the runs made from it, newest first
    assert {f["run_id"] for f in read["sweep"]["follow_ups"]} == {made[k] for k, (root, _, _) in FOLLOW_UPS.items() if root == "sweep"}
    assert {f["kind"] for f in read["attribution"]["follow_ups"]} == {"Activation patching", "Ablation"}

    # The list: the newest runs nothing precedes, on every page or one
    listed = _tool(app, "get_run", {"run_id": "", "page": ""})
    assert not listed.error and _fits(listed.content) and listed.chip == "Your runs"
    ids = [run["run_id"] for run in listed.content["runs"]]
    roots = {run_id for name, run_id in made.items() if name not in FOLLOW_UPS and name != "circuit_intervene"}
    assert set(ids) == roots and len(ids) == len(roots) == 13 and listed.content["listed"] == "the newest 13 of 13"
    made_at = [run["made"] for run in listed.content["runs"]]
    assert made_at == sorted(made_at, reverse=True) and listed.content["now"] >= made_at[0], "newest first, next to the server's time"
    first = next(run for run in listed.content["runs"] if run["run_id"] == made["sweep"])
    assert first == {"run_id": made["sweep"], "kind": "Probe sweep", "page": "probes", "name": "Bridges · nano", "shows": first["shows"],
                     "model": "nano", "made": first["made"], "kept_until": first["kept_until"]} and "60 examples" in first["shows"]
    probes = _tool(app, "get_run", {"run_id": "", "page": "probes"})
    assert [run["run_id"] for run in probes.content["runs"]] == [made["sweep"]] and probes.content["listed"] == "the newest 1 of 1 on Probe Lab"
    assert _tool(app, "get_run", {"run_id": "", "page": "nowhere"}).error
    # At most 20, and it says how many there are
    app.monkeypatch.setattr("services.assistant_tools.RUNS_LISTED", 3)
    short = _tool(app, "get_run", {"run_id": "", "page": ""})
    assert len(short.content["runs"]) == 3 and short.content["listed"] == "the newest 3 of 13" and "page" in short.content["more"]
    # Another user's list is their own, and this user's IDs aren't theirs to read
    other = _tool(app, "get_run", {"run_id": "", "page": ""}, app.users[1])
    assert other.content["runs"] == [] and _read(app, made["sweep"], app.users[1]).error
    assert len(_transactions(app)) == before, "listing writes nothing either"


def test_open_run_sends_the_runs_address_and_answers_plainly_for_one_that_is_gone(labs, gen):
    from core.assistant.loop import _finish_chip
    from services.runs import store

    app = labs
    made = _every_kind(app)
    before = len(_transactions(app))
    _unreachable(app)
    pages = {"sweep": "/probes", "geometry": "/geometry", "attribution": "/attribution", "diff-layers": "/diff", "diff-directions": "/diff",
             "diff-patch": "/diff", "continuation": "/attribution", "circuit": "/circuits", "circuit_intervene": "/circuits",
             "sae_analyze": "/sae", **{kind: {"sweep": "/probes", "geometry": "/geometry", "attribution": "/attribution"}[root]
                                        for kind, (root, _, _) in FOLLOW_UPS.items()}}
    for name, path in pages.items():
        outcome = _tool(app, "open_run", {"run_id": made[name]})
        assert not outcome.error, (name, outcome.content)
        assert outcome.ui == {"type": "navigate", "page": path[1:], "route": f"{path}?run={made[name]}"}, name
        assert outcome.content["name"] == _row(app, made[name]).title and outcome.chip.startswith("Opened ")
    # A generation opens by ?id=, with or without visualizations
    for name in ("generation", "generation-text"):
        assert _tool(app, "open_run", {"run_id": made[name]}).ui["route"] == f"/generate?id={made[name]}"
    # The browser gets the action as navigate's, so the page opens the run from the account
    events = []
    _finish_chip({"id": "toolu_1", "name": "open_run", "kind": "ui", "chip": "Open run"}, _tool(app, "open_run", {"run_id": made["sweep"]}), events.append)
    assert events[1] == {"type": "ui", "action": {"type": "navigate", "page": "probes", "route": f"/probes?run={made['sweep']}"}}

    # A comparison of SAEs is kept but no page reopens it: said plainly, nothing sent to the browser
    compare = _tool(app, "open_run", {"run_id": made["sae_compare-features"]})
    assert compare.error and compare.ui is None and "downloads" in compare.content["error"]
    # Another user's ID, one that was never there and an empty one are not found
    for run_id, user in ((made["sweep"], app.users[1]), ("sweep-00000000", None), ("", None)):
        missing = _tool(app, "open_run", {"run_id": run_id}, user)
        assert missing.error and missing.ui is None and "No run with that run_id" in missing.content["error"]
    # An expired run: its record, and nothing opened
    asyncio.run(store.expire(app.db, datetime.utcnow() + timedelta(days=31)))
    expired = _tool(app, "open_run", {"run_id": made["sweep"]})
    assert expired.error and expired.ui is None and "expired on" in expired.content["error"] and expired.content["record"]["title"] == "Bridges · nano"
    gone = _read(app, made["sweep"])
    assert gone.error and gone.content["kept"] is False and gone.content["record"]["kind"] == "sweep" and "expired" in gone.content["error"]
    listed = _tool(app, "get_run", {"run_id": "", "page": "probes"}).content["runs"]
    assert listed[0]["expired"] is True and "kept_until" not in listed[0], "a record is listed as one"
    # A deleted run is not found
    assert asyncio.run(store.delete(app.db, app.users[0], [made["geometry"]])) >= 1
    assert "No run with that run_id" in _tool(app, "open_run", {"run_id": made["geometry"]}).content["error"]
    assert len(_transactions(app)) == before


def test_save_run_saves_and_renames_through_the_store(labs):
    from services.runs import usage

    app = labs
    _, sweep = _run(app, "sweep")
    run_id = sweep["run_id"]
    _, steer = _follow(app, "probe_steer", sweep)
    before = len(_transactions(app))
    _unreachable(app)

    # Its card: free, with what is saved and what it counts for
    quoted = _quote(app, {"run_id": run_id, "name": "baseline"})
    assert isinstance(quoted, RunQuote) and quoted.estimate == 0.0 and quoted.title == "Save a run" and quoted.chip == "Save run · baseline"
    details = dict(quoted.details)
    assert details["Run"] == "Bridges · nano · Probe Lab" and details["With"] == "its 1 follow-up" and details["Name"] == "baseline"
    assert details["Storage"] == f"{round(_counted(app, run_id) / 1000 + _counted(app, steer['run_id']) / 1000):,} KB of your limit"
    assert _row(app, run_id).pinned is False, "pricing saves nothing"

    saved = _save(app, {"run_id": run_id, "name": "  baseline  "})
    assert not saved.error and saved.chip == "Saved run · baseline", saved.content
    assert saved.content["saved"] is True and saved.content["name"] == "baseline" and saved.content["run_id"] == run_id
    assert saved.content["follow_ups_saved_with_it"] == 1 and saved.content["charged_usd"] == 0 and saved.charged == 0
    row, child = _row(app, run_id), _row(app, steer["run_id"])
    assert (row.pinned, row.expires_at, row.title) == (True, None, "baseline") and child.pinned and child.expires_at is None
    counted = _counted(app, run_id) + _counted(app, steer["run_id"])
    assert _usage(app).saved_items == 2 and usage.recount(app.db, app.users[0]) == {}, "counted as the page's own Save counts it"
    assert saved.content["storage"] == {"used_mb": round(_usage(app).counted_bytes / 1e6, 2), "limit_mb": 100.0} and counted > 0
    assert _read(app, run_id).content["saved"] is True and "kept_until" not in _read(app, run_id).content
    assert app.client.get(f"/runs/{run_id}").json()["title"] == "baseline", "what the page's Runs list shows"

    # Saved already: a name renames it, and nothing more is counted
    used = _usage(app).counted_bytes
    again = _quote(app, {"run_id": run_id, "name": "baseline v2"})
    assert isinstance(again, RunQuote) and again.title == "Rename a saved run" and "Storage" not in dict(again.details)
    renamed = _save(app, {"run_id": run_id, "name": "baseline v2"})
    assert renamed.content["name"] == "baseline v2" and _row(app, run_id).title == "baseline v2" and _usage(app).counted_bytes == used
    assert renamed.chip == "Renamed run · baseline v2" and renamed.run == {"id": run_id, "page": "probes"}
    nothing = _quote(app, {"run_id": run_id, "name": ""})
    assert not isinstance(nothing, RunQuote) and nothing.error and "already saved" in nothing.content["error"]
    assert _quote(app, {"run_id": run_id, "name": "x" * 201}).error

    # A follow-up's ID: the run it follows is what is saved (they are saved as one), and the name is the follow-up's
    app.client.patch(f"/runs/{run_id}", json={"saved": False})
    assert _row(app, run_id).pinned is False
    via = _quote(app, {"run_id": steer["run_id"], "name": "strong steer"})
    assert dict(via.details)["Run"] == "baseline v2 · Probe Lab" and "which follows it" in dict(via.details)["Given"]
    out = _save(app, {"run_id": steer["run_id"], "name": "strong steer"})
    assert not out.error and out.content["run_id"] == run_id and out.content["name"] == "baseline v2", out.content
    assert out.content["given"]["run_id"] == steer["run_id"] and out.content["given"]["name"] == "strong steer"
    assert _row(app, run_id).pinned and _row(app, steer["run_id"]).pinned and _row(app, steer["run_id"]).title == "strong steer"
    assert _row(app, run_id).title == "baseline v2" and usage.recount(app.db, app.users[0]) == {}
    assert len(_transactions(app)) == before, "saving and renaming write no transaction"


def test_save_run_at_a_full_limit_says_what_is_used_and_how_to_make_room(labs):
    from services.runs import usage

    app = labs
    _, sweep = _run(app, "sweep")
    run_id = sweep["run_id"]
    title = _row(app, run_id).title
    used = _usage(app).counted_bytes
    _set_limit(app, used + 10)
    before = len(_transactions(app))

    # No card for a save that can't fit: the answer, with the account's figures and both ways out
    full = _quote(app, {"run_id": run_id, "name": "baseline"})
    assert not isinstance(full, RunQuote) and full.error and full.content["saved"] is False
    assert full.content["storage"] == {"used_mb": round(used / 1e6, 2), "limit_mb": round((used + 10) / 1e6, 2),
                                       "this_run_mb": round(_counted(app, run_id) / 1e6, 2)}
    message = full.content["error"]
    assert "storage is full" in message and "delete saved runs" in message and "buy credits" in message and "50 MB" in message
    assert f"{used / 1e6:,.1f} MB of {(used + 10) / 1e6:,.1f} MB used, and this run takes {round(_counted(app, run_id) / 1000):,} KB" in message

    # The limit filled between the card and Allow: the same answer, and nothing changed (the name neither)
    _set_limit(app, 200_000_000)
    assert isinstance(_quote(app, {"run_id": run_id, "name": "baseline"}), RunQuote)
    _set_limit(app, used + 10)
    refused = _save(app, {"run_id": run_id, "name": "baseline"})
    assert refused.error and refused.content["saved"] is False and "storage is full" in refused.content["error"] and refused.content["charged_usd"] == 0
    row = _row(app, run_id)
    assert (row.pinned, row.title) == (False, title) and row.expires_at is not None and _usage(app).counted_bytes == used
    assert len(_transactions(app)) == before


def test_save_run_refuses_another_users_run_and_an_expired_one(labs):
    from services.runs import store

    app = labs
    _, sweep = _run(app, "sweep")
    run_id = sweep["run_id"]
    for attempt in (_quote(app, {"run_id": run_id, "name": "mine now"}, app.users[1]), _save(app, {"run_id": run_id, "name": "mine now"}, app.users[1]),
                    _quote(app, {"run_id": "sweep-00000000", "name": "x"}), _quote(app, {"run_id": "", "name": "x"})):
        assert not isinstance(attempt, RunQuote) and attempt.error and "No run with that run_id" in attempt.content["error"]
    assert _row(app, run_id).pinned is False and _row(app, run_id).title == "Bridges · nano"

    asyncio.run(store.expire(app.db, datetime.utcnow() + timedelta(days=31)))
    for attempt in (_quote(app, {"run_id": run_id, "name": "baseline"}), _save(app, {"run_id": run_id, "name": "baseline"})):
        assert attempt.error and "expired" in attempt.content["error"] and "nothing to save" in attempt.content["error"]
    assert _row(app, run_id).pinned is False and _row(app, run_id).title == "Bridges · nano" and _usage(app).saved_items == 0


def test_get_balance_reports_storage(labs):
    app = labs
    empty = _tool(app, "get_balance", {}).content
    assert empty["storage"]["limit_mb"] == 100.0 and empty["available_usd"] == 10.0
    _, sweep = _run(app, "sweep")
    app.client.patch(f"/runs/{sweep['run_id']}", json={"saved": True})
    after = _tool(app, "get_balance", {}).content["storage"]
    usage = app.client.get("/runs/usage").json()
    assert after == {"used_mb": round(usage["used_bytes"] / 1e6, 2), "limit_mb": round(usage["limit_bytes"] / 1e6, 2)}
    assert after["used_mb"] > empty["storage"]["used_mb"]


# The plan's sentence, with the model scripted: the production loop in manual mode

def _events(response) -> list[dict]:
    assert response.status_code == 200, response.text
    return [json.loads(line[len("data: "):]) for line in response.text.splitlines() if line.startswith("data: ")]


def test_a_run_from_yesterday_is_found_opened_and_saved_with_no_gpu(labs):
    pytest.importorskip("anthropic")
    from models.database import Run, TransactionType
    from services import assistant
    from tests.test_assistant_modes import Client, reply, use

    app = labs
    _, sweep = _run(app, "sweep")
    run_id = sweep["run_id"]
    _run(app, "geometry")
    # The sweep was made yesterday
    yesterday = datetime.utcnow() - timedelta(days=1)
    app.db.query(Run).filter(Run.public_id == run_id).update({"created_at": yesterday, "expires_at": yesterday + timedelta(days=30)})
    app.db.commit()
    before = len(_transactions(app))
    runs = app.db.query(Run).count()
    _unreachable(app)

    client = Client(
        reply(use("t1", "get_run", {"run_id": "", "page": ""}), stop="tool_use"),
        reply(use("t2", "open_run", {"run_id": run_id}), use("t3", "save_run", {"run_id": run_id, "name": "baseline"}), stop="tool_use"),
        reply({"type": "text", "text": "Opened in the [Probe Lab](ozera:page/probes) and saved as baseline."}),
    )
    app.monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    app.monkeypatch.setattr(assistant, "_client", client)
    # What a turn remembers per process (the counted prefix, and that a call wrote it to the cache) stays this test's own
    app.monkeypatch.setattr(assistant, "_prefix_written", {})
    app.monkeypatch.setattr("core.assistant.loop._static_tokens", {})
    chat = app.client.post("/assistant/chats", json={"model": "claude-sonnet-5-5"}).json()
    assert chat["mode"] == "manual"

    # The list waits on a card (in manual mode every call does), then the open and the save share one
    first = _events(app.client.post(f"/assistant/chats/{chat['id']}/messages", json={
        "text": "open the sweep I ran yesterday and save it as baseline", "snapshot": {"route": "/generate"}}))
    assert first[-1]["type"] == "done" and first[-1]["status"] == "approval"
    card = next(e for e in first if e["type"] == "approval")["runs"]
    assert [(r["name"], r["kind"], r["estimate"]) for r in card] == [("get_run", "read", 0.0)]

    second = _events(app.client.post(f"/assistant/chats/{chat['id']}/approvals", json={"decisions": {"t1": "run"}}))
    assert second[-1]["status"] == "approval"
    listed = json.loads(client.requests[1]["messages"][-1]["content"][0]["content"])
    assert [r["run_id"] for r in listed["runs"]][-1] == run_id and listed["runs"][-1]["made"][:10] == yesterday.strftime("%Y-%m-%d")
    assert listed["now"][:10] == datetime.utcnow().strftime("%Y-%m-%d"), "the list says what day it is"
    card = next(e for e in second if e["type"] == "approval")["runs"]
    assert [(r["name"], r["kind"]) for r in card] == [("open_run", "ui"), ("save_run", "run")]
    assert card[0]["chip"] == "Open run · Bridges · nano", "the card names the run, not its ID"
    assert card[1]["title"] == "Save a run" and card[1]["estimate"] == 0.0 and ["Name", "baseline"] in card[1]["details"]
    assert _row(app, run_id).pinned is False, "nothing is saved before the card is allowed"

    third = _events(app.client.post(f"/assistant/chats/{chat['id']}/approvals", json={"decisions": {"t2": "run", "t3": "run"}}))
    assert third[-1]["type"] == "done" and third[-1]["status"] == "done"
    assert {"type": "ui", "action": {"type": "navigate", "page": "probes", "route": f"/probes?run={run_id}"}} in third
    row = _row(app, run_id)
    assert (row.pinned, row.title, row.expires_at) == (True, "baseline", None)
    chips = {e["name"]: e for e in third if e["type"] == "tool" and e.get("status") == "done"}
    assert chips["open_run"]["chip"] == "Opened Bridges · nano" and chips["save_run"]["chip"] == "Saved run · baseline" and chips["save_run"]["charged"] == 0
    # Each row names the run, so it opens it again after a reload and on a later day
    assert all((chips[name]["run_id"], chips[name]["run_page"]) == (run_id, "probes") for name in ("open_run", "save_run"))
    stored = app.client.get(f"/assistant/chats/{chat['id']}").json()["turns"][-1]
    assert [(t["name"], t.get("run_id")) for t in stored["tools"]] == [("get_run", None), ("open_run", run_id), ("save_run", run_id)]
    # Two cards in all, no worker reached (they are unreachable), and only the assistant's own charges written
    assert sum(e["type"] == "approval" for e in first + second + third) == 2
    added = _transactions(app)[before:]
    assert added and {t.transaction_type for t in added} == {TransactionType.ASSISTANT}
    assert app.db.query(Run).count() == runs
    assert app.client.get("/runs", params={"page": "probes"}).json()["runs"][0]["title"] == "baseline"
