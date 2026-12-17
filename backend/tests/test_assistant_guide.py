"""
The assistant's guide and tools name only what exists (ASSISTANT_PLAN.md): every page route,
page control and tool the system prompt mentions, every control the backend accepts is one the
frontend registers and can highlight, the tool schemas stay within strict tool use's limits,
and every run tool can be priced and run. Run from backend/: python -m pytest tests/test_assistant_guide.py
"""

import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.assistant.pages import PAGES, ControlNames, check_patches, check_value, control_names, run_route, sae_key, sae_ref  # noqa: E402
from core.assistant.prompt import ROLE, render_guide, system_prompt  # noqa: E402
from core.assistant.tools import BY_NAME, ESTIMATE_ACTIONS, MAX_STRICT_TOOLS, RUN_PAGES, RUN_TOOLS, TOOLS, check_input, definitions  # noqa: E402

FRONTEND = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "frontend", "src")
BRIDGES = os.path.join(FRONTEND, "components", "assistant", "pages")


def test_guide_routes_are_pages():
    routes = {p.route for p in PAGES.values()}
    named = set(re.findall(r"`(/[a-z]*)`", render_guide()))
    assert named, "the guide names page routes"
    assert named <= routes, f"unknown routes: {named - routes}"
    assert {p.route for p in PAGES.values() if p.id != "settings"} <= named | {"/settings"}


def test_guide_controls_exist():
    text = system_prompt()
    named = set(re.findall(r"`([a-z]+)\.([a-z_]+)`", text))
    assert named
    for page_id, control_id in named:
        assert page_id in PAGES, f"unknown page {page_id}"
        assert PAGES[page_id].control(control_id) is not None, f"{page_id} has no control {control_id}"


def test_guide_tools_exist():
    text = system_prompt()
    called = set(re.findall(r"`([a-z_]+)\(\)`", text))
    assert called, "the guide names tools as `name()`"
    assert called <= set(BY_NAME), f"unknown tools: {called - set(BY_NAME)}"
    # Tool-like names anywhere in the role and guide, and in the tools' own descriptions
    described = " ".join(t.description + " " + " ".join(str(p.get("description", "")) for p in t.properties.values()) for t in TOOLS)
    # (not a control's ID: probes.save_button)
    mentioned = set(re.findall(r"(?<![.\w])((?:get|list|search|set|open|save)_[a-z_]+)\b", text + " " + described)) | set(re.findall(r"\b(navigate|highlight|estimate)\b", ROLE))
    assert mentioned <= set(BY_NAME), f"unknown tools: {mentioned - set(BY_NAME)}"
    # Runs are listed by get_run itself (run_id ""): there is no list tool for them, and nothing may name one
    assert "list_runs" not in text and "list_runs" not in described and "list_runs" not in BY_NAME
    assert all(name in BY_NAME for name in re.findall(r"\blist_[a-z_]+\b", text + " " + described))
    # The rules on runs name every run tool
    runs = ROLE[ROLE.index("# Runs"):]
    assert all(re.search(rf"\b{name}\b", runs) for name in RUN_TOOLS), "the Runs section lists every run tool"


def test_system_prompt_is_static():
    assert system_prompt() == ROLE + "\n\n" + render_guide()
    assert "{{" not in system_prompt()
    assert not re.search(r"\b20\d\d-\d\d-\d\d\b", system_prompt()), "no dates in the system prompt (it would change the shared cache)"


def _walk(schema: dict, path: str):
    """Every object in a schema must be strict: closed, with every property required, and no unions."""
    assert "anyOf" not in schema and not isinstance(schema.get("type"), list), f"{path} uses a union type"
    if schema.get("type") == "object" and schema.get("additionalProperties") is True:
        # A deliberately open object (estimate's run input): no fields of its own, and never in a strict tool
        assert not schema.get("properties") and not BY_NAME[path.split(".")[0]].strict, f"{path} is open"
        return
    if schema.get("type") == "object":
        assert schema.get("additionalProperties") is False, f"{path} isn't closed"
        assert sorted(schema.get("required", [])) == sorted(schema.get("properties", {})), f"{path} has optional properties"
        for name, sub in schema.get("properties", {}).items():
            _walk(sub, f"{path}.{name}")
    if schema.get("type") == "array":
        _walk(schema["items"], f"{path}[]")
    for key in ("minimum", "maximum", "minLength", "maxLength"):
        assert key not in schema, f"{path} uses {key}, which strict schemas don't support"


def test_tool_schemas_are_strict():
    tools = definitions()
    # The API refuses strict sets whose compiled grammar is too large (core.assistant.tools)
    assert 0 < sum(1 for t in tools if t.get("strict")) <= MAX_STRICT_TOOLS
    assert [t["name"] for t in tools] == sorted(t["name"] for t in tools), "tools keep a fixed, sorted order"
    for t in tools:
        # Strict or not, every schema is written the strict way (closed, everything required)
        _walk(t["input_schema"], t["name"])
    for spec in TOOLS:
        assert spec.kind in {"read", "ui", "run"}
    assert len(definitions()) == len(BY_NAME)


def _sample(schema: dict):
    """A value that fits a schema."""
    if "enum" in schema:
        return schema["enum"][0]
    kind = schema["type"]
    if kind == "object":
        return {k: _sample(v) for k, v in schema.get("properties", {}).items()}
    if kind == "array":
        return [_sample(schema["items"])]
    return {"string": "x", "integer": 1, "number": 0.5, "boolean": True}[kind]


def test_check_input():
    for spec in TOOLS:
        assert check_input(spec, _sample(spec.input_schema)) is None, spec.name
    generate, patching, navigate = BY_NAME["generate"], BY_NAME["run_patching"], BY_NAME["navigate"]
    good = _sample(generate.input_schema)
    assert check_input(generate, None) == "the input must be an object"
    assert check_input(generate, {k: v for k, v in good.items() if k != "prompt"}) == "the input is missing prompt"
    assert check_input(generate, {**good, "seed": 1}) == "the input has unknown seed"
    assert check_input(generate, {**good, "max_tokens": "50"}) == "max_tokens must be a whole number"
    assert check_input(generate, {**good, "max_tokens": True}) == "max_tokens must be a whole number"
    assert check_input(generate, {**good, "max_tokens": 2.5}) == "max_tokens must be a whole number"
    assert check_input(generate, {**good, "temperature": 1}) is None, "a whole number is a number"
    assert check_input(generate, {**good, "until_eos": "true"}) == "until_eos must be true or false"
    assert check_input(navigate, {"page": "nowhere"}).startswith("page must be one of: ")
    patch = _sample(patching.input_schema)
    patch["patches"][0]["heads"] = ["0"]
    assert check_input(patching, patch) == "patches[0].heads[0] must be a whole number"


def test_run_tools_can_be_priced_and_run():
    from services.assistant_runs import RUNS
    from services.assistant_tools import EXECUTORS

    assert set(RUN_TOOLS) == set(RUNS), "every run tool has a quote and an executor, and nothing else does"
    assert not set(RUN_TOOLS) & set(EXECUTORS), "run tools only run through assistant_runs, after approval"
    assert {t.name for t in TOOLS if t.kind != "run"} == set(EXECUTORS)
    assert set(ESTIMATE_ACTIONS) == set(RUN_TOOLS), "estimate prices every run (with the run's own quote)"


def test_stored_runs_are_opened_and_saved_by_their_own_tools():
    """open_run is a UI tool and save_run a free run tool with a card, each in its sorted place with a closed schema; get_run lists by page."""
    from services.assistant_runs import READERS, RUNS
    from services.assistant_tools import EXECUTORS
    from services.runs import kinds

    names = [t.name for t in TOOLS]
    assert "open_run" in EXECUTORS and BY_NAME["open_run"].kind == "ui" and "open_run" not in RUNS
    assert "save_run" in RUNS and "save_run" in ESTIMATE_ACTIONS and BY_NAME["save_run"].kind == "run" and "save_run" not in EXECUTORS
    assert list(ESTIMATE_ACTIONS) == sorted(ESTIMATE_ACTIONS)
    assert names == sorted(names) and names[names.index("open_run") - 1] == "navigate" and names[names.index("save_run") - 1] == "save_probe"
    for name, properties in (("open_run", ["run_id"]), ("save_run", ["run_id", "name"]), ("get_run", ["run_id", "page"])):
        schema = BY_NAME[name].input_schema
        assert list(schema["properties"]) == properties == schema["required"] and schema["additionalProperties"] is False, name
        assert not BY_NAME[name].strict, "the strict set is unchanged (its grammar's size was measured)"
    assert sum(t.strict for t in TOOLS) == 3
    # get_run's pages are the pages whose runs are stored, and it has a reader for every kind
    assert BY_NAME["get_run"].properties["page"]["enum"] == ["", *RUN_PAGES] and set(RUN_PAGES) == {k.page for k in kinds.KINDS.values()}
    assert set(READERS) == set(kinds.KINDS)
    # The assistant never unsaves or deletes: no tool does either
    assert not [n for n in names if re.search(r"delete|unsave|remove", n)]


def test_the_guide_fills_the_storage_limit_from_the_constants(monkeypatch):
    from services import credit_service

    stored = render_guide()
    section = stored[stored.index("## Stored runs"):stored.index("## Data and sharing")]
    assert "for 30 days" in section and "50 MB for every $1 of credits bought, at least 100 MB and at most 50 GB" in section
    for name in ("`get_run()`", "`open_run()`", "`save_run()`", "`get_balance()`"):
        assert name in section, name
    monkeypatch.setattr(credit_service, "SAVED_BYTES_PER_USD", 20 * credit_service.MB)
    monkeypatch.setattr(credit_service, "FREE_ACCOUNT_BYTES", 40 * credit_service.MB)
    monkeypatch.setattr(credit_service, "SAVED_BYTES_MAX", 7 * credit_service.GB)
    monkeypatch.setattr(credit_service, "RECENT_DAYS", 9)
    changed = render_guide()
    assert "for 9 days" in changed and "20 MB for every $1 of credits bought, at least 40 MB and at most 7 GB" in changed


@pytest.mark.skipif(not os.path.isdir(BRIDGES), reason="needs the frontend next to the backend")
def test_every_stored_kind_opens_where_open_run_sends_it():
    """Every kind the store holds has an opener in the frontend's lib/runs.ts, and open_run's address for it is the one runPath gives."""
    from services.runs import kinds

    with open(os.path.join(FRONTEND, "lib", "runs.ts")) as f:
        source = f.read()
    openers = source[source.index("export const OPENERS"):]
    openers = openers[: openers.index("\n}\n")]
    assert set(re.findall(r"^  ([a-z_]+): \(read, loaders(?:, focus(?:, root)?)?\) =>", openers, re.M)) == set(kinds.KINDS)
    pages = source[source.index("export const RUN_PAGES"):]
    pages = pages[: pages.index("\n}\n")]
    frontend = {page: (path, param or "run") for page, path, param in re.findall(r"^  ([a-z]+): \{ path: '([^']+)'[^}]*?(?:param: '([a-z]+)')? \}", pages, re.M)}
    assert set(frontend) == set(RUN_PAGES)
    # runPath: `${page.path}?${page.param ?? 'run'}=${encodeURIComponent(run.id)}`
    assert "`${page.path}?${page.param ?? 'run'}=${encodeURIComponent(run.id)}`" in source
    for kind in kinds.KINDS.values():
        path, param = frontend[kind.page]
        assert run_route(kind.page, "sweep-1a2b3c4d") == f"{path}?{param}=sweep-1a2b3c4d", kind.id
    assert frontend["generate"][1] == "id" and run_route("generate", "a b/c") == "/generate?id=a%20b%2Fc"


@pytest.mark.skipif(not os.path.isdir(BRIDGES), reason="needs the frontend next to the backend")
def test_every_tool_has_its_words():
    """Each tool reads as what it does: in replies (a tool name written as code) and on its row in the panel."""
    from core.assistant.pages import _TOOL_WORDS

    assert set(_TOOL_WORDS) == set(BY_NAME)
    assert control_names("I'll use `open_run` then `save_run()`.") == "I'll use opening the run then saving the run."
    with open(os.path.join(FRONTEND, "components", "assistant", "toolWords.ts")) as f:
        source = f.read()
    phrases = source[source.index("const PHRASES"):source.index("// What an estimate was for")]
    assert set(re.findall(r"^  '?([a-z_]+)'?: \{ says:", phrases, re.M)) == set(BY_NAME)
    actions = source[source.index("const ACTIONS"):source.index("/** A tool call in words")]
    assert set(re.findall(r"\b([a-z_]+): '", actions)) == set(RUN_TOOLS), "estimate names every run it can price"


def test_the_prefix_is_about_the_size_it_was_measured_at():
    """The prompt's size is what the estimates assume: a prompt that has grown or shrunk since is measured again (core/assistant/models.py)."""
    import json

    from core.assistant import models as am
    from services import assistant_billing as billing

    chars = len(system_prompt()) + len(json.dumps(definitions(), ensure_ascii=False, separators=(",", ":")))
    assert abs(chars - am.PREFIX_CHARS) <= am.PREFIX_DRIFT * am.PREFIX_CHARS, (
        f"the prompt is {chars} characters and was measured at {am.PREFIX_CHARS}: count its tokens again and update PREFIX_TOKENS, "
        "PREFIX_CHARS and the TYPICAL_* estimates")
    # The estimates stand on the measured prefix: a first call holds it with a margin, a turn reads it once per call
    assert am.PREFIX_TOKENS < am.TYPICAL_FIRST_PROMPT_TOKENS <= am.PREFIX_TOKENS + 4_000
    turn = am.TYPICAL_TURN_TOKENS
    assert turn["read"] == pytest.approx(turn["calls"] * am.PREFIX_TOKENS, rel=0.02)
    # A typical call is under Haiku 5.5's long-prompt line, so a turn isn't priced as one long prompt
    assert (turn["read"] + turn["written"]) // turn["calls"] < 100_000 < am.CHAT_TOKEN_CAP + 1
    assert billing.turn_estimate(am.HAIKU) < billing.turn_estimate(am.SONNET) / 10 < billing.turn_estimate(am.OPUS) / 10


def test_patches_are_checked():
    patches, problem = check_patches('[{"layer": 2, "patch_type": "residual", "intervention_type": "patch", "positions": [3, 1], "heads": [], "blend_factor": 1}]')
    assert problem is None and patches[0]["positions"] == [1, 3] and patches[0]["heads"] is None
    for bad in ("[]", "{}", "x", '[{"layer": -1, "patch_type": "residual"}]', '[{"layer": 0, "patch_type": "nope"}]',
                '[{"layer": 0, "patch_type": "mlp", "blend_factor": 2}]'):
        assert check_patches(bad)[1], bad


def test_sae_keys_round_trip():
    for key in ("ozera:nano:3", "ozera:mini:0", "external:google--gemma-scope-2-270m-pt__resid_post-layer_9"):
        assert sae_key(sae_ref(key)) == key
    for bad in ("ozera:big:1", "external:../x", "nano:3", ""):
        assert sae_ref(bad) is None


def test_values_are_checked():
    generate = PAGES["generate"]
    assert check_value(generate.control("max_tokens"), "300") == (300, None)
    assert check_value(generate.control("max_tokens"), "301")[1]
    assert check_value(generate.control("until_eos"), "true") == (True, None)
    assert check_value(generate.control("mode"), "Visualize") == ("visualize", None)
    assert check_value(generate.control("generate_button"), "x")[1]


def _frontend_files() -> list[str]:
    out = []
    for root, _, files in os.walk(FRONTEND):
        out += [os.path.join(root, f) for f in files if f.endswith((".ts", ".tsx"))]
    return out


@pytest.mark.skipif(not os.path.isdir(BRIDGES), reason="needs the frontend next to the backend")
def test_control_ids_are_shown_as_labels():
    assert control_names("To run it, press geometry.run_button. The estimate is $0.12.") == "To run it, press **Run**. The estimate is $0.12."
    assert control_names("Set `probes.seed` to 0 and press **`probes.ablate_button`**") == "Set **Seed** to 0 and press **Run ablation**"
    # The longest ID wins; links, other words and plain page names are left alone
    assert control_names("geometry.run picks it") == "**Runs** picks it"
    assert control_names("[Geometry Lab](ozera:page/geometry) and geometry.running") == "[Geometry Lab](ozera:page/geometry) and geometry.running"

    reply = "Filled it in. Press `geometry.run_button` (**Run**), then probes.steer_button.\n\n- sae.text: done"
    expected = control_names(reply)
    assert "_button" not in expected and "sae.text" not in expected
    for cut in range(len(reply) + 1):
        for step in (1, 3):
            names = ControlNames()
            pieces = [reply[:cut]] + [reply[i:i + step] for i in range(cut, len(reply), step)]
            out = "".join(names.feed(piece) for piece in pieces) + names.flush()
            assert out == expected, (cut, step)


def test_frontend_registers_the_same_controls():
    for page in PAGES.values():
        if not page.bridged:
            continue
        with open(os.path.join(BRIDGES, f"{page.id}.ts")) as f:
            source = f.read()
        declared = set(re.findall(r"id: '([a-z_]+)'", source))
        expected = {c.id for c in page.controls}
        assert declared == expected, f"{page.id}: frontend {sorted(declared)} vs backend {sorted(expected)}"


@pytest.mark.skipif(not os.path.isdir(BRIDGES), reason="needs the frontend next to the backend")
def test_every_control_can_be_highlighted():
    sources = ""
    for path in _frontend_files():
        with open(path) as f:
            sources += f.read()
    missing = [
        f"{p.id}.{c.id}" for p in PAGES.values() if p.bridged for c in p.controls if f'"{p.id}.{c.id}"' not in sources
    ]
    assert not missing, f"controls without a data-assist target: {missing}"


def test_bad_input_is_answered_without_running():
    """A non-strict tool's bad input gets an error result saying what's wrong; nothing runs or is priced."""
    import asyncio
    import json
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from core.assistant.loop import _run_tools

    turn = SimpleNamespace(run_tool=AsyncMock(), quote=AsyncMock())
    uses = [
        {"type": "tool_use", "id": "a", "name": "get_feature", "input": {"model": "nano", "sae": "ozera:nano:1", "corpus": "", "feature": "12"}},
        {"type": "tool_use", "id": "b", "name": "explain_feature", "input": {"model": "nano"}},
    ]
    events = []
    answered, chips, quotes = asyncio.run(_run_tools(turn, uses, events.append))
    turn.run_tool.assert_not_called()
    turn.quote.assert_not_called()
    assert quotes == {}
    assert answered["a"]["is_error"] and "feature must be a whole number" in json.loads(answered["a"]["content"])["error"]
    assert answered["b"]["is_error"] and "missing sae, feature, explainer" in json.loads(answered["b"]["content"])["error"]
    assert chips["a"]["status"] == "error" and chips["a"]["chip"].startswith("Feature 12")
