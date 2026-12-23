"""
Every route has a caller: a request in the page's code, or one of the callers outside it named
here; and the page asks for nothing the backend doesn't have. A route goes with its last caller.
Read from the source, as test_assistant_guide.py does.
Run from backend/: python -m pytest tests/test_routes.py
"""

import os
import re
import sys

import pytest

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND = os.path.join(os.path.dirname(BACKEND), "frontend", "src")
sys.path.insert(0, BACKEND)

# The routes the page doesn't call, and who does
OUTSIDE = {
    ("GET", "/"): "whoever opens the API's address",
    ("GET", "/health"): "start-dev.sh",
    ("POST", "/payments/webhook"): "Stripe",
    ("POST", "/webhooks/training/{job_id}/progress"): "the training worker",
    ("GET", "/webhooks/training/{job_id}/status"): "the training worker",
}


def _read(*path: str) -> str:
    with open(os.path.join(*path)) as f:
        return f.read()


def _address(template: str) -> str:
    """A template's address with `*` for each ${...}, without its query (written out, or a ${query} that ends a part)."""
    return re.sub(r"(?<=[^/*])\*$", "", re.sub(r"(\$\{[^}]*\})+", "*", template).split("?")[0])


def _page_calls() -> set[tuple[str, str]]:
    """(verb, address) of the page's requests: those of api/client.ts whose method something calls, and axios's."""
    sources = {
        os.path.join(root, name): _read(root, name) for root, _, names in os.walk(FRONTEND) for name in names if name.endswith((".ts", ".tsx"))
    }
    client = sources.pop(os.path.join(FRONTEND, "api", "client.ts"))
    # Requests made anywhere else would go unseen here
    stray = sorted(os.path.relpath(path, FRONTEND) for path, text in sources.items() if re.search(r"\b(?:fetch|EventSource|XMLHttpRequest|sendBeacon)\(", text))
    assert not stray, f"requests are made in api/client.ts or with axios, not in {stray}"
    others = "\n".join(sources.values())
    axios = re.findall(r"\b(?:apiClient|axiosClient)\s*\.(get|post|put|patch|delete)(?:<[^(]*>)?\(\s*[`']([^`']+)[`']", others)
    calls = {(verb.upper(), _address(path)) for verb, path in axios}

    instances = {cls: name for name, cls in re.findall(r"^export const (\w+) = new (\w+)\(", client, re.M)}
    for cls, body in re.findall(r"^class (\w+) \{\n(.*?)^\}", client, re.M | re.S):
        pieces = re.split(r"^  (?:private )?(?:async )?(\w+)(?:<[^>]*>)?\(", body, flags=re.M)
        methods = dict(zip(pieces[1::2], pieces[2::2]))
        # Methods given the rest of the address (`${path}`): their request counts as each caller's, with the path it gives
        shared = {name: text for name, text in methods.items() if "${path}" in text}
        for name, text in methods.items():
            if name in shared or not (re.search(rf"\b{instances[cls]}\s*\.{name}\b", others) or f"this.{name}(" in body):
                continue
            for helper, path in re.findall(r"\bthis\.(\w+)(?:<.*?>)?\(\s*[`']([^`']+)[`']", text):
                text += shared.get(helper, "").replace("${path}", path)
            verb = re.search(r"method: '(\w+)'", text)
            calls |= {(verb[1] if verb else "GET", _address(path)) for path in re.findall(r"\$\{this\.baseUrl\}([^`]*)`", text)}
    return calls


def _serves(route: str, address: str) -> bool:
    """Whether a route's path is the address's: a ${...} stands for a parameter, never for a fixed part."""
    parts, given = route.split("/"), address.split("/")
    return len(parts) == len(given) and all(part == g or (part[:1] == "{" and g == "*") for part, g in zip(parts, given))


@pytest.mark.skipif(not os.path.isdir(FRONTEND), reason="needs the frontend next to the backend")
def test_every_route_has_a_caller_and_every_request_a_route():
    from api.main import app

    routes = {(verb.upper(), path) for path, verbs in app.openapi()["paths"].items() for verb in verbs}
    calls = _page_calls()
    uncalled = {(verb, path) for verb, path in routes if not any(verb == v and _serves(path, address) for v, address in calls)}
    assert uncalled == set(OUTSIDE), (
        f"nothing calls {sorted(uncalled - set(OUTSIDE))}, or the page writes the address in a way this test doesn't read; "
        f"called, or gone: {sorted(set(OUTSIDE) - uncalled)}"
    )
    missing = {(verb, address) for verb, address in calls if not any(verb == v and _serves(path, address) for v, path in routes)}
    assert not missing, f"the page asks for {sorted(missing)}"


def test_the_sae_service_has_the_routes_the_backend_asks():
    asked = set(re.findall(r'(/sae/[a-z/-]+)"', _read(BACKEND, "api", "sae.py")))
    served = set(re.findall(r'^@web_app\.\w+\("(/[^"]+)"', _read(BACKEND, "services", "modal_sae_inference.py"), re.M))
    assert asked and served == asked | {"/health"}
