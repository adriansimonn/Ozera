"""
The kinds of run the store keeps (STORAGE_PLAN.md): for each, the page it opens on, the response
model its stored document is the exact JSON of, which request fields hold the user's own text
(stored as input blobs when large, and dropped from an expired run's record), and what a list
shows of it.

A kind is a column of its run, never parsed from the run's ID. Adding one: a Kind here, its
route calling store.record, and a row in tests/test_runs.py.
"""

from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class Kind:
    id: str
    page: str  # The app page it belongs to (the frontend's page ID)
    label: str
    # The stored format's version; readers upgrade older documents in memory
    format: int = 1
    # Request fields (dotted paths) that hold the user's own rows, texts or prompts
    text: tuple[str, ...] = ()
    # Its views, when a kind has several (the run's view column)
    views: tuple[str, ...] = ()


KINDS: dict[str, Kind] = {
    kind.id: kind
    for kind in (
        Kind("sweep", "probes", "Probe sweep", text=("dataset.rows", "dataset.ood_rows")),
        Kind("geometry", "geometry", "Geometry run", text=("concept.custom",)),
        Kind("attribution", "attribution", "Attribution sweep", text=("pairs.rows",)),
        Kind("diff", "diff", "Model diff", text=("texts.texts", "prompt"), views=("layers", "directions", "patch")),
        # A generation with visualizations: its capture is stored as parts written where it was
        # made (core/runs/), read piece by piece (services/runs/captures.py). Format 2: the
        # first stored format; 1 was the inline payload held in memory. A text-only stream has
        # a pending row of this kind while it runs, and nothing stored yet.
        Kind("generation", "generate", "Generation", format=2, text=("prompt",)),
    )
}

VIEW_LABELS = {"layers": "Layers", "directions": "Directions", "patch": "Patch"}


def kind_of(kind_id: str) -> Kind:
    if kind_id not in KINDS:
        raise ValueError(f"Unknown run kind {kind_id}")
    return KINDS[kind_id]


def label(kind_id: str, view: Optional[str]) -> str:
    """What a list calls a run of this kind (and view)."""
    name = KINDS[kind_id].label if kind_id in KINDS else kind_id
    return f"{name} · {VIEW_LABELS.get(view, view)}" if view else name


def _response_model(kind_id: str, view: Optional[str]):
    if kind_id == "sweep":
        from api.schemas.probes import ProbeRunResponse

        return ProbeRunResponse
    if kind_id == "geometry":
        from api.schemas.geometry import GeometryRunResponse

        return GeometryRunResponse
    if kind_id == "attribution":
        from api.schemas.attribution import SweepResponse

        return SweepResponse
    if kind_id == "diff":
        from api.schemas.diff import DirectionsResponse, LayersResponse, PatchResponse

        models = {"layers": LayersResponse, "directions": DirectionsResponse, "patch": PatchResponse}
        if view not in models:
            raise ValueError(f"A model diff's view is one of {', '.join(models)}")
        return models[view]
    raise ValueError(f"Runs of kind {kind_id} have no stored result")


def encode(kind_id: str, view: Optional[str], response: dict) -> dict:
    """
    A route's result as the JSON its response is (through the route's own response model), so
    what is read back is what the page was sent. Without `stored`, which describes this storing.
    """
    doc = _response_model(kind_id, view).model_validate(response).model_dump(mode="json")
    doc.pop("stored", None)
    return doc


# Request fields

def _walk(data: Any, path: str):
    """(the dict holding a dotted path's last key, that key), or (None, None) when the path isn't there."""
    *parents, last = path.split(".")
    for key in parents:
        if not isinstance(data, dict) or not isinstance(data.get(key), dict):
            return None, None
        data = data[key]
    if not isinstance(data, dict) or data.get(last) is None:
        return None, None
    return data, last


def text_fields(kind_id: str, inputs: dict) -> list[tuple[dict, str]]:
    """The request's fields that hold the user's own text and are set, as (holder, key)."""
    found = []
    for path in kind_of(kind_id).text:
        holder, key = _walk(inputs, path)
        if holder is not None:
            found.append((holder, key))
    return found


def record_inputs(kind_id: str, inputs: Optional[dict]) -> Optional[dict]:
    """
    What an expired run's record keeps of its request: its settings (built-in IDs, seeds,
    options, names), without the user's rows, texts and prompts.
    """
    import copy

    if not isinstance(inputs, dict) or kind_id not in KINDS:
        return None
    if "$blob" in inputs:
        return None
    kept = copy.deepcopy(inputs)
    for holder, key in text_fields(kind_id, kept):
        holder[key] = None
    return kept


# What lists show

def _best_auroc(doc: dict) -> Optional[float]:
    best = None
    for pooling in (doc.get("poolings") or {}).values():
        for method in (pooling.get("methods") or {}).values():
            values = [v for v in (method.get("metrics") or {}).get("test_auroc") or [] if isinstance(v, (int, float))]
            if values and (best is None or max(values) > best):
                best = max(values)
    return best


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


def describe(kind_id: str, view: Optional[str], doc: dict) -> tuple[str, str, dict]:
    """
    (title, the model it ran on, a summary of display facts) of a run's document. The summary's
    "line" is what a list prints under the title; it carries names and counts, never the
    user's rows or prompts (it stays with the record after the run expires).
    """
    if kind_id == "sweep":
        dataset = doc["dataset"]
        examples = dataset["n_train"] + dataset["n_test"]
        facts = {"dataset": dataset["name"], "examples": examples, "ood": dataset["n_ood"], "layers": doc["num_layers"]}
        line = _count(examples, "example")
        best = _best_auroc(doc)
        if best is not None:
            facts["best_auroc"] = round(best, 4)
            line += f" · best AUROC {best:.2f}"
        return f"{dataset['name']} · {doc['model']}", doc["model"], {**facts, "line": line}
    if kind_id == "geometry":
        concept = doc["concept"]
        facts = {"concept": concept["name"], "values": len(concept["values"]), "structure": concept["structure"], "read": doc["read"],
                 "layers": doc["num_layers"]}
        return f"{concept['name']} · {doc['model']}", doc["model"], {**facts, "line": f"{_count(len(concept['values']), 'value')} · {concept['structure']}"}
    if kind_id == "attribution":
        facts = {"task": doc["task_name"], "pairs": doc["num_pairs"], "metric": doc["metric"], "layers": doc["num_layers"], "heads": doc["num_heads"]}
        return f"{doc['task_name']} · {doc['model']}", doc["model"], {**facts, "line": _count(doc["num_pairs"], "pair")}
    if kind_id == "diff":
        title = f"{doc['base_name']} vs {doc['other_name']}"
        if view == "layers":
            facts = {"texts": doc["texts_name"], "num_texts": doc["num_texts"], "tokens": doc["total_tokens"]}
            line = f"{doc['texts_name']} · {_count(doc['num_texts'], 'text')}"
        elif view == "directions":
            facts = {"texts": doc["texts_name"], "layer": doc["layer"]}
            line = f"{doc['texts_name']} · position {doc['layer']}"
        else:
            facts = {"donor": doc["donor"], "component": doc["kind"], "tokens": len(doc["tokens"])}
            line = f"{doc['kind']} from {doc['donor']} · {_count(len(doc['tokens']), 'token')}"
        return title, doc["base"], {**facts, "line": line}
    raise ValueError(f"Runs of kind {kind_id} have no stored result")


# Generations: described from what their rows hold, since their result is no one document

# Leading characters of the prompt a list shows of a generation (dropped from its record when it expires)
PROMPT_SNIPPET = 80


def generation_title(model: Optional[str]) -> str:
    return f"Generation · {model}" if model else "Generation"


def generation_opening(prompt: str) -> dict:
    """What a generation's row says of it before it has run: the start of its prompt, for lists."""
    text = " ".join((prompt or "").split())
    return {"prompt": text[:PROMPT_SNIPPET] + ("…" if len(text) > PROMPT_SNIPPET else "")}


def generation_summary(opening: dict, prompt_tokens: int, generated_tokens: int, finish_reason: Optional[str]) -> dict:
    """
    A finished generation's summary. Its line shows the start of the prompt while the run is
    kept; record_line, without the user's text, is what its record shows once it has expired.
    """
    record_line = _count(prompt_tokens + generated_tokens, "token")
    snippet = (opening or {}).get("prompt")
    return {
        "prompt_tokens": prompt_tokens, "generated_tokens": generated_tokens, "tokens": prompt_tokens + generated_tokens,
        "finish_reason": finish_reason, "prompt": snippet,
        "line": f"“{snippet}” · {record_line}" if snippet else record_line, "record_line": record_line,
    }


def record_summary(kind_id: str, summary: Optional[dict]) -> Optional[dict]:
    """What an expired run's record keeps of its summary: everything but the user's own text."""
    if kind_id != "generation" or not isinstance(summary, dict):
        return summary
    kept = {key: value for key, value in summary.items() if key not in ("prompt", "record_line")}
    kept["line"] = summary.get("record_line") or ""
    return kept


def model_entry(role: str, ref) -> dict:
    """
    A model as a run records it, from the ModelRef its request resolved to. version is a custom
    model's (it changes whenever its weights do); shared models have none.
    """
    from core.open_source import OPEN_SOURCE_MODELS

    if ref.owner_id is not None:
        kind = "custom"
    elif ref.name in OPEN_SOURCE_MODELS:
        kind = "open"
    else:
        kind = "ozera"
    return {"role": role, "id": ref.name, "kind": kind, "version": ref.version, "revision": None}
