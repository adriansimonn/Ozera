"""
The kinds of run the store keeps (STORAGE_PLAN.md): for each, the page it opens on, the response
model its stored document is the exact JSON of, which request fields hold the user's own text
(stored as input blobs when large, and dropped from an expired run's record), and what a list
shows of it.

A kind is a column of its run, never parsed from the run's ID. Adding one: a Kind here, its
route calling store.record, an opener in the frontend's lib/runs.ts, and a row in
tests/test_run_kinds.py.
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
    # Request fields (dotted paths; * for every item of a list) that hold the user's own rows,
    # texts or prompts, or are large for another reason (a probe's weights): they become input
    # blobs when the request is too large for its row, and are left out of an expired run's record
    text: tuple[str, ...] = ()
    # Its views, when a kind has several (the run's view column)
    views: tuple[str, ...] = ()
    # The kinds of run it can follow (its request's parent_run_id): kept, saved and deleted with that run
    follows: tuple[str, ...] = ()
    # Its result is stored as the JSON it arrived as, not through a response model
    raw: bool = False


_PROBE = ("probe.weights",)
_DATASET = ("dataset.rows", "dataset.ood_rows")

KINDS: dict[str, Kind] = {
    kind.id: kind
    for kind in (
        Kind("sweep", "probes", "Probe sweep", text=_DATASET),
        Kind("geometry", "geometry", "Geometry run", text=("concept.custom",)),
        Kind("attribution", "attribution", "Attribution sweep", text=("pairs.rows",)),
        Kind("diff", "diff", "Model diff", text=("texts.texts", "prompt"), views=("layers", "directions", "patch")),
        # A generation. With visualizations its capture is stored as parts written where it was
        # made (core/runs/), read piece by piece (services/runs/captures.py): format 2, the
        # first stored format (1 was the inline payload held in memory). A text-only one (view
        # "text") is one small document: its text, counts and settings.
        Kind("generation", "generate", "Generation", format=2, text=("prompt",), views=("text",)),
        # Follow-ups: what the labs' other views run on a sweep, a geometry run or an attribution sweep
        Kind("probe_score", "probes", "Probe scores", text=("texts",) + _PROBE, follows=("sweep",)),
        Kind("probe_steer", "probes", "Probe steering", text=("prompt",) + _PROBE, follows=("sweep",)),
        Kind("probe_ablate", "probes", "Probe ablation", text=_DATASET + _PROBE, follows=("sweep",)),
        Kind("probe_sae", "probes", "Probe SAE comparison", text=_DATASET + _PROBE, follows=("sweep",)),
        Kind("probe_generalize", "probes", "Probe generalization", text=("datasets.*.rows",), follows=("sweep",)),
        Kind("geometry_steer", "geometry", "Geometry steering", text=("concept.custom", "eval_template"), follows=("geometry",)),
        Kind("geometry_sae", "geometry", "Geometry SAE run", text=("concept.custom",), follows=("geometry",)),
        Kind("attribution_verify", "attribution", "Activation patching", text=("pairs.rows", "cells"), follows=("attribution",)),
        Kind("attribution_ablate", "attribution", "Ablation", text=("pairs.rows",), follows=("attribution",)),
        Kind("continuation", "attribution", "Continuation", text=("source_prompt", "target_prompt")),
        # A circuit graph is its job's graph.json as the worker wrote it; its run's ID is the job's
        Kind("circuit", "circuits", "Circuit graph", text=("prompt", "target"), raw=True),
        Kind("circuit_intervene", "circuits", "Circuit intervention", follows=("circuit",)),
        # The SAE service's responses, as they arrived
        Kind("sae_analyze", "sae", "SAE analysis", text=("text",), raw=True),
        Kind("sae_compare", "sae", "SAE comparison", text=("text",), views=("features", "layers"), raw=True),
    )
}

VIEW_LABELS = {"layers": "Layers", "directions": "Directions", "patch": "Patch", "text": "Text", "features": "Features"}


def kind_of(kind_id: str) -> Kind:
    if kind_id not in KINDS:
        raise ValueError(f"Unknown run kind {kind_id}")
    return KINDS[kind_id]


def label(kind_id: str, view: Optional[str]) -> str:
    """What a list calls a run of this kind (and view)."""
    name = KINDS[kind_id].label if kind_id in KINDS else kind_id
    if kind_id == "generation":
        # One name for both: a list shows which by what it says of each
        return name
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
    if kind_id.startswith("probe_"):
        from api.schemas import probes

        return {
            "probe_score": probes.ScoreProbeResponse, "probe_steer": probes.SteerProbeResponse, "probe_ablate": probes.AblateProbeResponse,
            "probe_sae": probes.SaeProbeResponse, "probe_generalize": probes.GeneralizeResponse,
        }[kind_id]
    if kind_id.startswith("geometry_"):
        from api.schemas import geometry

        return {"geometry_steer": geometry.SteerResponse, "geometry_sae": geometry.GeometrySaeResponse}[kind_id]
    if kind_id.startswith("attribution_"):
        from api.schemas import attribution

        return {"attribution_verify": attribution.VerifyResponse, "attribution_ablate": attribution.AblateResponse}[kind_id]
    if kind_id == "continuation":
        from api.schemas.patching import PatchingResult

        return PatchingResult
    if kind_id == "circuit_intervene":
        from api.schemas.circuits import InterveneResponse

        return InterveneResponse
    raise ValueError(f"Runs of kind {kind_id} have no response model")


# A text-only generation's view, and its document's format (a capture's is its kind's)
TEXT = "text"


def format_of(kind_id: str, view: Optional[str]) -> int:
    """The stored format's version of a run of this kind and view."""
    return 1 if kind_id == "generation" and view == TEXT else KINDS[kind_id].format


def has_document(kind_id: str, view: Optional[str] = None) -> bool:
    """Whether a run of this kind (and view) is stored as one document (a capture is parts)."""
    return kind_id != "generation" or view == "text"


def encode(kind_id: str, view: Optional[str], response: dict) -> dict:
    """
    A route's result as the JSON its response is (through the route's own response model), so
    what is read back is what the page was sent. Without `stored`, which describes this storing.
    A kind stored raw, and a text-only generation (the store builds its document), go as they are.
    """
    if KINDS[kind_id].raw or kind_id == "generation":
        doc = dict(response)
    else:
        doc = _response_model(kind_id, view).model_validate(response).model_dump(mode="json")
    doc.pop("stored", None)
    return doc


# Request fields

def _walk(data: Any, path: str) -> list[tuple[dict, str]]:
    """Every (dict holding a dotted path's last key, that key) where the path is set; * stands for each item of a list."""
    holders = [data]
    *parents, last = path.split(".")
    for key in parents:
        if key == "*":
            holders = [item for holder in holders if isinstance(holder, list) for item in holder]
        else:
            holders = [holder[key] for holder in holders if isinstance(holder, dict) and holder.get(key) is not None]
    return [(holder, last) for holder in holders if isinstance(holder, dict) and holder.get(last) is not None]


def text_fields(kind_id: str, inputs: dict) -> list[tuple[dict, str]]:
    """The request's fields that hold the user's own text (or are large) and are set, as (holder, key)."""
    found = []
    for path in kind_of(kind_id).text:
        found += _walk(inputs, path)
    return found


# Inputs a user can save under a name and pick again (services/runs/inputs.py): for each kind,
# the kind of run whose request holds one, and where
@dataclass(frozen=True)
class InputKind:
    id: str
    page: str
    noun: str  # What messages call one
    run_kind: str
    path: tuple[str, ...]  # The request field that is the input
    name_path: tuple[str, ...]  # The request field that names it


INPUT_KINDS: dict[str, InputKind] = {
    kind.id: kind
    for kind in (
        InputKind("dataset", "probes", "dataset", "sweep", ("dataset", "rows"), ("dataset", "name")),
        InputKind("pairs", "attribution", "pair set", "attribution", ("pairs", "rows"), ("pairs", "name")),
        InputKind("texts", "diff", "text set", "diff", ("texts", "texts"), ("texts", "name")),
        InputKind("concept", "geometry", "concept", "geometry", ("concept", "custom"), ("concept", "custom", "name")),
    )
}
_INPUT_OF_RUN = {kind.run_kind: kind for kind in INPUT_KINDS.values()}


def field(inputs: Any, path: tuple[str, ...]) -> Any:
    """A request's field by its path, or None where it isn't set."""
    for key in path:
        if not isinstance(inputs, dict):
            return None
        inputs = inputs.get(key)
    return inputs


def own_input(kind_id: str, inputs: Any) -> Optional[str]:
    """
    The kind of input of the user's own that a run's stored request holds (their rows, pairs,
    texts or concept, in the row or as an input blob), which can be saved under a name. None
    for a run on a built-in one, a kind that has none, and an expired run's record.
    """
    kind = _INPUT_OF_RUN.get(kind_id)
    return kind.id if kind is not None and field(inputs, kind.path) else None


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


def _layer(position: int) -> str:
    """A residual stream position as lists name it: 0 the embeddings, i layer i - 1's output."""
    return "embeddings" if position == 0 else f"layer {position - 1}"


def _snippet(text: Optional[str]) -> str:
    text = " ".join((text or "").split())
    return text[:PROMPT_SNIPPET] + ("…" if len(text) > PROMPT_SNIPPET else "")


def _with_prompt(facts: dict, prompt: Optional[str], record_line: str) -> dict:
    """
    A summary whose line starts with the user's prompt while the run is kept: record_line,
    without the user's text, is what its record shows once it has expired (record_summary).
    """
    snippet = _snippet(prompt)
    return {**facts, "prompt": snippet or None, "line": f"“{snippet}” · {record_line}" if snippet else record_line, "record_line": record_line}


def _sae_name(inputs: dict, side: str = "") -> str:
    """An SAE as a request names it: an external one's ID, or Ozera's by model, layer and activation."""
    external = inputs.get(f"external_id{side}") or inputs.get("sae_id")
    if external:
        return str(external)
    model = inputs.get(f"model{side}") or "nano"
    layer = inputs.get(f"layer{side}")
    kind = inputs.get(f"activation_type{side}") or "residual"
    return f"{model} L{layer} {kind}" if layer is not None else f"{model} {kind}"


def describe(kind_id: str, view: Optional[str], doc: dict, inputs: Optional[dict] = None) -> tuple[str, Optional[str], dict]:
    """
    (title, the model it ran on, a summary of display facts) of a run's document (and, for kinds
    whose result doesn't say, its request). The summary's "line" is what a list prints under the
    title; it carries names and counts, never the user's rows or prompts (it stays with the
    record after the run expires), except through _with_prompt, whose record line has none.
    """
    inputs = inputs if isinstance(inputs, dict) else {}
    if kind_id == "probe_score":
        n = len(doc["results"])
        return f"Score · {_layer(doc['layer'] + 1)} · {doc['model']}", doc["model"], {"texts": n, "layer": doc["layer"], "line": _count(n, "text")}
    if kind_id == "probe_steer":
        n = len(doc["generations"])
        facts = {"layer": doc["layer"], "generations": n, "controls": len(doc.get("controls") or [])}
        return f"Steer · {_layer(doc['layer'] + 1)} · {doc['model']}", doc["model"], {**facts, "line": _count(n, "generation")}
    if kind_id == "probe_ablate":
        name, kl = doc["dataset"]["name"], doc["behaviour"]["probe"]["kl"]
        facts = {"dataset": name, "layer": doc["layer"], "kl": kl}
        line = f"{name} · {_layer(doc['layer'] + 1)}" + (f" · KL {kl:.3f}" if isinstance(kl, (int, float)) else "")
        return f"Ablate · {_layer(doc['layer'] + 1)} · {doc['model']}", doc["model"], {**facts, "line": line}
    if kind_id == "probe_sae":
        sae = doc["sae"]["info"]["name"]
        facts = {"sae": sae, "dataset": doc["dataset"]["name"], "layer": doc["layer"]}
        return f"SAE · {sae}"[:120] + f" · {doc['model']}", doc["model"], {**facts, "line": f"{doc['dataset']['name']} · {_layer(doc['layer'] + 1)}"}
    if kind_id == "probe_generalize":
        names = [d["name"] for d in doc["datasets"]]
        facts = {"datasets": names, "models": doc["models"], "pooling": doc["pooling"]}
        return f"Generalize · {' + '.join(doc['models'])}", doc["model"], {**facts, "line": f"{_count(len(names), 'dataset')} · {doc['pooling']} pooling"}
    if kind_id == "geometry_steer":
        facts = {"position": doc["position"], "dims": doc["dims"], "steps": doc["steps"], "source": doc["source"], "target": doc["target"]}
        return f"Steer · {_layer(doc['position'])} · {doc['model']}", doc["model"], {**facts, "line": f"{doc['dims']} dims · {_count(doc['steps'], 'step')}"}
    if kind_id == "geometry_sae":
        sae = doc["sae"]["info"]["name"]
        facts = {"sae": sae, "layer": doc["layer"], "values": len(doc["values"])}
        return f"SAE · {sae}"[:120] + f" · {doc['model']}", doc["model"], {**facts, "line": f"{_layer(doc['layer'] + 1)} · {_count(len(doc['values']), 'value')}"}
    if kind_id == "attribution_verify":
        rank = doc.get("rank_correlation")
        facts = {"cells": len(doc["cells"]), "pairs": doc["num_pairs"], "rank_correlation": rank}
        line = f"{_count(len(doc['cells']), 'cell')} · {_count(doc['num_pairs'], 'pair')}" + (f" · ρ {rank:.2f}" if isinstance(rank, (int, float)) else "")
        return f"Verify · {doc['model']}", doc["model"], {**facts, "line": line}
    if kind_id == "attribution_ablate":
        facts = {"components": len(doc["components"]), "pairs": doc["num_pairs"], "methods": list(doc["methods"])}
        return f"Ablate · {doc['model']}", doc["model"], {**facts, "line": f"{_count(len(doc['components']), 'component')} · {_count(doc['num_pairs'], 'pair')}"}
    if kind_id == "continuation":
        model, changed = inputs.get("model"), doc["effect_summary"]["token_changes"]
        facts = {"patches": len(doc["patches_applied"]), "token_changes": changed}
        record_line = f"{_count(len(doc['patches_applied']), 'patch').replace('patchs', 'patches')} · {_count(changed, 'token')} changed"
        return f"Continuation · {model}" if model else "Continuation", model, _with_prompt(facts, inputs.get("target_prompt"), record_line)
    if kind_id == "circuit":
        model, target = doc.get("model") or inputs.get("model"), (doc.get("target") or {}).get("token")
        features = sum(1 for node in doc.get("nodes") or [] if node.get("kind") == "feature")
        replacement = (doc.get("scores") or {}).get("replacement")
        facts = {"target": target, "tokens": len(doc.get("tokens") or []), "feature_nodes": features, "replacement": replacement}
        record_line = _count(features, "feature node") + (f" · {replacement:.0%} through features" if isinstance(replacement, (int, float)) else "")
        return f"Circuit · {model}" if model else "Circuit", model, _with_prompt(facts, doc.get("prompt") or inputs.get("prompt"), record_line)
    if kind_id == "circuit_intervene":
        n, scale = len(doc["nodes"]), doc["scale"]
        return f"Intervene · {doc['model']}", doc["model"], {"nodes": n, "scale": scale, "line": f"{_count(n, 'node')} × {scale:g}"}
    if kind_id == "sae_analyze":
        sae, tokens = _sae_name(inputs), doc.get("num_tokens")
        model = None if inputs.get("sae_id") else inputs.get("model")
        return f"Analyze · {sae}"[:160], model, _with_prompt({"sae": sae, "tokens": tokens}, inputs.get("text"), _count(int(tokens or 0), "token"))
    if kind_id == "sae_compare":
        a, b = _sae_name(inputs, "_a"), _sae_name(inputs, "_b") if (inputs.get("model_b") or inputs.get("external_id_b")) else _sae_name(inputs, "_a")
        tokens = doc.get("num_tokens")
        record_line = _count(int(tokens or 0), "token") if tokens is not None else ("every layer" if view == "layers" else "")
        return f"Compare · {a} vs {b}"[:160], None, _with_prompt({"a": a, "b": b, "tokens": tokens}, inputs.get("text"), record_line)
    if kind_id == "generation":
        # A text-only generation (the store builds its document)
        model = doc.get("model")
        opening = generation_opening(inputs.get("prompt") or "")
        return generation_title(model), model, generation_summary(opening, doc["prompt_tokens"], doc["generated_tokens"], doc.get("finish_reason"))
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
    if not isinstance(summary, dict) or "record_line" not in summary:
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
