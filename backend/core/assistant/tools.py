"""
The assistant's tools: one fixed list, sorted by name, the same on every page and for every
user (it renders at the start of every prompt, so a stable list keeps the shared cache).

Three kinds:
- read: answered on the backend at once, as the calling user (services/assistant_tools.py).
  Costs nothing beyond tokens.
- ui: checked against the page's controls (core.assistant.pages), then applied by the browser.
  A ui tool only changes what's on screen; it never runs anything charged.
- run: charged by its page's own service, and only after the user approves the run and its
  price (services/assistant_runs.py prices and runs them). The loop stops at a reply with run
  calls and the panel shows an approval card.

Every schema has all parameters required and no unions: a parameter that doesn't apply takes ""
or 0, as its description says (estimate's `input` is the one open object: a run tool's input). The loop checks every call's input against its schema
(check_input) and answers a bad one with what's wrong, so Claude can call again. Only the tools
with the most structured inputs are strict, because the API compiles all strict schemas of a
request into one grammar and refuses one that's too large ("The compiled grammar is too large"),
well before its documented limits of 20 strict tools, 24 optional and 16 union-typed parameters.
Measured 2026-11-13 on Haiku, Sonnet and Opus 5.5: all 20 tools strict failed, the 12 run tools
plus navigate were the most that compiled, and five (these three, run_geometry and train_probe)
plus six more compiled. run_geometry and train_probe stopped being strict when they took custom
concepts and rows. After changing a strict tool, check with scripts/assistant_pilot.py --check-tools.
"""

from dataclasses import dataclass, field
from typing import Callable, Optional

from core.autointerp.budget import JOB_MODELS, SINGLE_FEATURE_MODELS
from core.diff.budget import DONORS, MAX_TEXTS, MIN_TEXTS, PATCH_KINDS
from core.diff.texts import builtin_samples
from core.probes.budget import MAX_STEER_CONTROLS

from .pages import INTERVENTIONS, PAGE_IDS, PAGES, PATCH_TYPES

READ = "read"
UI = "ui"
RUN = "run"

# A guard well under what compiled (see above); the grammar's size, not the count, is the limit
MAX_STRICT_TOOLS = 8

# Runs estimate prices: every run tool (a test checks it's RUN_TOOLS)
ESTIMATE_ACTIONS = (
    "ablate_components",
    "ablate_probe",
    "analyze_sae",
    "build_atlas",
    "compare_probe_sae",
    "diff_directions",
    "diff_layers",
    "diff_patch",
    "explain_feature",
    "generalize_probes",
    "generate",
    "generation_test",
    "geometry_sae",
    "intervene_circuit",
    "run_attribution",
    "run_geometry",
    "run_patching",
    "save_probe",
    "save_run",
    "score_probe",
    "start_autointerp_job",
    "steer_geometry",
    "steer_probe",
    "test_hypothesis",
    "trace_circuit",
    "train_probe",
    "verify_attribution",
)


@dataclass(frozen=True)
class Tool:
    name: str
    kind: str
    description: str
    properties: dict = field(default_factory=dict)
    # A short label for the tool chip under the reply, from the call's arguments (executors may
    # give a better one, e.g. with an SAE's name)
    chip: Callable[[dict], str] = lambda args: ""
    # Whether the API enforces the schema (see the module docstring); check_input checks every tool
    strict: bool = False

    @property
    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": self.properties,
            "required": list(self.properties),
            "additionalProperties": False,
        }

    def definition(self) -> dict:
        out = {"name": self.name, "description": self.description, "input_schema": self.input_schema}
        if self.strict:
            out["strict"] = True
        return out


def _string(description: str) -> dict:
    return {"type": "string", "description": description}


def _integer(description: str) -> dict:
    return {"type": "integer", "description": description}


def _number(description: str) -> dict:
    return {"type": "number", "description": description}


def _boolean(description: str) -> dict:
    return {"type": "boolean", "description": description}


def _enum(values, description: str = "") -> dict:
    out: dict = {"type": "string", "enum": list(values)}
    if description:
        out["description"] = description
    return out


_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}
_NAMES = {"string": "text", "integer": "a whole number", "number": "a number", "boolean": "true or false", "array": "a list", "object": "an object"}


def _problem(schema: dict, value, path: str) -> Optional[str]:
    kind = schema.get("type")
    where = path or "the input"
    if kind in _TYPES:
        # JSON's true and false aren't numbers (Python's bool is an int)
        if not isinstance(value, _TYPES[kind]) or (isinstance(value, bool) and kind in ("integer", "number")):
            return f"{where} must be {_NAMES[kind]}"
    if "enum" in schema and value not in schema["enum"]:
        return f"{where} must be one of: {', '.join(map(str, schema['enum']))}"
    if kind == "object":
        properties = schema.get("properties", {})
        missing = [k for k in schema.get("required", []) if k not in value]
        if missing:
            return f"{where} is missing {', '.join(missing)}"
        unknown = [k for k in value if k not in properties]
        if unknown and schema.get("additionalProperties") is False:
            return f"{where} has unknown {', '.join(unknown)}"
        for key, sub in properties.items():
            if key in value:
                problem = _problem(sub, value[key], f"{path}.{key}" if path else key)
                if problem:
                    return problem
    if kind == "array" and "items" in schema:
        for i, item in enumerate(value):
            problem = _problem(schema["items"], item, f"{path}[{i}]")
            if problem:
                return problem
    return None


def check_input(spec: "Tool", args) -> Optional[str]:
    """What's wrong with a call's input against the tool's schema (the first problem), or None."""
    return _problem(spec.input_schema, args, "")


MODEL = _string("A model ID: one of the built-in IDs in the guide's Reference (e.g. nano, smollm-135m, gemma-3-270m-it), or the "
                "name of the user's custom model")
SAE = _string("An SAE key: ozera:<nano|mini>:<layer> for Ozera's own, or external:<sae id> for one the user loaded (the page state "
              "or list_saes gives it)")
CORPUS = _string("Which of the SAE's atlases to read, by corpus (openwebtext, wikitext or tinystories), or \"\" for its default "
                 "(OpenWebText's, else its newest)")
FEATURE = _integer("The feature's index")
PROBE_ID = _integer("A saved probe's ID (list_probes gives them; save_probe saves one from a sweep)")
BRIDGED = tuple(p for p in PAGE_IDS if PAGES[p].bridged)
# The pages whose runs are stored (services/runs/kinds.py's pages; a test checks they match)
RUN_PAGES = ("generate", "attribution", "circuits", "sae", "probes", "geometry", "diff")

# core.attribution.tasks.TASKS and core.attribution.budget.ABLATION_METHODS (a test checks they match)
ATTRIBUTION_TASKS = ("ioi", "induction", "agreement", "capitals")
ATTRIBUTION_METRICS = ("auto", "logit_diff", "kl")
ABLATION_METHODS = ("zero", "mean", "resample")
COMPONENT_KINDS = ("head", "attn", "mlp")
CIRCUIT_GRAPH = _string("A Circuit Tracing graph's graph_id (trace_circuit's result, or the Circuit Tracing page's state)")
ATTRIBUTION_RUN = _string("An Attribution sweep's run_id (run_attribution's result, or the Attribution page's state)")
# A Model Diff run's pair and texts
DIFF_PAIR = _string(
    "Either model of the pair to compare: an open-weight model's ID (compared with its base or instruct sibling), or a "
    "custom model's name (compared with the Ozera model of its shape). list_models gives the IDs"
)
DIFF_SAMPLE = _enum(("",) + tuple(builtin_samples()), "A built-in text sample (see the guide), or \"\" with texts")
DIFF_COUNT = _integer(f"Texts of the built-in sample, {MIN_TEXTS} to its size (48 is usual); 0 with texts")
DIFF_TEXTS = {
    "type": "array", "items": {"type": "string"},
    "description": f"Your own texts instead of a built-in sample ([] for one): {MIN_TEXTS} to {MAX_TEXTS}, each under 2000 characters",
}
DIFF_SEED = _integer("Which texts of the built-in sample (0 by default)")
DIFF_TEMPLATE = _boolean(
    "Read each text as a user message in the instruct model's chat template, the same templated tokens for both models "
    "(pairs with an instruct model only); false for plain text"
)
GEOMETRY_READS = ("value_last", "value_mean", "template_last")
STRUCTURES = ("cyclic", "ordinal", "categorical")
ATLAS_TOKENS = (1_000_000, 2_000_000, 5_000_000)
# core.geometry.atlas.CORPORA (a test checks they match)
ATLAS_CORPORA = ("openwebtext", "wikitext", "tinystories")
POOLINGS = ("mean", "last", "max")
METHODS = ("logreg", "diff_means")
RUN_NOTE = " Charged: the user sees its price and approves it before it runs."

# What estimate prices a run with where its input leaves a field out: the value its page starts
# out with (core.assistant.pages' defaults), by (tool, parameter) or by parameter. Parameters not
# here take their schema's "doesn't apply" value ("", 0, false, []).
PRICING_DEFAULTS: dict = {
    "test_fraction": 0.2, ("ablate_probe", "test_fraction"): 0, ("generalize_probes", "test_fraction"): 0.3,
    ("ablate_probe", "seed"): -1,
    ("generate", "max_tokens"): 100, ("generate", "temperature"): 0.7,
    ("run_patching", "max_tokens"): 30, ("steer_probe", "max_tokens"): 40, ("steer_probe", "alphas"): [-4, -2, 2, 4],
    ("run_attribution", "pairs"): 40, ("run_attribution", "metric"): "auto",
    ("verify_attribution", "count"): 20, ("verify_attribution", "cells"): "top",
    "sample": "prose", "count": 48,
    "read": "value_last", "pooling": "mean",
    "steps": 16, "dims": 3,
    "tokens": 1_000_000, "corpus": "openwebtext",
    ("intervene_circuit", "top"): 10,
}


def _strings(description: str) -> dict:
    return {"type": "array", "items": {"type": "string"}, "description": description}


# A labeled dataset of the user's own, given inline (the Probe Lab's upload)
ROWS = {
    "type": "array",
    "description": "Your own labeled examples instead of a built-in dataset ([] for a built-in one): at least 10 of each "
                   "label, at most 2000, each text under 2000 characters",
    "items": {
        "type": "object",
        "properties": {"text": _string("The example"), "label": _integer("0 or 1 (label_names[0] or [1])")},
        "required": ["text", "label"],
        "additionalProperties": False,
    },
}
LABEL_NAMES = _strings("With rows: the two labels' names, label 0's first (e.g. [\"false\", \"true\"]); [] otherwise")
DATASET_NAME = _string("With rows: the dataset's name; \"\" otherwise")

# A concept of the user's own (the Geometry Lab's custom concept)
CUSTOM_CONCEPT = {
    "type": "object",
    "description": "With concept \"\": a concept of your own. Otherwise give name \"\" and empty lists",
    "properties": {
        "name": _string("Its name"),
        "structure": _enum(("",) + tuple(STRUCTURES), "cyclic (wraps around, e.g. seasons), ordinal (ordered, e.g. sizes) or "
                                                      "categorical (no order); \"\" with a built-in concept"),
        "values": _strings("5 to 100 values, in order for cyclic and ordinal concepts; one line each"),
        "groups": _strings("Each value's group, for categorical concepts the shape tests compare groups of (e.g. each animal's "
                           "class); [] for none"),
        "templates": _strings("4 to 30 sentences, each with {x} once where a value goes; values × templates at most 2000"),
        "eval_templates": _strings("Up to 4 prompts for steering, each with {x} once and ending where the model would say "
                                   "the next value (e.g. \"After {x} comes\"); [] for none"),
    },
    "required": ["name", "structure", "values", "groups", "templates", "eval_templates"],
    "additionalProperties": False,
}


def _sae_chip(args: dict) -> str:
    return args.get("sae", "")


def _concept_chip(args: dict) -> str:
    custom = args.get("custom") if isinstance(args.get("custom"), dict) else {}
    return args.get("concept") or custom.get("name") or "custom concept"


TOOLS: tuple[Tool, ...] = tuple(sorted((
    Tool(
        "count_tokens", READ,
        "Texts and prompt pairs as a model's tokenizer reads them (free, no GPU): each text's token count and pieces, "
        "and for each pair both prompts' counts and whether an Attribution sweep can use it (same count, answers that "
        "start with different tokens). Check pairs you wrote, or the user's, before run_attribution; also for a "
        "prompt's token positions and limits.",
        {
            "model": MODEL,
            "texts": _strings("Texts to count ([] for none), at most 40"),
            "pairs": {
                "type": "array",
                "description": "Prompt pairs to check ([] for none), at most 200",
                "items": {
                    "type": "object",
                    "properties": {
                        "clean": _string("The clean prompt"), "corrupted": _string("The corrupted prompt"),
                        "correct": _string("The clean prompt's next word, or \"\""), "incorrect": _string("The corrupted prompt's next word, or \"\""),
                    },
                    "required": ["clean", "corrupted", "correct", "incorrect"],
                    "additionalProperties": False,
                },
            },
        },
        lambda a: f"Tokens · {a.get('model', '')}",
    ),
    Tool(
        "estimate", READ,
        "The price of one or more runs, each from the same quote its approval card shows (nothing runs), with their "
        "total. For each: action is the run tool's name and input its input, as you'd call it; fields you leave out "
        "are priced as the page starts out, and the result says which. Use it when the user asks what something "
        "costs, to price a run they'll start from the page, to price several options at once (one call), and before "
        "starting a background job (build_atlas, start_autointerp_job). Otherwise call the run: its card shows the price.",
        {
            "runs": {
                "type": "array",
                "description": "The runs to price, at most 12",
                "items": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": list(ESTIMATE_ACTIONS)},
                        # The one open object: its fields are the named run tool's (checked against its schema when priced)
                        "input": {"type": "object", "additionalProperties": True,
                                  "description": "The run tool's input, e.g. {\"model\": \"nano\", \"dataset\": \"truth\"}"},
                    },
                    "required": ["action", "input"],
                    "additionalProperties": False,
                },
            },
        },
        lambda a: "Estimate · " + (str((a.get("runs") or [{}])[0].get("action", "")) if len(a.get("runs") or []) == 1 else f"{len(a.get('runs') or [])} runs"),
    ),
    Tool(
        "get_activation", READ,
        "A stored generation of the user's (the Generate page's activation ID), free: its model, prompt and tokens, "
        "and at each position the model's top predictions with the probability and rank of the token that followed. "
        "From the last prompt token on, also the layer the next token settles at in the logit lens and its largest "
        "direct contributions. With position: that position in full, the next token's rank and probability after "
        "every layer (the logit lens) and its whole logit attribution (embeddings, each layer's attention and MLP, the "
        "largest heads, the total). With layer and head: that head's attention pattern (what each token attends to).",
        {
            "activation_id": _string("The activation ID"),
            "position": _integer("A token position to read in full (from 0), or -1 for none"),
            "token": _string("With position: another token to look for in each layer's top predictions, e.g. \" Paris\" (only seen while it's in "
                             "a layer's top few; the position's own next token is followed at every layer without this); \"\" for none"),
            "layer": _integer("With head: the layer of an attention head to read (from 0), or -1 for none"),
            "head": _integer("With layer: the head (from 0), or -1 for none"),
        },
        lambda a: "Stored generation",
    ),
    Tool(
        "get_atlas", READ,
        "An SAE's atlas on a model (Geometry Lab): what it read, the SAE's fit (L0, density, unexplained variance), "
        "how many features are alive and explained, and its best-ranked communities with their names, sizes, "
        "top tokens and geometry scores against random groups.",
        {"model": MODEL, "sae": SAE, "corpus": CORPUS},
        lambda a: f"Atlas · {_sae_chip(a)}",
    ),
    Tool(
        "get_balance", READ,
        "The user's available credit balance, the free assistant messages left today, and their storage used and its "
        "limit (the note before each user message already gives the balance: call this for the free messages or "
        "storage, or after runs).",
        {},
        lambda a: "Balance",
    ),
    Tool(
        "get_circuit", READ,
        "A Circuit Tracing graph of the user's: its prompt and target, how much of the target's attribution "
        "flows through features rather than error nodes (the replacement and completeness scores), and its "
        "most influential feature nodes with their IDs, where they sit, whether they support the target or hold "
        "it down, the tokens their decoders promote and their strongest inputs. With graph_id \"\", the user's graphs instead. A graph still being built "
        "reports its stage.",
        {"graph_id": _string("A graph's graph_id, or \"\" to list the user's graphs")},
        lambda a: f"Graph · {a.get('graph_id') or 'your graphs'}",
    ),
    Tool(
        "get_community", READ,
        "One atlas community: its most active features with their explanations and statistics, the tokens it fires "
        "on, a few contexts, and its geometry against random groups.",
        {"model": MODEL, "sae": SAE, "corpus": CORPUS, "community": _integer("The community's ID")},
        lambda a: f"Community {a.get('community', '')} · {_sae_chip(a)}",
    ),
    Tool(
        "get_feature", READ,
        "One SAE feature, from its SAE's atlas (free): its newest explanation and earlier versions, with scores (± "
        "and their percentile among random-direction controls, and the token baseline), its top firing tokens, the "
        "tokens its decoder row promotes and suppresses, how often and how strongly it fires, short contexts, and "
        "the user's own hypotheses and generation tests of it. Without an explanation: whether it can be explained "
        "and what that costs.",
        {"model": MODEL, "sae": SAE, "corpus": CORPUS, "feature": _integer("The feature's index")},
        lambda a: f"Feature {a.get('feature', '')} · {_sae_chip(a)}",
    ),
    Tool(
        "get_probe", READ,
        "One of the user's saved probes (free): what it was trained on, its layer, pooling and method, its metrics "
        "with their baselines (control task, embeddings), and its sweep's test and control AUROC at every position "
        "for its pooling and method.",
        {"probe_id": _integer("The saved probe's ID")},
        lambda a: f"Probe {a.get('probe_id', '')}",
    ),
    Tool(
        "compare_geometry", READ,
        "Compare two Geometry Lab runs of the same values (free, computed from the kept runs): run_id's class "
        "means at one position aligned onto other_run_id's at every position (another layer, model, or the "
        "base/instruct sibling; the same run_id compares its layers), as aligned R² and linear CKA next to "
        "shuffled value pairings. The way to compare a concept across two models, of any shapes: run it on both, "
        "then call this each way. Run IDs come from run_geometry's results and the Geometry Lab's page state. "
        "Opens in the Geometry Lab's compare view.",
        {
            "run_id": _string("The run whose layer is compared"),
            "layer": _integer("Its residual stream position (0 the embeddings, i layer i-1's output), or -1 for its "
                              "best-fitting hypothesis's best position"),
            "other_run_id": _string("The run compared at every layer (the same run_id for its own layers)"),
            "dims": _integer("Top components compared: 2, 3, 4, 6 or 8, or 0 for all"),
        },
        lambda a: f"Geometry · {a.get('run_id', '')} vs {a.get('other_run_id', '')}",
    ),
    Tool(
        "get_run", READ,
        "A stored run of the user's read again by its run_id, free: any run the instrument pages keep, as its own run "
        "tool reports it (a sweep's AUROC at every position, a geometry run's fits, an attribution sweep with every "
        "head's estimate, a verify, a steer, a graph, an SAE analysis, a generation's text …), with its name, whether "
        "it's saved or until when it's kept, and the runs made from it. With run_id \"\": the user's newest 20 runs "
        "instead, on every page or one. Use it for a run on the user's screen (its page state gives the run_id), one "
        "from earlier in the chat or one the user describes, before any charged rerun.",
        {
            "run_id": _string("A run's ID (a generation's is its activation ID, a circuit graph's its graph_id), or \"\" to list the user's runs"),
            "page": _enum(("",) + RUN_PAGES, "With run_id \"\": only this page's runs, or \"\" for every page's"),
        },
        lambda a: f"Run · {a.get('run_id', '')}" if a.get("run_id") else "Your runs",
    ),
    Tool(
        "get_transactions", READ,
        "What the user spent and on what (free): spending by kind over the last days, the largest single charges and "
        "the most recent ones, from the Settings page's transactions.",
        {"days": _integer("How many days back, 1 to 365 (30 is usual)")},
        lambda a: f"Spending · {a.get('days', 30)} days",
    ),
    Tool(
        "highlight", UI,
        "Scroll to a control on a page and make it pulse, to show the user where it is (e.g. the button "
        "that runs something). The page must be open, or opened by navigate in the same reply.",
        {
            "page": {"type": "string", "enum": list(BRIDGED)},
            "control": _string("A control ID of that page (see the guide)"),
        },
        lambda a: f"Pointed at {a.get('control', '')}",
    ),
    Tool(
        "list_jobs", READ,
        "The user's recent background jobs (free): custom model training (with its settings, losses and error), "
        "atlases, autointerp jobs and circuit graphs, with their status, progress and what each was charged.",
        {},
        lambda a: "Jobs",
    ),
    Tool(
        "list_models", READ,
        "Every model the user can read: Ozera's nano and mini, open-weight models and the user's custom "
        "models, with their layers, heads, width, parameters, GPU tier, per-request minimum price and "
        "HuggingFace checkpoint. For a model's shape, tier or checkpoint, or the user's custom model's name: the "
        "built-in model IDs are in the guide, so a run on a model the user named needs no lookup here first.",
        {},
        lambda a: "Models",
    ),
    Tool(
        "list_probes", READ,
        "The user's saved probes, newest first, with their test AUROC and its control-task baseline.",
        {},
        lambda a: "Saved probes",
    ),
    Tool(
        "list_saes", READ,
        "SAEs that read a model's residual stream (Ozera's for nano and mini, and those the user loaded), "
        "each with its key, layer, width, and its atlases if any: density (L0 as a share of width), whether "
        "its features can be explained, and how many are. With model \"\": every SAE the user has, on every model.",
        {"model": _string("A model ID, or \"\" for every model the user has an SAE for")},
        lambda a: f"SAEs · {a.get('model', '')}",
    ),
    Tool(
        "navigate", UI,
        "Open one of Ozera's pages in the user's browser (nothing runs). To fill the page's inputs or point at a "
        "control too, call set_inputs and highlight in the same reply as this (they wait for the page to open).",
        {"page": {"type": "string", "enum": list(PAGE_IDS)}},
        lambda a: f"Opened {PAGES[a['page']].title if a.get('page') in PAGES else a.get('page', '')}",
    ),
    Tool(
        "open_run", UI,
        "Open a stored run on its page in the user's browser, by its run_id: the page reads it from the user's account "
        "with its inputs back in the form (free; nothing runs). A run made from another opens with that run, in its "
        "own view. An expired or deleted run isn't opened: the result says so.",
        {"run_id": _string("The run's ID (get_run with \"\" lists the user's runs)")},
        lambda a: f"Open run · {a.get('run_id', '')}",
    ),
    Tool(
        "search_features", READ,
        "Search an SAE's feature explanations (and its atlas's community names and top tokens) for words, on its "
        "atlas on a model. Any of the words matches; features matching more of them come first. Only explained "
        "features can match: the result says how many of the SAE's features that is.",
        {"model": MODEL, "sae": SAE, "corpus": CORPUS, "query": _string("Words to search for (a few; synonyms help)")},
        lambda a: f"Search “{a.get('query', '')}” · {_sae_chip(a)}",
    ),
    Tool(
        "set_inputs", UI,
        "Fill controls on a page (the guide lists each page's controls and what they start at), without running "
        "anything: the user presses the page's button to run it. Values are text: numbers as digits, toggles as "
        "true or false, SAEs as their keys, lists one item per line, rows as a JSON array. A page that isn't open "
        "is filled once it opens, so send navigate, set_inputs and highlight for a page together in one reply; a "
        "view's controls fill when it shows. The result lists the page's other inputs where they're known, and "
        "the price of the page's own run with what it now holds (run_price), so no separate estimate is needed.",
        {
            "page": {"type": "string", "enum": list(BRIDGED)},
            "fields": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"control": _string("A control ID"), "value": _string("Its value")},
                    "required": ["control", "value"],
                    "additionalProperties": False,
                },
            },
        },
        lambda a: f"Filled {', '.join(f.get('control', '') for f in a.get('fields', [])[:4])}",
        strict=True,
    ),
    # Run tools (charged; each stops the turn for the user's approval)
    Tool(
        "ablate_components", RUN,
        "Attribution ablate view: ablate heads and whole attention or MLP layers together on a sweep's clean "
        "prompts (zeroed, set to their mean over the pair set, or resampled from each pair's corrupted prompt), "
        "next to random sets of as many components. The metric is on the sweep's scale: 1 is the clean run, 0 "
        "the corrupted one. One joint number for the set: to tell which component carries it, ablate that one "
        "alone (another call). Opens in the Attribution page's ablate view." + RUN_NOTE,
        {
            "run_id": ATTRIBUTION_RUN,
            "components": {
                "type": "array",
                "description": "1 to 64 components, ablated together",
                "items": {
                    "type": "object",
                    "properties": {
                        "kind": _enum(COMPONENT_KINDS, "head, or a layer's whole attention (attn) or MLP (mlp) output"),
                        "layer": _integer("Layer index (0-based)"),
                        "head": _integer("The head, for a head; -1 otherwise"),
                    },
                    "required": ["kind", "layer", "head"],
                    "additionalProperties": False,
                },
            },
            "methods": {"type": "array", "items": _enum(ABLATION_METHODS), "description": "Ways to ablate; [] for all three"},
        },
        lambda a: f"Ablate · {len(a.get('components') or [])} components",
    ),
    Tool(
        "ablate_probe", RUN,
        "Probe Lab ablate view: project a saved probe's direction out of the residual stream everywhere (and "
        "control directions removing as much), then measure how far next-token predictions move (KL, next to the "
        "controls') and test AUROC at every position of probes on the clean and ablated model, refit or not. On "
        "the probe's own built-in dataset and split unless dataset or rows are given. Opens in the Probe Lab's "
        "ablate view." + RUN_NOTE,
        {
            "probe_id": PROBE_ID,
            "dataset": _string("A built-in dataset ID, or \"\" for the probe's own (or with rows)"),
            "rows": ROWS, "label_names": LABEL_NAMES, "dataset_name": DATASET_NAME,
            "test_fraction": _number("The held-out share (0.1 to 0.5), or 0 for the probe's own"),
            "seed": _integer("The split's seed, or -1 for the probe's own"),
        },
        lambda a: f"Ablate · probe {a.get('probe_id', '')}",
    ),
    Tool(
        "analyze_sae", RUN,
        "Run a text through an SAE, as the SAE page's Analyze button does: the SAE's L0, width and density on the "
        "text, the strongest features at every token, the largest (feature, token) activations overall, and, for "
        "features you name, every token they're active on (the way to ask where a feature fires, or whether it "
        "does). Stored explanations come with the features that have one. The full result opens in the SAE page's "
        "Analyze view." + RUN_NOTE,
        {"sae": SAE, "text": _string("The text to analyze"),
         "features": {"type": "array", "items": {"type": "integer"},
                      "description": "Features to report at every token they're active on, at most 8 ([] for none)"}},
        lambda a: f"Analyze · {_sae_chip(a)}",
    ),
    Tool(
        "build_atlas", RUN,
        "Build an SAE's atlas on a model (the Geometry Lab's atlas view): a background GPU job reads "
        "a corpus through the SAE for feature statistics, contexts and communities, and replaces any "
        "atlas of it on that corpus. list_jobs follows it." + RUN_NOTE,
        {"model": MODEL, "sae": SAE,
         "corpus": _enum(ATLAS_CORPORA, "openwebtext (the default, web text), wikitext (Wikipedia) or tinystories (simple stories)"),
         "tokens": _integer("Corpus tokens to read: 1000000, 2000000 or 5000000")},
        lambda a: f"Atlas job · {_sae_chip(a)}",
    ),
    Tool(
        "compare_probe_sae", RUN,
        "Compare one of the user's saved probes with an SAE at the probe's layer, as the Probe Lab's SAE "
        "view does, on the probe's own built-in dataset and split: the features whose decoder directions "
        "are nearest the probe's (against random and shuffled-label directions), the features its score "
        "reads on this data, and sparse probes on the top k features next to a dense probe. Opens in the "
        "Probe Lab's SAE view." + RUN_NOTE,
        {"probe_id": PROBE_ID, "sae": SAE},
        lambda a: f"Probe {a.get('probe_id', '')} vs {_sae_chip(a)}",
    ),
    Tool(
        "diff_directions", RUN,
        "Model Diff directions view: the principal components of the difference between a pair's activations at one "
        "residual stream position, fit on half of the texts, each with its share of the difference and the tokens at "
        "its ends. On the other half the base model is run with each of the largest components added, token by token, "
        "and its next-token predictions are compared with the other model's: closed is the share of the KL between "
        "them that the edit removes, next to random directions carrying as much and to the whole difference added. "
        "Opens in the Model Diff page's directions view." + RUN_NOTE,
        {
            "model": DIFF_PAIR, "sample": DIFF_SAMPLE, "count": DIFF_COUNT, "texts": DIFF_TEXTS, "seed": DIFF_SEED,
            "chat_template": DIFF_TEMPLATE,
            "layer": _integer("The residual stream position: 0 the embeddings, i layer i-1's output"),
        },
        lambda a: f"Diff directions · position {a.get('layer', '')} · {a.get('model', '')}",
    ),
    Tool(
        "diff_layers", RUN,
        "Model Diff layers view: compare two models of the same shape on the same tokens (a base model and its instruct "
        "sibling, or an Ozera model and the user's custom model of its shape). One pass of each over a set of texts "
        "gives, at every residual stream position, the relative distance between their activations, linear CKA (with "
        "its chance level) and Procrustes R², each also on the two halves of the texts; and the KL between their "
        "next-token predictions, with the tokens they disagree on most. Opens on the Model Diff page." + RUN_NOTE,
        {
            "model": DIFF_PAIR, "sample": DIFF_SAMPLE, "count": DIFF_COUNT, "texts": DIFF_TEXTS, "seed": DIFF_SEED,
            "chat_template": DIFF_TEMPLATE,
        },
        lambda a: f"Diff layers · {a.get('model', '')}",
    ),
    Tool(
        "diff_patch", RUN,
        "Model Diff patch view: on one prompt, patch one model's activations into the other at every layer, one "
        "position at a time and all positions at once, and read how far the patched model's next-token prediction at "
        "the last position is from the donor's (KL, next to the unpatched KL). What's patched is the residual stream "
        "entering a layer, or a layer's attention or MLP output. Opens in the Model Diff page's patch view." + RUN_NOTE,
        {
            "model": DIFF_PAIR,
            "prompt": _string("The prompt both models read (at most 600 characters and 64 tokens)"),
            "donor": _enum(DONORS, "The model whose activations are patched in: other (the instruct or custom model, into the base model) or base"),
            "kind": _enum(PATCH_KINDS, "What's patched: the residual stream entering each layer, or each layer's attention or MLP output"),
            "chat_template": DIFF_TEMPLATE,
        },
        lambda a: f"Diff patch · {a.get('model', '')}",
    ),
    Tool(
        "explain_feature", RUN,
        "Explain one feature with autointerp, as the SAE page's Explain button does: Claude writes an "
        "explanation from its atlas contexts, and a scorer tests it on held-out contexts against the token "
        "baseline. A feature already explained with the default models comes back as stored, free. The "
        "explanation is shared with everyone who has the SAE." + RUN_NOTE,
        {"model": MODEL, "sae": SAE, "feature": FEATURE,
         "explainer": _enum(("",) + tuple(SINGLE_FEATURE_MODELS), "The Claude model that writes it, or \"\" for the default (Sonnet 5.5)")},
        lambda a: f"Explain {a.get('feature', '')} · {_sae_chip(a)}",
    ),
    Tool(
        "generalize_probes", RUN,
        "Probe Lab generalize view: train probes (both methods, one pooling, every layer) on each of 2 to 6 "
        "datasets and test them on every other's held-out split, optionally also on the model's base/instruct "
        "sibling, for a train × test AUROC matrix. Opens in the Probe Lab's generalize view." + RUN_NOTE,
        {
            "model": MODEL,
            "datasets": {
                "type": "array",
                "description": "2 to 6 datasets: built-in ones by ID (part main, or ood for its OOD set), or your own rows",
                "items": {
                    "type": "object",
                    "properties": {
                        "dataset": _string("A built-in dataset ID, or \"\" with rows"),
                        "part": _enum(("main", "ood"), "A built-in dataset's main rows or its OOD set"),
                        "rows": ROWS, "label_names": LABEL_NAMES, "name": DATASET_NAME,
                    },
                    "required": ["dataset", "part", "rows", "label_names", "name"],
                    "additionalProperties": False,
                },
            },
            "transfer": _boolean("Also read every dataset with the model's base/instruct sibling and test across the two"),
            "pooling": _enum(POOLINGS, "How a text's tokens are pooled"),
            "chat_template": _boolean("Read texts in an instruct model's chat template"),
            "test_fraction": _number("The held-out share, 0.1 to 0.5 (0.3 by default)"),
            "seed": _integer("The split's seed (0 by default)"),
        },
        lambda a: f"Generalization · {a.get('model', '')}",
    ),
    Tool(
        "generate", RUN,
        "Generate text from a prompt with activations captured, as the Generate page's visualize mode "
        "does. It opens on the Generate page (the generation flow; set_inputs switches the visualization); "
        "get_activation then reads each position's top predictions, logit lens, logit attribution and attention, "
        "free. One token is enough to read a prompt's last position." + RUN_NOTE,
        {
            "model": MODEL,
            "prompt": _string("The prompt"),
            "max_tokens": _integer("Tokens to generate, 1 to 300"),
            "temperature": _number("0 to 2 (0 is greedy)"),
            "top_k": _integer("1 to 100, or 0 for the page's default (40)"),
            "until_eos": _boolean("Stop at the model's end-of-sequence token, with max_tokens as the cap"),
        },
        lambda a: f"Generate · {a.get('model', '')}",
        strict=True,
    ),
    Tool(
        "generation_test", RUN,
        "Test whether an explanation is specific enough to write text: Claude writes 10 texts it says fire "
        "the feature and 5 near-misses, and the model reads them. hypothesis_id 0 tests the feature's newest "
        "explanation; otherwise one of the user's scored hypotheses (get_feature gives their IDs). A test "
        "already stored comes back free." + RUN_NOTE,
        {"model": MODEL, "sae": SAE, "feature": FEATURE,
         "hypothesis_id": _integer("A scored hypothesis's ID, or 0 for the newest explanation")},
        lambda a: f"Generation test {a.get('feature', '')} · {_sae_chip(a)}",
    ),
    Tool(
        "geometry_sae", RUN,
        "Geometry Lab SAE view: read a run's concept through an SAE (at the layer it reads): every feature's "
        "tuning curve over the values, how few features write the class means' shape (capture, shatter, "
        "dilute or missed, next to random feature orders), and the SAE's L0 and unexplained variance on these "
        "activations. Opens in the Geometry Lab's SAE view." + RUN_NOTE,
        {"run_id": _string("A Geometry Lab run's ID (run_geometry's result or the page state)"), "sae": SAE},
        lambda a: f"Geometry SAE · {_sae_chip(a)}",
    ),
    Tool(
        "intervene_circuit", RUN,
        "Circuit Tracing intervene view: the test of a graph. Its feature nodes' activations are multiplied by a "
        "factor in the real model (0 ablates them; nothing is frozen) and the target is read again, next to "
        "control sets of as many other active features: matched in activation anywhere in the prompt, and at the "
        "nodes' own layers and positions. Give nodes, or top for the nodes that support the target most. Opens in the "
        "Circuit Tracing page's intervene view." + RUN_NOTE,
        {
            "graph_id": CIRCUIT_GRAPH,
            "nodes": {
                "type": "array", "items": {"type": "string"},
                "description": "Feature node IDs from get_circuit (f:<layer>:<position>:<feature>), at most 64; [] with top",
            },
            "top": _integer("Instead of nodes: the n feature nodes that support the target most, 1 to 64 (10 is usual); 0 with nodes"),
            "scale": _number("What the activations are multiplied by: 0 ablates, 2 doubles, -1 flips the sign (-4 to 8, not 1)"),
        },
        lambda a: f"Intervene · {len(a.get('nodes') or []) or a.get('top', '')} nodes",
    ),
    Tool(
        "run_attribution", RUN,
        "Attribution sweep: attribution patching over prompt pairs (a clean prompt and a corrupted one that "
        "changes the answer), built-in or your own. From two forward passes and one backward pass per pair it "
        "estimates what patching each component from the clean run into the corrupted run would do to the "
        "metric: every head, and each layer's residual stream, attention and MLP output by position. The "
        "estimates are first-order: verify_attribution measures cells exactly. Its result has a run_id for "
        "verify_attribution and ablate_components. The full result opens on the Attribution page." + RUN_NOTE,
        {
            "model": MODEL,
            "task": _enum(("",) + ATTRIBUTION_TASKS, "A built-in task (see the guide), or \"\" with rows"),
            "pairs": _integer("Pairs of the built-in task, 1 to 200 (40 is usual); 0 with rows"),
            "rows": {
                "type": "array",
                "description": "Your own pairs instead of a built-in task ([] for one): at most 200. A pair's prompts must "
                               "have the same number of tokens, so change as few words as you can",
                "items": {
                    "type": "object",
                    "properties": {
                        "clean": _string("The prompt the model should answer with correct"),
                        "corrupted": _string("The same prompt changed so the answer becomes incorrect"),
                        "correct": _string("The clean prompt's next word (e.g. \" Mary\"), or \"\" to measure KL instead"),
                        "incorrect": _string("The corrupted prompt's next word, or \"\""),
                    },
                    "required": ["clean", "corrupted", "correct", "incorrect"],
                    "additionalProperties": False,
                },
            },
            "seed": _integer("Which pairs of the built-in task (0 by default)"),
            "metric": _enum(ATTRIBUTION_METRICS, "auto: logit difference when every pair has answers, else KL from the clean run"),
        },
        lambda a: f"Attribution · {a.get('task') or 'your pairs'} · {a.get('model', '')}",
    ),
    Tool(
        "run_geometry", RUN,
        "Run the Geometry Lab on a concept, built-in or your own: class means at every layer and the shape "
        "tests against shuffled baselines. Its result has a run_id for compare_geometry, steer_geometry and "
        "geometry_sae. The full result opens in the Geometry Lab." + RUN_NOTE,
        {
            "model": MODEL,
            "concept": _string("A built-in concept ID (see the guide), or \"\" with custom"),
            "custom": CUSTOM_CONCEPT,
            "read": _enum(GEOMETRY_READS, "Where each example is read"),
            "chat_template": _boolean("Read examples in an instruct model's chat template (instruct models only)"),
            "seed": _integer("The run's seed (0 by default)"),
        },
        lambda a: f"Geometry · {_concept_chip(a)} · {a.get('model', '')}",
    ),
    Tool(
        "run_patching", RUN,
        "Attribution continuation view: generate from the target prompt with and without the patches, and "
        "compare the two continuations. A patch intervention copies the source prompt's activations at that "
        "layer and patch point; the ablations (zero_ablate, mean_ablate, noise_ablate) need no source prompt "
        "(give \"\"). Layers count from 0. Patch points: residual (the stream entering the layer), post_attn and "
        "post_ff (the stream after the layer's attention, and after its MLP: the layer's output), attn_output and "
        "ff_output (what the attention or the MLP adds), attention (its heads' outputs, by head) and mlp (the MLP's "
        "hidden activations). Empty positions or heads mean all; blend_factor 1 replaces fully. With positions, the "
        "two prompts should have the same number of tokens (count_tokens). One prompt and no metric: for which "
        "components matter, run_attribution. The full result opens in the Attribution page's continuation view." + RUN_NOTE,
        {
            "model": MODEL,
            "source_prompt": _string("The prompt activations are copied from, or \"\" for ablations only"),
            "target_prompt": _string("The prompt generation runs on"),
            "patches": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "layer": _integer("Layer index (0-based)"),
                        "patch_type": _enum(PATCH_TYPES),
                        "intervention_type": _enum(INTERVENTIONS),
                        "positions": {"type": "array", "items": {"type": "integer"}, "description": "Token positions, or [] for all"},
                        "heads": {"type": "array", "items": {"type": "integer"}, "description": "Attention heads (attention patches), or [] for all"},
                        "blend_factor": _number("0 to 1"),
                    },
                    "required": ["layer", "patch_type", "intervention_type", "positions", "heads", "blend_factor"],
                    "additionalProperties": False,
                },
            },
            "max_tokens": _integer("Tokens to generate, 1 to 100"),
            "temperature": _number("0 to 2 (0 for a deterministic comparison)"),
        },
        lambda a: f"Patching · {a.get('model', '')}",
        strict=True,
    ),
    Tool(
        "save_probe", RUN,
        "Save one probe of a Probe Lab sweep to the user's saved probes (free), so score_probe, steer_probe, "
        "ablate_probe, compare_probe_sae and the Generate page can use it. run_id is the sweep's (train_probe's "
        "result, or the Probe Lab's page state); sweeps are stored in the user's account for 30 days. It takes a sweep "
        "position, and the saved probe's layer is that position minus 1 (position 13 reads layer 12's output): "
        "when the user names a layer, say which of the two you took it as." + RUN_NOTE,
        {
            "run_id": _string("The sweep's run_id"),
            "layer": _integer("The sweep position (1 to the model's layers; 0, the embeddings, can't be saved): the residual "
                              "stream after decoder layer position - 1"),
            "pooling": _enum(POOLINGS),
            "method": _enum(METHODS),
            "name": _string("Its name, or \"\" for one from its dataset and layer"),
        },
        lambda a: f"Save probe · position {a.get('layer', '')}",
    ),
    Tool(
        "save_run", RUN,
        "Save a stored run of the user's (free): it's then kept until they delete it, under the name you give, and "
        "counts against their storage. When the storage is full nothing is saved, and the result says what is used and "
        "the two ways to make room. A run is saved together with the runs made from it: given a follow-up's run_id, "
        "it saves the run that one follows and the name goes to the follow-up. On a run that is already saved it only "
        "renames. Unsaving and deleting are the user's alone." + RUN_NOTE,
        {
            "run_id": _string("The run's ID"),
            "name": _string("Its new name, or \"\" to keep the name it has"),
        },
        lambda a: f"Save run · {a.get('name') or a.get('run_id', '')}",
    ),
    Tool(
        "score_probe", RUN,
        "Probe Lab score view: a saved probe's score at every token of up to 8 texts, and its pooled score of "
        "each (above 0 reads as label 1). Charged as one GPU request. Opens in the Probe Lab's score view." + RUN_NOTE,
        {"probe_id": PROBE_ID, "texts": _strings("1 to 8 texts, each under 2000 characters")},
        lambda a: f"Score · probe {a.get('probe_id', '')}",
    ),
    Tool(
        "start_autointerp_job", RUN,
        "Explain and score an atlas's most frequent features in the background (the SAE page's Autointerp "
        "view), through the Batch API, with its random-direction controls; features already explained are "
        "skipped, and only features that fire in the atlas can be explained. It holds its upper bound and is "
        "charged its usage when it ends. A large job costs a lot: price it with estimate first and tell the user "
        "before starting. list_jobs reads its progress." + RUN_NOTE,
        {"model": MODEL, "sae": SAE, "features": _integer("How many of the most frequent features"),
         "explainer": _enum(("",) + tuple(JOB_MODELS), "The Claude model that writes the explanations, or \"\" for the default (Sonnet 5.5)")},
        lambda a: f"Autointerp job · {_sae_chip(a)}",
    ),
    Tool(
        "steer_geometry", RUN,
        "Geometry Lab steer view: walk an eval prompt from a source value to a target value at one layer of a "
        "run's concept, along the class means' curve (manifold) and in a straight line (linear), reading the "
        "next-token probabilities of the values at each step. Not for categorical concepts. Opens in the "
        "Geometry Lab's steer view." + RUN_NOTE,
        {
            "run_id": _string("A Geometry Lab run's ID (run_geometry's result or the page state)"),
            "layer": _integer("The residual stream position steered (0 the embeddings, i layer i-1's output)"),
            "dims": _integer("The class means' top components the curve lives in (1 to 16, under the number of values; 3 is usual)"),
            "source": _string("The value the walk starts at (filled into the eval prompt)"),
            "target": _string("The value it ends at"),
            "steps": _integer("Steps along the way, 4 to 32 (16 by default)"),
            "eval_template": _string("A prompt with {x} once, ending where the model would say a value, or \"\" for the concept's first"),
        },
        lambda a: f"Steer · {a.get('source', '')} → {a.get('target', '')}",
    ),
    Tool(
        "steer_probe", RUN,
        "Probe Lab steer view: generate from a prompt with α × a saved probe's direction added after its layer "
        "(α in class gaps; negative steers toward label 0), next to the unsteered baseline, random control "
        "directions at the same strengths, and optionally the direction ablated; each text comes back with the "
        "probe's score and its perplexity under the unsteered model. A steer shows the model uses the direction "
        "only against its controls, so ask for them unless the user only wants to see the text. Opens in the "
        "Probe Lab's steer view." + RUN_NOTE,
        {
            "probe_id": PROBE_ID,
            "prompt": _string("The prompt to continue"),
            "alphas": {"type": "array", "items": {"type": "number"}, "description": "1 to 6 nonzero strengths, at most ±64 (e.g. [-4, -2, 2, 4])"},
            "ablate": _boolean("Also generate with the direction ablated everywhere"),
            "controls": _integer(f"Random directions (as long as the probe's, orthogonal to it) steered at every strength too: 0 to {MAX_STEER_CONTROLS} (2 is usual; each adds a generation per strength)"),
            "generated_only": _boolean("Steer only the generated tokens, not the prompt's"),
            "max_tokens": _integer("Tokens per generation, 1 to 200 (40 by default)"),
            "temperature": _number("0 to 2 (0 is greedy; otherwise every generation samples from the same seed)"),
        },
        lambda a: f"Steer · probe {a.get('probe_id', '')}",
    ),
    Tool(
        "test_hypothesis", RUN,
        "Score a hypothesis about a feature the way explanations are scored (detection and fuzzing on the "
        "held-out set, next to the token baseline). It's kept private to the user; the same text scored "
        "again comes back free. Write it as a short explanation of what the feature fires on." + RUN_NOTE,
        {"model": MODEL, "sae": SAE, "feature": FEATURE, "hypothesis": _string("The hypothesis, under 200 characters")},
        lambda a: f"Hypothesis {a.get('feature', '')} · {_sae_chip(a)}",
    ),
    Tool(
        "trace_circuit", RUN,
        "Circuit Tracing: build the attribution graph of one target token at a prompt's last position, through "
        "the model's transcoders (only models that have them: see the guide). The graph has a node per prompt "
        "token, per feature active on the prompt, per layer and position for what the transcoders missed "
        "(error nodes), and one for the target, with the direct effect of each on each; it's pruned to what "
        "carries the target's attribution. Takes a minute or two (a job: the result has the graph once it's "
        "built, or its graph_id to read with get_circuit). Opens on the Circuit Tracing page." + RUN_NOTE,
        {
            "model": MODEL,
            "transcoders": _string("One of the model's transcoder sets, by ID, or \"\" for its default"),
            "prompt": _string("A short prompt (at most 600 characters), ending where the target comes next"),
            "target": _string("The next word to trace, e.g. \" Paris\" (its first token is traced), or \"\" for the model's top prediction"),
        },
        lambda a: f"Circuit · {a.get('model', '')}",
    ),
    Tool(
        "train_probe", RUN,
        "Train the Probe Lab's layer sweep on a built-in dataset or your own rows: probes at every residual stream "
        "position (logistic regression and difference in means, three poolings) with their control-task and "
        "embedding baselines, and each probe type's test and control AUROC at every position. Its result has a "
        "run_id for save_probe and get_run. The full result opens in the Probe Lab." + RUN_NOTE,
        {
            "model": MODEL,
            "dataset": _string("A built-in dataset ID (see the guide), or \"\" with rows"),
            "rows": ROWS, "label_names": LABEL_NAMES, "dataset_name": DATASET_NAME,
            "chat_template": _boolean("Read texts in an instruct model's chat template (instruct models only)"),
            "test_fraction": _number("The held-out share: 0.1, 0.2, 0.3 or 0.4 (the page starts at 0.2)"),
            "seed": _integer("The split's seed (0 by default)"),
        },
        lambda a: f"Probes · {a.get('dataset') or a.get('dataset_name') or 'your rows'} · {a.get('model', '')}",
    ),
    Tool(
        "verify_attribution", RUN,
        "Attribution verify view: exact activation patching of an Attribution sweep's cells (the corrupted "
        "prompt run with one activation replaced by the clean run's), next to the sweep's estimates, with their "
        "rank correlation. cells: top (the sweep's largest heads and whole attention and MLP layers), heads (every "
        "head), layer_heads (every head of the layers you name, e.g. to see which heads make up a layer's effect), "
        "positions (the largest cells of the layer × position map: where in the prompt), or resid (one pair's "
        "largest residual stream cells). The page's own Cells menu has top, positions, heads (All heads) and resid; "
        "layer_heads is yours alone, so point a user at All heads for it. Opens in the Attribution page's verify view." + RUN_NOTE,
        {
            "run_id": ATTRIBUTION_RUN,
            "cells": _enum(("top", "heads", "layer_heads", "positions", "resid"), "Which cells to patch"),
            "count": _integer("With top, positions or resid: how many cells, 1 to 64 (20 is usual); 0 otherwise"),
            "layers": {"type": "array", "items": {"type": "integer"}, "description": "With layer_heads: the layers (from 0) whose heads to check; [] otherwise"},
            "pair": _integer("With resid: which pair, from 1; 0 otherwise"),
        },
        lambda a: f"Verify · {a.get('cells', '')}",
    ),
), key=lambda t: t.name))

BY_NAME = {t.name: t for t in TOOLS}

RUN_TOOLS = tuple(t.name for t in TOOLS if t.kind == RUN)

if sum(t.strict for t in TOOLS) > MAX_STRICT_TOOLS:
    raise RuntimeError(f"{sum(t.strict for t in TOOLS)} strict tools; a request may have {MAX_STRICT_TOOLS}")


def definitions() -> list[dict]:
    """The tools as the Messages API takes them, in their fixed order."""
    return [t.definition() for t in TOOLS]


def tool(name: str) -> Optional[Tool]:
    return BY_NAME.get(name)
