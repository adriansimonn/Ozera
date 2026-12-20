"""
Ozera's pages as the assistant knows them: each page's route, and the controls its UI tools may
fill (set_inputs) or point at (highlight). The frontend registers the same control IDs for each
page (frontend/src/components/assistant/pages/); tests/test_assistant_guide.py checks both sides
and the guide agree.

A ui tool never runs anything: setting a control only changes what's on screen, and actions
(buttons) can only be highlighted, for the user to press.
"""

import json
import re
from dataclasses import dataclass
from typing import Optional

from core.attribution.budget import MAX_PAIRS, AttributionInputError
from core.attribution.tasks import TASKS, normalize_rows
from core.diff.budget import COMPONENTS, MAX_TEXTS, MIN_TEXTS
from core.diff.texts import builtin_samples
from core.geometry.concepts import builtin_concepts
from core.probes.datasets import builtin_datasets


# The continuation view's patch points and interventions (api/schemas/patching.py's PatchSpec)
PATCH_TYPES = ("attention", "mlp", "residual", "attn_output", "ff_output", "post_attn", "post_ff")
INTERVENTIONS = ("patch", "zero_ablate", "mean_ablate", "noise_ablate")
# Patches a page or a run may set at most
MAX_PATCHES = 32


@dataclass(frozen=True)
class Control:
    id: str
    label: str
    # text, number, select, toggle, sae (an SAE key, see sae_key), patches (a JSON array of
    # patches, see check_patches), rows (a JSON array of labeled examples, see check_rows),
    # pairs (a JSON array of prompt pairs, see check_pairs), labels (two names,
    # comma-separated), or action (highlight only)
    kind: str
    note: str = ""
    options: tuple[str, ...] = ()
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    integer: bool = False
    # What the page starts out with (the frontend's own initial value), where it has one worth knowing
    default: Optional[object] = None
    # A picker that also takes the name of one of the user's saved inputs of this kind
    # (services/runs/inputs.py): set_inputs resolves the name, and the page gets "saved:<id>"
    saved: Optional[str] = None


@dataclass(frozen=True)
class Page:
    id: str
    route: str
    title: str
    # Whether the page reports what's on screen and accepts set_inputs and highlight
    bridged: bool
    controls: tuple[Control, ...] = ()

    def control(self, control_id: str) -> Optional[Control]:
        return next((c for c in self.controls if c.id == control_id), None)


def _dataset_ids() -> tuple[str, ...]:
    return tuple(sorted(builtin_datasets()))


def _concept_ids() -> tuple[str, ...]:
    concepts = builtin_concepts()
    ids = concepts.keys() if isinstance(concepts, dict) else (c["id"] for c in concepts)
    return tuple(sorted(ids))


PAGES: dict[str, Page] = {
    "generate": Page("generate", "/generate", "Generate", True, (
        Control("prompt", "Prompt", "text"),
        Control("model", "Model", "text", "a model ID from list_models"),
        Control("max_tokens", "Tokens", "number", minimum=1, maximum=300, integer=True, default=100),
        Control("until_eos", "Generate until EOS", "toggle", default=False),
        Control("temperature", "Temperature", "number", minimum=0, maximum=2, default=0.7),
        Control("top_k", "Top-k", "number", minimum=1, maximum=100, integer=True, default=40),
        Control("mode", "Generation mode", "select", "visualize captures activations; tokens is text only", ("visualize", "tokens"), default="visualize"),
        Control(
            "visualization", "Visualization", "select",
            "network (generation flow), attention (heatmap), lens (logit lens), attribution (logit attribution)",
            ("network", "attention", "lens", "attribution"),
        ),
        Control(
            "token", "Token", "number",
            "the position logit attribution shows, counted from 0: to see why the model wrote a word, the position just before it "
            "(also selected by clicking a logit lens cell)", minimum=0, integer=True,
        ),
        Control("layer", "Layer", "number", "attention view: the layer whose heads are shown, from 0", minimum=0, integer=True, default=0),
        Control("head", "Head", "number", "attention view: the head shown, from 0", minimum=0, integer=True, default=0),
        Control("activation", "Stored generation", "text", "an activation ID; opens that generation's visualizations (free)"),
        Control("generate_button", "Generate", "action", "reads Generate + Visualize in visualize mode"),
        Control(
            "export_button", "Export figure", "action",
            "attention, lens and attribution views: the download icon; its dialog exports the view as a figure (PNG, PDF, SVG or "
            "TIFF) at a venue's width and type (conferences, journals, slides)",
        ),
    )),
    "training": Page("training", "/training", "Custom Models", True, (
        Control(
            "dataset", "Dataset", "select",
            "the text to train on: uploaded (the user's own uploaded file; only they can upload one, 10 KB to 50 MB of .txt) or a "
            "built-in corpus", ("uploaded", "tinystories", "openwebtext", "shakespeare", "wikitext"),
        ),
        Control("architecture", "Architecture", "select", "the Ozera model trained from scratch", ("nano", "mini"), default="nano"),
        Control("model_name", "Model name", "text", "1 to 64 letters, digits, _ or -; not a built-in model's name"),
        Control("gpu", "GPU", "select", "what it trains on (priced per hour)", ("t4", "a10g", "a100"), default="a10g"),
        Control("epochs", "Epochs", "number", "5 to 100, in steps of 5", minimum=5, maximum=100, integer=True, default=20),
        Control("batch_size", "Batch size", "select", options=("8", "16", "32", "64"), default="32"),
        Control("learning_rate", "Learning rate", "number", "0.00001 to 0.01", minimum=0.00001, maximum=0.01, default=0.0003),
        Control("seq_len", "Sequence length", "select", "the trained model's context window", ("128", "256", "512"), default="256"),
        Control("start_button", "Start Training", "action", "asks before replacing the user's current custom model"),
    )),
    "attribution": Page("attribution", "/attribution", "Attribution", True, (
        Control("view", "View", "select", options=("sweep", "verify", "heads", "ablate", "continuation")),
        Control("model", "Model", "text", "a model ID from list_models"),
        Control("task", "Task", "select", "a built-in task, or a saved pair set's name", tuple(TASKS), default="ioi", saved="pairs"),
        Control("pairs", "Pairs", "number", "how many pairs of the built-in task", minimum=1, maximum=MAX_PAIRS, integer=True, default=40),
        Control("rows", "Your pairs", "pairs", "your own pairs instead of a built-in task: a JSON array of {clean, corrupted, correct, incorrect}"),
        Control("seed", "Seed", "number", "which pairs of the built-in task", minimum=0, integer=True, default=0),
        Control("metric", "Metric", "select", "logit difference (pairs with answers) or KL from the clean run", ("logit_diff", "kl"), default="logit_diff"),
        Control("run_button", "Run sweep", "action"),
        Control("sites", "Show", "select", "sweep view: the activation its layer × position map shows", ("resid", "attn", "mlp")),
        Control("scope", "Positions of", "text", "sweep view: mean (the largest group of pairs whose tokens line up) or a pair's number, from 1"),
        Control("verify_cells", "Cells", "select", "verify view: the sweep's top heads and layers, the top cells of its position map, every head, or one pair's residual stream", ("top", "positions", "heads", "resid")),
        Control("verify_count", "Top", "select", "verify view: how many of the top cells", ("10", "20", "40")),
        Control("verify_button", "Verify", "action"),
        Control("head", "Head", "text", "heads view: layer.head, from 0 (2.3 is layer 2, head 3)"),
        Control("components", "Components", "text", "ablate view: comma-separated, a head as layer.head, a layer's attention as a<layer>, its MLP as m<layer> (2.3, a4, m5: layers and heads the model has, from 0)"),
        Control("ablate_button", "Run ablation", "action"),
        Control("source_prompt", "Source prompt", "text", "continuation view: activations are copied from it (patch interventions)"),
        Control("target_prompt", "Target prompt", "text", "continuation view: generation runs on it"),
        Control("patches", "Patches", "patches", "continuation view: a JSON array of {layer, patch_type, intervention_type, positions, heads, blend_factor}; replaces the view's patches"),
        Control("max_tokens", "Max tokens", "number", "continuation view", minimum=1, maximum=100, integer=True),
        Control("temperature", "Temperature", "number", "continuation view", minimum=0, maximum=2),
        Control("patch_button", "Run Experiment", "action", "continuation view"),
    )),
    "circuits": Page("circuits", "/circuits", "Circuit Tracing", True, (
        Control("view", "View", "select", options=("graph", "intervene")),
        Control("model", "Model", "text", "a model that has transcoders (the page state lists them)"),
        Control("transcoders", "Transcoders", "text", "one of the model's transcoder sets, by ID (the page state lists them)"),
        Control("prompt", "Prompt", "text", "a short prompt, ending where the next word would come"),
        Control("target", "Target", "text", "the next word to trace (its first token); empty for the model's top prediction"),
        Control("trace_button", "Trace", "action"),
        Control("graph", "Graphs", "text", "a graph's graph_id from the page state: opens that graph (free)"),
        Control("node", "Node", "text", "graph view: a node's ID to select (a feature's is f:<layer>:<position>:<feature>)"),
        Control("nodes", "Pinned nodes", "text", "the feature nodes an intervention changes: node IDs, comma-separated, or top:<n> for the n that support the target most"),
        Control("scale", "Change", "select", "intervene view: what the pinned nodes' activations are multiplied by (0 ablates them)", ("0", "0.5", "2", "-1")),
        Control("intervene_button", "Run intervention", "action"),
    )),
    "sae": Page("sae", "/sae", "SAE Analysis", True, (
        Control("mode", "View", "select", options=("analyze", "browse", "dashboard", "compare", "autointerp", "load")),
        Control("sae", "SAE", "sae", "an SAE key from list_saes"),
        Control("text", "Input text", "text"),
        Control("feature", "Feature", "number", "selected in Browse, or once the text is analyzed", minimum=0, integer=True),
        Control("analyze_button", "Analyze", "action"),
        Control(
            "load_repo", "Repository", "text",
            "load view: a HuggingFace repo of SAEs, e.g. google/gemma-scope-2-270m-pt (Gemma Scope: Gemma models only) or "
            "EleutherAI/sae-SmolLM2-135M-64x",
        ),
        Control(
            "load_browse_button", "Browse", "action",
            "load view: lists the repo's SAEs (one per layer, width and sparsity) for the user to load; listing and loading each "
            "cost the SAE service's minimum",
        ),
        Control("job_features", "N", "number", "autointerp view's job form: how many of the most frequent features a job explains (it sets Features to Most frequent)", minimum=1, integer=True, default=1000),
        Control(
            "job_explainer", "Explainer", "select", "autointerp view: the Claude model that writes a job's explanations",
            ("claude-haiku-4-5", "claude-sonnet-5-5", "claude-opus-5-5"), default="claude-sonnet-5-5",
        ),
        Control("job_button", "Run job", "action", "autointerp view: starts the job at the price shown beside it"),
    )),
    "probes": Page("probes", "/probes", "Probe Lab", True, (
        Control("view", "View", "select", options=("sweep", "score", "generalize", "steer", "ablate", "sae")),
        Control("model", "Model", "text", "a model ID from list_models"),
        Control("dataset", "Dataset", "select", "a built-in dataset, or a saved one's name", _dataset_ids(), default="truth", saved="dataset"),
        Control("rows", "Your rows", "rows", "your own labeled examples instead of a built-in dataset (at least 10 per label)"),
        Control("label_names", "Label names", "labels", "with rows: label 0's name, then label 1's"),
        Control("dataset_name", "Dataset name", "text", "with rows"),
        Control("chat_template", "Chat template", "toggle", "instruct models only", default=False),
        Control("test_fraction", "Test split", "select", options=("0.1", "0.2", "0.3", "0.4"), default="0.2"),
        Control("seed", "Seed", "number", minimum=0, integer=True, default=0),
        Control("pooling", "Pooling", "select", "sweep view: the pooling whose AUROC-by-layer curve is charted", options=("mean", "last", "max"), default="mean"),
        Control("method", "Method", "select", "sweep view: logistic regression or difference in means", ("logreg", "diff_means"), default="logreg"),
        Control("layer", "Layer", "number", "the residual stream position shown (0 is the embeddings)", minimum=0, integer=True),
        Control("train_button", "Train probes", "action"),
        Control("save_button", "Save probe", "action", "sweep view: saves the probe at the Pooling, Method and Layer chosen (a name box sits beside it)"),
        Control("probe", "Probe", "text", "the score, steer, ablate and sae views' probe: sweep (the sweep's selection) or a saved probe's ID"),
        Control("direction", "Direction", "select", "a sweep probe's direction in the steer, ablate and sae views", ("diff_means", "logreg")),
        Control("score_text", "Text to score", "text", "score view"),
        Control("score_button", "Score text", "action"),
        Control("steer_prompt", "Steering prompt", "text", "steer view"),
        Control("steer_alphas", "Strengths", "text", "steer view: comma-separated, e.g. -4, -2, 2, 4"),
        Control("steer_max_tokens", "Max tokens", "number", "steer view", minimum=1, maximum=200, integer=True, default=40),
        Control("steer_temperature", "Temperature", "number", "steer view", minimum=0, maximum=2, default=0),
        Control("steer_generated_only", "Steer generated tokens only", "toggle", "steer view"),
        Control("steer_ablate", "Also ablate", "toggle", "steer view"),
        Control("steer_button", "Steer", "action"),
        Control("ablate_button", "Run ablation", "action"),
        Control("sae", "SAE", "sae", "sae view: an SAE at the probe's layer"),
        Control("sae_button", "Compare with SAE", "action"),
        Control("gen_datasets", "Datasets", "text", "generalize view: 2 to 6 built-in dataset IDs, comma-separated (id:ood for an OOD set)"),
        Control("gen_transfer", "Base/instruct transfer", "toggle", "generalize view"),
        Control("gen_pooling", "Pooling", "select", "generalize view", ("mean", "last", "max")),
        Control("gen_test_fraction", "Test split", "select", "generalize view", ("0.2", "0.3", "0.4", "0.5")),
        Control("gen_chat_template", "Chat template", "toggle", "generalize view"),
        Control("gen_button", "Run matrix", "action"),
    )),
    "geometry": Page("geometry", "/geometry", "Geometry Lab", True, (
        Control("view", "View", "select", options=("shape", "layers", "similarity", "compare", "steer", "sae", "atlas")),
        Control("model", "Model", "text", "a model ID from list_models"),
        Control("run", "Runs", "text", "a kept run's run_id from the page state"),
        Control("concept", "Concept", "select", "a built-in concept, or a saved one's name", _concept_ids(), default="months", saved="concept"),
        Control("concept_name", "Concept name", "text", "your own concept (setting any of these switches to it)"),
        Control("structure", "Structure", "select", "your own concept", ("cyclic", "ordinal", "categorical")),
        Control("values", "Values", "text", "your own concept: one per line, in order (value | group for grouped categorical ones)"),
        Control("templates", "Templates", "text", "your own concept: one per line, each with {x} once"),
        Control("eval_templates", "Eval prompts", "text", "your own concept, for steering: one per line, each with {x}"),
        Control("read", "Read at", "select", "the value's last token, the mean over its tokens, or the template's last token", ("value_last", "value_mean", "template_last"), default="value_last"),
        Control("chat_template", "Chat template", "toggle", "instruct models only", default=False),
        Control("seed", "Seed", "number", minimum=0, integer=True, default=0),
        Control("layer", "Layer", "number", "the residual stream position shown", minimum=0, integer=True),
        Control("run_button", "Run", "action"),
        Control("compare_with", "Compare with", "text", "compare view: another kept run's run_id (or the same one for its own layers)"),
        Control("compare_dims", "Dims", "select", "compare view", ("2", "3", "4", "6", "8", "all")),
        Control("steer_source", "From", "text", "steer view: a value of the run's concept"),
        Control("steer_target", "To", "text", "steer view: a value of the run's concept"),
        Control("steer_steps", "Steps", "number", "steer view", minimum=4, maximum=32, integer=True),
        Control("steer_dims", "Dims", "number", "steer view", minimum=1, maximum=16, integer=True),
        Control("steer_template", "Eval prompt", "text", "steer view: with {x} once"),
        Control("steer_button", "Steer", "action"),
        Control("sae", "SAE", "sae", "sae view"),
        Control("sae_button", "Read with SAE", "action"),
        Control("atlas_sae", "SAE", "sae", "atlas view"),
        Control("atlas_corpus", "Corpus", "select", "atlas view", ("openwebtext", "wikitext", "tinystories")),
        Control("atlas_tokens", "Tokens", "select", "atlas view", ("1000000", "2000000", "5000000")),
        Control("atlas_button", "Compute atlas", "action", "reads Recompute once the atlas exists"),
    )),
    "diff": Page("diff", "/diff", "Model Diff", True, (
        Control("view", "View", "select", options=("layers", "directions", "patch")),
        Control(
            "model", "Pair", "text",
            "either model of a pair: an open-weight model's ID (compared with its base or instruct sibling), or a custom "
            "model's name (compared with the Ozera model of its shape)",
        ),
        Control("sample", "Sample", "select", "a built-in text sample, or a saved text set's name", tuple(builtin_samples()), default="prose", saved="texts"),
        Control("count", "Texts", "number", "how many texts of the built-in sample", minimum=MIN_TEXTS, maximum=MAX_TEXTS, integer=True, default=48),
        Control("seed", "Seed", "number", "which texts of the built-in sample", minimum=0, integer=True, default=0),
        Control("texts", "Your texts", "text", f"your own texts instead of a built-in sample: one per line, at least {MIN_TEXTS}"),
        Control("chat_template", "Chat template", "toggle", "pairs with an instruct model only: both models read each text as a user message in its chat template", default=False),
        Control("run_button", "Compare layers", "action"),
        Control("metric", "Measure", "select", "layers view: what the layer profile shows", ("distance", "cka", "procrustes", "cosine")),
        Control("layer", "Layer", "number", "the residual stream position shown and decomposed (0 is the embeddings)", minimum=0, integer=True),
        Control("directions_button", "Find directions", "action", "directions view"),
        Control("component", "Component", "number", "directions view: the component whose tokens are shown, from 1", minimum=1, maximum=COMPONENTS, integer=True),
        Control("prompt", "Prompt", "text", "patch view: the prompt both models read"),
        Control("donor", "Donor", "select", "patch view: the model whose activations are patched into the other one", ("other", "base")),
        Control("sites", "Patch", "select", "patch view: the activation patched", ("resid", "attn", "mlp")),
        Control("patch_button", "Run patching", "action", "patch view"),
    )),
    "settings": Page("settings", "/settings", "Settings", True, (
        Control("theme", "Background", "select", "the app's theme (UI preferences tab); saved to the user's settings at once", ("dark", "light", "system")),
        Control(
            "default_page", "Default landing page", "select", "the page Open app lands on (UI preferences tab); saved at once",
            ("generate", "attribution", "circuits", "sae", "probes", "geometry", "diff", "training"),
        ),
        Control("add_credits_button", "Add Credits", "action", "credit balance tab: buys credits through Stripe ($5 to $500); only the user can"),
    )),
}

PAGE_IDS = tuple(PAGES)

# Built-in SAE keys: "ozera:<nano|mini>:<layer>" (Ozera's residual stream SAEs) and
# "external:<sae_id>" (one the user loaded on the SAE page)
_SAE_KEY = re.compile(r"^(?:ozera:(nano|mini):(\d{1,3})|external:([A-Za-z0-9][A-Za-z0-9._-]*))$")


def sae_ref(key: str) -> Optional[dict]:
    """An SAE key as an SAE reference ({"kind": "ozera", ...} or {"kind": "external", ...}), or None."""
    match = _SAE_KEY.match(key.strip())
    if match is None or ".." in key:
        return None
    if match.group(1):
        return {"kind": "ozera", "model": match.group(1), "layer": int(match.group(2))}
    return {"kind": "external", "sae_id": match.group(3)}


def sae_key(ref: dict) -> str:
    """An SAE reference's key (the frontend's refKey)."""
    if ref.get("kind") == "ozera":
        return f"ozera:{ref['model']}:{ref['layer']}"
    return f"external:{ref['sae_id']}"


# The address parameter a page's stored runs open by (the frontend's RUN_PAGES in lib/runs.ts): `run`, unless it says otherwise
RUN_PARAMS = {"generate": "id"}


def run_route(page_id: str, run_id: str) -> str:
    """Where a stored run opens: its page with ?run=<id> (a generation: ?id=), as the frontend's runPath gives it."""
    from urllib.parse import quote

    return f"{PAGES[page_id].route}?{RUN_PARAMS.get(page_id, 'run')}={quote(run_id, safe='')}"


def page_for_route(route: str) -> Optional[Page]:
    path = (route or "").split("?")[0].rstrip("/") or "/"
    return next((p for p in PAGES.values() if p.route == path), None)


# Control IDs (page.control) in the assistant's text, with any code or bold marks around them:
# the user sees each as its label instead. The prompt asks for labels; this catches the rest.
_LABELS = {f"{p.id}.{c.id}": c.label for p in PAGES.values() for c in p.controls}
_CONTROL_ID = re.compile(
    r"(?:\*\*)?`?(?<![\w/:.-])("
    + "|".join(re.escape(k) for k in sorted(_LABELS, key=len, reverse=True))
    + r")(?![\w-])`?(?:\*\*)?"
)
# The end of streamed text that may be the start of a control ID, a tool name or a run ID
_HELD = re.compile(r"\s*[\w.`*()-]*\Z")

# Tool names in the assistant's text, written as code (`get_run`, `get_run()`): the user sees pages
# and buttons, not tools, so each reads as what it does. The prompt asks for that; this catches the rest.
_TOOL_WORDS = {
    "ablate_components": "a component ablation", "ablate_probe": "a probe ablation", "analyze_sae": "an SAE analysis",
    "build_atlas": "an atlas build", "compare_geometry": "a comparison of the two runs", "compare_probe_sae": "a probe and SAE comparison",
    "count_tokens": "a token count", "diff_directions": "the directions view's run", "diff_layers": "a layer comparison",
    "diff_patch": "a cross-model patch", "estimate": "an estimate", "explain_feature": "an explanation of the feature",
    "generalize_probes": "a generalization matrix", "generate": "a generation", "generation_test": "a generation test",
    "geometry_sae": "a read of the concept through an SAE", "get_activation": "a read of the stored generation",
    "get_atlas": "a read of the atlas", "get_balance": "a balance check", "get_circuit": "a read of the graph",
    "get_community": "a read of the community", "get_feature": "a read of the feature", "get_probe": "a read of the saved probe",
    "get_run": "a read of the kept run", "get_transactions": "a read of your transactions", "highlight": "a pointer to the control",
    "intervene_circuit": "an intervention on the graph", "list_jobs": "a look at your jobs", "list_models": "the model list",
    "list_probes": "your saved probes", "list_saes": "the SAE list", "navigate": "opening the page", "open_run": "opening the run",
    "run_attribution": "an attribution sweep", "run_geometry": "a geometry run", "run_patching": "a patched continuation",
    "save_probe": "saving the probe", "save_run": "saving the run", "score_probe": "probe scoring", "search_features": "a feature search",
    "set_inputs": "filling the page", "start_autointerp_job": "an autointerp job", "steer_geometry": "steering along the concept",
    "steer_probe": "probe steering", "test_hypothesis": "a hypothesis test", "trace_circuit": "a circuit trace",
    "train_probe": "a probe sweep", "verify_attribution": "exact patching",
}
_TOOL_NAME = re.compile(r"`(" + "|".join(sorted(_TOOL_WORDS, key=len, reverse=True)) + r")(?:\(\))?`")
def control_names(text: str) -> str:
    """Text as the user should read it: control IDs as their labels (**Run**), and tool names as what they do."""
    if not text:
        return text
    text = _CONTROL_ID.sub(lambda m: f"**{_LABELS[m.group(1)]}**", text)
    return _TOOL_NAME.sub(lambda m: _TOOL_WORDS[m.group(1)], text)


class ControlNames:
    """control_names for streamed text: holds back a fragment's end until the next shows what it is."""

    def __init__(self):
        self.held = ""

    def feed(self, text: str) -> str:
        text = self.held + text
        tail = _HELD.search(text)
        self.held = tail.group(0) if tail else ""
        return control_names(text[: len(text) - len(self.held)])

    def flush(self) -> str:
        text, self.held = self.held, ""
        return control_names(text)


def check_patches(value) -> tuple[Optional[list], Optional[str]]:
    """Patches (a list, or JSON text of one) checked as PatchSpec checks them: (patches, None), or (None, why not)."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None, "patches is a JSON array of patches"
    if not isinstance(value, list) or not value:
        return None, "patches is a non-empty array of patches"
    if len(value) > MAX_PATCHES:
        return None, f"At most {MAX_PATCHES} patches"
    patches = []
    for i, p in enumerate(value):
        if not isinstance(p, dict):
            return None, f"Patch {i + 1} isn't an object"
        layer = p.get("layer")
        if not isinstance(layer, int) or isinstance(layer, bool) or layer < 0:
            return None, f"Patch {i + 1}'s layer is a whole number from 0"
        if p.get("patch_type") not in PATCH_TYPES:
            return None, f"Patch {i + 1}'s patch_type is one of: {', '.join(PATCH_TYPES)}"
        intervention = p.get("intervention_type", "patch")
        if intervention not in INTERVENTIONS:
            return None, f"Patch {i + 1}'s intervention_type is one of: {', '.join(INTERVENTIONS)}"
        lists = {}
        for key in ("positions", "heads"):
            items = p.get(key)
            if items in (None, []):
                lists[key] = None
            elif isinstance(items, list) and all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in items):
                lists[key] = sorted(set(items))
            else:
                return None, f"Patch {i + 1}'s {key} is a list of whole numbers from 0 ([] for all)"
        blend = p.get("blend_factor", 1.0)
        if isinstance(blend, bool) or not isinstance(blend, (int, float)) or not 0 <= blend <= 1:
            return None, f"Patch {i + 1}'s blend_factor is between 0 and 1"
        patches.append({
            "layer": layer, "patch_type": p["patch_type"], "intervention_type": intervention,
            "positions": lists["positions"], "heads": lists["heads"], "neurons": None, "blend_factor": float(blend),
        })
    return patches, None


# A labeled dataset's limits (core.probes.budget)
MIN_ROWS_PER_LABEL = 10
MAX_ROWS = 2000
MAX_ROW_CHARS = 2000


def check_rows(value) -> tuple[Optional[list], Optional[str]]:
    """Labeled examples (a list, or JSON text of one) as {text, label} dicts: (rows, None), or (None, why not)."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None, "rows is a JSON array of {text, label}"
    if not isinstance(value, list) or not value:
        return None, "rows is a non-empty array of {text, label}"
    if len(value) > MAX_ROWS:
        return None, f"At most {MAX_ROWS} rows"
    rows = []
    for i, r in enumerate(value):
        if not isinstance(r, dict) or not isinstance(r.get("text"), str) or not r["text"].strip():
            return None, f"Row {i + 1} needs a text"
        if len(r["text"]) > MAX_ROW_CHARS:
            return None, f"Row {i + 1} is over {MAX_ROW_CHARS} characters"
        if r.get("label") not in (0, 1) or isinstance(r.get("label"), bool):
            return None, f"Row {i + 1}'s label is 0 or 1"
        rows.append({"text": r["text"], "label": r["label"]})
    counts = [sum(1 for r in rows if r["label"] == label) for label in (0, 1)]
    if min(counts) < MIN_ROWS_PER_LABEL:
        return None, f"Each label needs at least {MIN_ROWS_PER_LABEL} rows (these have {counts[0]} and {counts[1]})"
    return rows, None


def check_pairs(value) -> tuple[Optional[list], Optional[str]]:
    """Prompt pairs (a list, or JSON text of one) as the Attribution page takes them: (pairs, None), or (None, why not)."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None, "rows is a JSON array of {clean, corrupted, correct, incorrect}"
    if not isinstance(value, list) or not value or not all(isinstance(row, dict) for row in value):
        return None, "rows is a non-empty array of {clean, corrupted, correct, incorrect}"
    if len(value) > MAX_PAIRS:
        return None, f"At most {MAX_PAIRS} pairs"
    try:
        # "" is no answer, as the tools' schemas write an optional text
        return normalize_rows([{key: (v if v != "" else None) for key, v in row.items()} for row in value]), None
    except AttributionInputError as e:
        return None, str(e)


def check_labels(value) -> tuple[Optional[list], Optional[str]]:
    """Two label names (a list, or text with a comma between them): (names, None), or (None, why not)."""
    names = value if isinstance(value, list) else str(value).split(",")
    names = [str(n).strip() for n in names]
    if len(names) != 2 or not all(names) or any(len(n) > 60 for n in names):
        return None, "Give two label names, label 0's first"
    return names, None


def check_value(control: Control, value: str) -> tuple[Optional[object], Optional[str]]:
    """A value for a control, parsed and checked: (value, None), or (None, why it's refused)."""
    text = value.strip() if control.kind != "text" else value
    if control.kind == "action":
        return None, f"{control.id} is a button: highlight it for the user to press"
    if control.kind == "text":
        return value, None
    if control.kind == "sae":
        return (text, None) if sae_ref(text) else (None, f"{control.id} takes an SAE key such as ozera:nano:3 (see list_saes)")
    if control.kind == "patches":
        return check_patches(text)
    if control.kind == "rows":
        return check_rows(text)
    if control.kind == "pairs":
        return check_pairs(text)
    if control.kind == "labels":
        return check_labels(text)
    if control.kind == "toggle":
        lowered = text.lower()
        if lowered in ("true", "on", "yes", "1"):
            return True, None
        if lowered in ("false", "off", "no", "0"):
            return False, None
        return None, f"{control.id} is on or off: true or false"
    if control.kind == "select":
        match = next((o for o in control.options if o.lower() == text.lower()), None)
        return (match, None) if match is not None else (None, f"{control.id} is one of: {', '.join(control.options)}")
    if control.kind == "number":
        try:
            number = float(text)
        except ValueError:
            return None, f"{control.id} takes a number"
        if control.integer:
            if number != int(number):
                return None, f"{control.id} takes a whole number"
            number = int(number)
        if control.minimum is not None and number < control.minimum or control.maximum is not None and number > control.maximum:
            low = "" if control.minimum is None else f"{control.minimum:g}"
            high = "" if control.maximum is None else f"{control.maximum:g}"
            return None, f"{control.id} is between {low or '-∞'} and {high or '∞'}"
        return number, None
    return None, f"{control.id} can't be set"
