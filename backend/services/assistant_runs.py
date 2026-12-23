"""
The assistant's run tools (core.assistant.tools lists them; ASSISTANT_PLAN.md, Phase 2). Each
has a quote, its price for the approval card (computed as its page prices it), and an
executor, which runs once the user has approved it, as the user, through its page's own route
function: it's checked, charged and stored exactly as when the page runs it. What the run's
own service charged is recorded (credit_service.recording_charges) and reported with it.

A run returns a compact summary for Claude (its numbers with their baselines, and a `link`
for every feature) and its full result for the page ({"page", "data"}, and a "route" to open
when there's one), which the browser opens there. A run never spends the assistant's own
credits: its service charges it, free messages or not.
"""

import logging
import math
import re
from typing import Awaitable, Callable, Optional, Sequence

from fastapi import HTTPException
from sqlalchemy.orm import Session

from core.assistant.loop import RunQuote, ToolOutcome
from core.assistant.pages import PAGES, check_labels, check_pairs, check_patches, check_rows
from core.assistant.tools import ATLAS_CORPORA, ATLAS_TOKENS, GEOMETRY_READS, METHODS, POOLINGS, STRUCTURES
from db import SessionLocal
from models.database import FeatureHypothesis, User, UserExternalSAE
from services import tokenization
from services.assistant_tools import ToolContext, _atlas, _explanation_brief, _parse_sae, _round, _short, feature_link

logger = logging.getLogger(__name__)

# Limits on what a run may be given (the pages' own limits)
MAX_TEXT_CHARS = 20_000
MAX_GENERATE_TOKENS = 300
MAX_PATCHING_TOKENS = 100
TEST_FRACTIONS = (0.1, 0.2, 0.3, 0.4)
# Characters of a text the approval card and a summary show
CARD_CHARS = 240
SUMMARY_TEXT_CHARS = 1500
# Items a summary lists at most
STRONGEST_FEATURES = 15
# An SAE analysis: the strongest features listed at each token, the tokens listed, and the
# features a call may ask about at every token
TOKEN_FEATURES = 4
ANALYSIS_TOKENS = 80
ASKED_FEATURES = 8
# Above this share of an SAE's features active per token its features say little (autointerp's own limit)
DENSE_SHARE = 0.05


def _bad(detail: str):
    raise HTTPException(status_code=400, detail=detail)


def _cut(text: Optional[str], chars: int = CARD_CHARS) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= chars else text[: chars - 1] + "…"


def _money(value: float) -> str:
    return f"${value:.2f}" if value >= 0.1 else f"${value:.3f}"


def _text(args: dict, key: str, what: str, required: bool = True, limit: int = MAX_TEXT_CHARS) -> str:
    value = args.get(key)
    value = value if isinstance(value, str) else ""
    if required and not value.strip():
        _bad(f"Give the {what}")
    if len(value) > limit:
        _bad(f"The {what} is over {limit} characters")
    return value


def _int(args: dict, key: str, low: int, high: Optional[int], what: str) -> int:
    value = args.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value):
        _bad(f"{what} is a whole number")
    value = int(value)
    if value < low or (high is not None and value > high):
        _bad(f"{what} is between {low} and {high}" if high is not None else f"{what} is at least {low}")
    return value


def _float(args: dict, key: str, low: float, high: float, what: str) -> float:
    value = args.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _bad(f"{what} is a number")
    if not low <= value <= high:
        _bad(f"{what} is between {low:g} and {high:g}")
    return float(value)


def _model_name(model_id: str) -> str:
    from core.open_source import OPEN_SOURCE_MODELS

    if model_id in OPEN_SOURCE_MODELS:
        return OPEN_SOURCE_MODELS[model_id].display_name
    return f"Ozera {model_id.title()}" if model_id in ("nano", "mini") else model_id


def _check_model(db: Session, user: User, model_id: str) -> str:
    from services.custom_models import resolve_model

    model_id = (model_id or "").strip()
    if not model_id:
        _bad("Give a model (list_models gives the IDs)")
    resolve_model(db, user.id, model_id)
    return model_id


def _links_model(model_id: Optional[str]) -> str:
    return model_id or ""


# Generate

def _generate_request(db: Session, user: User, args: dict):
    from api.main import GenerateRequest

    model = _check_model(db, user, args.get("model", ""))
    prompt = _text(args, "prompt", "prompt")
    top_k = int(args.get("top_k") or 0) or 40
    if not 1 <= top_k <= 100:
        _bad("top_k is between 1 and 100 (0 for 40)")
    return GenerateRequest(
        prompt=prompt, model=model,
        max_tokens=_int(args, "max_tokens", 1, MAX_GENERATE_TOKENS, "max_tokens"),
        temperature=_float(args, "temperature", 0, 2, "temperature"),
        top_k=top_k, stop_at_eos=bool(args.get("until_eos")),
    )


async def quote_generate(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    from api.main import _check_visualizable, _visualized_window, generation_estimate

    body = _generate_request(db, user, args)
    await _check_visualizable(db, body, await _visualized_window(db, user.id, body))
    estimate = generation_estimate(body)
    tokens = f"until end of sequence, at most {body.max_tokens}" if body.stop_at_eos else f"{body.max_tokens}"
    return RunQuote(
        title="Generate with activations",
        details=[["Model", _model_name(body.model)], ["Prompt", _cut(body.prompt)], ["Tokens", tokens],
                 ["Sampling", f"temperature {body.temperature:g}, top-k {body.top_k}"]],
        estimate=estimate, note="At most this; charged on the tokens it generates",
    )


def _generation_summary(activation_id: Optional[str], model: Optional[str], result: dict) -> dict:
    """A generation with visualizations for Claude: its text and counts (get_activation reads its positions)."""
    return {
        "activation_id": activation_id, "model": model, "prompt_tokens": result.get("prompt_tokens"),
        "generated_tokens": result.get("generated_tokens"), "finish_reason": result.get("finish_reason"),
        "text": _cut(result.get("text"), SUMMARY_TEXT_CHARS),
        "note": "Opened on the Generate page; get_activation reads each position's top predictions",
    }


def _text_generation_summary(doc: dict) -> dict:
    """A text-only generation for Claude: its prompt, text, counts and settings (it has no activations to read)."""
    probe = doc.get("probe") or {}
    scores = [s for s in probe.get("scores") or [] if isinstance(s, (int, float))]
    return {
        "model": doc.get("model"), "prompt": _cut(doc.get("prompt"), SUMMARY_TEXT_CHARS), "text": _cut(doc.get("text"), SUMMARY_TEXT_CHARS),
        "prompt_tokens": doc.get("prompt_tokens"), "generated_tokens": doc.get("generated_tokens"), "finish_reason": doc.get("finish_reason"),
        "settings": {key: doc.get(key) for key in ("max_tokens", "temperature", "top_k", "top_p", "stop_at_eos") if doc.get(key) is not None},
        **({"probe": {"probe_id": doc.get("probe_id"), "layer": probe.get("layer"), "positions_scored": len(scores),
                      "mean_score": _round(sum(scores) / len(scores)) if scores else None}} if doc.get("probe_id") is not None else {}),
        "note": "A text-only generation (tokens mode): no activations were captured, so get_activation can't read it. A probe's "
                "mean_score is over the positions it scored as the text was generated",
    }


async def run_generate(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.main import generate_with_activations_for

    body = _generate_request(db, user, args)
    result = await generate_with_activations_for(db, user, body)
    activation_id = result.get("activation_id")
    out = _generation_summary(activation_id, body.model, result)
    return ToolOutcome(out, chip=f"Generated · {_model_name(body.model)}", result={
        "page": "generate",
        "route": f"{PAGES['generate'].route}?id={activation_id}" if activation_id else None,
        "data": {"activation_id": activation_id, "prompt": body.prompt, "model": body.model, "run_id": activation_id, "stored": result.get("stored")},
    })


# SAE analysis

def _sae_target(db: Session, user: User, args: dict) -> tuple[str, dict, str, Optional[str]]:
    """(the SAE key, its reference, its name, the model ID its features link with) for a run, checked like the SAE page."""
    from core.open_source.registry import model_for_hf_id
    from services.model_specs import BASE_MODEL_CONFIGS

    key = (args.get("sae") or "").strip()
    ref, _ = _parse_sae(key)
    if ref["kind"] == "ozera":
        layers = BASE_MODEL_CONFIGS[ref["model"]].num_layers
        if ref["layer"] >= layers:
            _bad(f"Ozera {ref['model']} has {layers} layers")
        return key, ref, f"Ozera {ref['model'].title()} L{ref['layer']} residual", ref["model"]
    row = db.query(UserExternalSAE).filter_by(user_id=user.id, sae_id=ref["sae_id"]).first()
    if row is None:
        raise HTTPException(status_code=404, detail="That SAE isn't in the user's list (the SAE page's load view adds one)")
    linked = model_for_hf_id(row.base_model) if row.base_model else None
    return key, ref, row.display_name or ref["sae_id"], linked


async def quote_analyze_sae(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    from services.credit_service import MIN_SAE_CHARGE, estimate_sae_cost

    key, ref, name, _ = _sae_target(db, user, args)
    text = _text(args, "text", "text")
    _asked_features(args)
    estimate = estimate_sae_cost(len(text), ref["model"] if ref["kind"] == "ozera" else "external", "analyze")
    return RunQuote(
        title="Analyze text through an SAE", details=[["SAE", name], ["Text", _cut(text)]],
        estimate=estimate, hold=estimate * 1.5,
        note=f"Charged by the tokens it reads, at least {_money(MIN_SAE_CHARGE)}", chip=f"Analyze · {_short(name)}",
    )


def _asked_features(args: dict) -> list[int]:
    """The features a call wants reported at every token."""
    asked = args.get("features") or []
    if not isinstance(asked, list) or any(isinstance(f, bool) or not isinstance(f, int) or f < 0 for f in asked):
        _bad("features is a list of feature indices ([] for none)")
    if len(asked) > ASKED_FEATURES:
        _bad(f"At most {ASKED_FEATURES} features")
    return list(dict.fromkeys(asked))


def _dense_note(density: Optional[float]) -> Optional[str]:
    if density is None or density <= DENSE_SHARE:
        return None
    return (
        f"Dense: {density:.0%} of this SAE's features are active on a token, so single features say little about the text "
        "(a sparse SAE has a few percent or less). Don't read these features as concepts"
    )


def _analysis_summary(response: dict, key: str, model: Optional[str], asked: Sequence[int] = (), labels: Optional[dict] = None) -> dict:
    """
    An SAE analysis for Claude: the SAE's fit on the text, the strongest features at every token,
    the strongest (feature, token) pairs overall, and the features the call asked about at every
    token. labels: stored explanations by feature (FeatureExplanation rows), attached where there are any.
    """
    metrics = response.get("metrics") or {}
    width = metrics.get("total_features")
    l0 = metrics.get("avg_l0")
    sparse = (response.get("features") or {}).get("sparse_activations") or []
    tokens = response.get("tokens") or []
    labels = labels or {}
    link_model = _links_model(model)

    def explained(feature: int) -> dict:
        return labels.get(feature) or {}

    def token(position: int) -> Optional[str]:
        return tokens[position] if position < len(tokens) else None

    counts: dict[int, int] = {}
    by_token = []
    for position, active in enumerate(sparse):
        ranked = sorted(((int(f), float(v)) for f, v in active.items()), key=lambda fv: -fv[1])
        for feature, _ in ranked:
            counts[feature] = counts.get(feature, 0) + 1
        if position < ANALYSIS_TOKENS:
            by_token.append({"position": position, "token": token(position), "active": len(ranked),
                             "top": [[feature, _round(value)] for feature, value in ranked[:TOKEN_FEATURES]]})
    # A stored analysis is the SAE service's response as it arrived: an entry without its feature is left out
    strongest = sorted((f for f in response.get("top_features") or [] if isinstance(f, dict) and "feature_id" in f),
                       key=lambda f: -(f.get("activation") or 0))[:STRONGEST_FEATURES]
    density = l0 / width if l0 is not None and width else None
    out = {
        "sae": key, "tokens": response.get("num_tokens"),
        "avg_l0": _round(l0, 1), "width": width, "density": _round(density, 4),
        "active_features": metrics.get("num_active_features"), "max_activation": _round(metrics.get("max_activation")),
        "by_token": by_token,
        "strongest_pairs": [
            {"feature": f["feature_id"], "link": feature_link(key, f["feature_id"], link_model),
             "token": f.get("token"), "position": f.get("token_idx"), "activation": _round(f.get("activation")),
             **explained(f["feature_id"])}
            for f in strongest
        ],
        "feature_link_format": feature_link(key, 0, link_model).replace("&n=0", "&n={feature}"),
    }
    if len(sparse) > ANALYSIS_TOKENS:
        out["by_token_cut"] = f"the first {ANALYSIS_TOKENS} of {len(sparse)} tokens"
    if asked:
        out["asked"] = []
        for feature in asked:
            fires = [[position, token(position), _round(float(active[k]))]
                     for position, active in enumerate(sparse) for k in (feature, str(feature)) if k in active]
            out["asked"].append({
                "feature": feature, "link": feature_link(key, feature, link_model), "active_on_tokens": len(fires),
                "fires": fires[:ANALYSIS_TOKENS], **explained(feature),
            })
    # Features on several tokens only say something when the text is long enough to have several
    repeated = [(f, n) for f, n in sorted(counts.items(), key=lambda kv: -kv[1]) if n > 1][:8]
    if repeated and len(sparse) >= 12 and not _dense_note(density):
        out["on_most_tokens"] = [{"feature": f, "tokens_active": n} for f, n in repeated]
    dense = _dense_note(density)
    if dense:
        out["warning"] = dense
    out["note"] = (
        "by_token: every token with how many features are active on it and its strongest [feature, activation] pairs. "
        "strongest_pairs: the largest (feature, token) activations in the text (a feature can appear at several tokens). "
        "asked: each feature you named, at every token it's active on as [position, token, activation] (active_on_tokens 0: "
        "it didn't fire on this text). A feature missing from by_token or strongest_pairs may still be active: name it in "
        "features to see. Activations are in this SAE's units, not comparable across SAEs or features. An explanation here is "
        "the feature's stored one with its scores (score ± score_pm; reading: what the scores say of it). stored says whether "
        "get_feature (free) has more on these features: their top tokens, contexts and, for one with no explanation, what "
        "it fires on. Opened in the SAE page's Analyze view"
    )
    return out


async def _analysis_labels(db: Session, user: User, model: Optional[str], key: str, features: Sequence[int]) -> tuple[dict, Optional[str]]:
    """
    (the stored explanations of an analysis's features with their scores, by feature; the corpus
    of the atlas they come from, None without one), when the SAE has an atlas on its model (free).
    """
    from core.autointerp import scoring
    from core.autointerp.budget import SCORE_PM
    from services import autointerp
    from services.assistant_tools import _explanation_brief

    if not model:
        return {}, None
    try:
        _, atlas = await _atlas(db, user, model, key)
    except HTTPException:
        return {}, None
    if atlas is None:
        return {}, None
    out = {}
    for row in autointerp.labels(db, atlas.directory, list(features)):
        if not row.explanation:
            continue
        percentile = (autointerp.control_percentile(db, atlas.directory, row.score, row.explainer_model, row.scorer_model)[0]
                      if row.score is not None else None)
        # labels() gives the label columns, not whole rows
        brief = _explanation_brief({
            "explanation": row.explanation, "status": row.status, "score": row.score,
            "score_pm": SCORE_PM if row.score is not None else None, "detection": row.detection, "fuzzing": row.fuzzing,
            "token_detection": row.token_detection, "token_feature": scoring.token_feature(row.detection, row.token_detection),
            "control_percentile": percentile,
        }) or {}
        out[row.feature] = {k: brief[k] for k in ("explanation", "score", "score_pm", "detection", "token_baseline", "token_feature",
                                                  "control_percentile", "reading") if brief.get(k) is not None}
    return out, atlas.corpus


async def run_analyze_sae(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.sae import ExternalSAEAnalyzeRequest, SAEAnalyzeRequest, analyze_external_sae, analyze_text

    key, ref, name, model = _sae_target(db, user, args)
    text = _text(args, "text", "text")
    asked = _asked_features(args)
    if ref["kind"] == "ozera":
        response = await analyze_text(
            request=SAEAnalyzeRequest(model=ref["model"], layer=ref["layer"], activation_type="residual", text=text, top_k=50),
            db=db, user=user,
        )
    else:
        response = await analyze_external_sae(request=ExternalSAEAnalyzeRequest(sae_id=ref["sae_id"], text=text, top_k=50), db=db, user=user)
    width = (response.get("metrics") or {}).get("total_features")
    if width and any(f >= width for f in asked):
        asked = [f for f in asked if f < width]
    strongest = sorted(response.get("top_features") or [], key=lambda f: -(f.get("activation") or 0))[:STRONGEST_FEATURES]
    labels, corpus = await _analysis_labels(db, user, model, key, list(dict.fromkeys([f["feature_id"] for f in strongest] + list(asked))))
    summary = _analysis_summary(response, key, model, asked, labels)
    summary["stored"] = (
        f"This SAE has an atlas ({corpus}): get_feature reads any feature here for free. Read the ones your answer is about "
        "before you describe them" if corpus else "No atlas on this model: nothing is stored about these features"
    )
    if summary.get("warning"):
        from services.assistant_tools import sparse_saes

        summary["sparse_saes"] = await sparse_saes(db, user, ctx)
    return ToolOutcome(summary, chip=f"Analyzed · {_short(name)}", result={
        "page": "sae", "data": {"sae": key, "text": text, "response": response},
    })


# Autointerp: one feature

async def _feature_atlas(db: Session, user: User, args: dict, explainable: bool = True):
    """(info, atlas, model, key, feature) for a single-feature autointerp run, checked as its route checks it."""
    from services import autointerp

    model, key = (args.get("model") or "").strip(), (args.get("sae") or "").strip()
    feature = _int(args, "feature", 0, None, "feature")
    info, atlas = await _atlas(db, user, model, key)
    if atlas is None:
        raise HTTPException(status_code=404, detail="This SAE has no atlas on this model yet (build_atlas builds one)")
    if explainable:
        state, reason = autointerp.state(atlas.meta)
        if state != "ready":
            _bad(reason)
    if feature >= atlas.width:
        _bad(f"This SAE has {atlas.width} features")
    return info, atlas, model, key, feature


def _explainer(args: dict, allowed: Sequence[str]) -> str:
    """The explainer model a call names ("" for the default), among those its kind of run allows."""
    from core.autointerp.budget import DEFAULT_EXPLAINER, MODELS

    explainer = (args.get("explainer") or "").strip() or DEFAULT_EXPLAINER
    if explainer not in allowed:
        _bad("explainer is \"\" (the default) or one of: " + ", ".join(f"{m} ({MODELS[m].name})" for m in allowed))
    return explainer


def _models_note(explainer: Optional[str] = None) -> str:
    from core.autointerp.budget import DEFAULT_EXPLAINER, DEFAULT_SCORER, MODELS

    return f"{MODELS[explainer or DEFAULT_EXPLAINER].name} explains, {MODELS[DEFAULT_SCORER].name} scores"


def _feature_details(info, atlas, model: str, feature: int) -> list[list[str]]:
    return [["Feature", str(feature)], ["SAE", info.name], ["Model", _model_name(model)], ["Corpus", atlas.corpus]]


async def quote_explain_feature(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    from core.autointerp.budget import DEFAULT_SCORER, SINGLE_FEATURE_MODELS
    from services import autointerp
    from services.credit_service import MIN_AUTOINTERP_CHARGE, estimate_autointerp_cost

    info, atlas, model, key, feature = await _feature_atlas(db, user, args)
    explainer = _explainer(args, SINGLE_FEATURE_MODELS)
    chip = f"Explain {feature} · {_short(info.name)}"
    details = _feature_details(info, atlas, model, feature) + [["Models", _models_note(explainer)]]
    if autointerp.stored(db, atlas.directory, feature, explainer, DEFAULT_SCORER) is not None:
        return RunQuote("Explain a feature", details, 0.0, note="Already explained with these models: the stored explanation, free", chip=chip)
    return RunQuote(
        "Explain a feature", details, max(estimate_autointerp_cost(explainer, DEFAULT_SCORER), MIN_AUTOINTERP_CHARGE),
        note=f"Charged its usage, at least {_money(MIN_AUTOINTERP_CHARGE)}; its exact upper bound is held while it runs (10–30 s)", chip=chip,
    )


def _ref(key: str):
    _, ref = _parse_sae(key)
    return ref


async def run_explain_feature(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.autointerp import explain_feature_for
    from api.schemas.autointerp import ExplainRequest
    from core.autointerp.budget import SINGLE_FEATURE_MODELS

    info, atlas, model, key, feature = await _feature_atlas(db, user, args)
    explainer = _explainer(args, SINGLE_FEATURE_MODELS)
    result = await explain_feature_for(
        db, user, ExplainRequest(model=model, sae=_ref(key), corpus=atlas.corpus, feature=feature, explainer=explainer),
    )
    out = {
        "feature": feature, "link": feature_link(key, feature, model), "sae_name": info.name, "corpus": atlas.corpus,
        "explanation": _explanation_brief(result), "already_stored": result.get("cached"),
        "note": "Shared with everyone who has the SAE; the feature's chip shows it now",
    }
    return ToolOutcome(out, chip=f"Explained {feature} · {_short(info.name)}", result={"page": None, "labels": key, "data": None})


async def quote_test_hypothesis(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    from api.autointerp import _hypothesis_price
    from core.autointerp.budget import DEFAULT_SCORER, MAX_HYPOTHESIS_CHARS
    from core.autointerp.pipeline import clean_text
    from services import autointerp

    info, atlas, model, key, feature = await _feature_atlas(db, user, args)
    text = clean_text(_text(args, "hypothesis", "hypothesis", limit=1000))
    if not text:
        _bad("Write the hypothesis")
    if len(" ".join(args.get("hypothesis", "").split())) > MAX_HYPOTHESIS_CHARS:
        _bad(f"Keep the hypothesis under {MAX_HYPOTHESIS_CHARS} characters")
    details = _feature_details(info, atlas, model, feature) + [["Hypothesis", text]]
    chip = f"Hypothesis {feature} · {_short(info.name)}"
    same = [h for h in autointerp.hypotheses(db, user.id, atlas.directory, feature) if h.text == text and h.scorer_model == DEFAULT_SCORER]
    if same:
        return RunQuote("Score a hypothesis", details, 0.0, note="Already scored: the stored scores, free", chip=chip)
    return RunQuote("Score a hypothesis", details, _hypothesis_price(),
                    note="Charged its usage; its exact upper bound is held while it runs. Private to you", chip=chip)


async def run_test_hypothesis(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.autointerp import score_hypothesis_for
    from api.schemas.autointerp import HypothesisRequest
    from core.autointerp import scoring
    from core.autointerp.budget import SCORE_PM

    info, atlas, model, key, feature = await _feature_atlas(db, user, args)
    text = " ".join(_text(args, "hypothesis", "hypothesis", limit=1000).split())
    result = await score_hypothesis_for(db, user, HypothesisRequest(model=model, sae=_ref(key), corpus=atlas.corpus, feature=feature, text=text))
    h = result["hypothesis"]
    from services import autointerp

    stored = autointerp.newest(db, atlas.directory, feature)
    stored_score = stored.score if stored is not None else None

    def at_chance(value) -> Optional[bool]:
        return None if value is None else abs(value - 0.5) <= SCORE_PM

    versus = None
    if h.get("score") is not None and stored_score is not None:
        versus = "a tie" if abs(h["score"] - stored_score) <= SCORE_PM else "higher" if h["score"] > stored_score else "lower"
    out = {
        "feature": feature, "link": feature_link(key, feature, model), "hypothesis_id": h.get("id"), "text": h.get("text"),
        "status": h.get("status"), "status_note": h.get("note"),
        "score": _round(h.get("score")), "score_pm": SCORE_PM if h.get("score") is not None else None,
        "detection": _round(h.get("detection")), "detection_hard": _round(h.get("detection_hard")), "fuzzing": _round(h.get("fuzzing")),
        "token_baseline": _round(h.get("token_detection")),
        "token_feature": scoring.token_feature(h.get("detection"), h.get("token_detection")),
        "control_percentile": _round(h.get("control_percentile"), 1), "already_scored": result.get("cached"),
        "score_at_chance": at_chance(h.get("score")), "detection_at_chance": at_chance(h.get("detection")),
        "stored_explanation_score": _round(stored_score), "versus_stored_explanation": versus,
        "note": f"Scores are ±{SCORE_PM}: within that of 0.5 is at chance (score_at_chance, detection_at_chance), and within that of "
                "another score is a tie (versus_stored_explanation compares it with the feature's stored explanation, scored on the "
                "same held-out set). Detection at chance with fuzzing above it: the hypothesis finds the token inside a context "
                "that fires but can't tell which contexts fire",
    }
    return ToolOutcome(out, chip=f"Hypothesis scored · {feature}", result={"page": None, "labels": key, "data": None})


def _test_source(db: Session, user: User, atlas, feature: int, hypothesis_id: int):
    """What a generation test tests: one of the user's hypotheses of the feature (by ID), or (0) its newest explanation."""
    from services import autointerp

    if hypothesis_id:
        source = autointerp.hypothesis_by_id(db, user.id, hypothesis_id)
        if source is None or source.atlas_key != atlas.directory or source.feature != feature:
            raise HTTPException(status_code=404, detail="No hypothesis of the user's with that ID for this feature (get_feature lists them)")
        return source
    versions = autointerp.versions(db, atlas.directory, feature)
    if not versions or not versions[0].explanation:
        raise HTTPException(status_code=404, detail="The feature has no explanation yet (explain_feature writes one)")
    return versions[0]


async def quote_generation_test(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    from api.autointerp import _atlas_specs, _generation_test_price
    from core.autointerp.budget import DEFAULT_EXPLAINER
    from services import autointerp

    info, atlas, model, key, feature = await _feature_atlas(db, user, args)
    source = _test_source(db, user, atlas, feature, _int(args, "hypothesis_id", 0, None, "hypothesis_id"))
    tested = source.text if isinstance(source, FeatureHypothesis) else source.explanation
    details = _feature_details(info, atlas, model, feature) + [["Tests", _cut(tested)]]
    chip = f"Generation test {feature} · {_short(info.name)}"
    if autointerp._stored_test(db, atlas, source, DEFAULT_EXPLAINER) is not None:
        return RunQuote("Generation test", details, 0.0, note="Already tested: the stored test, free", chip=chip)
    specs, _, _ = await _atlas_specs(db, user, model, _ref(key), atlas.corpus)
    return RunQuote("Generation test", details, _generation_test_price(atlas.model_id, specs, atlas.width),
                    note="Claude writes 15 texts and one GPU call reads them; charged their usage", chip=chip)


async def run_generation_test(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.autointerp import generation_test_for
    from api.schemas.autointerp import GenerationTestRequest

    info, atlas, model, key, feature = await _feature_atlas(db, user, args)
    source = _test_source(db, user, atlas, feature, _int(args, "hypothesis_id", 0, None, "hypothesis_id"))
    is_hypothesis = isinstance(source, FeatureHypothesis)
    body = GenerationTestRequest(
        model=model, sae=_ref(key), corpus=atlas.corpus, feature=feature,
        explanation_id=None if is_hypothesis else source.id, hypothesis_id=source.id if is_hypothesis else None,
    )
    result = await generation_test_for(db, user, body)
    t = result["test"]
    texts = t.get("texts") or []

    def text_of(entry: dict) -> str:
        return _cut("".join(entry.get("tokens") or []), 160)

    out = {
        "feature": feature, "link": feature_link(key, feature, model), "tested": t.get("text"),
        "firing_rate": _round(t.get("firing_rate")), "near_miss_rate": _round(t.get("near_miss_rate")),
        "threshold": _round(t.get("threshold")), "corpus_maximum": _round(t.get("maximum")),
        "firing_texts": [{"text": text_of(e), "peak": _round(e.get("peak")), "fired": e.get("fired")} for e in texts if e.get("kind") == "firing"][:10],
        "near_misses": [{"text": text_of(e), "peak": _round(e.get("peak")), "fired": e.get("fired")} for e in texts if e.get("kind") == "near_miss"][:5],
        "already_tested": result.get("cached"),
        "note": "firing_rate: share of firing texts reaching half the feature's corpus maximum; near_miss_rate: share of near-misses staying below",
    }
    return ToolOutcome(out, chip=f"Generation test · {feature}", result={"page": None, "labels": key, "data": None})


# Autointerp jobs and atlases

async def _job_request(db: Session, user: User, args: dict):
    from api.schemas.autointerp import JobRequest, JobSelection
    from core.autointerp.budget import JOB_MODELS, MAX_JOB_FEATURES

    model, key = (args.get("model") or "").strip(), (args.get("sae") or "").strip()
    features = _int(args, "features", 1, MAX_JOB_FEATURES, "features")
    info, atlas = await _atlas(db, user, model, key)
    if atlas is None:
        raise HTTPException(status_code=404, detail="This SAE has no atlas on this model yet (build_atlas builds one)")
    return info, atlas, JobRequest(model=model, sae=_ref(key), corpus=atlas.corpus, selection=JobSelection(kind="top", n=features),
                                   explainer=_explainer(args, JOB_MODELS))


async def quote_start_autointerp_job(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    from api.autointerp import estimate_job_for
    from services import autointerp

    if not autointerp.available():
        raise HTTPException(status_code=503, detail="Autointerp isn't configured on this server")
    info_sae, atlas, body = await _job_request(db, user, args)
    plan = await estimate_job_for(db, user, body)
    if not plan["features"] and not plan["controls"]:
        _bad("Every selected feature is already explained with these models")
    asked = body.selection.n or 0
    # Only features that fire in the atlas can be explained, so a job may hold fewer than asked for
    dead = max(0, asked - plan["features"] - plan["skipped"])
    features = f"{plan['features']} to explain, of the {asked} most frequent asked for"
    parts = ([f"{plan['skipped']} already explained"] if plan["skipped"] else []) + ([f"{dead} never fire in the atlas"] if dead else [])
    controls = f"{plan['controls']} random directions" if plan["controls"] else "none new (this atlas's controls are already scored)"
    info = {"features_to_explain": plan["features"], "asked": asked, "already_explained": plan["skipped"], "never_fire": dead,
            "per_feature_usd": round(plan["estimated_cost"] / plan["features"], 4) if plan["features"] else None}
    from services.assistant_tools import _available

    balance = _available(db, user)
    if plan["hold"] > balance and asked > 1:
        # The largest job whose hold the balance covers (the hold grows with the features asked for)
        low, high, fits = 1, asked - 1, None
        while low <= high:
            n = (low + high) // 2
            smaller = await estimate_job_for(db, user, body.model_copy(update={"selection": body.selection.model_copy(update={"n": n})}))
            if smaller["hold"] <= balance and (smaller["features"] or smaller["controls"]):
                fits, low = (n, smaller), n + 1
            else:
                high = n - 1
        info["largest_job_the_balance_covers"] = (
            {"features": fits[0], "features_to_explain": fits[1]["features"], "estimate_usd": fits[1]["estimated_cost"],
             "hold_usd": fits[1]["hold"], "balance_usd": round(balance, 2),
             "note": "the job asked for can't start on this balance; to set one up for the user, fill the form with this count"} if fits
            else {"features": 0, "balance_usd": round(balance, 2), "note": "not even a one-feature job: its controls alone hold more"}
        )
    return RunQuote(
        "Autointerp job",
        [["SAE", info_sae.name], ["Model", _model_name(body.model)], ["Corpus", atlas.corpus],
         ["Features", features + (f" ({', '.join(parts)})" if parts else "")],
         ["Controls", controls], ["Models", _models_note(body.explainer) + " · Batch API"]],
        plan["estimated_cost"], plan["hold"],
        note="Holds about its upper bound when it starts; charged its usage when it ends (most within an hour) and the rest refunded",
        chip=f"Autointerp job · {_short(info_sae.name)}",
        info=info,
    )


async def run_start_autointerp_job(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.autointerp import submit_job_for

    info, atlas, body = await _job_request(db, user, args)
    job = await submit_job_for(db, user, body)
    out = {
        "job": job.get("job_id"), "status": job.get("status"), "sae_name": info.name, "corpus": atlas.corpus,
        "features": job.get("features"), "explainer": body.explainer,
        "note": "Runs in the background (most end within an hour); nothing notifies the user when it ends. The SAE page's Autointerp "
                "view lists it, and list_jobs reads its progress when the user asks again",
    }
    return ToolOutcome(out, chip=f"Job started · {_short(info.name)}")


def _atlas_request(args: dict):
    from api.schemas.geometry import AtlasJobRequest

    model, key = (args.get("model") or "").strip(), (args.get("sae") or "").strip()
    tokens = _int(args, "tokens", 1, None, "tokens")
    if tokens not in ATLAS_TOKENS:
        _bad("tokens is 1000000, 2000000 or 5000000")
    corpus = (args.get("corpus") or "openwebtext").strip()
    if corpus not in ATLAS_CORPORA:
        _bad(f"corpus is one of: {', '.join(ATLAS_CORPORA)}")
    return AtlasJobRequest(model=model, sae=_ref(key), corpus=corpus, tokens=tokens)


async def quote_build_atlas(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    from api.geometry import estimate_atlas
    from core.geometry.atlas import CORPORA

    body = _atlas_request(args)
    info, existing = await _atlas(db, user, body.model, args.get("sae", ""))
    estimate = await estimate_atlas(body=body, current_user=user, db=db)
    if not estimate["within_limit"]:
        _bad("This atlas would run past the job's time limit; read fewer tokens")
    if not estimate["corpus_available"]:
        _bad(f"{CORPORA[body.corpus]['name']} isn't available on this server")
    details = [["SAE", info.name], ["Model", _model_name(body.model)], ["Corpus", f"{CORPORA[body.corpus]['name']}, {body.tokens:,} tokens"],
               ["Time", f"about {round(estimate['estimated_seconds'] / 60) or 1} min"]]
    if existing is not None and existing.corpus == body.corpus:
        details.append(["Replaces", f"its atlas from {str(existing.meta.get('created_at', ''))[:10]}"])
    return RunQuote("Build an atlas", details, estimate["estimated_cost"],
                    note="Charged its estimate when it starts; a failed job is refunded all but the GPU time it used",
                    chip=f"Atlas job · {_short(info.name)}")


async def run_build_atlas(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.geometry import submit_atlas_job_for

    body = _atlas_request(args)
    job = await submit_atlas_job_for(db, user, body)
    out = {
        "job": job.get("job_id"), "status": job.get("status"), "sae_name": job.get("sae_name"), "tokens": job.get("tokens"),
        "minutes": round((job.get("estimated_seconds") or 0) / 60, 1),
        "corpus": body.corpus,
        "note": "Runs in the background and can't be cancelled; nothing notifies the user when it ends. The Geometry Lab's atlas "
                "view shows it when done, and list_jobs reads its progress when the user asks again",
    }
    return ToolOutcome(out, chip=f"Atlas job started · {_short(job.get('sae_name') or '')}", result={
        "page": "geometry", "data": {"model": body.model, "sae": args.get("sae", "").strip(), "corpus": body.corpus, "tokens": body.tokens},
    })


# Saved inputs: a run tool's dataset, task, sample or concept that isn't a built-in's ID is the
# name of one the user saved (services/runs/inputs.py). The spec names it by its ID, and the
# route's own resolver puts its content in before anything reads the spec (_own_*).

def _saved_input(db: Optional[Session], user: Optional[User], kind: str, name: str) -> int:
    """The ID of the user's saved input of this kind and name. 404 names what they have saved."""
    from services.runs import inputs as run_inputs

    noun = run_inputs.INPUT_KINDS[kind].noun
    found = run_inputs.find_by_name(db, user.id, kind, name) if db is not None and user is not None else None
    if found is None:
        have = run_inputs.names(db, user.id, kind)[:12] if db is not None and user is not None else []
        raise HTTPException(
            status_code=404,
            detail=f"No built-in or saved {noun} is named {name!r} (the guide lists the built-in ones; "
                   + (f"saved: {', '.join(have)})" if have else f"the user has saved no {noun})"),
        )
    return found["id"]


# Probe Lab

def _dataset_spec(args: dict, required: bool = True, use_ood: bool = True, db: Optional[Session] = None, user: Optional[User] = None):
    """
    A run's dataset: a built-in one or one the user saved (args["dataset"]: an ID, or a saved
    dataset's name), or the user's rows, checked as the Probe Lab checks them; None if none and
    not required.
    """
    from api.schemas.probes import ProbeDatasetSpec
    from core.probes.datasets import builtin_datasets

    dataset = (args.get("dataset") or "").strip()
    rows = args.get("rows") or []
    if dataset and rows:
        _bad("Give a built-in or saved dataset, or rows, not both")
    if dataset:
        if dataset not in builtin_datasets():
            return ProbeDatasetSpec(saved=_saved_input(db, user, "dataset", dataset))
        return ProbeDatasetSpec(builtin_id=dataset, use_builtin_ood=use_ood)
    if not rows:
        if required:
            _bad("Give a built-in dataset ID, or rows of your own")
        return None
    checked, problem = check_rows(rows)
    if problem:
        _bad(problem)
    names = None
    if args.get("label_names"):
        names, problem = check_labels(args["label_names"])
        if problem:
            _bad(problem)
    name = " ".join(str(args.get("dataset_name") or "").split())[:255] or "Your rows"
    return ProbeDatasetSpec(rows=checked, name=name, label_names=names)


async def _own_dataset(db: Session, user: User, body):
    """A probe request with a saved dataset put in as its rows (the route's own resolver), so what follows reads rows."""
    from api.probes import own_dataset

    body.dataset = await own_dataset(db, user.id, body.dataset)
    return body


def _dataset_size(spec) -> tuple[int, int, str]:
    """(examples, characters, name) of a run's dataset, any OOD set included."""
    from core.probes.datasets import builtin_datasets, dataset_summary

    if spec.builtin_id:
        summary = dataset_summary(builtin_datasets()[spec.builtin_id])
        ood = (summary.get("ood") or {}) if spec.use_builtin_ood else {}
        return summary["num_rows"] + (ood.get("num_rows") or 0), summary["total_chars"] + (ood.get("total_chars") or 0), summary["name"]
    return len(spec.rows), sum(len(r.text) for r in spec.rows), spec.name or "Your rows"


def _rows_data(spec) -> Optional[dict]:
    """The user's rows as the Probe Lab's upload shows them (None for a built-in dataset)."""
    if spec.builtin_id:
        return None
    return {"filename": spec.name, "rows": [r.model_dump() for r in spec.rows], "label_names": spec.label_names or ["0", "1"], "warnings": []}


def _probe_request(db: Session, user: User, args: dict):
    from api.schemas.probes import TrainProbesRequest

    model = _check_model(db, user, args.get("model", ""))
    dataset = _dataset_spec(args, db=db, user=user)
    fraction = round(_float(args, "test_fraction", 0.1, 0.4, "test_fraction"), 2)
    if fraction not in TEST_FRACTIONS:
        _bad("test_fraction is 0.1, 0.2, 0.3 or 0.4")
    return TrainProbesRequest(
        model=model, dataset=dataset, chat_template=bool(args.get("chat_template")),
        read_span="text", test_fraction=fraction, seed=_int(args, "seed", 0, 2**31 - 1, "seed"),
    )


async def quote_train_probe(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    from api.probes import estimate_run
    from api.schemas.probes import EstimateProbesRequest

    body = await _own_dataset(db, user, _probe_request(db, user, args))
    examples, chars, name = _dataset_size(body.dataset)
    estimate = await estimate_run(
        body=EstimateProbesRequest(model=body.model, num_examples=examples, total_chars=chars, chat_template=body.chat_template),
        current_user=user, db=db,
    )
    if not estimate["within_limit"]:
        _bad("This run would take longer than the model's time limit")
    return RunQuote(
        "Train probes",
        [["Model", _model_name(body.model)], ["Dataset", f"{name} ({examples} examples)"],
         ["Split", f"{round(body.test_fraction * 100)}% held out, seed {body.seed}"], ["Chat template", "yes" if body.chat_template else "no"]],
        estimate["estimated_cost"], note="Charged by its size when it ends (token counts are estimated until then)",
        chip=f"Probes · {name}",
    )


def auroc_pm(auroc: Optional[float], positives: Optional[int], negatives: Optional[int]) -> Optional[float]:
    """
    About two standard errors of an AUROC measured on a test split of this many examples of each
    label (Hanley & McNeil 1982): what "the same within noise" means for it. None without both.
    """
    if auroc is None or not positives or not negatives:
        return None
    a = min(max(float(auroc), 0.0), 1.0)
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    variance = (a * (1 - a) + (positives - 1) * (q1 - a * a) + (negatives - 1) * (q2 - a * a)) / (positives * negatives)
    return round(2 * math.sqrt(max(variance, 0.0)), 3)


def _test_labels(run: dict) -> tuple[Optional[int], Optional[int]]:
    """(label 1, label 0) examples in a sweep's test split."""
    dataset = run.get("dataset") or {}
    labels = [e.get("label") for e in (run.get("test_examples") or []) if isinstance(e, dict)]
    n_test = dataset.get("n_test")
    if labels and (not n_test or len(labels) == n_test):
        return sum(1 for label in labels if label == 1), sum(1 for label in labels if label == 0)
    majority = (run.get("majority") or {}).get("test_acc")
    if n_test and majority:
        larger = round(n_test * majority)
        return larger, n_test - larger
    return (n_test // 2, n_test - n_test // 2) if n_test else (None, None)


def _sweep_summary(run: dict) -> dict:
    """A layer sweep for Claude: each probe type at its best position with its baselines, and every position's AUROC."""
    def at(values, i):
        return _round(values[i]) if values and i is not None and i < len(values) and values[i] is not None else None

    positives, negatives = _test_labels(run)
    best, curves = [], {}
    for pooling, entry in (run.get("poolings") or {}).items():
        for method, data in (entry.get("methods") or {}).items():
            metrics = data.get("metrics") or {}
            auroc = metrics.get("test_auroc") or []
            control = metrics.get("control_test_auroc") or []
            position = max(range(1, len(auroc)), key=lambda i: auroc[i] if auroc[i] is not None else -1, default=None)
            if position is None:
                continue
            pm = auroc_pm(auroc[position], positives, negatives)
            top = auroc[position] or 0.0
            tied = _ranges([i for i in range(1, len(auroc)) if auroc[i] is not None and top - auroc[i] <= (pm or 0.0)])
            margin = at(auroc, position) - at(control, position) if at(auroc, position) is not None and at(control, position) is not None else None
            best.append({
                "pooling": pooling, "method": method, "best_position": position, "reads": _layer_text(position),
                "test_auroc": at(auroc, position), "test_auroc_pm": pm, "control_auroc": at(control, position),
                "auroc_over_control": _round(margin), "embeddings_auroc": at(auroc, 0),
                "test_acc": at(metrics.get("test_acc"), position), "selectivity": at(metrics.get("selectivity"), position),
                "ood_auroc": at(metrics.get("ood_auroc"), position), "positions_within_pm_of_best": tied,
                "_curves": (auroc, control),
            })
            curves[f"{pooling}/{method}"] = {
                "test_auroc": [at(auroc, i) for i in range(len(auroc))],
                "control_auroc": [at(control, i) for i in range(len(auroc))],
            }
    best.sort(key=lambda b: -(b["auroc_over_control"] if b["auroc_over_control"] is not None else -1))
    dataset = run.get("dataset") or {}
    n_test = dataset.get("n_test")
    chance_pm = auroc_pm(0.5, positives, negatives) or 0.0
    for b in best:
        # Within the chance band of 0.5, or no further from its control than that
        b["at_chance"] = b["test_auroc"] is not None and (
            b["test_auroc"] - 0.5 <= chance_pm or (b["auroc_over_control"] is not None and b["auroc_over_control"] <= chance_pm)
        )
        auroc, control = b.pop("_curves")
        scored = [i for i in range(1, len(auroc)) if auroc[i] is not None]
        b["readable_at_positions"] = _ranges([
            i for i in scored if auroc[i] - 0.5 > chance_pm and (i >= len(control) or control[i] is None or auroc[i] - control[i] > chance_pm)
        ])
        low = min(scored, key=lambda i: auroc[i], default=None)
        b["lowest"] = {"position": low, "test_auroc": _round(auroc[low])} if low is not None else None
    readable = [b for b in best if not b["at_chance"]]
    # The probe to keep, by the Probe Lab's own rule: furthest over its control, from a pooling the
    # embeddings don't already solve; difference in means, the direction steering and ablation want
    clean = [b for b in readable if b["embeddings_auroc"] is not None and b["embeddings_auroc"] - 0.5 <= max(chance_pm, 0.1)]
    pool = [b for b in clean if b["method"] == "diff_means"] or [b for b in readable if b["method"] == "diff_means"] or clean or readable
    keep = pool[0] if pool else None
    if keep is None:
        finding = (f"At chance: no probe's test AUROC is more than ±{chance_pm} from 0.5 and from its control task's, so this sweep "
                   "doesn't show the model separates the labels")
    else:
        top = readable[0]
        finding = (
            f"Readable: {top['pooling']}/{top['method']} at position {top['best_position']} has test AUROC {top['test_auroc']} "
            f"(±{top['test_auroc_pm']}) against a control of {top['control_auroc']}"
            + (f"; {len(best) - len(readable)} of {len(best)} probe types are at chance" if len(readable) < len(best) else "")
            + ". Readable isn't used: only steering or ablating a probe's direction against controls shows that"
        )
    out = {
        "model": run.get("model"), "layers": run.get("num_layers"), "dataset": dataset.get("name"),
        "labels": dataset.get("label_names"), "examples": {"train": dataset.get("n_train"), "test": n_test, "ood": dataset.get("n_ood")},
        "ood_set": dataset.get("ood_name"), "chat_template": run.get("chat_template"),
        "majority_test_acc": _round((run.get("majority") or {}).get("test_acc")),
        "chance": {"auroc": 0.5, "auroc_pm": auroc_pm(0.5, positives, negatives)},
        "finding": finding,
        "probe_to_keep": {
            "pooling": keep["pooling"], "method": keep["method"], "position": keep["best_position"],
            "why": f"difference in means, {keep['auroc_over_control']} over its control" if keep["method"] == "diff_means"
                   else f"{keep['auroc_over_control']} over its control",
            "embeddings_auroc": keep["embeddings_auroc"],
            "note": "furthest over its control among probes whose pooling the embeddings don't already solve (difference in means "
                    "first: the direction to steer or ablate with). A probe with a higher raw AUROC isn't better for it. This is "
                    "the probe to save when the user asks for the best one: say it's chosen by that rule, not for the highest "
                    "AUROC or margin, and call no other probe \"best\" in the same reply",
        } if keep else None,
        "best_by_probe": best,
        "by_position": curves,
        "run_id": run.get("run_id"),
        "note": "Positions are residual stream positions: 0 is the embeddings (its AUROC is what the tokens alone give), position i "
                "reads layer i-1's output; by_position lists every position from 0. best_by_probe is sorted by auroc_over_control "
                "(test minus the shuffled-label control task's AUROC); best_position is picked on the test split, so its AUROC "
                "runs a little high. test_auroc_pm is about two standard errors on this test split: AUROCs within it are a tie "
                "(positions_within_pm_of_best lists the positions that tie with the best one, itself included), and one "
                "within chance.auroc_pm of 0.5 is at chance. readable_at_positions: the positions from 1 up where that probe "
                "type's test AUROC is over 0.5 and over its control by more than chance.auroc_pm; lowest: its smallest test "
                "AUROC from position 1 up. Each probe type has its own: say which one a \"readable from\" claim or a range is "
                "about, and take a range's ends from lowest and the best position, not by eye. selectivity is test "
                "accuracy minus control accuracy. save_probe takes run_id and a position (the saved probe's layer is position - 1). "
                "Opened in the Probe Lab",
    }
    if n_test and any((b["test_auroc"] or 0) >= 0.999 for b in best):
        out["saturated"] = f"A test AUROC of 1.0 on {n_test} examples can't rank probes or layers: every position that reaches it is tied"
    return out


async def run_train_probe(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.probes import train_probes_for
    from api.schemas.probes import ProbeRunResponse

    body = await _own_dataset(db, user, _probe_request(db, user, args))
    run = ProbeRunResponse.model_validate(await train_probes_for(db, user, body)).model_dump(mode="json")
    return ToolOutcome(_sweep_summary(run), chip=f"Probes trained · {run['dataset']['name']}", result={
        "page": "probes",
        "data": {"run": run, "test_fraction": body.test_fraction, "dataset": body.dataset.builtin_id, "upload": _rows_data(body.dataset)},
    })


# Probe Lab: a saved probe against an SAE

def _compare_request(db: Session, user: User, args: dict):
    """(the saved probe, the SAE's key and name, the request, the dataset's summary) for compare_probe_sae, on the probe's own data and split."""
    from api.schemas.probes import ProbeDatasetSpec, SaeProbeRequest
    from core.probes.datasets import builtin_datasets, dataset_summary
    from models.database import Probe

    probe_id = _int(args, "probe_id", 1, None, "probe_id")
    probe = db.query(Probe).filter(Probe.id == probe_id, Probe.user_id == user.id).first()
    if probe is None:
        raise HTTPException(status_code=404, detail="No saved probe of the user's with that ID (list_probes gives them)")
    dataset = probe.dataset or {}
    builtin = dataset.get("builtin_id")
    if not builtin or builtin not in builtin_datasets():
        _bad("This probe was trained on uploaded rows: compare it from the Probe Lab's SAE view")
    key, ref, name, _ = _sae_target(db, user, args)
    summary = dataset_summary(builtin_datasets()[builtin])
    with_ood = bool(dataset.get("n_ood"))
    fraction = min(0.5, max(0.1, float(dataset.get("test_fraction") or 0.2)))
    body = SaeProbeRequest(
        probe_id=probe.id, sae=_parse_sae(key)[1], dataset=ProbeDatasetSpec(builtin_id=builtin, use_builtin_ood=with_ood),
        test_fraction=fraction, seed=int(dataset.get("seed") or 0),
    )
    return probe, key, name, body, summary, with_ood


async def quote_compare_probe_sae(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    from api.probes import _model_specs, _resolve_sae, estimate_run
    from api.schemas.probes import EstimateProbesRequest

    probe, key, name, body, summary, with_ood = _compare_request(db, user, args)
    # The route's own check: the SAE reads the probe's model at the probe's layer
    _resolve_sae(db, user.id, probe.model_id, await _model_specs(db, user.id, probe.model_id), body.sae, probe.layer)
    ood = (summary.get("ood") or {}) if with_ood else {}
    examples = summary["num_rows"] + (ood.get("num_rows") or 0)
    estimate = await estimate_run(
        body=EstimateProbesRequest(model=probe.model_id, num_examples=examples, total_chars=summary["total_chars"] + (ood.get("total_chars") or 0),
                                   chat_template=probe.chat_template, kind="sae", sae=body.sae),
        current_user=user, db=db,
    )
    if not estimate["within_limit"]:
        _bad("This comparison would take longer than the model's time limit")
    return RunQuote(
        "Compare a probe with an SAE",
        [["Probe", f"{probe.name} · layer {probe.layer}, {probe.pooling}, {probe.method}"], ["Model", _model_name(probe.model_id)], ["SAE", name],
         ["Dataset", f"{summary['name']} ({examples} examples)"], ["Split", f"{round(body.test_fraction * 100)}% held out, seed {body.seed}"]],
        estimate["estimated_cost"], note="Charged by its size when it ends", chip=f"Probe vs {_short(name)}",
    )


def _comparison_summary(r: dict, key: str, probe: dict) -> dict:
    """A probe compared with an SAE's features, for Claude (probe: _probe_facts)."""
    alignment = r.get("alignment") or {}
    contributions = alignment.get("contributions") or {}

    def feature(f: dict) -> dict:
        return {"feature": f["feature"], "link": feature_link(key, f["feature"], r.get("model")), "cos": _round(f.get("cos")),
                "contribution": _round(f.get("contribution")), "mean_pos": _round(f.get("mean_pos")), "mean_neg": _round(f.get("mean_neg"))}

    controls = alignment.get("control_max_cos") or []
    sparse = r.get("sparse")
    sparse_probes = None
    if sparse:
        metrics = sparse.get("metrics") or {}

        def at(name: str, i: int):
            values = metrics.get(name) or []
            return _round(values[i]) if i < len(values) else None

        sparse_probes = [{"k": k, "test_auroc": at("test_auroc", i), "ood_auroc": at("ood_auroc", i)} for i, k in enumerate(sparse.get("ks") or [])]
    sae = r.get("sae") or {}
    dataset = r.get("dataset") or {}
    return {
        "probe": {"id": probe["id"], "name": probe["name"], "layer": r.get("layer"), "pooling": r.get("pooling"), "method": r.get("method")},
        "sae": key, "sae_name": (sae.get("info") or {}).get("name"), "width": (sae.get("info") or {}).get("width"),
        "l0": _round(sae.get("l0"), 1), "fvu": _round(sae.get("fvu")),
        "nearest": [feature(f) for f in (alignment.get("features") or [])[:8]],
        "random_max_cos": _round(alignment.get("random_max_cos")),
        "shuffled_max_cos": _round(sum(controls) / len(controls)) if controls else None,
        "captured": [{"k": c["k"], "fraction": _round(c["fraction"])} for c in (alignment.get("captured") or [])[:8]],
        "by_contribution": [feature(f) for f in (contributions.get("features") or [])[:8]],
        "class_gap": _round(contributions.get("gap")), "reconstructed_gap": _round(contributions.get("reconstructed")),
        "sparse_probes": sparse_probes, "dense_probe": {k: _round(v) for k, v in (r.get("dense") or {}).items()},
        "examples": {"train": dataset.get("n_train"), "test": dataset.get("n_test"), "ood": dataset.get("n_ood")},
        "note": "cos: |cosine| of a feature's decoder direction with the probe's; random_max_cos and shuffled_max_cos are the nearest feature's for "
                "random and shuffled-label directions. captured: share of the direction in the span of its k nearest features. contribution: the "
                "feature's part of the probe's class gap. Sparse probes use the k features that differ most between the classes, on the dense probe's split",
    }


async def run_compare_probe_sae(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.probes import sae_probe_for
    from api.schemas.probes import SaeProbeResponse

    probe, key, name, body, _, _ = _compare_request(db, user, args)
    result = SaeProbeResponse.model_validate(await sae_probe_for(db, user, body)).model_dump(mode="json")
    summary = {**_comparison_summary(result, key, _probe_facts(probe)), "opened": "the Probe Lab's SAE view"}
    return ToolOutcome(summary, chip=f"Probe vs {_short(name)}", result={
        "page": "probes", "data": {"probe_id": probe.id, "sae": key, "response": result},
    })


# Geometry Lab

def _concept_spec(args: dict, db: Optional[Session] = None, user: Optional[User] = None):
    """A run's concept: a built-in one or one the user saved (args["concept"]: an ID, or a saved concept's name), or the user's own (args["custom"])."""
    from api.schemas.geometry import ConceptSpec, CustomConcept
    from core.geometry.concepts import builtin_concepts

    concept = (args.get("concept") or "").strip()
    custom = args.get("custom") if isinstance(args.get("custom"), dict) else {}
    values = [str(v).strip() for v in custom.get("values") or []]
    if concept:
        if values:
            _bad("Give a built-in or saved concept, or your own, not both")
        if concept not in builtin_concepts():
            return ConceptSpec(saved=_saved_input(db, user, "concept", concept))
        return ConceptSpec(builtin_id=concept)
    if not values:
        _bad("Give a built-in concept ID, or your own concept's values and templates")
    structure = custom.get("structure")
    if structure not in STRUCTURES:
        _bad(f"custom.structure is one of: {', '.join(STRUCTURES)}")
    groups = [str(g).strip() for g in custom.get("groups") or []]
    if groups and len(groups) != len(values):
        _bad(f"custom.groups has one group per value ({len(values)}), or none")
    try:
        return ConceptSpec(custom=CustomConcept(
            name=" ".join(str(custom.get("name") or "").split())[:100] or "Custom concept", structure=structure, values=values,
            templates=[str(t).strip() for t in custom.get("templates") or []],
            eval_templates=[str(t).strip() for t in custom.get("eval_templates") or []][:4],
            groups=groups or None,
        ))
    except ValueError as e:
        _bad(f"custom: {e}")


def _geometry_request(db: Session, user: User, args: dict):
    from api.geometry import _concept
    from api.schemas.geometry import GeometryRunRequest

    model = _check_model(db, user, args.get("model", ""))
    concept = _concept_spec(args, db=db, user=user)
    if concept.saved is None:
        # The route's own checks of a custom concept (values, templates, sizes), before anything is priced
        _concept(concept)
    read = args.get("read")
    if read not in GEOMETRY_READS:
        _bad(f"read is one of: {', '.join(GEOMETRY_READS)}")
    return GeometryRunRequest(model=model, concept=concept, read=read,
                              chat_template=bool(args.get("chat_template")), seed=_int(args, "seed", 0, 2**31 - 1, "seed"))


async def _own_concept(db: Session, user: User, body):
    """A geometry request with a saved concept put in as the custom concept it is (the route's own resolver)."""
    from api.geometry import own_concept

    body.concept = await own_concept(db, user.id, body.concept)
    return body


def _concept_name(spec) -> str:
    from core.geometry.concepts import builtin_concepts

    return builtin_concepts()[spec.builtin_id]["name"] if spec.builtin_id else spec.custom.name


async def quote_run_geometry(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    from api.geometry import estimate_run
    from api.schemas.geometry import EstimateGeometryRequest

    body = await _own_concept(db, user, _geometry_request(db, user, args))
    estimate = await estimate_run(body=EstimateGeometryRequest(model=body.model, concept=body.concept, chat_template=body.chat_template),
                                  current_user=user, db=db)
    if not estimate["within_limit"]:
        _bad("This run would take longer than the model's time limit")
    name = _concept_name(body.concept)
    details = [["Model", _model_name(body.model)], ["Concept", f"{name} ({estimate['num_examples']} examples)"]]
    if body.concept.custom:
        c = body.concept.custom
        details.append(["Values", _cut(", ".join(c.values), 160) + f" ({c.structure})"])
        details.append(["Templates", f"{len(c.templates)}, e.g. {_cut(c.templates[0], 100)}" if c.templates else "none"])
    details += [["Read at", body.read], ["Chat template", "yes" if body.chat_template else "no"], ["Seed", str(body.seed)]]
    return RunQuote("Concept geometry", details, estimate["estimated_cost"], note="Charged by its size when it ends", chip=f"Geometry · {name}")


def _ranges(positions: list[int]) -> str:
    """Positions as text, runs joined: [3, 4, 5, 9] -> "3–5, 9"."""
    out, start = [], None
    for i, p in enumerate(positions):
        if start is None:
            start = p
        if i + 1 == len(positions) or positions[i + 1] != p + 1:
            out.append(str(start) if start == p else f"{start}–{p}")
            start = None
    return ", ".join(out) or "none"


def _geometry_summary(run: dict) -> dict:
    """A geometry run for Claude: every hypothesis's fit against its shuffled baseline, at its best position and at every position."""
    shapes = run.get("shapes") or {}
    tested = shapes.get("dims") or []
    dims = 3 if 3 in tested else (tested[-1] if tested else None)
    d = tested.index(dims) if dims in tested else 0
    layers = run.get("num_layers") or 0

    def row(values) -> list:
        return values[d] if values and d < len(values) and values[d] else []

    def at(values, i, digits: int = 3):
        return _round(values[i], digits) if values and i is not None and i < len(values) and values[i] is not None else None

    hypotheses = []
    for h in shapes.get("hypotheses") or []:
        r2, shuffled, spread = row(h.get("r2")), row(h.get("shuffled_max")), row(h.get("r2_fold_sd"))
        margins = [(p, r2[p] - shuffled[p]) for p in range(1, min(len(r2), len(shuffled), layers + 1)) if r2[p] is not None and shuffled[p] is not None]
        if not margins:
            continue
        best, margin = max(margins, key=lambda m: m[1])
        fits_at = _ranges([p for p, m in margins if m > 0])
        embeddings_fit = (r2[0] is not None and shuffled[0] is not None and r2[0] > shuffled[0] and r2[0] >= 0.9 * r2[best]) if r2 else False
        sd = spread[best] if spread and best < len(spread) and spread[best] is not None else None
        if margin <= 0:
            verdict = "doesn't beat its shuffled baseline at any position"
        else:
            verdict = (
                f"fits at position {best}: held-out R² {_round(r2[best])} against a shuffled max of {_round(shuffled[best])}"
                + (f", a margin of {margin / sd:.0f} fold standard deviations" if sd and sd > 0 and margin / sd < 1000 else "")
                + f"; beats its shuffles at positions {fits_at}"
                + (f"; the embeddings (position 0) already fit as well (R² {_round(r2[0])}), so the layout largely comes with the tokens" if embeddings_fit else "")
            )
        hypotheses.append({
            "hypothesis": h.get("label"), "best_position": best, "reads": _layer_text(best),
            "held_out_r2": at(r2, best), "r2_fold_sd": at(spread, best), "shuffled_max_r2": at(shuffled, best), "margin": _round(margin),
            "beats_shuffles": margin > 0, "verdict": verdict,
            "at_embeddings": {"held_out_r2": at(r2, 0), "shuffled_max_r2": at(shuffled, 0)},
            "by_position": {"held_out_r2": [at(r2, p) for p in range(min(len(r2), layers + 1))],
                            "shuffled_max_r2": [at(shuffled, p) for p in range(min(len(shuffled), layers + 1))]},
        })
    hypotheses.sort(key=lambda h: -(h["margin"] or 0))
    fitting = [h for h in hypotheses if h["beats_shuffles"]]
    if not hypotheses:
        finding = None
    elif not fitting:
        finding = "No layout is supported: no hypothesis beats its shuffled baseline at any position"
    elif len(fitting) == 1:
        finding = f"{fitting[0]['hypothesis']} is the only layout that beats its shuffles (margin {fitting[0]['margin']} at position {fitting[0]['best_position']})"
    else:
        first, second = fitting[0], fitting[1]
        spread_of = max(first["r2_fold_sd"] or 0.0, second["r2_fold_sd"] or 0.0, 0.01)
        if first["margin"] - second["margin"] <= 2 * spread_of:
            finding = (f"{first['hypothesis']} and {second['hypothesis']} both fit, with margins too close to rank "
                       f"({first['margin']} and {second['margin']}, fold SD up to {_round(spread_of)})")
        else:
            finding = (f"{first['hypothesis']} fits best (margin {first['margin']} over its shuffles at position {first['best_position']}); "
                       + ", ".join(f"{h['hypothesis']} also beats its shuffles (margin {h['margin']})" for h in fitting[1:]))
    position = hypotheses[0]["best_position"] if hypotheses else None
    if position is None:
        # No shape test applies (a categorical concept without groups): the position whose variance is most between values
        between = run.get("between_fraction") or []
        scored = [(p, v) for p, v in enumerate(between) if p >= 1 and v is not None]
        position = max(scored, key=lambda pv: pv[1])[0] if scored else None

    concept = run.get("concept") or {}
    out = {
        "model": run.get("model"), "concept": concept.get("name"), "structure": concept.get("structure"),
        "values": len(concept.get("values") or []), "read": run.get("read"), "chat_template": run.get("chat_template"),
        "layers": layers, "subspace_dims": dims, "template_folds": shapes.get("folds"), "shuffles": shapes.get("shuffles"),
        "finding": finding,
        "hypotheses": hypotheses,
        "class_means_at": {
            "position": position,
            "of": f"{hypotheses[0]['hypothesis']}'s best position" if hypotheses else "the position whose variance is most between values",
            "participation_ratio": at(run.get("participation_ratio"), position, 2),
            "components_90": (run.get("components_90") or [None] * (layers + 1))[position] if position is not None else None,
            "between_fraction": at(run.get("between_fraction"), position, 2),
            "neighbor_share": at(run.get("neighbors"), position, 2), "neighbor_chance": _round(run.get("neighbor_chance"), 3),
        },
        "run_id": run.get("run_id"),
        "note": "Positions are residual stream positions (0 the embeddings, i layer i-1's output); by_position lists every position "
                "from 0. Each hypothesis's ideal layout is fit to the class means on their top subspace_dims principal components "
                "and scored on held-out templates (held_out_r2; r2_fold_sd is its standard deviation over the template folds). It "
                "fits only where held_out_r2 beats shuffled_max_r2, the best of the same fit with the values' order shuffled. "
                "best_position is where that margin is largest (positions 1 up), not where R² is; hypotheses are sorted by margin. "
                "at_embeddings is the same fit at position 0: a layout that fits there as well comes with the tokens, and the model "
                "didn't build it. Two hypotheses can both beat their shuffles (an arc of a circle is nearly a line): compare margins, "
                "and say both fit when the margins are within an r2_fold_sd or two. class_means_at: participation_ratio is the "
                "effective number of dimensions the class means span, components_90 the components holding 90% of their variance, "
                "between_fraction the share of the examples' variance that is between values (the rest is between templates), "
                "neighbor_share the share of values whose nearest class mean is an adjacent value (neighbor_chance by chance). "
                "compare_geometry, steer_geometry and geometry_sae take its run_id. Opened in the Geometry Lab",
    }
    if not shapes.get("hypotheses"):
        out["shape_tests"] = "none apply: a categorical concept without groups has no layout to test"
    return out


async def run_run_geometry(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.geometry import run_geometry_for
    from api.schemas.geometry import GeometryRunResponse

    body = await _own_concept(db, user, _geometry_request(db, user, args))
    run = GeometryRunResponse.model_validate(await run_geometry_for(db, user, body)).model_dump(mode="json")
    return ToolOutcome(_geometry_summary(run), chip=f"Geometry · {run['concept']['name']}", result={"page": "geometry", "data": {"run": run}})


# Attribution's continuation view (generating with patches applied)

async def _patching_request(db: Session, user: User, args: dict):
    from api.patching import _check_patches
    from api.schemas.patching import PatchSpec, RunPatchingRequest

    model = _check_model(db, user, args.get("model", ""))
    patches, problem = check_patches(args.get("patches"))
    if problem:
        _bad(problem)
    source = _text(args, "source_prompt", "source prompt", required=False)
    if any(p["intervention_type"] == "patch" for p in patches) and not source.strip():
        _bad("A patch intervention copies the source prompt's activations: give a source prompt, or use an ablation")
    specs = [PatchSpec(**p) for p in patches]
    await _check_patches(db, user.id, model, specs)
    return RunPatchingRequest(
        source_prompt=source if source.strip() else None, target_prompt=_text(args, "target_prompt", "target prompt"),
        model=model, patches=specs, max_tokens=_int(args, "max_tokens", 1, MAX_PATCHING_TOKENS, "max_tokens"),
        temperature=_float(args, "temperature", 0, 2, "temperature"),
    )


def _changed_spans(result: dict, limit: int = 6) -> list[dict]:
    """
    Where a patched continuation differs from the baseline, as stretches of text: a token of a
    multi-byte character decodes to nothing on its own, so differing tokens are joined to their
    neighbours and each stretch is read from the tokens' decoded pieces together.
    """
    base, patched = result.get("baseline_decoded") or [], result.get("patched_decoded") or []
    base_ids, patched_ids = result.get("baseline_tokens") or [], result.get("patched_tokens") or []
    length = max(len(base_ids), len(patched_ids))
    differs = [i for i in range(length) if i >= len(base_ids) or i >= len(patched_ids) or base_ids[i] != patched_ids[i]]
    spans: list[list[int]] = []
    for i in differs:
        if spans and i - spans[-1][1] <= 1:
            spans[-1][1] = i
        else:
            spans.append([i, i])

    def text(pieces: list, start: int, end: int) -> str:
        return "".join(str(piece) for piece in pieces[start:end + 1])

    out = []
    for start, end in spans[:limit]:
        out.append({"positions": [start, end], "baseline": _cut(text(base, start, end), 120), "patched": _cut(text(patched, start, end), 120)})
    if len(spans) > limit:
        out.append({"more": f"{len(spans) - limit} more stretches differ"})
    return out


def _patch_text(p) -> str:
    where = f"L{p.layer} {p.patch_type}"
    if p.heads:
        where += f" heads {','.join(map(str, p.heads))}"
    if p.positions:
        where += f" positions {','.join(map(str, p.positions))}"
    blend = "" if p.blend_factor == 1 else f" ×{p.blend_factor:g}"
    return f"{where}: {p.intervention_type.replace('_', ' ')}{blend}"


async def quote_run_patching(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    from services.credit_service import estimate_patching_cost

    body = await _patching_request(db, user, args)
    estimate = estimate_patching_cost(
        source_prompt_length=len(body.source_prompt or ""), target_prompt_length=len(body.target_prompt),
        max_tokens=body.max_tokens, model_id=body.model, num_patches=len(body.patches),
    )
    details = [["Model", _model_name(body.model)]]
    if body.source_prompt:
        details.append(["Source", _cut(body.source_prompt)])
    details += [["Target", _cut(body.target_prompt)], ["Patches", "; ".join(_patch_text(p) for p in body.patches[:6]) + (" …" if len(body.patches) > 6 else "")],
                ["Tokens", f"{body.max_tokens}, temperature {body.temperature:g}"]]
    return RunQuote("Patched continuation", details, estimate, note="Charged on the tokens it generates", chip=f"Patching · {_model_name(body.model)}")


def _continuation_summary(result: dict, model: Optional[str]) -> dict:
    """A patched continuation for Claude: both texts and where they differ."""
    effect = result.get("effect_summary") or {}
    return {
        "model": model, "baseline_output": _cut(result.get("baseline_output"), 800), "patched_output": _cut(result.get("patched_output"), 800),
        "first_divergence_position": effect.get("first_divergence_position"), "token_changes": effect.get("token_changes"),
        "baseline_length": effect.get("baseline_length"), "patched_length": effect.get("patched_length"),
        "changed": _changed_spans(result),
        "note": "Outputs are generated continuations of the target prompt (baseline: unpatched). changed: the first stretches of "
                "tokens that differ, by token position in the whole sequence. One prompt and no metric: a changed text shows the "
                "intervention matters here, not which components carry a behaviour (run_attribution measures that). A residual "
                "patch at every position replaces the target's whole state at that layer with the source's, so the text is "
                "expected to follow the source: patch single positions to localize. Opened in the Attribution page's continuation view",
    }


async def run_run_patching(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.patching import run_patching_experiment

    body = await _patching_request(db, user, args)
    result = (await run_patching_experiment(request=body, current_user=user, db=db)).model_dump(mode="json")
    return ToolOutcome(_continuation_summary(result, body.model), chip=f"Patched · {_model_name(body.model)}", result={
        "page": "attribution", "data": {"request": body.model_dump(mode="json"), "result": result},
    })


# Probe Lab: saving a sweep's probe, and what saved probes do

async def stored_run(db: Session, user: User, run_id: str, kind: str, what: str, again: str):
    """
    One of the user's stored runs of a kind, by its run_id (services/runs/store.py: read from the
    user's account, no GPU and no charge). Raises HTTPException 404 with what to do instead when
    there is none, or it has expired.
    """
    from services.custom_models import custom_model_versions
    from services.runs import store

    try:
        kept = await store.load(db, user.id, (run_id or "").strip(), kind=kind)
        if store.model_changed(kept.info.get("models"), custom_model_versions(db, user.id)):
            raise HTTPException(status_code=409, detail=f"That {what} was made on a custom model that has since been retrained, replaced or "
                                                        f"deleted, so nothing more can be run from it: {again}")
        return kept
    except store.RunGone as e:
        gone = "has expired (runs are kept 30 days unless saved)" if e.code == "expired" else "can't be read any more"
        raise HTTPException(status_code=404, detail=f"That {what} {gone}: {again}")
    except store.RunNotFound:
        raise HTTPException(status_code=404, detail=f"No stored {what} with that run_id among the user's runs: {again}")


async def _kept_sweep(db: Session, user: User, run_id: str) -> tuple[dict, dict]:
    """(a stored sweep, {"test_fraction"} of its request)."""
    kept = await stored_run(db, user, run_id, "sweep", "sweep",
                            "train_probe trains one again, or the Probe Lab's Save button saves from the page")
    return kept.doc, {"test_fraction": (kept.inputs or {}).get("test_fraction", 0.2)}


def _plain(value):
    """A run's value as JSON data (the kept sweep holds the route's models)."""
    return value.model_dump(mode="json") if hasattr(value, "model_dump") else value


async def _save_request(db: Session, user: User, args: dict):
    """The save request for a stored sweep's probe, built as the Probe Lab's Save button builds it (probeUtils.saveRequest)."""
    import numpy as np

    from api.schemas.probes import SaveProbeRequest
    from core.tensor_codec import to_float32

    run, extra = await _kept_sweep(db, user, (args.get("run_id") or "").strip())
    position = _int(args, "layer", 1, run["num_layers"], "layer")
    pooling, method = args.get("pooling"), args.get("method")
    if pooling not in POOLINGS or method not in METHODS:
        _bad(f"pooling is one of {', '.join(POOLINGS)}; method one of {', '.join(METHODS)}")
    entry = run["poolings"][pooling]
    result = entry["methods"][method]
    weights = to_float32(result["weights"])[position].astype(np.float64)
    mean_diff = to_float32(entry["methods"]["diff_means"]["weights"])[position].astype(np.float64)
    norm = float(np.linalg.norm(weights))
    class_gap = float(weights @ mean_diff / norm) if norm > 0 else None
    metrics = result.get("metrics") or {}

    def at(name: str):
        values = metrics.get(name) or []
        return values[position] if position < len(values) else None

    dataset = _plain(run["dataset"])
    short = {"logreg": "LR", "diff_means": "DiM"}[method]
    name = " ".join(str(args.get("name") or "").split())[:255] or f"{dataset['name']} · position {position} (L{position - 1}) {pooling} {short}"
    l2 = result.get("l2")
    # Each label's mean score on the test split, so a later score can be read against them
    label_means = None
    labels = [(_plain(e) or {}).get("label") for e in run.get("test_examples") or []]
    try:
        scores = to_float32(result["test_scores"])[position]
        if len(labels) == len(scores) and 0 in labels and 1 in labels:
            label_means = [float(np.mean([v for v, label in zip(scores, labels) if label == side])) for side in (0, 1)]
    except (KeyError, TypeError, ValueError, IndexError):
        label_means = None
    return SaveProbeRequest(
        source_run_id=run.get("run_id"),
        name=name, model=run["model"], layer=position - 1, pooling=pooling, method=method,
        weights=weights.tolist(), bias=float(result["biases"][position] or 0.0),
        chat_template=run["chat_template"], read_span=run["read_span"],
        normalization={"score_mean": at("score_mean"), "score_std": at("score_std"),
                       "act_norm": (entry.get("act_norms") or [None] * (position + 1))[position], "class_gap": class_gap,
                       "label_means": label_means},
        metrics={
            **{key: at(key) for key in ("test_auroc", "test_acc", "train_acc", "ood_auroc", "ood_acc", "control_test_auroc",
                                        "control_test_acc", "control_train_acc", "selectivity")},
            "embedding_test_auroc": (metrics.get("test_auroc") or [None])[0],
            "majority_test_acc": (_plain(run.get("majority")) or {}).get("test_acc"),
            "sweep_position": position,
            "l2": l2[position] if l2 and position < len(l2) else None,
            "sweep": {"test_auroc": metrics.get("test_auroc") or [], "control_test_auroc": metrics.get("control_test_auroc") or [],
                      "ood_auroc": metrics.get("ood_auroc")},
        },
        dataset={**dataset, "seed": run["seed"], "test_fraction": extra.get("test_fraction", 0.2)},
    )


async def quote_save_probe(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    body = await _save_request(db, user, args)
    auroc, control = body.metrics.get("test_auroc"), body.metrics.get("control_test_auroc")
    return RunQuote(
        "Save a probe",
        [["Name", body.name], ["Model", _model_name(body.model)],
         ["Probe", f"sweep position {body.layer + 1} (layer {body.layer}'s output), {body.pooling} pooling, {body.method}"],
         ["Test AUROC", f"{auroc:.3f} (control task {control:.3f})" if auroc is not None and control is not None else "–"]],
        0.0, note="Free; adds it to your saved probes", chip=f"Save probe · {_short(body.name)}",
    )


async def run_save_probe(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.probes import save_probe

    body = await _save_request(db, user, args)
    saved = (await save_probe(body=body, current_user=user, db=db)).model_dump(mode="json")
    kept, _ = await _kept_sweep(db, user, (args.get("run_id") or "").strip())
    positives, negatives = _test_labels({"dataset": _plain(kept["dataset"]), "majority": _plain(kept.get("majority")),
                                          "test_examples": [_plain(e) for e in kept.get("test_examples") or []]})
    out = {
        "probe_id": saved["id"], "name": saved["name"], "model": saved["model_id"],
        "sweep_position": saved["layer"] + 1, "layer": saved["layer"],
        "pooling": saved["pooling"], "method": saved["method"],
        "test_auroc": _round(body.metrics.get("test_auroc")), "test_auroc_pm": auroc_pm(body.metrics.get("test_auroc"), positives, negatives),
        "control_auroc": _round(body.metrics.get("control_test_auroc")),
        "embeddings_auroc": _round(body.metrics.get("embedding_test_auroc")), "test_acc": _round(body.metrics.get("test_acc")),
        "selectivity": _round(body.metrics.get("selectivity")), "ood_auroc": _round(body.metrics.get("ood_auroc")),
        "note": "layer is the decoder layer whose output it reads: the sweep position minus 1. score_probe, steer_probe, ablate_probe and "
                "compare_probe_sae take its probe_id; the Generate page can score generations with it. Saved to the Probe Lab's saved probes",
    }
    return ToolOutcome(out, chip=f"Saved probe · {_short(saved['name'])}", result={"page": "probes", "data": {"probe": saved}})


def _saved(db: Session, user: User, args: dict):
    from models.database import Probe

    probe_id = _int(args, "probe_id", 1, None, "probe_id")
    probe = db.query(Probe).filter(Probe.id == probe_id, Probe.user_id == user.id).first()
    if probe is None:
        raise HTTPException(status_code=404, detail="No saved probe of the user's with that ID (list_probes gives them)")
    return probe


def _labels_of(probe) -> list[str]:
    names = (probe.dataset or {}).get("label_names")
    return [str(n) for n in names] if isinstance(names, list) and len(names) == 2 else ["label 0", "label 1"]


def _probe_facts(probe) -> dict:
    """A saved probe as the summaries of what it ran name it."""
    normalization = probe.normalization or {}
    return {"id": probe.id, "name": probe.name, "layer": probe.layer, "pooling": probe.pooling, "method": probe.method,
            "labels": _labels_of(probe), "score_std": normalization.get("score_std"), "label_means": normalization.get("label_means")}


def _probe_detail(probe) -> str:
    return f"{probe.name} · layer {probe.layer}, {probe.pooling}, {probe.method}"


def _score_texts(args: dict) -> list[str]:
    from api.schemas.probes import MAX_SCORE_TEXTS

    texts = args.get("texts")
    if not isinstance(texts, list) or not texts or not all(isinstance(t, str) and t.strip() for t in texts):
        _bad("texts is a list of 1 to 8 non-empty texts")
    if len(texts) > MAX_SCORE_TEXTS:
        _bad(f"At most {MAX_SCORE_TEXTS} texts")
    if any(len(t) > 2000 for t in texts):
        _bad("Each text is at most 2000 characters")
    return texts


async def quote_score_probe(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    from services.credit_service import min_gpu_request_charge

    probe = _saved(db, user, args)
    texts = _score_texts(args)
    return RunQuote(
        "Score texts with a probe",
        [["Probe", _probe_detail(probe)], ["Model", _model_name(probe.model_id)],
         ["Texts", f"{len(texts)}: {_cut(texts[0], 160)}" + (" …" if len(texts) > 1 else "")]],
        min_gpu_request_charge(probe.model_id), note="One GPU request", chip=f"Score · {_short(probe.name)}",
    )


def _score_summary(result: dict, probe: dict) -> dict:
    """Texts scored by a probe, for Claude (probe: _probe_facts)."""
    labels = probe["labels"]
    std = probe.get("score_std")
    means = probe.get("label_means")

    def strongest(r: dict) -> list:
        start, end = r["span"]
        # Not the text's first token: its activation is unlike any other position's, so it scores far from 0 whatever the text
        pooled = [(i, r["scores"][i]) for i in range(max(start, 1), min(end, len(r["scores"])))]
        top = sorted(pooled, key=lambda p: -abs(p[1]))[:6]
        return [{"token": r["tokens"][i], "position": i, "score": _round(v)} for i, v in top]

    def entry(r: dict) -> dict:
        start, end = r["span"]
        scores = r["scores"][start:min(end, len(r["scores"]))]
        out = {"text": _cut(r["text"], 300), "score": _round(r["score"]), "reads_as": labels[1 if r["score"] > 0 else 0]}
        if isinstance(means, list) and len(means) == 2 and means[1] != means[0]:
            # Where the score sits between the two labels' mean test scores (0: label 0's mean, 1: label 1's)
            between = (r["score"] - means[0]) / (means[1] - means[0])
            out["between_label_means"] = _round(between, 2)
            side = labels[1] if between > 0.5 else labels[0]
            out["reading"] = (
                f"past the {side} mean: as strong as a typical {side} text or stronger" if between >= 1 or between <= 0
                else "near the midpoint between the label means: not clearly either" if 0.35 <= between <= 0.65
                else f"on the {side} side, short of its mean"
            )
        if start == 0 and len(scores) > 1:
            out["first_token_score"] = _round(scores[0])
            if probe["pooling"] == "mean":
                out["mean_without_first_token"] = _round(sum(scores[1:]) / len(scores[1:]))
        out["strongest_tokens"] = strongest(r)
        return out

    return {
        "probe": {"id": probe["id"], "name": probe["name"], "layer": probe["layer"], "pooling": probe["pooling"], "labels": labels},
        "label_mean_scores": {labels[i]: _round(means[i]) for i in (0, 1)} if isinstance(means, list) and len(means) == 2 else None,
        "training_score_std": _round(std),
        "texts": [entry(r) for r in result["results"]],
        "note": "A pooled score above 0 reads as the second label. Read its size against label_mean_scores (each label's mean score on "
                "the probe's test split; between_label_means puts a score on that scale, 0.5 halfway) or, without them, against "
                "training_score_std. The first token of a text scores far from 0 whatever the text, and a mean-pooled score "
                "includes it: mean_without_first_token leaves it out. A last-pooled score is the last token's alone. "
                "Opened in the Probe Lab's score view (the first text)",
    }


async def run_score_probe(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.probes import score_probe_for
    from api.schemas.probes import ScoreProbeRequest, ScoreProbeResponse

    probe = _saved(db, user, args)
    texts = _score_texts(args)
    result = ScoreProbeResponse.model_validate(
        await score_probe_for(db, user, ScoreProbeRequest(probe_id=probe.id, texts=texts))
    ).model_dump(mode="json")
    facts = _probe_facts(probe)
    std = facts["score_std"]
    return ToolOutcome(_score_summary(result, facts), chip=f"Scored · {_short(probe.name)}", result={
        "page": "probes", "data": {
            "probe_id": probe.id, "texts": texts, "response": result, "labels": facts["labels"],
            "scale": 2 * std if std else None, "description": f"{probe.name} ({probe.model_id}, layer {probe.layer})",
        },
    })


def _steer_request(db: Session, user: User, args: dict):
    from api.schemas.probes import SteerProbeRequest
    from core.probes.budget import MAX_STEER_ALPHAS, MAX_STEER_CONTROLS, MAX_STEER_TOKENS

    probe = _saved(db, user, args)
    gap = (probe.normalization or {}).get("class_gap")
    if gap is None:
        _bad("This probe was saved without its class gap, which steering is measured in; save it again from a sweep")
    if gap <= 0:
        _bad("The classes' means aren't apart along this probe's direction, so it can't steer")
    alphas = args.get("alphas")
    if not isinstance(alphas, list) or not all(isinstance(a, (int, float)) and not isinstance(a, bool) for a in alphas):
        _bad("alphas is a list of numbers")
    alphas = list(dict.fromkeys(float(a) for a in alphas if a != 0))
    if not alphas and not args.get("ablate"):
        _bad("Give a nonzero strength, or ablate the direction")
    if len(alphas) > MAX_STEER_ALPHAS or any(abs(a) > 64 for a in alphas):
        _bad(f"At most {MAX_STEER_ALPHAS} strengths, each at most ±64")
    return probe, SteerProbeRequest(
        # Only the ablation: a zero strength, which the route leaves out
        probe_id=probe.id, prompt=_text(args, "prompt", "prompt", limit=2000), alphas=alphas or [0.0],
        ablate=bool(args.get("ablate")), generated_only=bool(args.get("generated_only")),
        max_tokens=_int(args, "max_tokens", 1, MAX_STEER_TOKENS, "max_tokens"),
        temperature=_float(args, "temperature", 0, 2, "temperature"), seed=0,
        controls=_int(args, "controls", 0, MAX_STEER_CONTROLS, "controls") if alphas else 0,
    ), bool(alphas)


async def quote_steer_probe(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    from api.probes import estimate_steering
    from api.schemas.probes import EstimateSteeringRequest

    probe, body, steered = _steer_request(db, user, args)
    estimate = await estimate_steering(
        body=EstimateSteeringRequest(model=probe.model_id, prompt_chars=len(body.prompt), num_alphas=len(body.alphas) if steered else 0,
                                     ablate=body.ablate, max_tokens=body.max_tokens, controls=body.controls),
        current_user=user, db=db,
    )
    strengths = ", ".join(f"{a:+g}" for a in body.alphas) if steered else "none"
    return RunQuote(
        "Steer with a probe",
        [["Probe", _probe_detail(probe)], ["Model", _model_name(probe.model_id)], ["Prompt", _cut(body.prompt)],
         ["Strengths", strengths + (" · and ablated" if body.ablate else "")],
         ["Controls", f"{body.controls} random directions at each strength" if body.controls else "none"],
         ["Tokens", f"{body.max_tokens} each, temperature {body.temperature:g}" + (", generated tokens only" if body.generated_only else "")]],
        estimate["estimated_cost"], note=f"{estimate['generations']} generations; charged on the tokens they generate",
        chip=f"Steer · {_short(probe.name)}",
    )


def _beats_controls(own: Optional[float], shifts: list, alpha: float) -> bool:
    """Whether a steer moved the probe score the way alpha points, further that way than every control (one that swung the other way isn't ahead)."""
    return bool(shifts) and own is not None and own * alpha > 0 and all(own * alpha > m * alpha for m in shifts)


def _steer_finding(controls: list, baseline: Optional[dict], steered: dict) -> Optional[str]:
    """What a steer shows, in a sentence: at which strengths the probe's direction beat every control direction."""
    if not controls:
        return ("No control directions were run, so this shows what steering does to the text, not whether the model uses the "
                "direction" if steered else None)
    won = [c["alpha"] for c in controls if c["beats_every_control"]]
    # A text the unsteered model finds far less likely than the baseline has broken down
    base = (baseline or {}).get("perplexity")
    broken = [a for a in won if base and (steered.get(a) or {}).get("perplexity") and steered[a]["perplexity"] > 5 * base]
    said = lambda alphas: ", ".join(f"{a:+g}" for a in alphas)  # noqa: E731
    if not won:
        return "At no strength did the probe's direction move the probe score the way α points and further than every control direction: no evidence here that the model uses it"
    out = f"The probe's direction moved the probe score the way α points, further than every control direction, at α = {said(won)}"
    if len(won) < len(controls):
        out += f" (not at {said([c['alpha'] for c in controls if not c['beats_every_control']])})"
    if broken:
        out += f"; at {said(broken)} the text's perplexity is over five times the baseline's, so the score there may come from broken text"
    return out + ". One prompt, one continuation each"


def _steer_summary(result: dict, probe: dict) -> dict:
    """Generations steered along a probe's direction, next to their controls, for Claude (probe: _probe_facts)."""
    labels = probe["labels"]
    by_alpha: dict[float, list] = {}
    for c in result.get("controls") or []:
        by_alpha.setdefault(c["alpha"], []).append(c)
    baseline = next((g for g in result["generations"] if g["kind"] == "baseline"), None)
    steered = {g["alpha"]: g for g in result["generations"] if g["kind"] == "steer"}

    def moved(g: Optional[dict]) -> Optional[float]:
        if g is None or baseline is None or g.get("probe_score") is None or baseline.get("probe_score") is None:
            return None
        return g["probe_score"] - baseline["probe_score"]

    controls = []
    for alpha, entries in sorted(by_alpha.items()):
        shifts = [m for m in (moved(c) for c in entries) if m is not None]
        own = moved(steered.get(alpha))
        controls.append({
            "alpha": alpha, "probe_score_change": _round(own), "control_score_changes": [_round(m) for m in shifts],
            "control_perplexities": [_round(c["perplexity"], 2) for c in entries],
            "beats_every_control": _beats_controls(own, shifts, alpha),
        })
    return {
        "probe": {"id": probe["id"], "name": probe["name"], "layer": result["layer"], "method": result["method"], "labels": labels},
        "prompt": _cut(result.get("prompt"), 200), "unit_norm": _round(result["unit_norm"]), "prompt_tokens": result["prompt_tokens"],
        "generations": [
            {"kind": g["kind"], "alpha": g["alpha"], "text": _cut(g["text"], 400), "probe_score": _round(g["probe_score"]),
             "perplexity": _round(g["perplexity"], 2), "first_divergence": g["first_divergence"], "tokens_changed": g["tokens_changed"]}
            for g in sorted(result["generations"], key=lambda g: (g["kind"] == "ablate", g["alpha"] or 0))
        ],
        "against_controls": controls or None,
        "finding": _steer_finding(controls, baseline, steered),
        "note": "probe_score and perplexity are read by the unsteered model; the baseline (alpha 0) is the comparison. Positive alpha "
                "steers toward the second label. against_controls: at each alpha, how far the probe's direction moved the probe score "
                "from the baseline's, next to random directions of the same length (orthogonal to the probe's). The model uses the "
                "direction only where the score moves the way alpha points, further that way than every control's (changes are signed: a "
                "control that moved it the other way, however far, isn't ahead), with perplexity near the "
                "baseline's (a text that scores high because it broke down isn't steering). Without controls (controls 0) a moving "
                "score alone shows nothing. One prompt and one continuation each: a single example. Opened in the Probe Lab's steer view",
    }


async def run_steer_probe(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.probes import steer_probe_for
    from api.schemas.probes import SteerProbeResponse

    probe, body, _ = _steer_request(db, user, args)
    result = SteerProbeResponse.model_validate(await steer_probe_for(db, user, body)).model_dump(mode="json")
    return ToolOutcome(_steer_summary(result, _probe_facts(probe)), chip=f"Steered · {_short(probe.name)}", result={
        "page": "probes", "data": {"probe_id": probe.id, "request": body.model_dump(mode="json"), "response": result},
    })


def _ablate_request(db: Session, user: User, args: dict):
    from api.schemas.probes import AblateProbeRequest, ProbeDatasetSpec
    from core.probes.datasets import builtin_datasets

    probe = _saved(db, user, args)
    own = probe.dataset or {}
    spec = _dataset_spec(args, required=False, use_ood=False, db=db, user=user)
    if spec is None:
        builtin = own.get("builtin_id")
        if not builtin or builtin not in builtin_datasets():
            _bad("This probe was trained on uploaded rows: give a built-in dataset or rows to ablate on")
        spec = ProbeDatasetSpec(builtin_id=builtin, use_builtin_ood=False)
    fraction = args.get("test_fraction") or 0
    fraction = min(0.5, max(0.1, float(own.get("test_fraction") or 0.2))) if not fraction else _float(args, "test_fraction", 0.1, 0.5, "test_fraction")
    seed = _int(args, "seed", -1, 2**31 - 1, "seed")
    seed = int(own.get("seed") or 0) if seed < 0 else seed
    return probe, AblateProbeRequest(probe_id=probe.id, dataset=spec, test_fraction=fraction, seed=seed)


async def quote_ablate_probe(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    from api.probes import estimate_run
    from api.schemas.probes import EstimateProbesRequest

    probe, body = _ablate_request(db, user, args)
    await _own_dataset(db, user, body)
    examples, chars, name = _dataset_size(body.dataset)
    estimate = await estimate_run(
        body=EstimateProbesRequest(model=probe.model_id, num_examples=examples, total_chars=chars, chat_template=probe.chat_template,
                                   kind="ablate", method=probe.method),
        current_user=user, db=db,
    )
    if not estimate["within_limit"]:
        _bad("This ablation would take longer than the model's time limit")
    return RunQuote(
        "Ablate a probe's direction",
        [["Probe", _probe_detail(probe)], ["Model", _model_name(probe.model_id)], ["Dataset", f"{name} ({examples} examples)"],
         ["Split", f"{round(body.test_fraction * 100)}% held out, seed {body.seed}"]],
        estimate["estimated_cost"], note="Charged by its size when it ends", chip=f"Ablate · {_short(probe.name)}",
    )


def _ablate_summary(result: dict, probe: dict) -> dict:
    """A probe's direction ablated, next to control directions, for Claude (probe: _probe_facts)."""
    curves = result["curves"]
    reads = result["layer"] + 1

    def at(name: str, p: Optional[int]):
        values = curves.get(name) or []
        return _round(values[p]) if p is not None and p < len(values) and values[p] is not None else None

    def behaviour(b: dict) -> dict:
        out = {}
        for k, v in b.items():
            digits = 5 if k == "energy_fraction" else 4 if k == "kl" else 3
            out[k] = [_round(x, digits) for x in v] if isinstance(v, list) else _round(v, digits)
        return out

    names = ("clean", "probe_frozen", "probe_retrained", "control_frozen", "control_retrained")
    sides = {side: behaviour(b) for side, b in result["behaviour"].items()}
    probe_kl, control_range = (sides.get("probe") or {}).get("kl"), (sides.get("control") or {}).get("kl_range")
    kl_above = bool(control_range) and probe_kl is not None and probe_kl > max(control_range)
    clean_at, refit, control_refit = at("clean", reads), at("probe_retrained", reads), at("control_retrained", reads)
    refit_falls = refit is not None and control_refit is not None and control_refit - refit >= 0.05
    parts = []
    if probe_kl is not None and control_range:
        parts.append(
            f"removing the direction moves next-token predictions {'more than every' if kl_above else 'no more than the'} control "
            f"direction{'' if kl_above else 's'} (KL {probe_kl} against {min(control_range)} to {max(control_range)})"
        )
    if refit is not None and control_refit is not None:
        parts.append(
            f"probes refit on the ablated model read the label at {refit} at the probe's position, against {control_refit} after "
            f"control ablations (clean {clean_at})" + (": the label is harder to read at all" if refit_falls else ": no real loss")
        )
    verdict = ("Both tests say the model uses the direction" if kl_above and refit_falls else
               "One of the two tests says the model uses the direction" if kl_above or refit_falls else
               "Neither test shows the model uses the direction")
    return {
        "probe": {"id": probe["id"], "name": probe["name"], "layer": result["layer"], "method": result["method"], "pooling": result["pooling"]},
        "dataset": result["dataset"]["name"], "examples": {"train": result["dataset"]["n_train"], "test": result["dataset"]["n_test"]},
        "finding": f"{verdict}: " + "; ".join(parts) if parts else None,
        "behaviour": sides,
        "kl_above_every_control": kl_above,
        "refit_falls_further_than_controls": refit_falls,
        "at_probe_position": {"position": reads, **{name: at(name, reads) for name in names}},
        "test_auroc_by_position": {name: [at(name, p) for p in range(len(curves.get("clean") or []))] for name in names},
        "note": "Positions are residual stream positions (0 the embeddings; the probe reads position layer + 1). frozen: the clean "
                "model's probes read ablated activations; retrained: probes refit on them. probe_frozen falls by construction "
                "(the probe reads the direction that was removed), so it isn't evidence. What shows the model uses the direction: "
                "behaviour.probe.kl above every control direction's (kl_range; each control removes as much of the residual "
                "stream, energy_fraction), and probe_retrained falling further than control_retrained (the label can no longer "
                "be read at all). Opened in the Probe Lab's ablate view",
    }


async def run_ablate_probe(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.probes import ablate_probe_for
    from api.schemas.probes import AblateProbeResponse

    probe, body = _ablate_request(db, user, args)
    await _own_dataset(db, user, body)
    result = AblateProbeResponse.model_validate(await ablate_probe_for(db, user, body)).model_dump(mode="json")
    return ToolOutcome(_ablate_summary(result, _probe_facts(probe)), chip=f"Ablated · {_short(probe.name)}", result={
        "page": "probes", "data": {"probe_id": probe.id, "response": result},
    })


def _generalize_request(db: Session, user: User, args: dict):
    from api.schemas.probes import GeneralizeRequest, MatrixDatasetSpec
    from core.open_source.registry import instruct_sibling
    from core.probes.budget import MAX_MATRIX_DATASETS, MIN_MATRIX_DATASETS
    from core.probes.datasets import builtin_datasets

    model = _check_model(db, user, args.get("model", ""))
    items = args.get("datasets")
    if not isinstance(items, list) or not MIN_MATRIX_DATASETS <= len(items) <= MAX_MATRIX_DATASETS:
        _bad(f"datasets lists {MIN_MATRIX_DATASETS} to {MAX_MATRIX_DATASETS} datasets")
    specs = []
    for i, item in enumerate(items):
        item = item if isinstance(item, dict) else {}
        dataset = (item.get("dataset") or "").strip()
        part = item.get("part") or "main"
        if dataset:
            if dataset not in builtin_datasets():
                raise HTTPException(status_code=404, detail=f"Dataset {i + 1}: unknown built-in dataset {dataset!r}")
            if part == "ood" and not builtin_datasets()[dataset].get("ood"):
                _bad(f"{builtin_datasets()[dataset]['name']} has no OOD set")
            specs.append(MatrixDatasetSpec(builtin_id=dataset, part=part))
            continue
        rows, problem = check_rows(item.get("rows") or [])
        if problem:
            _bad(f"Dataset {i + 1}: {problem}")
        names = None
        if item.get("label_names"):
            names, problem = check_labels(item["label_names"])
            if problem:
                _bad(f"Dataset {i + 1}: {problem}")
        specs.append(MatrixDatasetSpec(rows=rows, name=" ".join(str(item.get("name") or "").split())[:255] or None, label_names=names))
    transfer = None
    if args.get("transfer"):
        transfer = instruct_sibling(model)
        if transfer is None:
            _bad(f"{model} has no base/instruct sibling to transfer to")
    pooling = args.get("pooling")
    if pooling not in POOLINGS:
        _bad(f"pooling is one of: {', '.join(POOLINGS)}")
    return GeneralizeRequest(
        model=model, transfer_model=transfer, datasets=specs, pooling=pooling, chat_template=bool(args.get("chat_template")),
        read_span="text", test_fraction=round(_float(args, "test_fraction", 0.1, 0.5, "test_fraction"), 2),
        seed=_int(args, "seed", 0, 2**31 - 1, "seed"),
    )


def _matrix_size(spec) -> tuple[int, int, str]:
    from core.probes.datasets import builtin_datasets, dataset_summary

    if spec.builtin_id:
        summary = dataset_summary(builtin_datasets()[spec.builtin_id])
        if spec.part == "ood":
            ood = summary["ood"]
            return ood["num_rows"], ood["total_chars"], f"{summary['name']} · OOD"
        return summary["num_rows"], summary["total_chars"], summary["name"]
    return len(spec.rows), sum(len(r.text) for r in spec.rows), spec.name or "Your rows"


async def quote_generalize_probes(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    from api.probes import estimate_generalization
    from api.schemas.probes import EstimateGeneralizeRequest, MatrixDatasetSize

    body = _generalize_request(db, user, args)
    sizes = [_matrix_size(d) for d in body.datasets]
    estimate = await estimate_generalization(
        body=EstimateGeneralizeRequest(model=body.model, transfer_model=body.transfer_model,
                                       datasets=[MatrixDatasetSize(num_examples=n, total_chars=c) for n, c, _ in sizes],
                                       chat_template=body.chat_template, test_fraction=body.test_fraction),
        current_user=user, db=db,
    )
    if not estimate["within_limit"]:
        _bad("This run would take longer than the model's time limit; use fewer or smaller datasets")
    models = _model_name(body.model) + (f" and {_model_name(body.transfer_model)}" if body.transfer_model else "")
    return RunQuote(
        "Generalization matrix",
        [["Models", models], ["Datasets", "; ".join(f"{name} ({n})" for n, _, name in sizes)],
         ["Probes", f"{body.pooling} pooling, both methods, every layer"],
         ["Split", f"{round(body.test_fraction * 100)}% held out, seed {body.seed}"], ["Chat template", "yes" if body.chat_template else "no"]],
        estimate["estimated_cost"], note="Charged by its size when it ends", chip=f"Generalization · {_model_name(body.model)}",
    )


def _generalize_summary(result: dict) -> dict:
    """A generalization matrix for Claude: each method's train-by-test AUROC at its best position, and how each cell reads."""
    names = [d["name"] for d in result["datasets"]]
    conditions = [f"{m} · {n}" if len(result["models"]) > 1 else n for m in result["models"] for n in names]
    # Each test set's chance band (about two standard errors of an AUROC of 0.5 on it)
    bands = [auroc_pm(0.5, d.get("n_test_positive"), d["n_test"] - d["n_test_positive"] if d.get("n_test_positive") is not None else None)
             for d in result["datasets"]]

    def matrices(method: str) -> dict:
        auroc = result["auroc"][method]
        n = len(conditions)
        positions = len(auroc[0][0]) if n and auroc[0] else 0
        # The position where in-distribution (diagonal) AUROC is best on average
        diagonal = {p: [auroc[i][i][p] for i in range(n) if auroc[i][i][p] is not None] for p in range(1, positions)}
        best = max((p for p, v in diagonal.items() if v), key=lambda p: sum(diagonal[p]) / len(diagonal[p]), default=None)
        cells = []
        for i in range(n):
            for j in range(n):
                value = auroc[i][j][best] if best is not None else None
                if i == j or value is None:
                    continue
                band = bands[j % len(bands)] or 0.0
                cells.append({"train": conditions[i], "test": conditions[j], "auroc": _round(value),
                              "reads": "above chance" if value - 0.5 > band else "flipped (below chance)" if 0.5 - value > band else "at chance"})
        cells.sort(key=lambda c: -c["auroc"])
        return {
            "position": best,
            "auroc_train_by_test": [[_round(auroc[i][j][best]) if best is not None else None for j in range(n)] for i in range(n)],
            "transfer": cells,
        }

    tests = []
    for d in result["datasets"]:
        positives = d.get("n_test_positive")
        negatives = d["n_test"] - positives if positives is not None else None
        tests.append({"dataset": d["name"], "test_examples": d["n_test"], "chance_auroc_pm": auroc_pm(0.5, positives, negatives)})
    return {
        "conditions": conditions,
        "pooling": result["pooling"],
        "by_method": {method: matrices(method) for method in result["auroc"]},
        "test_sets": tests,
        "overlap": result["overlap"],
        "note": "Rows train, columns test; every cell is read at one residual stream position per method (position: where "
                "in-distribution AUROC, the diagonal, is best on average), so off-diagonal cells may be higher elsewhere. 0.5 is "
                "chance: transfer lists every off-diagonal cell with how it reads against its test set's chance_auroc_pm (use "
                "these readings as they are, the same threshold for every cell): at chance shows no transfer, and flipped is a "
                "direction that reads the other dataset's labels the other way round, not transfer. With two models, a probe fit on one model's "
                "activations is applied to the other's as is. overlap counts test texts also in another dataset's training split. "
                "Opened in the Probe Lab's generalize view",
    }


async def run_generalize_probes(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.probes import generalize_probes_for
    from api.schemas.probes import GeneralizeResponse

    body = _generalize_request(db, user, args)
    result = GeneralizeResponse.model_validate(await generalize_probes_for(db, user, body)).model_dump(mode="json")
    return ToolOutcome(_generalize_summary(result), chip=f"Generalization · {_model_name(body.model)}", result={
        "page": "probes", "data": {"request": body.model_dump(mode="json"), "response": result},
    })


# Geometry Lab: what a kept run's concept does

async def _kept_run(db: Session, user: User, run_id: str) -> dict:
    return (await stored_run(db, user, run_id, "geometry", "Geometry Lab run", "run_geometry runs one again")).doc


def _run_concept(run: dict):
    """A kept run's concept as a request's (its built-in ID, or the whole custom concept)."""
    from api.schemas.geometry import ConceptSpec, CustomConcept

    c = run["concept"]
    if c.get("builtin_id"):
        return ConceptSpec(builtin_id=c["builtin_id"])
    return ConceptSpec(custom=CustomConcept(**{k: c[k] for k in (
        "name", "structure", "values", "templates", "eval_templates", "positions", "groups", "helix_periods")}))


def _value_index(values: list[str], value, what: str) -> int:
    text = str(value or "").strip()
    for i, v in enumerate(values):
        if v == text:
            return i
    lowered = [v.lower() for v in values]
    if text.lower() in lowered:
        return lowered.index(text.lower())
    _bad(f"{what} is one of the concept's values: {', '.join(values[:20])}" + (" …" if len(values) > 20 else ""))


async def _geometry_steer_request(db: Session, user: User, args: dict):
    from api.schemas.geometry import SteerRequest

    run_id = (args.get("run_id") or "").strip()
    run = await _kept_run(db, user, run_id)
    c = run["concept"]
    if c["structure"] == "categorical":
        _bad("Steering follows the values' order; categorical concepts have none")
    values = c["values"]
    template = (args.get("eval_template") or "").strip()
    if not template:
        if not c.get("eval_templates"):
            _bad("This concept has no eval prompts: give eval_template")
        template = c["eval_templates"][0]
    return run_id, run, SteerRequest(
        model=run["model"], concept=_run_concept(run), read=run["read"], chat_template=run["chat_template"],
        position=_int(args, "layer", 0, run["num_layers"], "layer"), dims=_int(args, "dims", 1, 16, "dims"),
        source=_value_index(values, args.get("source"), "source"), target=_value_index(values, args.get("target"), "target"),
        steps=_int(args, "steps", 4, 32, "steps"), eval_template=template,
        # Kept with the run it follows
        parent_run_id=run_id,
    )


def _layer_text(position: int) -> str:
    return "the embeddings" if position == 0 else f"layer {position - 1}'s output"


async def quote_steer_geometry(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    from api.geometry import estimate_steer

    run_id, run, body = await _geometry_steer_request(db, user, args)
    estimate = await estimate_steer(body=body, current_user=user, db=db)
    if not estimate["within_limit"]:
        _bad("This run would take longer than the model's time limit; take fewer steps")
    values = run["concept"]["values"]
    return RunQuote(
        "Steer along a concept",
        [["Run", f"{run['concept']['name']} · {_model_name(run['model'])} · {run['read']}"],
         ["Walk", f"{values[body.source]} → {values[body.target]}, {body.steps} steps"],
         ["At", f"{_layer_text(body.position)}, top {body.dims} components"], ["Eval prompt", _cut(body.eval_template, 160)]],
        estimate["estimated_cost"], note=f"{estimate['eval_passes']} forward passes; charged by its size",
        chip=f"Steer · {values[body.source]} → {values[body.target]}",
    )


def _geometry_steer_summary(result: dict) -> dict:
    """A walk along a concept's shape for Claude: where each method's steps land."""
    values = result["values"]
    source, target = result["source"], result["target"]
    reference = result["reference"]
    readable = result["readable"]
    target_other = reference["nearest_other"][target] if target < len(reference["nearest_other"]) else None

    def walk(method: str) -> dict:
        m = result["methods"][method]
        nearest = [values[i] for i in m["nearest"]]
        reached = next((step for step, i in enumerate(m["nearest"]) if i == target), None)
        final = m["to_target"][-1] if m["to_target"] else None
        # The values the walk is nearest to, in order (each once per stretch)
        visits = [value for i, value in enumerate(nearest) if i == 0 or value != nearest[i - 1]]
        target_name = values[target]
        # What it passes on the way: the values it's nearest to before it first reaches the target
        between = visits[1:visits.index(target_name)] if target_name in visits else []
        lands = final is not None and target_other is not None and final < 0.5 * target_other
        if reached is None:
            says = f"never reaches {values[target]}: it ends nearest {nearest[-1]}" if nearest else "has no steps"
        elif between:
            says = f"passes through {', '.join(dict.fromkeys(between))} on the way and reaches {values[target]} at step {reached}"
        else:
            says = f"jumps to {values[target]} at step {reached} without passing through another value"
        return {
            "finding": f"The {method} walk {says}" + ("" if reached is None else ("; it lands on it" if lands else "; at the end it's nearest the target but not close to it")),
            "values_in_order": visits, "nearest_value_by_step": nearest, "reaches_target_at_step": reached,
            "hellinger_to_nearest_by_step": [_round(v) for v in m["hellinger"]],
            "final_to_target": _round(final), "lands_on_target": lands,
            "final_mass": _round(m["mass"][-1]) if m["mass"] else None,
            "max_edit_size": _round(max((v for v in m["edit_size"] if v is not None), default=None)),
        }

    return {
        "walk": f"{values[source]} → {values[target]}", "position": result["position"], "reads": _layer_text(result["position"]),
        "dims": result["dims"], "steps": result["steps"], "prompt": result.get("prompt"),
        "explained": _round(result["explained"]), "eval_decoding": _round(result["eval_decoding"]),
        "readable_values": [values[i] for i in readable],
        "target_nearest_other": _round(target_other),
        "manifold": walk("manifold"), "linear": walk("linear"),
        "note": "Steps go from 0 (the source, unedited) to the last (the target). nearest_value_by_step: the value whose unsteered "
                "next-token distribution each step's is closest to (Hellinger distance, 0 to 1): 'being at Monday' means "
                "predicting what the prompt predicts with Monday in it, whatever that is. values_in_order: those values with "
                "repeats dropped, so a walk that passes through the values between source and target lists them, and one that "
                "jumps doesn't. lands_on_target: the last step's distance to the target's own distribution (final_to_target) "
                "is under half of target_nearest_other, the distance from the target to its nearest other value. explained: the share of the class "
                "means' variance in the dims components steered in. eval_decoding: the share of values whose eval prompt activation "
                "is nearest its own class mean there (low: this prompt doesn't read the concept the way the run's templates do, "
                "so steering it shows little). final_mass: probability on the values' tokens at the last step. max_edit_size: the "
                "edit's norm over the activation's. Opened in the Geometry Lab's steer view",
    }


async def run_steer_geometry(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.geometry import steer_for
    from api.schemas.geometry import SteerResponse

    run_id, run, body = await _geometry_steer_request(db, user, args)
    result = SteerResponse.model_validate(await steer_for(db, user, body)).model_dump(mode="json")
    values = result["values"]
    return ToolOutcome(_geometry_steer_summary(result), chip=f"Steered · {values[body.source]} → {values[body.target]}", result={
        "page": "geometry", "data": {"run_id": run_id, "response": result},
    })


async def _geometry_sae_request(db: Session, user: User, args: dict):
    from api.schemas.geometry import GeometrySaeRequest

    run_id = (args.get("run_id") or "").strip()
    run = await _kept_run(db, user, run_id)
    key, ref, name, _ = _sae_target(db, user, args)
    return run_id, run, key, name, GeometrySaeRequest(
        model=run["model"], concept=_run_concept(run), read=run["read"], chat_template=run["chat_template"],
        sae=_parse_sae(key)[1], seed=run["seed"], parent_run_id=run_id,
    )


async def quote_geometry_sae(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    from api.geometry import estimate_sae

    run_id, run, key, name, body = await _geometry_sae_request(db, user, args)
    estimate = await estimate_sae(body=body, current_user=user, db=db)
    if not estimate["within_limit"]:
        _bad("This run would take longer than the model's time limit")
    return RunQuote(
        "Read a concept through an SAE",
        [["Run", f"{run['concept']['name']} · {_model_name(run['model'])} · {run['read']}"], ["SAE", f"{name} (reads layer {estimate['layer']}'s output)"]],
        estimate["estimated_cost"], note="Charged by its size when it ends", chip=f"Geometry SAE · {_short(name)}",
    )


def _geometry_sae_summary(result: dict, key: str, name: Optional[str] = None) -> dict:
    """A concept read through an SAE, for Claude: the SAE's fit and each fit's verdict with its features."""
    sae = result["sae"]
    info = sae.get("info") or {}
    width = info.get("width")
    return {
        "sae": key, "sae_name": name or info.get("name"), "layer": result["layer"], "width": width, "l0": _round(sae.get("l0"), 1),
        "density": _round(sae["l0"] / width, 4) if sae.get("l0") is not None and width else None, "fvu": _round(sae.get("fvu")),
        "active_features": result["active_features"], "varying_features": result["varying_features"],
        "fits": [
            {"dims": f["dims"] if f["dims"] is not None else "all", "verdict": f["verdict"], "variance": _round(f["variance"]),
             "ceiling_r2": _round(f["ceiling"]), "features_for_90": f["n90"], "compact_limit": f["compact"],
             "top_features": [{"feature": i, "link": feature_link(key, i, result["model"])} for i in f["order"][:8]],
             "random_order_r2_at_n90": _round((f["random"]["mean"] or [None])[f["n90"] - 1]) if f["n90"] and f["random"]["mean"] and f["n90"] <= len(f["random"]["mean"]) else None,
             "coactive": _round(f["fields"]["coactive"]), "contiguous_fields": _round(f["fields"]["contiguous"])}
            for f in result["fits"]
        ],
        "note": "Verdicts: capture (a compact group of features writes 90% of the class means' shape), shatter (the features writing 90% "
                "are nearly never active together), dilute (it takes many), missed (all features together write under 90%). fvu is the "
                "SAE's unexplained variance on these activations: high fvu makes every verdict unreliable. Opened in the Geometry Lab's SAE view",
    }


async def run_geometry_sae(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.geometry import sae_geometry_for
    from api.schemas.geometry import GeometrySaeResponse

    run_id, run, key, name, body = await _geometry_sae_request(db, user, args)
    result = GeometrySaeResponse.model_validate(await sae_geometry_for(db, user, body)).model_dump(mode="json")
    return ToolOutcome(_geometry_sae_summary(result, key, name), chip=f"Geometry SAE · {_short(name)}", result={
        "page": "geometry", "data": {"run_id": run_id, "sae": key, "response": result},
    })


# Attribution

def _pair_spec(args: dict, db: Optional[Session] = None, user: Optional[User] = None):
    """
    A sweep's pairs: a built-in task (args["task"], args["pairs"] of them), a pair set the user
    saved (args["task"]: its name), or the user's rows, checked as the page checks them.
    """
    from api.schemas.attribution import PairSpec
    from core.attribution.budget import MAX_PAIRS
    from core.attribution.tasks import TASKS

    task = (args.get("task") or "").strip()
    rows = args.get("rows") or []
    if task and rows:
        _bad("Give a built-in task or a saved pair set, or rows, not both")
    if task:
        if task not in TASKS:
            return PairSpec(saved=_saved_input(db, user, "pairs", task))
        return PairSpec(task=task, n=_int(args, "pairs", 1, MAX_PAIRS, "pairs"), seed=_int(args, "seed", 0, 2**31 - 1, "seed"))
    if not rows:
        _bad("Give a built-in task ID, or rows of your own")
    checked, problem = check_pairs(rows)
    if problem:
        _bad(problem)
    return PairSpec(rows=checked, name="Your pairs")


def _attribution_request(db: Session, user: User, args: dict):
    from api.schemas.attribution import SweepRequest
    from core.assistant.tools import ATTRIBUTION_METRICS

    metric = args.get("metric") or "auto"
    if metric not in ATTRIBUTION_METRICS:
        _bad(f"metric is one of: {', '.join(ATTRIBUTION_METRICS)}")
    return SweepRequest(model=_check_model(db, user, args.get("model", "")), pairs=_pair_spec(args, db, user), metric=None if metric == "auto" else metric)


def _pairs_name(pairs) -> str:
    from core.attribution.tasks import TASKS

    return TASKS[pairs.task]["name"] if pairs.task else (pairs.name or "Your pairs")


async def _attribution_estimate(db: Session, user: User, kind: str, model: str, pairs, **sized) -> dict:
    from api.attribution import estimate_for
    from api.schemas.attribution import EstimateRequest

    estimate = await estimate_for(db, user, EstimateRequest(kind=kind, model=model, pairs=pairs, **sized))
    if not estimate["within_limit"]:
        _bad("This run would take longer than the model's time limit: use fewer pairs or cells")
    return estimate


async def _own_pairs(db: Session, user: User, body):
    """An attribution request with a saved pair set put in as its rows (the route's own resolver)."""
    from api.attribution import own_pairs

    body.pairs = await own_pairs(db, user.id, body.pairs)
    return body


async def quote_run_attribution(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    body = await _own_pairs(db, user, _attribution_request(db, user, args))
    estimate = await _attribution_estimate(db, user, "sweep", body.model, body.pairs)
    name = _pairs_name(body.pairs)
    count = f"{estimate['num_pairs']} pairs" if estimate["checked"] else f"{body.pairs.n if body.pairs.task else len(body.pairs.rows)} pairs"
    details = [["Model", _model_name(body.model)], ["Pairs", f"{name} ({count})"],
               ["Metric", {"logit_diff": "logit difference", "kl": "KL from the clean run", None: "logit difference, or KL without answers"}[body.metric]]]
    if estimate["dropped"]:
        details.append(["Dropped", f"{len(estimate['dropped'])} pair(s) this model can't use"])
    info = {"pairs_checked": estimate["checked"], "usable_pairs": estimate["num_pairs"] if estimate["checked"] else None,
            "dropped": _dropped_pairs(estimate["dropped"])}
    if not estimate["checked"]:
        info["note"] = "This model's tokenizer isn't on the backend, so its pairs are checked when the run starts: count_tokens checks them first, free"
    return RunQuote("Attribution sweep", details, estimate["estimated_cost"],
                    note="Charged by its size when it ends (token counts are estimated until then)", chip=f"Attribution · {name}", info=info)


def _values(tensor):
    """A response's tensor as a float32 array."""
    from core.tensor_codec import to_float32

    return to_float32(tensor)


DROPPED_LISTED = 30
POSITION_KINDS = ("resid", "attn", "mlp")


def _position_token(run: dict, cls: dict, position: int) -> str:
    """What sits at a position of an alignment class: the token all its prompts share, or one prompt's as an example."""
    label = cls["labels"][position] if position < len(cls["labels"]) else None
    last = " (the last position)" if position == cls["tokens"] - 1 else ""
    if label is not None:
        return f"{label!r}{last}"
    pairs = run.get("pairs") or []
    first = pairs[cls["pairs"][0]] if cls["pairs"] and cls["pairs"][0] < len(pairs) else None
    sample = (first.get("clean_tokens") or [None] * (position + 1))[position] if first else None
    return (f"differs by pair, e.g. {sample!r}" if sample is not None else "differs by pair") + last


def _dropped_pairs(dropped: list) -> Optional[dict]:
    if not dropped:
        return None
    out = {"count": len(dropped), "pairs": [{"pair": d["index"] + 1, "why": d["reason"]} for d in dropped[:DROPPED_LISTED]]}
    if len(dropped) > DROPPED_LISTED:
        out["more"] = len(dropped) - DROPPED_LISTED
    return out


def _attribution_summary(run: dict, every_head: bool = False) -> dict:
    """An attribution sweep for Claude: the gap, the largest estimated heads, layers and position cells. every_head: all heads, by layer."""
    import numpy as np

    heads, heads_se = _values(run["heads"]), _values(run["heads_se"])
    direct = _values(run["dla"]) if run.get("dla") else None
    order = np.dstack(np.unravel_index(np.argsort(-np.abs(heads), axis=None), heads.shape))[0][:10]
    layers = _values(run["layers"])
    whole = sorted(
        [{"kind": kind, "layer": layer, "estimate": _round(float(layers[k][layer]))} for k, kind in enumerate(("attn", "mlp")) for layer in range(layers.shape[1])],
        key=lambda c: -abs(c["estimate"]),
    )[:8]
    # Positions: the largest group of pairs whose tokens line up
    positions = []
    classes = run.get("classes") or []
    largest = None
    if classes:
        largest = max(classes, key=lambda c: len(c["pairs"]))
        grid = _values(run["position_classes"][largest["id"]])
        flat = np.dstack(np.unravel_index(np.argsort(-np.abs(grid), axis=None), grid.shape))[0][:10]
        positions = [
            {"kind": POSITION_KINDS[k], "layer": int(layer), "position": int(p),
             "token": _position_token(run, largest, int(p)), "estimate": _round(float(grid[k, layer, p]))}
            for k, layer, p in flat
        ]
    solved = run.get("solved")
    num_pairs = run.get("num_pairs")
    out = {
        "run_id": run.get("run_id"), "model": run.get("model"), "pairs": num_pairs, "task": run.get("task_name"),
        "dropped": _dropped_pairs(run.get("dropped") or []),
        "metric": run.get("metric"), "clean": _round(run.get("clean_mean")), "corrupted": _round(run.get("corrupted_mean")),
        "gap": _round(run.get("gap")), "scale": "corrupted run 0, clean run 1" if run.get("normalized") else "the metric's own units (the model doesn't separate the prompts)",
        "pairs_solved": f"{round(solved * num_pairs)} of {num_pairs}" if solved is not None and num_pairs else None,
        "top_heads": [
            {"layer": int(layer), "head": int(head), "estimate": _round(float(heads[layer, head])), "se": _round(float(heads_se[layer, head])),
             **({"direct_logits": _round(float(direct[layer, head]))} if direct is not None else {})}
            for layer, head in order
        ],
        "top_layers": whole,
        "top_positions": {
            "over": f"{len(largest['pairs'])} pairs whose tokens line up" + (f" (template {largest['group']})" if largest.get("group") else ""),
            "prompt_tokens": largest["tokens"], "cells": positions,
        } if largest else None,
        "note": "Estimates are first-order (gradient × the clean-minus-corrupted activation): candidates, not findings, until "
                "verify_attribution measures them. Layers and heads count from 0. clean and corrupted are the metric on each "
                "run and gap their difference: with clean no higher than corrupted the model doesn't do the task. pairs_solved: "
                "pairs whose clean run prefers the correct answer. An estimate is in gaps (1 = the whole clean-corrupted gap) "
                "when scale says so; direct_logits is in logits, a head's direct effect on the clean logit difference. resid "
                "is the residual stream entering a layer. top_positions: cells of the layer × position map, averaged over the "
                "largest group of pairs with the same template and length, each with the token at that position. "
                "verify_attribution and ablate_components take its run_id. Opened on the Attribution page",
    }
    if every_head:
        out["heads_by_layer"] = [[_round(float(v)) for v in row] for row in heads]
    return out


async def run_run_attribution(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.attribution import run_sweep_for
    from api.schemas.attribution import SweepResponse

    body = await _own_pairs(db, user, _attribution_request(db, user, args))
    run = SweepResponse.model_validate(await run_sweep_for(db, user, body)).model_dump(mode="json")
    return ToolOutcome(_attribution_summary(run), chip=f"Attribution · {run['task_name']}", result={
        "page": "attribution", "data": {"run": run, "pairs": body.pairs.model_dump(mode="json")},
    })


async def _kept_attribution(db: Session, user: User, run_id: str):
    """(a stored sweep, its pairs) by run_id."""
    from api.schemas.attribution import PairSpec

    kept = await stored_run(db, user, run_id, "attribution", "Attribution sweep", "run_attribution runs one again")
    return kept.doc, PairSpec(**kept.inputs["pairs"])


MAX_ASSISTANT_CELLS = 64


VERIFY_CELLS = ("top", "heads", "positions", "resid", "layer_heads")


async def _verify_request(db: Session, user: User, args: dict):
    import numpy as np

    from api.schemas.attribution import Cell, VerifyRequest

    run, pairs = await _kept_attribution(db, user, (args.get("run_id") or "").strip())
    what = args.get("cells")
    if what not in VERIFY_CELLS:
        _bad(f"cells is one of: {', '.join(VERIFY_CELLS)}")
    heads, layers = _values(run["heads"]), _values(run["layers"])
    every_head = [Cell(kind="head", layer=layer, head=head, estimate=float(heads[layer, head]))
                  for layer in range(heads.shape[0]) for head in range(heads.shape[1])]
    described = ""
    if what == "heads":
        cells = every_head
        described = f"every head ({len(cells)})"
    elif what == "layer_heads":
        wanted = args.get("layers") or []
        if not isinstance(wanted, list) or not wanted or any(isinstance(x, bool) or not isinstance(x, int) or not 0 <= x < heads.shape[0] for x in wanted):
            _bad(f"With layer_heads, layers lists the layers whose heads to check (0 to {heads.shape[0] - 1})")
        cells = [c for c in every_head if c.layer in set(wanted)]
        described = f"every head of layer{'s' if len(set(wanted)) > 1 else ''} {', '.join(map(str, sorted(set(wanted))))} ({len(cells)})"
    else:
        count = _int(args, "count", 1, MAX_ASSISTANT_CELLS, "count")
        if what == "top":
            cells = every_head + [Cell(kind=kind, layer=layer, estimate=float(layers[k][layer]))
                                  for k, kind in enumerate(("attn", "mlp")) for layer in range(layers.shape[1])]
            described = "the sweep's top {n} heads and layers"
        elif what == "positions":
            classes = run.get("classes") or []
            if not classes:
                _bad("This sweep has no position map (its pairs' tokens don't line up)")
            largest = max(classes, key=lambda c: len(c["pairs"]))
            grid = _values(run["position_classes"][largest["id"]])
            cells = [Cell(kind=POSITION_KINDS[k], layer=int(layer), position=int(p), cls=largest["id"], estimate=float(grid[k, layer, p]))
                     for k, layer, p in np.ndindex(*grid.shape)]
            described = "the top {n} cells of the layer × position map"
        else:
            number = _int(args, "pair", 1, run["num_pairs"], "pair")
            grid = _values(run["position_pairs"][number - 1])
            cells = [Cell(kind="resid", layer=int(layer), position=int(p), pair=number - 1, estimate=float(grid[0, layer, p]))
                     for layer, p in np.ndindex(*grid.shape[1:])]
            described = f"the top {{n}} residual stream cells of pair {number}"
        cells = sorted(cells, key=lambda c: -abs(c.estimate))[:count]
        described = described.format(n=len(cells))
    if len(cells) > MAX_ASSISTANT_CELLS and what != "heads":
        _bad(f"That's {len(cells)} cells; at most {MAX_ASSISTANT_CELLS} (fewer layers)")
    return run, described, VerifyRequest(
        model=run["model"], pairs=pairs, metric=run["metric"], cells=cells, pairs_key=run["pairs_key"], parent_run_id=run.get("run_id"),
    )


async def quote_verify_attribution(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    run, cells, body = await _verify_request(db, user, args)
    estimate = await _attribution_estimate(db, user, "verify", body.model, body.pairs, cells=body.cells)
    return RunQuote(
        "Exact patching",
        [["Model", _model_name(body.model)], ["Sweep", f"{run['task_name']} ({run['num_pairs']} pairs)"], ["Cells", cells]],
        estimate["estimated_cost"], note="Charged by its size when it ends", chip=f"Verify · {run['task_name']}",
    )


def _cell_name(cell: dict) -> str:
    if cell["kind"] == "head":
        return f"L{cell['layer']}H{cell['head']}"
    where = "" if cell.get("position") is None else f" @{cell['position']}"
    return f"L{cell['layer']} {cell['kind']}{where}"


def _verify_summary(result: dict, sweep: Optional[dict], run_id: Optional[str], described: Optional[str] = None) -> dict:
    """
    Exact patching of a sweep's cells for Claude: each cell's exact effect next to its estimate, and
    which hold up. sweep: the sweep they are cells of, for the token at a position and where the
    model's early layers end (None when it can't be read any more: those two are then left out).
    """
    sweep = sweep or {}
    cells = sorted(result["cells"], key=lambda c: -abs(c["effect"]))
    classes = {c["id"]: c for c in sweep.get("classes") or []}

    def entry(c: dict) -> dict:
        out = {"cell": _cell_name(c), "exact": _round(c["effect"]), "se": _round(c["se"]), "estimate": _round(c["estimate"]),
               # Beyond two standard errors and a tenth of the gap: an effect worth ablating
               "holds_up": abs(c["effect"]) > 2 * (c["se"] or 0.0) and abs(c["effect"]) >= 0.1}
        if c.get("position") is not None and c.get("cls") in classes:
            out["token"] = _position_token(sweep, classes[c["cls"]], c["position"])
        return out

    entries = [entry(c) for c in cells]
    # A whole early layer whose patch restores about all of the gap is where the prompts' difference enters, not a component
    early = max(2, int(sweep.get("num_layers") or 0) // 4)
    for c, e in zip(cells, entries):
        if result["normalized"] and c["kind"] != "head" and c.get("position") is None and c["layer"] < early and c["effect"] >= 0.9:
            e["difference_enters_here"] = True
    enters = [e["cell"] for e in entries if e.get("difference_enters_here")]
    held = [e["cell"] for e in entries if e["holds_up"] and not e.get("difference_enters_here")] if result["normalized"] else []
    correlation = result["rank_correlation"]
    return {
        "run_id": run_id, "checked": described or f"{len(cells)} cells of the sweep", "cells_patched": len(cells), "pairs": result["num_pairs"],
        "rank_correlation": _round(correlation),
        "finding": (
            (f"{len(held)} of {len(cells)} cells hold up under exact patching: {', '.join(held[:12])}" + (" …" if len(held) > 12 else "")
             if held else f"None of the {len(cells)} cells holds up under exact patching")
            + (f". {', '.join(enters)} restores about the whole gap this early in the model: the prompts' difference enters there, so "
               "it isn't a component of the behaviour and stays out of the ablation" if enters else "")
            + (f". The sweep's estimates rank these cells {'well' if correlation >= 0.7 else 'loosely' if correlation >= 0.4 else 'poorly'} "
               f"(rank correlation {_round(correlation)})" if correlation is not None else "")
        ) if result["normalized"] else None,
        "held_up": held,
        "largest_exact": entries[:24],
        "scale": "corrupted run 0, clean run 1" if result["normalized"] else "the metric's own units",
        "note": "exact: the metric with that one activation patched from the clean run into the corrupted run, mean over pairs "
                "(se its standard error). The exact effect is the measurement; the estimate is the sweep's first-order guess at "
                "it, so where they differ trust exact, and rank components by exact. holds_up: exact is beyond two standard "
                "errors and at least 0.1 on a 0 to 1 scale (on another scale judge it yourself); held_up lists those cells, "
                "heads and whole layers alike: they are what ablate_components should take next. A whole early layer whose "
                "patch restores about 1 shows where the difference between the prompts enters the model, not a part of the "
                "circuit: such a cell is marked difference_enters_here and left out of held_up (ablating it with the rest would "
                "break the model whatever the others do). A layer's effect can exceed its "
                "heads' sum (heads act together): cells layer_heads checks every head of a layer. rank_correlation is Spearman's "
                "between estimates and exact effects over these cells; cells picked for their large estimates say nothing of the "
                "ones the estimate missed. Opened in the Attribution page's verify view",
    }


async def run_verify_attribution(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.attribution import verify_for
    from api.schemas.attribution import VerifyResponse

    run, described, body = await _verify_request(db, user, args)
    run_id = (args.get("run_id") or "").strip()
    what = args.get("cells")
    result = VerifyResponse.model_validate(await verify_for(db, user, body)).model_dump(mode="json")
    return ToolOutcome(_verify_summary(result, run, run_id, described), chip=f"Verified · {len(result['cells'])} cells", result={
        "page": "attribution", "data": {"run_id": run_id, "what": what if what in ("top", "heads", "positions", "resid") else "top", "response": result},
    })


async def _ablate_components_request(db: Session, user: User, args: dict):
    from api.schemas.attribution import AblateRequest, Component
    from core.assistant.tools import ABLATION_METHODS, COMPONENT_KINDS
    from core.attribution.budget import MAX_ABLATE_COMPONENTS

    run, pairs = await _kept_attribution(db, user, (args.get("run_id") or "").strip())
    given = args.get("components")
    if not isinstance(given, list) or not given or len(given) > MAX_ABLATE_COMPONENTS:
        _bad(f"components is a list of 1 to {MAX_ABLATE_COMPONENTS} components")
    components = []
    for c in given:
        if not isinstance(c, dict) or c.get("kind") not in COMPONENT_KINDS:
            _bad(f"A component's kind is one of: {', '.join(COMPONENT_KINDS)}")
        layer = _int(c, "layer", 0, run["num_layers"] - 1, "layer")
        head = _int(c, "head", 0, run["num_heads"] - 1, "head") if c["kind"] == "head" else None
        components.append(Component(kind=c["kind"], layer=layer, head=head))
    methods = [m for m in ABLATION_METHODS if m in (args.get("methods") or ABLATION_METHODS)]
    if not methods:
        _bad(f"methods are among: {', '.join(ABLATION_METHODS)}")
    return run, AblateRequest(model=run["model"], pairs=pairs, metric=run["metric"], components=components, methods=methods,
                              pairs_key=run["pairs_key"], parent_run_id=run.get("run_id"))


def _component_name(c) -> str:
    c = c if isinstance(c, dict) else c.model_dump()
    return f"L{c['layer']}H{c['head']}" if c["kind"] == "head" else f"L{c['layer']} {c['kind']}"


async def quote_ablate_components(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    run, body = await _ablate_components_request(db, user, args)
    estimate = await _attribution_estimate(db, user, "ablate", body.model, body.pairs, methods=body.methods)
    names = ", ".join(_component_name(c) for c in body.components[:8]) + (" …" if len(body.components) > 8 else "")
    return RunQuote(
        "Ablate components",
        [["Model", _model_name(body.model)], ["Sweep", f"{run['task_name']} ({run['num_pairs']} pairs)"],
         ["Components", names], ["Ablations", ", ".join(body.methods)], ["Against", "random sets of as many components"]],
        estimate["estimated_cost"], note="Charged by its size when it ends", chip=f"Ablate · {len(body.components)} components",
    )


def _ablate_components_summary(result: dict, run_id: Optional[str]) -> dict:
    """Components ablated together, next to random sets of as many, for Claude."""
    methods = {}
    for name, r in result["methods"].items():
        random = r["random"]
        methods[name] = {
            "metric": _round(r["value"]), "se": _round(r["se"]),
            "random_sets": {"sets": len(random), "mean": _round(sum(random) / len(random)), "min": _round(min(random)), "max": _round(max(random))} if random else None,
            "below_every_random_set": bool(random) and r["value"] < min(random),
        }
    needed = [name for name, m in methods.items() if m["below_every_random_set"]]
    return {
        "run_id": run_id, "components": [_component_name(c) for c in result["components"]], "pairs": result["num_pairs"],
        "finding": (
            f"Ablating these {len(result['components'])} components together lowers the metric below every random set of as many under "
            f"{', '.join(needed)} ablation: the model needs them (together) for the task" if needed
            else "Ablating these components together leaves the metric within what random sets of as many give: this doesn't show the model needs them"
        ) + (f"; not under {', '.join(n for n in methods if n not in needed)} ablation" if needed and len(needed) < len(methods) else ""),
        "methods": methods,
        "mean_ablation_over": {"position": "each position's mean over the pairs", "tokens": "the mean over every pair and token"}.get(result["mean_over"]),
        "scale": "clean run 1, corrupted run 0" if result["normalized"] else "the metric's change from the corrupted run, in its own units",
        "note": "metric: the task's metric on the clean prompts with the components ablated together (zero: set to 0; mean: set "
                "to their mean activation; resample: replaced by the corrupted prompt's). Unablated, the clean run is 1 on this "
                "scale. The model needs the components for the task when the metric falls below what ablating random sets of as "
                "many components gives (below_every_random_set); one joint number can't say which component of the set carries "
                "it: ablate one alone for that (another call). Opened in the Attribution page's ablate view",
    }


async def run_ablate_components(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.attribution import ablate_for
    from api.schemas.attribution import AblateResponse

    run, body = await _ablate_components_request(db, user, args)
    run_id = (args.get("run_id") or "").strip()
    result = AblateResponse.model_validate(await ablate_for(db, user, body)).model_dump(mode="json")
    return ToolOutcome(_ablate_components_summary(result, run_id), chip=f"Ablated · {len(result['components'])} components", result={
        "page": "attribution", "data": {"run_id": run_id, "response": result},
    })

# Circuit Tracing

# How long trace_circuit waits for its graph before handing back the job to read later
CIRCUIT_WAIT_SECONDS = 240
CIRCUIT_POLL_SECONDS = 3


def _trace_request(args: dict):
    from api.schemas.circuits import TraceRequest
    from core.circuits.budget import MAX_PROMPT_CHARS, MAX_TARGET_CHARS

    model = (args.get("model") or "").strip()
    if not model:
        _bad("Give a model that has transcoders (list_models marks them)")
    prompt = _text(args, "prompt", "prompt", limit=MAX_PROMPT_CHARS)
    target = _text(args, "target", "target", required=False, limit=MAX_TARGET_CHARS)
    return TraceRequest(model=model, transcoders=(args.get("transcoders") or "").strip() or None, prompt=prompt, target=target or None)


async def quote_trace_circuit(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    from api.circuits import estimate_trace_for
    from core.circuits.registry import transcoder_set

    body = _trace_request(args)
    estimate = await estimate_trace_for(user, body)
    if not estimate["within_limit"]:
        _bad("This prompt is too long to trace")
    return RunQuote(
        "Trace a circuit",
        [["Model", _model_name(body.model)], ["Transcoders", transcoder_set(body.model, body.transcoders).name],
         ["Prompt", _cut(body.prompt)], ["Target", body.target or "the model's top prediction"],
         ["Time", f"about {max(1, round(estimate['estimated_seconds'] / 60))} min"]],
        estimate["estimated_cost"],
        note="Charged its estimate when it starts; a failed job is refunded all but the GPU time it used",
        chip=f"Circuit · {_model_name(body.model)}",
    )


async def run_trace_circuit(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    import asyncio

    from api.circuits import graph_for, job_for, submit_job_for
    from api.schemas.circuits import CircuitJobInfo
    from services.assistant_tools import circuit_brief

    body = _trace_request(args)
    job = await submit_job_for(db, user, body)
    waited = 0
    while job["status"] in ("queued", "running") and waited < CIRCUIT_WAIT_SECONDS:
        await asyncio.sleep(CIRCUIT_POLL_SECONDS)
        waited += CIRCUIT_POLL_SECONDS
        job = await job_for(db, user, job["job_id"])
    info = CircuitJobInfo.model_validate(job).model_dump(mode="json")
    result = {"page": "circuits", "data": {"job": info}}
    if job["status"] == "completed":
        out = {**circuit_brief(await graph_for(db, user, job["job_id"])), "status": "completed", "opened": "on the Circuit Tracing page"}
        return ToolOutcome(out, chip=f"Circuit · {_cut(body.prompt, 40)}", result=result)
    if job["status"] == "failed":
        return ToolOutcome({"graph_id": job["job_id"], "status": "failed", "error": job["error"], "refunded_usd": job["refunded"]},
                           error=True, chip="Circuit · failed", result=result)
    return ToolOutcome({
        "graph_id": job["job_id"], "status": job["status"],
        "note": "Still being built; get_circuit reads it once it's done, and the Circuit Tracing page opens it",
    }, chip=f"Circuit job started · {_model_name(body.model)}", result=result)


async def _intervene_request(db: Session, user: User, args: dict):
    from api.circuits import graph_for
    from api.schemas.circuits import InterveneRequest
    from core.circuits.budget import MAX_INTERVENE_NODES, MAX_SCALE, MIN_SCALE

    graph_id = (args.get("graph_id") or "").strip()
    if not graph_id:
        _bad("Give a graph_id (trace_circuit's result, or get_circuit with \"\" lists the user's graphs)")
    graph = await graph_for(db, user, graph_id)
    nodes = args.get("nodes") if isinstance(args.get("nodes"), list) else []
    top = args.get("top") or 0
    if nodes and top:
        _bad("Give either nodes or top, not both")
    if top:
        count = _int(args, "top", 1, MAX_INTERVENE_NODES, "top")
        ranked = sorted((n for n in graph["nodes"] if n["kind"] == "feature"), key=lambda n: -n.get("support", n["influence"]))
        nodes = [n["id"] for n in ranked[:count]]
    if not nodes or len(nodes) > MAX_INTERVENE_NODES or not all(isinstance(n, str) for n in nodes):
        _bad(f"Give 1 to {MAX_INTERVENE_NODES} feature node IDs, or top")
    scale = _float(args, "scale", MIN_SCALE, MAX_SCALE, "scale")
    return graph, InterveneRequest(job_id=graph_id, nodes=[n.strip() for n in nodes], scale=scale)


def _scale_words(scale: float) -> str:
    return "ablated (× 0)" if scale == 0 else f"× {scale:g}"


async def quote_intervene_circuit(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    from api.circuits import estimate_intervention_for
    from core.circuits.budget import CONTROL_SETS

    graph, body = await _intervene_request(db, user, args)
    estimate = await estimate_intervention_for(db, user, body)
    names = ", ".join(body.nodes[:6]) + (" …" if len(body.nodes) > 6 else "")
    return RunQuote(
        "Intervene on a circuit",
        [["Model", _model_name(graph["model"])], ["Graph", f"{_cut(graph['prompt'], 80)} → {graph['target']['token']!r}"],
         ["Nodes", f"{len(body.nodes)}: {names}"], ["Change", _scale_words(body.scale)],
         ["Against", f"{CONTROL_SETS} control sets of as many features, of each kind"]],
        estimate["estimated_cost"], note="Charged when it ends", chip=f"Intervene · {len(body.nodes)} nodes",
    )


def _by_token(nodes: list[dict]) -> dict:
    """Described nodes grouped by the token they sit at, so which tokens a set covers needs no counting."""
    out: dict[str, list] = {}
    for n in nodes:
        out.setdefault(repr(n.get("at")), []).append(n["node"])
    return out


def _intervention_summary(result: dict, graph: Optional[dict]) -> dict:
    """
    An intervention on a circuit graph for Claude: the target before and after, next to its
    controls. graph: the graph it was made on, for where each node sits (None when it can't be
    read any more: the nodes are then named by their IDs alone).
    """
    graph = graph or {}
    chosen, base = result["chosen"], result["base"]
    by_id = {n["id"]: n for n in graph.get("nodes") or [] if n["kind"] == "feature"}
    tokens = graph.get("tokens") or []
    scale = result["scale"]

    def described(node_id: str) -> dict:
        n = by_id.get(node_id)
        if n is None:
            return {"node": node_id}
        return {"node": node_id, "layer": n["layer"], "at": tokens[n["position"]] if n["position"] < len(tokens) else None,
                "support": _round(n.get("support")), "influence": _round(n["influence"]), "promotes": (n.get("promotes") or [])[:4]}

    controls = {}
    for kind, sets in result["controls"].items():
        changes = [c["change"] for c in sets if c.get("change") is not None]
        controls[kind] = {
            "changes": [_round(c) for c in changes],
            "largest": _round(max(changes, key=abs)) if changes else None,
            "nodes_change_is_larger_than_all": bool(changes) and all(abs(chosen["change"]) > abs(c) for c in changes),
        }
    strictest = max((abs(c) for kind in controls.values() for c in kind["changes"] if c is not None), default=None)
    return {
        "graph_id": result.get("job_id"), "change": _scale_words(scale), "nodes": [described(n["id"]) for n in result["nodes"]],
        "nodes_by_token": _by_token([described(n["id"]) for n in result["nodes"]]) if by_id else None,
        "nodes_support_together": _round(sum(by_id[n["id"]].get("support") or 0.0 for n in result["nodes"] if n["id"] in by_id)) if by_id else None,
        "target": result["target"]["token"],
        "target_logit": {"before": _round(base["logit"]), "after": _round(chosen["logit"]), "change": _round(chosen["change"])},
        "target_prob": {"before": _round(base["prob"]), "after": _round(chosen["prob"])},
        "target_rank_after": chosen["rank"] + 1,
        "controls": controls,
        "finding": (
            f"Changing these {len(result['nodes'])} nodes moved the target's logit by {_round(chosen['change'])}, more than every control set "
            f"(the largest control change is {_round(strictest)}): these nodes matter for the target"
            if controls and all(kind["nodes_change_is_larger_than_all"] for kind in controls.values()) else
            f"Changing these {len(result['nodes'])} nodes moved the target's logit by {_round(chosen['change'])}, no more than a control set did "
            f"(the largest control change is {_round(strictest)}): this doesn't show they matter more than other active features"
        ) if strictest is not None else None,
        "beats_every_control": bool(controls) and all(kind["nodes_change_is_larger_than_all"] for kind in controls.values()),
        "margin_over_largest_control": _round(abs(chosen["change"]) - strictest) if strictest is not None else None,
        "top_prediction_after": result["predictions"]["chosen"][0]["token"] if result["predictions"]["chosen"] else None,
        "note": "Logits are above the mean logit. One joint effect: the target's change with these nodes changed together, not "
                "each node's own (to test one step of a path, change just its nodes). controls: the target logit's change when "
                "as many other active features are changed the same way: activation (nearest in activation, anywhere in the "
                "prompt) and site (at the nodes' own layers and positions; the stricter one). The nodes matter for the target "
                "only where their change is larger than every control's (beats_every_control), and the claim covers the nodes "
                "listed here, not the rest of the graph. nodes_by_token lists them by the token they sit at: say which of a "
                "path's tokens and steps the set covered from it, not from memory. Opened in the Circuit Tracing page's "
                "intervene view",
    }


async def run_intervene_circuit(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.circuits import intervene_for
    from api.schemas.circuits import InterveneResponse

    graph, body = await _intervene_request(db, user, args)
    result = InterveneResponse.model_validate(await intervene_for(db, user, body)).model_dump(mode="json")
    return ToolOutcome(_intervention_summary(result, graph), chip=f"Intervened · {len(result['nodes'])} nodes", result={"page": "circuits", "data": {"response": result}})



# Model Diff

async def _diff_pair(db: Session, user: User, args: dict) -> tuple[str, str]:
    """(the pair's base model, the other one) for the model a run names."""
    from api.diff import pair_of

    return await pair_of(db, user, args.get("model", ""))


async def _diff_texts(db: Session, user: User, args: dict):
    """
    A run's texts: a built-in sample (args["sample"], args["count"] of them), a text set the user
    saved (args["sample"]: its name; its texts are put in), or the user's own, checked as the page checks them.
    """
    from api.diff import own_texts
    from api.schemas.diff import TextSpec
    from core.diff.budget import MAX_TEXTS, MIN_TEXTS
    from core.diff.texts import builtin_samples

    sample = (args.get("sample") or "").strip()
    texts = args.get("texts") or []
    if sample and texts:
        _bad("Give a built-in sample or a saved text set, or texts, not both")
    if sample:
        if sample not in builtin_samples():
            return await own_texts(db, user.id, TextSpec(saved=_saved_input(db, user, "texts", sample)))
        size = len(builtin_samples()[sample]["texts"])
        return TextSpec(sample=sample, n=_int(args, "count", MIN_TEXTS, size, "count"), seed=_int(args, "seed", 0, 2**31 - 1, "seed"))
    if not isinstance(texts, list) or not texts or not all(isinstance(text, str) for text in texts):
        _bad("Give a built-in sample ID, or texts of your own")
    if not MIN_TEXTS <= len(texts) <= MAX_TEXTS:
        _bad(f"Give {MIN_TEXTS} to {MAX_TEXTS} texts")
    return TextSpec(texts=texts, name="Your texts")


def _texts_name(texts) -> str:
    from core.diff.texts import builtin_samples

    return builtin_samples()[texts.sample]["name"] if texts.sample else (texts.name or "Your texts")


def _pair_name(base: str, other: str) -> str:
    from api.diff import display_name

    return f"{display_name(base)} vs {display_name(other)}"


async def _diff_estimate(db: Session, user: User, kind: str, base: str, other: str, chat_template: bool, **sized) -> dict:
    from api.diff import estimate_for
    from api.schemas.diff import EstimateRequest

    estimate = await estimate_for(db, user, EstimateRequest(kind=kind, base=base, other=other, chat_template=chat_template, **sized))
    if not estimate["within_limit"]:
        _bad("This run would take longer than the pair's time limit: use fewer or shorter texts")
    return estimate


def _read_as(chat_template: bool) -> str:
    return "user messages in the chat template" if chat_template else "plain text"


async def _diff_layers_request(db: Session, user: User, args: dict):
    from api.schemas.diff import LayersRequest

    base, other = await _diff_pair(db, user, args)
    return LayersRequest(base=base, other=other, texts=await _diff_texts(db, user, args), chat_template=bool(args.get("chat_template")))


async def quote_diff_layers(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    body = await _diff_layers_request(db, user, args)
    estimate = await _diff_estimate(db, user, "layers", body.base, body.other, body.chat_template, texts=body.texts)
    return RunQuote(
        "Compare two models' layers",
        [["Pair", _pair_name(body.base, body.other)], ["Texts", f"{_texts_name(body.texts)} ({estimate['num_texts']})"],
         ["Read as", _read_as(body.chat_template)]],
        estimate["estimated_cost"], note="Charged by its size when it ends (token counts are estimated until then)",
        chip=f"Diff layers · {_model_name(body.other)}",
    )


def _halves_gap(halves: dict, key: str) -> Optional[float]:
    """The largest difference between a measure's profiles on the two halves of the texts."""
    pair = halves.get(key)
    if not pair:
        return None
    gaps = [abs(a - b) for a, b in zip(*pair) if a is not None and b is not None]
    return _round(max(gaps)) if gaps else None


def _lowest(values: list, name: str) -> Optional[dict]:
    """A profile's smallest value and where it is (so a stated range has the right end)."""
    scored = [(v, p) for p, v in enumerate(values or []) if v is not None]
    if not scored:
        return None
    value, position = min(scored)
    return {"position": position, name: _round(value)}


def _diff_layers_summary(run: dict) -> dict:
    distance = [v if v is not None else 0.0 for v in run["distance"]]
    peak = max(range(len(distance)), key=lambda p: distance[p])
    tokens = sorted(
        ((kl, text, i) for text in run["texts"] for i, kl in enumerate(text["kl"])), key=lambda item: -item[0],
    )[:8]
    dropped = run.get("dropped") or []
    return {
        "pair": {"base": run["base"], "other": run["other"]},
        "texts": run["texts_name"], "num_texts": run["num_texts"], "tokens_compared": run["num_tokens"],
        "read_as": _read_as(run["chat_template"]),
        "dropped_texts": {"count": len(dropped), "first_reason": dropped[0]["reason"]} if dropped else None,
        "positions": f"0 to {run['num_layers']} (0 the embeddings, i layer i-1's output), one value each below",
        "distance": [_round(v) for v in run["distance"]],
        "cka": [_round(v) for v in run["cka"]],
        "cka_chance": [_round(v) for v in run["cka_chance"]],
        "procrustes": [_round(v) for v in run["procrustes"]],
        "largest_distance": {"position": peak, "distance": _round(distance[peak])},
        "lowest_cka": _lowest(run["cka"], "cka"), "lowest_procrustes": _lowest(run["procrustes"], "procrustes"),
        "halves_differ_by_at_most": {key: _halves_gap(run["halves"], key) for key in ("distance", "cka", "procrustes")},
        "next_token": {"mean_kl": _round(run["kl"], 4), "kl_on_each_half": [_round(v, 4) for v in run["half_kl"]],
                       "top_prediction_agrees": _round(run["top1_agreement"])},
        "most_divergent_tokens": [_divergent_token(kl, text, i) for kl, text, i in tokens],
        "run_id": run.get("run_id"),
        "note": "Positions are residual stream positions (0 the embeddings, i layer i-1's output). distance: the two models' "
                "activations of the same token, apart by this much of the activations' spread (0 identical, ~1.4 unrelated). "
                "cka and procrustes are 1 when one model's activations are a rotation and scaling of the other's; quote cka "
                "next to cka_chance (randomly paired tokens: high when there are few tokens for the model's width). A profile "
                "counts where the two halves of the texts agree (halves_differ_by_at_most; null: not kept for a model this "
                "wide). KL is KL(other ‖ base), nats per token. most_divergent_tokens: the tokens with the largest KL, each "
                "with the text up to and including it (context), what the text really has next (text_continues_with) and each "
                "model's top prediction with its probability there; same_top_prediction means the models' top word is the same: "
                "the KL there comes from how sure each is of it (compare the two probabilities) or, when those are close too, "
                "from the rest of the distribution, which this result doesn't list. Opened on the Model Diff page; "
                "diff_directions decomposes one position",
    }


def _divergent_token(kl: float, text: dict, i: int) -> dict:
    tokens = text["tokens"]

    def prob(side: str):
        values = text.get(f"{side}_prob") or []
        return _round(values[i]) if i < len(values) else None

    return {
        "context": _cut("".join(tokens[max(0, i - 12):i + 1]), 90), "text_continues_with": tokens[i + 1] if i + 1 < len(tokens) else None,
        "kl": _round(kl), "base_predicts": [text["base_top"][i], prob("base")], "other_predicts": [text["other_top"][i], prob("other")],
        "same_top_prediction": text["base_top"][i] == text["other_top"][i],
    }


async def run_diff_layers(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.diff import run_layers_for
    from api.schemas.diff import LayersResponse

    body = await _diff_layers_request(db, user, args)
    run = LayersResponse.model_validate(await run_layers_for(db, user, body)).model_dump(mode="json")
    return ToolOutcome(_diff_layers_summary(run), chip=f"Diff layers · {_short(run['other_name'])}", result={
        "page": "diff", "data": {"run": run, "texts": body.texts.model_dump(mode="json")},
    })


async def _diff_directions_request(db: Session, user: User, args: dict):
    from api.schemas.diff import DirectionsRequest

    base, other = await _diff_pair(db, user, args)
    layer = _int(args, "layer", 0, None, "layer")
    return DirectionsRequest(base=base, other=other, texts=await _diff_texts(db, user, args), layer=layer, chat_template=bool(args.get("chat_template")))


async def quote_diff_directions(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    from api.diff import resolve_pair
    from core.diff.budget import CONTROL_DIRECTIONS, TESTED_COMPONENTS

    body = await _diff_directions_request(db, user, args)
    pair = await resolve_pair(db, user, body.base, body.other)
    if body.layer > pair.specs.layers:
        _bad(f"layer is a residual stream position, 0 to {pair.specs.layers}")
    estimate = await _diff_estimate(db, user, "directions", body.base, body.other, body.chat_template, texts=body.texts)
    return RunQuote(
        "Find the directions two models differ along",
        [["Pair", _pair_name(body.base, body.other)], ["At", _layer_text(body.layer)],
         ["Texts", f"{_texts_name(body.texts)} ({estimate['num_texts']}), {_read_as(body.chat_template)}"],
         ["Tested", f"the {TESTED_COMPONENTS} largest components, each against {CONTROL_DIRECTIONS} random directions"]],
        estimate["estimated_cost"], note="Charged by its size when it ends", chip=f"Diff directions · {_layer_text(body.layer)}",
    )


def _context_text(context: dict) -> str:
    before = "".join(context["before"])[-60:]
    return f"{before}[{context['token']}]{''.join(context['after'])}"


def _diff_directions_summary(run: dict) -> dict:
    test = run["test"]
    tested = {t["index"]: t for t in test["components"]}
    components = []
    for c in run["components"]:
        entry = {"component": c["index"], "share": _round(c["share"]), "cosine_with_mean_difference": _round(c["mean_cosine"]),
                 "highest_tokens": [_context_text(x) for x in c["high"][:4]], "lowest_tokens": [_context_text(x) for x in c["low"][:3]]}
        if c["index"] in tested:
            t = tested[c["index"]]
            controls = [x["closed"] for x in t["controls"] if x["closed"] is not None]
            entry["closed"] = _round(t["closed"])
            entry["controls_closed"] = [_round(v) for v in controls]
            # Closing nothing (or making predictions worse, only less so than random directions) beats no one
            entry["beats_every_control"] = t["closed"] is not None and t["closed"] > 0 and bool(controls) and all(t["closed"] > v for v in controls)
        components.append(entry)
    out = {
        "pair": {"base": run["base"], "other": run["other"]}, "position": run["layer"], "at": _layer_text(run["layer"]),
        "texts": run["texts_name"], "fit_tokens": run["fit_tokens"], "held_out_tokens": run["test_tokens"],
        "relative_difference": _round(run["relative_difference"]), "mean_share": _round(run["mean_share"]),
        "components": components,
        "held_out_kl": {"base_unchanged": _round(test["kl_base"], 4), "whole_difference_added": _round(test["kl_full"], 4),
                        "full_closed": _round(test["full_closed"]),
                        f"top_{test['joint']['count']}_together_closed": _round(test["joint"]["closed"])},
        "top_prediction_agrees": {"base_unchanged": _round(test["agreement_base"]), "whole_difference_added": _round(test["agreement_full"])},
        "run_id": run.get("run_id"),
        "note": "share: a component's share of the mean squared difference between the models at this position (fit on half the texts). "
                "The token in brackets is where the difference lies furthest along it. closed: the share of the held-out KL(other ‖ base) "
                "removed by adding the component to the base model, each token getting its own difference along it (negative: the edit "
                "moved predictions further from the other model's); controls_closed is the same amounts along random directions, and "
                "full_closed the ceiling (the whole difference added). A component matters only where beats_every_control: it closes "
                "something and more than every control. The top components together (top_N_together_closed) have no control of "
                "their own: read it against full_closed, not as a tested claim. Opened in the Model Diff page's directions view",
    }
    return out


async def run_diff_directions(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.diff import run_directions_for
    from api.schemas.diff import DirectionsResponse

    body = await _diff_directions_request(db, user, args)
    run = DirectionsResponse.model_validate(await run_directions_for(db, user, body)).model_dump(mode="json")
    out = _diff_directions_summary(run)
    return ToolOutcome(out, chip=f"Diff directions · {_layer_text(run['layer'])}", result={
        "page": "diff", "data": {"response": run, "texts": body.texts.model_dump(mode="json")},
    })


async def _diff_patch_request(db: Session, user: User, args: dict):
    from api.schemas.diff import PatchRequest
    from core.diff.budget import DONORS, MAX_PROMPT_CHARS, PATCH_KINDS

    base, other = await _diff_pair(db, user, args)
    donor, kind = args.get("donor") or "other", args.get("kind") or "resid"
    if donor not in DONORS:
        _bad(f"donor is one of: {', '.join(DONORS)}")
    if kind not in PATCH_KINDS:
        _bad(f"kind is one of: {', '.join(PATCH_KINDS)}")
    prompt = _text(args, "prompt", "prompt", limit=MAX_PROMPT_CHARS)
    return PatchRequest(base=base, other=other, prompt=prompt, donor=donor, kind=kind, chat_template=bool(args.get("chat_template")))


_PATCH_KIND_NAMES = {"resid": "the residual stream entering each layer", "attn": "each layer's attention output", "mlp": "each layer's MLP output"}


async def quote_diff_patch(db: Session, user: User, ctx: ToolContext, args: dict) -> RunQuote:
    body = await _diff_patch_request(db, user, args)
    estimate = await _diff_estimate(db, user, "patch", body.base, body.other, body.chat_template, prompt=body.prompt)
    donor, recipient = (body.other, body.base) if body.donor == "other" else (body.base, body.other)
    return RunQuote(
        "Patch one model into the other",
        [["From", _model_name(donor)], ["Into", _model_name(recipient)], ["Patched", _PATCH_KIND_NAMES[body.kind]],
         ["Prompt", _cut(body.prompt)]],
        estimate["estimated_cost"], note="Charged by its size when it ends", chip=f"Diff patch · {_model_name(body.other)}",
    )


def _diff_patch_summary(run: dict) -> dict:
    base_kl = run["kl_base"]
    cells = sorted(
        ((value, layer, position) for layer, row in enumerate(run["grid"]) for position, value in enumerate(row)),
        key=lambda cell: cell[0],
    )[:10]
    out = {
        "run_id": run.get("run_id"),
        "pair": {"base": run["base"], "other": run["other"]}, "donor": run["donor"], "patched": _PATCH_KIND_NAMES[run["kind"]],
        "prompt_tokens": len(run["tokens"]), "kl_unpatched": _round(base_kl, 4),
        "donor_predicts": run["predictions"]["donor"][:3], "recipient_predicts": run["predictions"]["recipient"][:3],
        "lowest_kl_cells": [
            {"layer": layer, "position": position, "token": run["tokens"][position], "kl": _round(value, 4),
             "closed": _round(1 - value / base_kl) if base_kl > 1e-6 else None}
            for value, layer, position in cells
        ],
        "all_positions_by_layer": [_round(v, 4) for v in run["all_positions"]],
        "note": "Values are KL(donor ‖ patched recipient) at the prompt's last position, in nats; kl_unpatched is the recipient "
                "left alone. closed is the share of it a patch removes. all_positions_by_layer patches a whole layer: for the "
                "residual stream that runs the donor up to the layer and the recipient after it. With kl_unpatched near 0 the "
                "models already agree on this prompt and the cells mean little. Opened in the Model Diff page's patch view",
    }
    return out


async def run_diff_patch(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from api.diff import run_patch_for
    from api.schemas.diff import PatchResponse

    body = await _diff_patch_request(db, user, args)
    run = PatchResponse.model_validate(await run_patch_for(db, user, body)).model_dump(mode="json")
    out = _diff_patch_summary(run)
    return ToolOutcome(out, chip=f"Diff patch · {_short(run['other_name'])}", result={"page": "diff", "data": {"response": run}})


# Stored runs: any kind read again as its run tool reports it (get_run), and saved (save_run)

async def _followed(db: Session, user: User, kept, kind: str) -> Optional[dict]:
    """The run a stored follow-up was made from, when it can still be read (free), else None."""
    from services.runs import store

    parent = kept.info.get("parent") or ((kept.inputs or {}).get("job_id") if kind == "circuit" else None)
    if not parent:
        return None
    try:
        return (await store.load(db, user.id, parent, kind=kind)).doc
    except (store.RunNotFound, store.RunGone):
        return None


def _stored_probe(db: Session, user: User, kept, sweep: Optional[dict]) -> dict:
    """
    The probe a stored Probe Lab follow-up ran with, as _probe_facts gives one: the saved probe
    its request names while the user still has it, else the sweep's own probe, which the page sent
    with the request (its labels are the sweep's dataset's).
    """
    from models.database import Probe

    inputs, doc = kept.inputs or {}, kept.doc
    probe_id = inputs.get("probe_id")
    if probe_id is not None:
        row = db.query(Probe).filter(Probe.id == probe_id, Probe.user_id == user.id).first()
        if row is not None:
            return _probe_facts(row)
    spec = inputs.get("probe") if isinstance(inputs.get("probe"), dict) else {}
    names = ((sweep or {}).get("dataset") or {}).get("label_names")
    return {
        "id": probe_id, "name": "a saved probe that has since been deleted" if probe_id is not None else "the sweep's probe (not a saved one)",
        "layer": doc.get("layer", spec.get("layer")), "pooling": doc.get("pooling", spec.get("pooling")),
        "method": doc.get("method", spec.get("method")),
        "labels": [str(n) for n in names] if isinstance(names, list) and len(names) == 2 else ["label 0", "label 1"],
        "score_std": None, "label_means": None,
    }


def _stored_sae(inputs: dict) -> Optional[str]:
    """The SAE key of a stored run's request: its `sae` reference, or the SAE page's own fields (None: an SAE no key names)."""
    from core.assistant.pages import sae_key

    ref = inputs.get("sae")
    if isinstance(ref, dict) and ref.get("kind") in ("ozera", "external"):
        return sae_key(ref)
    if inputs.get("sae_id"):
        return f"external:{inputs['sae_id']}"
    if inputs.get("model") in ("nano", "mini") and inputs.get("layer") is not None and (inputs.get("activation_type") or "residual") == "residual":
        return f"ozera:{inputs['model']}:{inputs['layer']}"
    return None


async def _read_analysis(db: Session, user: User, kept) -> dict:
    """A stored SAE analysis as analyze_sae reports one, with its features' stored explanations where they can be read."""
    from services.runs import kinds

    inputs = kept.inputs or {}
    key = _stored_sae(inputs)
    model, labels = None, {}
    if key is not None:
        try:
            _, _, _, model = _sae_target(db, user, {"sae": key})
            strongest = sorted(kept.doc.get("top_features") or [], key=lambda f: -(f.get("activation") or 0))[:STRONGEST_FEATURES]
            labels, _ = await _analysis_labels(db, user, model, key, [f["feature_id"] for f in strongest if "feature_id" in f])
        except Exception:
            # The SAE is no longer in the user's list, or its atlas can't be reached: the analysis reads without them
            labels = {}
    summary = _analysis_summary(kept.doc, key or kinds._sae_name(inputs), model, labels=labels)
    summary["text"] = _cut(inputs.get("text") if isinstance(inputs.get("text"), str) else None, SUMMARY_TEXT_CHARS)
    if key is None:
        # No feature page for an SAE without a key
        summary.pop("feature_link_format", None)
        for pair in summary.get("strongest_pairs") or []:
            pair.pop("link", None)
    return summary


def _sae_compare_summary(doc: dict, view: Optional[str]) -> dict:
    """A comparison of two SAEs on one text (the SAE page's compare view) for Claude, from the SAE service's response as it arrived."""
    if view == "layers":
        matrix = doc.get("cka_matrix") or []
        layers_a, layers_b = doc.get("layers_a") or [], doc.get("layers_b") or []
        nearest = []
        for i, row in enumerate(matrix):
            scored = [(v, j) for j, v in enumerate(row) if isinstance(v, (int, float))]
            if scored:
                value, j = max(scored)
                nearest.append({"layer_a": layers_a[i] if i < len(layers_a) else i, "layer_b": layers_b[j] if j < len(layers_b) else j, "cka": _round(value)})
        return {
            "view": "layers", "tokens": doc.get("num_tokens"),
            "a": {"model": doc.get("model_a"), "activation": doc.get("activation_type_a"), "layers": layers_a},
            "b": {"model": doc.get("model_b"), "activation": doc.get("activation_type_b"), "layers": layers_b},
            "cka_a_by_b": [[_round(v) for v in row[:40]] for row in matrix[:40]],
            "nearest_layer_of_b": nearest[:40],
            "note": "cka_a_by_b[i][j]: linear CKA between a's i-th layer and b's j-th on this one text's tokens (1: the same up to "
                    "rotation and scaling). With few tokens CKA runs high for any two layers, and nothing here has a baseline: say so",
        }
    matches = doc.get("top_matches") or []
    return {
        "view": "features", "tokens": doc.get("num_tokens"), "a": doc.get("sae_a"), "b": doc.get("sae_b"),
        "cka": _round(doc.get("cka_score")), "overall_similarity": _round(doc.get("overall_similarity")),
        "matched_features": doc.get("matched_features"), "unmatched_a": doc.get("unmatched_a"), "unmatched_b": doc.get("unmatched_b"),
        "top_matches": [
            {"feature_a": m.get("feature_a"), "feature_b": m.get("feature_b"), "similarity": _round(m.get("similarity")),
             "method": m.get("method"), "shared_tokens": (m.get("shared_tokens") or [])[:6]}
            for m in matches[:15] if isinstance(m, dict)
        ],
        "active_only_in_a": (doc.get("divergent_features_a") or [])[:12], "active_only_in_b": (doc.get("divergent_features_b") or [])[:12],
        "note": "Two SAEs on one text. cka: linear CKA between their activations on its tokens. A match pairs a feature of a with one "
                "of b by decoder cosine (SAEs of the same width of model) or by how their activations correlate over this text's "
                "tokens (method says which); a feature number means nothing across SAEs. overall_similarity is the page's own blend "
                "of the two, with no baseline. One short text: correlations over a few tokens are weak evidence",
    }


async def _read_sweep(db: Session, user: User, kept) -> dict:
    return _sweep_summary(kept.doc)


async def _read_geometry(db: Session, user: User, kept) -> dict:
    return _geometry_summary(kept.doc)


async def _read_attribution(db: Session, user: User, kept) -> dict:
    return _attribution_summary(kept.doc, every_head=True)


async def _read_diff(db: Session, user: User, kept) -> dict:
    view = kept.info.get("view")
    summarize = {"layers": _diff_layers_summary, "directions": _diff_directions_summary}.get(view, _diff_patch_summary)
    return {"view": view, **summarize(kept.doc)}


async def _read_text_generation(db: Session, user: User, kept) -> dict:
    return _text_generation_summary(kept.doc)


def _read_probe_run(summarize: Callable[[dict, dict], dict]):
    async def read(db: Session, user: User, kept) -> dict:
        return summarize(kept.doc, _stored_probe(db, user, kept, await _followed(db, user, kept, "sweep")))

    return read


async def _read_probe_sae(db: Session, user: User, kept) -> dict:
    probe = _stored_probe(db, user, kept, await _followed(db, user, kept, "sweep"))
    return _comparison_summary(kept.doc, _stored_sae(kept.inputs or {}) or "", probe)


async def _read_generalization(db: Session, user: User, kept) -> dict:
    return _generalize_summary(kept.doc)


async def _read_geometry_steer(db: Session, user: User, kept) -> dict:
    return _geometry_steer_summary(kept.doc)


async def _read_geometry_sae(db: Session, user: User, kept) -> dict:
    return _geometry_sae_summary(kept.doc, _stored_sae(kept.inputs or {}) or "")


async def _read_verify(db: Session, user: User, kept) -> dict:
    return _verify_summary(kept.doc, await _followed(db, user, kept, "attribution"), kept.info.get("parent"))


async def _read_component_ablation(db: Session, user: User, kept) -> dict:
    return _ablate_components_summary(kept.doc, kept.info.get("parent"))


async def _read_continuation(db: Session, user: User, kept) -> dict:
    return _continuation_summary(kept.doc, (kept.inputs or {}).get("model"))


async def _read_circuit(db: Session, user: User, kept) -> dict:
    from services.assistant_tools import circuit_brief

    # The worker's graph as it was written: its job's ID is the run's
    return circuit_brief({**kept.doc, "job_id": kept.info.get("id")})


async def _read_intervention(db: Session, user: User, kept) -> dict:
    return _intervention_summary(kept.doc, await _followed(db, user, kept, "circuit"))


async def _read_sae_compare(db: Session, user: User, kept) -> dict:
    return _sae_compare_summary(kept.doc, kept.info.get("view"))


# One reader per kind the store holds (services/runs/kinds.py), each built on the summary function of the run tool that makes that kind
READERS: dict[str, Callable[[Session, User, object], Awaitable[dict]]] = {
    "sweep": _read_sweep, "geometry": _read_geometry, "attribution": _read_attribution, "diff": _read_diff,
    "generation": _read_text_generation,
    "probe_score": _read_probe_run(_score_summary), "probe_steer": _read_probe_run(_steer_summary),
    "probe_ablate": _read_probe_run(_ablate_summary), "probe_sae": _read_probe_sae, "probe_generalize": _read_generalization,
    "geometry_steer": _read_geometry_steer, "geometry_sae": _read_geometry_sae,
    "attribution_verify": _read_verify, "attribution_ablate": _read_component_ablation,
    "continuation": _read_continuation, "circuit": _read_circuit, "circuit_intervene": _read_intervention,
    "sae_analyze": _read_analysis, "sae_compare": _read_sae_compare,
}

_OPENED = re.compile(r"\.? ?Opened (?:in|on) [^.]*\.?$")


async def read_stored(db: Session, user: User, run_id: str) -> tuple[dict, dict, bool]:
    """
    One of the user's stored runs, of any kind, by its ID: (what lists show of it, its summary
    as its run tool reports one, whether it is kept in the account or only in memory). Free: read
    from the account, no GPU and no charge.

    Raises:
        store.RunNotFound: no such run of this user
        store.RunGone: it expired, or its parts are missing
    """
    from services.runs import captures, store

    try:
        kept = await store.load(db, user.id, run_id)
    except store.RunNotFound:
        # A generation with visualizations is no one document: its capture is read (a missing ID is not found there either)
        try:
            capture = await captures.open(db, user.id, run_id)
        except captures.TextOnly:
            raise store.RunNotFound() from None
        shown = capture.summary()
        meta = shown.get("metadata") or {}
        summary = _generation_summary(run_id, shown.get("model"), {**meta, "text": meta.get("generated_text")})
        summary["prompt"] = _cut(shown.get("prompt"), SUMMARY_TEXT_CHARS)
        summary["attention"] = {"kept": "kept", "dropped": "no longer kept (the rest of the generation is)"}.get(capture.attention_state, "none captured")
        summary["note"] = "A generation with visualizations: get_activation reads each position's top predictions, its logit lens and attribution, and a head's attention"
        return capture.info, summary, capture.kept
    kind = kept.info.get("kind")
    if kind not in READERS:
        raise store.RunNotFound()
    # A result written before its ID was minted has none inside
    kept = type(kept)(kept.info, {**kept.doc, "run_id": kept.info.get("id")}, kept.inputs, kept.kept)
    summary = await READERS[kind](db, user, kept)
    if isinstance(summary.get("note"), str):
        # Reading a run opens nothing: where its run tool's result opened isn't true of this read
        summary = {**summary, "note": _OPENED.sub("", summary["note"])}
    return kept.info, summary, kept.kept


def storage_mb(used: int, limit: int) -> dict:
    """What an account stores against its limit, in MB (a million bytes, as the Storage tab counts)."""
    from services.credit_service import MB

    return {"used_mb": round(used / MB, 2), "limit_mb": round(limit / MB, 2)}


def _size(n: int) -> str:
    """A run's size as the Storage tab prints one (a small run is kilobytes, not 0.0 MB)."""
    return f"{max(1, round(n / 1000)):,} KB" if n < 1_000_000 else f"{n / 1_000_000:,.1f} MB"


def _storage_full(db: Session, user: User, needs: Optional[int] = None) -> ToolOutcome:
    """Why a save didn't happen, with what the account uses, its limit and both ways out (nothing fails, nothing is deleted)."""
    from services.credit_service import MB, SAVED_BYTES_PER_USD
    from services.runs import usage

    used, limit = usage.used_and_limit(db, user.id)
    needed = f", and this run takes {_size(needs)}" if needs else ""
    return ToolOutcome({
        "saved": False,
        "error": f"Not saved: the user's storage is full ({usage._mb(used)} of {usage._mb(limit)} used{needed}). Nothing was changed or "
                 f"deleted. Two ways out, both the user's to take: delete saved runs, saved probes or chats (Settings → Storage lists "
                 f"what is stored), or buy credits (every $1 bought adds {SAVED_BYTES_PER_USD // MB} MB of storage)",
        "storage": {**storage_mb(used, limit), **({"this_run_mb": round(needs / MB, 2)} if needs else {})},
    }, error=True, chip="Save run · storage full")


def _save_run_request(db: Session, user: User, args: dict) -> dict:
    """
    What save_run would do, checked: {"given": the run whose ID was given, "root": the run that
    is saved (the run it follows, for a follow-up: a run is saved with its follow-ups, as one),
    "name": the new name or "", "unsaved": the tree's rows still to save, "counted": what they
    count for against the limit}. Raises HTTPException with the reason when there is nothing to save.
    """
    from services.runs import store, usage

    run_id = (args.get("run_id") or "").strip()
    name = " ".join(str(args.get("name") or "").split())
    if len(name) > 200:
        _bad("A run's name is at most 200 characters")
    try:
        given = store.get_info(db, user.id, run_id)
    except store.RunNotFound:
        raise HTTPException(status_code=404, detail="No run with that run_id among the user's stored runs: it was deleted, it couldn't be "
                                                    "stored, or the ID is wrong (get_run with \"\" lists the runs they have)")
    if given["status"] != "stored":
        gone = "expired (a run is kept 30 days unless it is saved before then)" if given["status"] == "expired" else "can't be read any more"
        _bad(f"That run {gone}: only a record of it is left, so there is nothing to save. Running it again makes a new one")
    try:
        root = store.get_info(db, user.id, given["parent"]) if given.get("parent") else given
        _, tree = store._tree(db, user.id, root["id"])
    except (store.RunNotFound, store.RunGone):
        raise HTTPException(status_code=404, detail="The run that one follows can't be read any more, so it can't be saved")
    unsaved = [r for r in tree if not r.pinned]
    if not unsaved and (not name or name == given["title"]):
        _bad(f"That run is already saved as {given['title']!r}: nothing to do (give a name to rename it)")
    return {"given": given, "root": root, "name": name, "unsaved": unsaved, "follow_ups": max(0, len(tree) - 1),
            "counted": sum(usage.run_counted(r) for r in unsaved)}


async def quote_save_run(db: Session, user: User, ctx: ToolContext, args: dict) -> "RunQuote | ToolOutcome":
    from core.assistant.pages import PAGES
    from services.runs import usage

    plan = _save_run_request(db, user, args)
    given, root, name = plan["given"], plan["root"], plan["name"]
    if plan["unsaved"]:
        used, limit = usage.used_and_limit(db, user.id)
        if used + plan["counted"] > limit:
            return _storage_full(db, user, plan["counted"])
    page = PAGES[root["page"]].title if root.get("page") in PAGES else "its page"
    details = [["Run", f"{root['title']} · {page}"]]
    if plan["follow_ups"]:
        details.append(["With", f"its {plan['follow_ups']} follow-up{'' if plan['follow_ups'] == 1 else 's'}"])
    if given["id"] != root["id"]:
        details.append(["Given", f"{given['title']}, which follows it (they are saved together)"])
    if name and name != given["title"]:
        details.append(["Name", name])
    if plan["unsaved"]:
        details.append(["Storage", f"{_size(plan['counted'])} of your limit"])
        return RunQuote("Save a run", details, 0.0, note="Free; kept until you delete it", chip=f"Save run · {_short(name or root['title'])}")
    return RunQuote("Rename a saved run", details, 0.0, note="Free", chip=f"Rename run · {_short(name)}")


async def run_save_run(db: Session, user: User, ctx: ToolContext, args: dict) -> ToolOutcome:
    from services.runs import store, usage

    plan = _save_run_request(db, user, args)
    given, root, name = plan["given"], plan["root"], plan["name"]
    # Saved first: a save that doesn't fit changes nothing, the name included
    try:
        saved = store.save(db, user.id, root["id"])
    except usage.StorageFull:
        return _storage_full(db, user, plan["counted"])
    except (store.RunNotFound, store.RunGone):
        raise HTTPException(status_code=404, detail="That run has just expired or been deleted: nothing was saved")
    renamed = store.rename(db, user.id, given["id"], name) if name and name != given["title"] else None
    title = (renamed or given)["title"]
    used, limit = usage.used_and_limit(db, user.id)
    out = {
        "saved": bool(saved["saved"]), "run_id": root["id"], "name": renamed["title"] if renamed and given["id"] == root["id"] else saved["title"],
        "kept": "until the user deletes it (it no longer expires)", "follow_ups_saved_with_it": plan["follow_ups"],
        "storage": storage_mb(used, limit),
        "note": "Saved in the user's account: it counts against their storage, and only they can unsave or delete it (its page's "
                "Runs list, or Settings → Storage). Nothing was run or charged",
    }
    if given["id"] != root["id"]:
        out["given"] = {"run_id": given["id"], "name": title,
                        "note": "The run whose ID was given follows the saved one: a run and its follow-ups are saved as one"}
    # Its row in the chat opens it (a comparison of SAEs opens on no page)
    opens = {"id": given["id"], "page": given["page"]} if given.get("page") and given["kind"] != "sae_compare" else None
    return ToolOutcome(out, chip=f"{'Saved' if plan['unsaved'] else 'Renamed'} run · {_short(title)}", run=opens)


Quote = Callable[[Session, User, ToolContext, dict], Awaitable[RunQuote]]
Run = Callable[[Session, User, ToolContext, dict], Awaitable[ToolOutcome]]

RUNS: dict[str, tuple[Quote, Run]] = {
    "ablate_components": (quote_ablate_components, run_ablate_components),
    "ablate_probe": (quote_ablate_probe, run_ablate_probe),
    "analyze_sae": (quote_analyze_sae, run_analyze_sae),
    "build_atlas": (quote_build_atlas, run_build_atlas),
    "compare_probe_sae": (quote_compare_probe_sae, run_compare_probe_sae),
    "diff_directions": (quote_diff_directions, run_diff_directions),
    "diff_layers": (quote_diff_layers, run_diff_layers),
    "diff_patch": (quote_diff_patch, run_diff_patch),
    "explain_feature": (quote_explain_feature, run_explain_feature),
    "generalize_probes": (quote_generalize_probes, run_generalize_probes),
    "generate": (quote_generate, run_generate),
    "generation_test": (quote_generation_test, run_generation_test),
    "geometry_sae": (quote_geometry_sae, run_geometry_sae),
    "intervene_circuit": (quote_intervene_circuit, run_intervene_circuit),
    "run_attribution": (quote_run_attribution, run_run_attribution),
    "run_geometry": (quote_run_geometry, run_run_geometry),
    "run_patching": (quote_run_patching, run_run_patching),
    "save_probe": (quote_save_probe, run_save_probe),
    "save_run": (quote_save_run, run_save_run),
    "score_probe": (quote_score_probe, run_score_probe),
    "start_autointerp_job": (quote_start_autointerp_job, run_start_autointerp_job),
    "steer_geometry": (quote_steer_geometry, run_steer_geometry),
    "steer_probe": (quote_steer_probe, run_steer_probe),
    "test_hypothesis": (quote_test_hypothesis, run_test_hypothesis),
    "trace_circuit": (quote_trace_circuit, run_trace_circuit),
    "train_probe": (quote_train_probe, run_train_probe),
    "verify_attribution": (quote_verify_attribution, run_verify_attribution),
}


def _error(e: HTTPException) -> ToolOutcome:
    detail = str(e.detail)
    if e.status_code == 402 or "INSUFFICIENT_CREDITS" in detail or "Insufficient credits" in detail:
        detail = "The user's balance doesn't cover this run"
    return ToolOutcome({"error": detail}, error=True)


async def quote(name: str, ctx: ToolContext, args: dict) -> "RunQuote | ToolOutcome":
    """A run's price for the approval card, or the error that keeps it from running (nothing runs or is charged)."""
    if name not in RUNS:
        return ToolOutcome({"error": f"There's no run tool named {name}"}, error=True)
    db = SessionLocal()
    # In a thread, a few at a time: several runs are priced together, or after one whose price had to wait.
    # Outside the try: when no connection comes free, an Allow keeps its card
    await tokenization.reconnect(db)
    try:
        user = db.get(User, ctx.user_id)
        if user is None:
            return ToolOutcome({"error": "Not signed in"}, error=True)
        return await RUNS[name][0](db, user, ctx, args)
    except HTTPException as e:
        return _error(e)
    except (ValueError, TypeError) as e:
        logger.warning("Assistant run %s got bad input: %s", name, e)
        return ToolOutcome({"error": "Bad input to this run"}, error=True)
    finally:
        db.close()


async def run(name: str, ctx: ToolContext, args: dict) -> ToolOutcome:
    """Run an approved run as the user, through its page's route function; reports what its service charged."""
    from services.credit_service import recording_charges

    if name not in RUNS:
        return ToolOutcome({"error": f"There's no run tool named {name}"}, error=True)
    db = SessionLocal()
    with recording_charges() as charges:
        try:
            # In a thread, a few at a time: approved runs start together
            await tokenization.reconnect(db)
            user = db.get(User, ctx.user_id)
            if user is None:
                outcome = ToolOutcome({"error": "Not signed in"}, error=True)
            else:
                outcome = await RUNS[name][1](db, user, ctx, args)
        except HTTPException as e:
            outcome = _error(e)
        except (ValueError, TypeError) as e:
            logger.warning("Assistant run %s got bad input: %s", name, e)
            outcome = ToolOutcome({"error": "Bad input to this run"}, error=True)
        except Exception:
            # A fault here, not the caller's. What the run's service had charged by then is still reported below
            logger.exception("Assistant run %s failed", name)
            outcome = ToolOutcome({"error": "This run failed on Ozera's side (not because of its input): don't call it again this "
                                            "turn. charged_usd is what it had been charged when it failed (0: nothing). Say both, "
                                            "and that the same run started from its page may fail the same way"}, error=True)
        finally:
            db.close()
    charged = round(-sum(charges), 4)
    outcome.charged = charged
    if isinstance(outcome.content, dict):
        outcome.content = {**outcome.content, "charged_usd": charged}
        opened = OPENS_IN.get(name)
        if opened and not outcome.error:
            page, view = opened
            # Where its full result opened, as the link to end the report with
            outcome.content["opened"] = f"[{PAGES[page].title}](ozera:page/{page})" + (f", {view}" if view else "")
    return outcome


# Where each run's full result opens: (page, the view in words)
OPENS_IN: dict[str, tuple[str, str]] = {
    "generate": ("generate", ""), "analyze_sae": ("sae", "Analyze view"),
    "train_probe": ("probes", "sweep view"), "save_probe": ("probes", "saved probes"), "score_probe": ("probes", "score view"),
    "steer_probe": ("probes", "steer view"), "ablate_probe": ("probes", "ablate view"), "generalize_probes": ("probes", "generalize view"),
    "compare_probe_sae": ("probes", "SAE view"),
    "run_geometry": ("geometry", "shape view"), "steer_geometry": ("geometry", "steer view"), "geometry_sae": ("geometry", "SAE view"),
    "build_atlas": ("geometry", "atlas view"),
    "run_attribution": ("attribution", "sweep view"), "verify_attribution": ("attribution", "verify view"),
    "ablate_components": ("attribution", "ablate view"), "run_patching": ("attribution", "continuation view"),
    "trace_circuit": ("circuits", "graph view"), "intervene_circuit": ("circuits", "intervene view"),
    "diff_layers": ("diff", "layers view"), "diff_directions": ("diff", "directions view"), "diff_patch": ("diff", "patch view"),
    "explain_feature": ("sae", "the feature's page in the browse view"), "test_hypothesis": ("sae", "the feature's page in the browse view"),
    "generation_test": ("sae", "the feature's page in the browse view"), "start_autointerp_job": ("sae", "Autointerp view"),
}
