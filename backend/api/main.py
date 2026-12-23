"""
FastAPI application for Ozera inference API.

Supports both local and Modal cloud inference based on INFERENCE_MODE env var.
"""

# Load environment variables BEFORE any other imports
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException, Depends, Path, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from typing import Optional
from slowapi.errors import RateLimitExceeded
from contextlib import asynccontextmanager
import asyncio
import gzip
import logging
import sys
import os
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

logger = logging.getLogger(__name__)

# First of all, before anything can read an answer from Modal: what one may be made of
from services import worker_answers  # noqa: F401
from inference import ModelLoader
from services.inference_router import get_inference_router
from services.custom_models import resolve_model
from services.model_specs import model_specs
from services.blobstore import check_configured as check_blobstore
from services.maintenance import run_maintenance
from services.runs.usage import StorageFull
from core.activation_limits import ActivationLimitError, check_fits_context
from core.open_source import OPEN_SOURCE_MODELS
from services.credit_service import (
    calculate_inference_cost,
    charge_uncommitted,
    check_sufficient_balance,
    get_credit_balance,
    InsufficientBalanceError,
)
from services import tokenization
from services.runs import captures, store as run_store
from api.datasets import router as datasets_router
from api.training import router as training_router
from api.auth import router as auth_router
from api.credits import router as credits_router
from api.payments import router as payments_router
from api.webhooks import router as webhooks_router
from api.patching import router as patching_router
from api.attribution import router as attribution_router
from api.circuits import router as circuits_router
from api.diff import router as diff_router
from api.export import router as export_router
from api.sae import router as sae_router
from api.probes import monitor_probe, router as probes_router
from api.geometry import router as geometry_router
from api.autointerp import router as autointerp_router
from api.settings import router as settings_router
from api.assistant import router as assistant_router
from api.runs import ModelChanged, gone as run_gone, router as runs_router
from api.inputs import router as inputs_router
from api.streaming import SSE_HEADERS, billed_generation_stream, charge_up_front, keep_alive
from services.generation_control import GENERATION_ID_PATTERN, new_generation_id, request_stop, stop_key
from middleware.auth_middleware import get_current_user
from middleware.rate_limit import limiter, rate_limit_exceeded_handler
from models.database import TransactionType, User
from db import get_db
from api.account import router as account_router
from api.error_utils import CodedError, safe_detail

_app_env = os.getenv("APP_ENV", "development")

# Validate critical environment variables in production
if _app_env == "production":
    _required_env_vars = ["MODAL_WEBHOOK_SECRET", "STRIPE_SECRET_KEY", "SUPABASE_URL"]
    _missing = [v for v in _required_env_vars if not os.getenv(v)]
    if _missing:
        raise RuntimeError(f"Missing required environment variables for production: {', '.join(_missing)}")

# Where stored runs go must be configured before a run is charged, not found missing after
check_blobstore()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # The periodic work, under a database lease (services/maintenance.py): refunds for streams
    # and assistant turns cut off by a restart, expiry of stored runs, and the settling of jobs
    # whose worker never reported back (e.g. killed at its timeout)
    maintenance = asyncio.create_task(run_maintenance())
    try:
        yield
    finally:
        maintenance.cancel()


app = FastAPI(
    title="Ozera API",
    description="Text generation API for Ozera language models",
    version="1.0.0",
    lifespan=lifespan,
)

# Rate limiting
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)


async def storage_full_handler(request: Request, exc: StorageFull):
    """A save that doesn't fit the storage limit: `detail` stays a string, with `code`, what is used and the limit beside it."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail, "code": "STORAGE_FULL", "used_bytes": exc.used_bytes, "limit_bytes": exc.limit_bytes},
    )


app.add_exception_handler(StorageFull, storage_full_handler)


async def model_changed_handler(request: Request, exc: ModelChanged):
    """A follow-up of a run whose custom model has changed: `detail` stays a string, with `code` beside it."""
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail, "code": "MODEL_CHANGED"})


app.add_exception_handler(ModelChanged, model_changed_handler)


async def coded_error_handler(request: Request, exc: CodedError):
    """A refusal the frontend tells apart by `code`: `detail` stays a string, with `code` and what goes with it beside it."""
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail, "code": exc.code, **exc.extra})


app.add_exception_handler(CodedError, coded_error_handler)

# CORS middleware for frontend
_cors_origins = [
    "http://localhost:3000",
    "http://localhost:5173",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
] if _app_env == "development" else [
    "https://ozera.app",
    "https://www.ozera.app",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "Accept", "X-Requested-With"],
)


class NoIndexMiddleware:
    """Keeps the API (JSON, /docs) out of search results: the site at www.ozera.app is what's indexed.
    Plain ASGI, so streamed responses (SSE) pass through untouched."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def send_with_header(message):
            if message["type"] == "http.response.start":
                message.setdefault("headers", [])
                message["headers"] = [*message["headers"], (b"x-robots-tag", b"noindex, nofollow")]
            await send(message)

        await self.app(scope, receive, send_with_header)


app.add_middleware(NoIndexMiddleware)

# Global model loader - use absolute path relative to backend directory
BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BACKEND_DIR, "models")
model_loader = ModelLoader(models_dir=MODELS_DIR)

# Inference router for local/Modal routing
inference_router = get_inference_router(models_dir=MODELS_DIR)

# Register routers for authentication, datasets, training, credits, payments, webhooks, and the instruments
app.include_router(auth_router)
app.include_router(datasets_router)
app.include_router(training_router)
app.include_router(credits_router)
app.include_router(payments_router)
app.include_router(webhooks_router)
app.include_router(patching_router)
app.include_router(attribution_router)
app.include_router(circuits_router)
app.include_router(diff_router)
app.include_router(export_router)
app.include_router(sae_router)
app.include_router(probes_router)
app.include_router(geometry_router)
app.include_router(autointerp_router)
app.include_router(settings_router)
app.include_router(assistant_router)
app.include_router(runs_router)
app.include_router(inputs_router)
app.include_router(account_router)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., description="Text prompt to start generation")
    model: str = Field(default="nano", description="Model to use ('nano' or 'mini')")
    max_tokens: int = Field(default=200, ge=1, le=2000, description="Maximum tokens to generate")
    temperature: float = Field(default=0.8, ge=0.0, le=2.0, description="Sampling temperature")
    top_k: Optional[int] = Field(default=40, ge=1, le=100, description="Top-k sampling")
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Nucleus sampling")
    stop_at_eos: bool = Field(
        default=False,
        description="End at the model's end-of-sequence token, with max_tokens as a cap; "
                    "otherwise generate max_tokens. Either way it ends when the GPU worker's time is up",
    )
    generation_id: Optional[str] = Field(
        default=None,
        pattern=GENERATION_ID_PATTERN,
        description="Streaming only: ID to stop the generation by (POST /generate/{id}/stop); "
                    "assigned if not given",
    )
    probe_id: Optional[int] = Field(
        default=None,
        description="Streaming only: one of the user's saved probes (for this model) to score every "
                    "token with as it's generated; the scores stream as \"probe\" events",
    )


class ModelInfo(BaseModel):
    # Specs are None only for an uploaded model whose file couldn't be read (see services.model_specs)
    name: str
    parameters: Optional[int]
    layers: Optional[int]
    heads: Optional[int]
    hidden_dim: Optional[int]
    vocab_size: Optional[int]


class HealthResponse(BaseModel):
    status: str
    available_models: list[str]


@app.get("/", response_model=dict)
async def root():
    # Root endpoint
    return {
        "name": "Ozera API",
        "version": "1.0.0",
        "description": "Text generation API for Ozera language models"
    }


@app.get("/robots.txt", include_in_schema=False)
async def robots_txt():
    # The API isn't for crawlers; the site's own robots.txt is at www.ozera.app
    return Response(content="User-agent: *\nDisallow: /\n", media_type="text/plain")


@app.get("/health", response_model=HealthResponse)
async def health():
    # Health check endpoint: the server is up. It asks the database nothing, so it says nothing about it.
    return {
        "status": "healthy",
        "available_models": model_loader.list_available_models()
    }


@app.get("/models/{model_name}", response_model=ModelInfo)
async def get_model_info(
    model_name: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Get information about a specific model.

    Answered from the model registries and database (an uploaded model's specs are read
    from its file's header), so it's free and starts no GPU worker.

    Args:
        model_name: Name of the model ('nano', 'mini', or custom model name)

    Returns:
        Model information
    """
    try:
        specs = await model_specs(db, current_user.id, model_name)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=safe_detail(e, "Resource not found"))

    return ModelInfo(
        name=specs.name,
        parameters=specs.parameters,
        layers=specs.layers,
        heads=specs.heads,
        hidden_dim=specs.hidden_dim,
        vocab_size=specs.vocab_size,
    )


def _charge_before_streaming(
    db: Session, user_id: int, body: GenerateRequest, capture: Optional[dict] = None, text: Optional[dict] = None,
) -> tuple[float, str]:
    """
    Charge a streaming generation for max_tokens before it starts (settled to the tokens it
    actually uses when the stream ends, see api/streaming.py).

    Args:
        capture: For a generation whose capture will be stored, what its row holds from the start (captures.plan)
        text: For a text-only generation, the same (run_store.text_plan)

    Returns:
        (the amount charged in USD, the pending row that goes with it)
    """
    return charge_up_front(db, user_id, body.model, body.prompt, body.max_tokens, capture=capture, text=text)


@app.post("/generate/stream")
@limiter.limit("10/minute")
async def generate_stream(
    request: Request,
    body: GenerateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Generate text from a prompt with streaming (Server-Sent Events).

    Routes to local or Modal inference based on INFERENCE_MODE env var.
    Requires authentication and charges user credits: max_tokens up front, settled to the
    tokens actually used when the stream ends (see api/streaming.py). The generation can be
    stopped by the generation_id in the "start" event (POST /generate/{id}/stop). With a
    probe_id, a saved probe scores every token as it's generated ("probe" events), at no
    extra charge.

    The generation is kept in the user's account: the "done" event carries its "run_id" (GET
    /runs/{id} reads it again: its text, counts and settings) and "stored" (whether it could
    be kept). If the backend restarts mid-stream, a generation whose worker finished is
    charged for its tokens and kept; otherwise the charge is refunded.
    """
    user_id = current_user.id
    model = resolve_model(db, user_id, body.model)
    await _check_prompt_length(db, user_id, body)
    probe = await monitor_probe(db, user_id, body.probe_id, body.model) if body.probe_id is not None else None
    _check_balance(db, user_id, body)
    plan = run_store.text_plan(model, body)
    charged_usd, hold_id = _charge_before_streaming(db, user_id, body, text=plan)

    generation_id = body.generation_id or new_generation_id()
    chunks = inference_router.generate_stream(
        model=model,
        prompt=body.prompt,
        max_tokens=body.max_tokens,
        temperature=body.temperature,
        top_k=body.top_k,
        top_p=body.top_p,
        stop_at_eos=body.stop_at_eos,
        stop_key=stop_key(user_id, generation_id),
        probe=probe,
        # The worker records the text under the run's ID, for the sweeper if this process dies
        outcome_key=hold_id,
    )
    return StreamingResponse(
        billed_generation_stream(
            chunks, body.prompt, user_id, body.model, charged_usd, generation_id, hold_id=hold_id,
            text={**plan, "prompt": body.prompt},
        ),
        media_type="text/event-stream; charset=utf-8",
        headers=SSE_HEADERS,
    )


@app.post("/generate/{generation_id}/stop")
@limiter.limit("30/minute")
async def stop_generation(
    request: Request,
    generation_id: str = Path(..., pattern=GENERATION_ID_PATTERN),
    current_user: User = Depends(get_current_user),
):
    """
    Stop one of the user's streaming generations.

    The generation ends within about a second and its stream finishes as usual, with a
    "done" event whose finish_reason is "stop"; it's charged for the tokens it generated
    (and a visualization captures those). Stopping a generation that has already ended
    does nothing.
    """
    try:
        await request_stop(current_user.id, generation_id)
    except Exception:
        logger.exception("Failed to stop generation %s", generation_id)
        raise HTTPException(status_code=500, detail="Failed to stop generation")
    return {"status": "stopping", "generation_id": generation_id}


# The longest prompt a generation takes, in characters: this many for each token of the model's
# context window (English has about four to a token), on every model as many as the other pages take,
# and on none more than the longest window here gives, whatever an uploaded model says of its own
PROMPT_CHARS_PER_TOKEN = 16
MIN_PROMPT_LIMIT = 20_000
MAX_PROMPT_LIMIT = PROMPT_CHARS_PER_TOKEN * max(config.max_seq_len for config in OPEN_SOURCE_MODELS.values())


async def _check_prompt_length(db: Session, user_id: int, body: GenerateRequest) -> None:
    """Refuse a prompt many times longer than the model can read, before anything is spent on it."""
    if len(body.prompt) <= MIN_PROMPT_LIMIT:
        return
    context_len = (await model_specs(db, user_id, body.model)).max_seq_len or 0
    limit = min(max(PROMPT_CHARS_PER_TOKEN * context_len, MIN_PROMPT_LIMIT), MAX_PROMPT_LIMIT)
    if len(body.prompt) > limit:
        raise HTTPException(
            status_code=400,
            detail=f"This prompt has {len(body.prompt):,} characters; {body.model} takes at most {limit:,}. Shorten it.",
        )


def _check_balance(db: Session, user_id: int, body: GenerateRequest) -> None:
    """Refuse a generation the user couldn't pay for (estimated from max_tokens, with model-based pricing)."""
    if not check_sufficient_balance(db, user_id, generation_estimate(body)):
        raise HTTPException(
            status_code=402,
            detail="Insufficient credits. Please add more credits to continue."
        )


async def _visualized_window(db: Session, user_id: int, body: GenerateRequest) -> Optional[int]:
    """The context window a visualization has to fit in: an Ozera model's, if it's known."""
    return None if body.model in OPEN_SOURCE_MODELS else (await model_specs(db, user_id, body.model)).max_seq_len


async def _check_visualizable(db: Session, body: GenerateRequest, context_len: Optional[int]) -> None:
    """
    Refuse a visualization of an Ozera model that can't fit its context window (_visualized_window).

    Ozera models are only visualized within their context window. The worker checks too;
    checking here first starts no GPU for a request that would fail. Open-ended generation
    (stop_at_eos) is fitted to the window instead, so only the prompt has to leave room.
    """
    if context_len is None:
        return
    [prompt_tokens] = await tokenization.ozera_counts(db, [body.prompt])
    max_tokens = min(body.max_tokens, max(context_len - prompt_tokens, 1)) if body.stop_at_eos else body.max_tokens
    try:
        check_fits_context(body.model, prompt_tokens, max_tokens, context_len)
    except ActivationLimitError as e:
        raise HTTPException(status_code=400, detail=str(e))


def generation_estimate(body: GenerateRequest) -> float:
    """What a generation is checked against before it runs (its max_tokens, the prompt estimated from its words)."""
    return calculate_inference_cost(
        prompt_tokens=len(body.prompt.split()) * 2,  # Rough estimate
        generated_tokens=body.max_tokens,
        model_id=body.model,
    )


async def _capture_job(db: Session, user_id: int, body: GenerateRequest, run_id: str, plan: dict) -> captures.Job:
    """The job for a generation whose pending row was just written (where its worker writes the capture)."""
    try:
        layers = (await model_specs(db, user_id, body.model)).layers
    except FileNotFoundError:
        layers = None
    # Nothing is open across the generation
    db.commit()
    return await captures.job(user_id, run_id, body.model, plan, layers)


async def _abandon(db: Session, user_id: int, run_id: str) -> None:
    """A generation that is charged when it succeeds didn't: its pending row and whatever its worker wrote go."""
    try:
        db.rollback()
        run_store.close_stream(db, run_id)
        db.commit()
    except Exception:
        logger.exception("Couldn't remove the pending row of generation %s", run_id)
        db.rollback()
    await run_store.delete_prefix(user_id, run_id)


async def generate_with_activations_for(db: Session, current_user: User, body: GenerateRequest) -> dict:
    """
    Generate with activations as the user (the assistant's generate tool): checked, run,
    stored and charged on the tokens it used.

    Charged after it succeeds: its pending row holds no charge, and the charge and the stored
    run are written in one transaction. If this process dies first, the sweeper removes the
    row (nothing was charged, and nobody got the result).

    Returns:
        The generation's result with "activation_id" (the stored run's ID; None if it was
        stopped before generating anything) and "stored" (whether its capture was kept)

    Raises:
        HTTPException: as a route reports it
    """
    user_id = current_user.id
    model = resolve_model(db, user_id, body.model)
    await _check_prompt_length(db, user_id, body)
    context_len = await _visualized_window(db, user_id, body)
    _check_balance(db, user_id, body)
    await _check_visualizable(db, body, context_len)
    await tokenization.reconnect(db)

    plan = captures.plan(model, body)
    run_id = run_store.open_stream(db, user_id, body.model, None, capture=plan)
    db.commit()
    job = await _capture_job(db, user_id, body, run_id, plan)
    alive = asyncio.create_task(keep_alive(run_id))
    try:
        result = await inference_router.generate_with_activations(
            model=model,
            prompt=body.prompt,
            max_tokens=body.max_tokens,
            temperature=body.temperature,
            top_k=body.top_k,
            top_p=body.top_p,
            stop_at_eos=body.stop_at_eos,
            fit_to_limit=body.stop_at_eos,
            capture=job.spec,
        )
        kept = await captures.keep(job, result)

        # The charge and the stored run, in one transaction — fail if the charge fails
        prompt_tokens, generated_tokens = result.get('prompt_tokens', 0), result.get('generated_tokens', 0)
        cost = calculate_inference_cost(prompt_tokens, generated_tokens, model_id=body.model)
        stored = {"kept": False, "reason": kept.reason or "error"} if kept.captured or kept.reason else None
        try:
            charge_uncommitted(
                db, user_id, cost, TransactionType.INFERENCE_CHARGE,
                f"Inference ({body.model}): {prompt_tokens} input + {generated_tokens} output tokens",
            )
            done = run_store.finalize_generation(db, run_id, kept.outcome, cost_usd=cost) if kept.outcome is not None else None
            if done is not None:
                stored = done["stored"]
            else:
                run_store.close_stream(db, run_id)
                if kept.outcome is not None:
                    # The row was taken meanwhile (this request outlived its heartbeat): charged, not kept
                    stored = {"kept": False, "reason": "error"}
            db.commit()
        except Exception:
            db.rollback()
            raise
        if kept.outcome is not None and done is None:
            await run_store.delete_prefix(user_id, run_id)
        result['charged'] = True
        # The ID its views are read by: its run when it was kept, this process's memory when it couldn't be
        result['activation_id'] = run_id if stored is not None and (stored["kept"] or kept.held) else None
        if stored is not None:
            result['stored'] = stored

        return result

    except InsufficientBalanceError:
        await _abandon(db, user_id, run_id)
        raise HTTPException(status_code=402, detail="Insufficient credits.")
    except ActivationLimitError as e:
        # Too many tokens to visualize on this model; the message says how many fit
        await _abandon(db, user_id, run_id)
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        await _abandon(db, user_id, run_id)
        raise HTTPException(status_code=400, detail=safe_detail(e, "Invalid request"))
    except FileNotFoundError as e:
        await _abandon(db, user_id, run_id)
        raise HTTPException(status_code=404, detail=safe_detail(e, "Resource not found"))
    except HTTPException:
        await _abandon(db, user_id, run_id)
        raise
    except Exception:
        logger.exception("Unhandled error")
        await _abandon(db, user_id, run_id)
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        alive.cancel()


@app.post("/generate/with-activations/stream")
@limiter.limit("10/minute")
async def generate_with_activations_stream(
    request: Request,
    body: GenerateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Generate text and capture activations for visualization, streaming the text (SSE).

    Events as for /generate/stream, plus a "status" event ("capturing") when generation is
    done and activations are being captured; the "done" event carries the activation_id, the
    ID of the run the capture is kept as in the user's account, and "stored" (whether it could
    be kept: a capture that couldn't is readable for a few hours all the same).
    A stopped generation is captured as far as it got (no activation_id if it was stopped
    before generating anything). With stop_at_eos, max_tokens is lowered to what the model
    can visualize instead of the request being refused. A probe_id streams a saved probe's
    scores as for /generate/stream.
    Charged like /generate/stream: max_tokens up front, settled to the tokens used. If the
    backend restarts mid-stream, a generation whose worker finished is charged for its tokens
    and kept; otherwise the charge is refunded.
    """
    user_id = current_user.id
    model = resolve_model(db, user_id, body.model)
    await _check_prompt_length(db, user_id, body)
    probe = await monitor_probe(db, user_id, body.probe_id, body.model) if body.probe_id is not None else None
    context_len = await _visualized_window(db, user_id, body)
    # What is read is read, and the balance checked, before the prompt is tokenized
    _check_balance(db, user_id, body)
    await _check_visualizable(db, body, context_len)
    await tokenization.reconnect(db, tokenization.GENERATIONS)
    plan = captures.plan(model, body)
    charged_usd, hold_id = _charge_before_streaming(db, user_id, body, capture=plan)
    job = await _capture_job(db, user_id, body, hold_id, plan)

    generation_id = body.generation_id or new_generation_id()
    chunks = inference_router.generate_with_activations_stream(
        model=model,
        prompt=body.prompt,
        max_tokens=body.max_tokens,
        temperature=body.temperature,
        top_k=body.top_k,
        top_p=body.top_p,
        stop_at_eos=body.stop_at_eos,
        fit_to_limit=body.stop_at_eos,
        stop_key=stop_key(user_id, generation_id),
        probe=probe,
        capture=job.spec,
    )

    return StreamingResponse(
        billed_generation_stream(
            chunks, body.prompt, user_id, body.model, charged_usd, generation_id,
            hold_id=hold_id, capture=job,
        ),
        media_type="text/event-stream; charset=utf-8",
        headers=SSE_HEADERS,
    )


def _json_bytes(payload, accepts_gzip: bool) -> tuple[bytes, bool]:
    """(the payload as JSON, whether it was gzipped)."""
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if accepts_gzip and len(body) >= 1024:
        return gzip.compress(body, compresslevel=1), True
    return body, False


async def _tensor_json_response(request: Request, payload) -> Response:
    """
    Render a JSON payload carrying activation tensors.

    Tensor payloads run to megabytes per layer, so they are gzip-compressed (at a fast
    level) when the client accepts it, and encoded and compressed in a thread instead of on
    the event loop.
    """
    body, gzipped = await asyncio.to_thread(_json_bytes, payload, "gzip" in request.headers.get("accept-encoding", ""))
    if gzipped:
        return Response(body, media_type="application/json", headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"})
    return Response(body, media_type="application/json")


async def _open_capture(db: Session, user_id: int, activation_id: str):
    """
    The user's stored generation, or the response that says why it can't be read: 404 for one
    that is missing or someone else's, 410 with its record once it has expired (as /runs does).
    """
    try:
        return await captures.open(db, user_id, activation_id), None
    except captures.TextOnly:
        # A text-only generation: the page reads its text as a run's result (GET /runs/{id})
        return None, JSONResponse(status_code=404, content={"detail": "This generation has no visualizations", "code": "text"})
    except run_store.RunNotFound:
        return None, JSONResponse(status_code=404, content={"detail": f"Activations not found: {activation_id}"})
    except run_store.RunGone as e:
        return None, run_gone(e)


@app.get("/activations/{activation_id}/summary")
async def get_activation_summary(
    activation_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    A stored generation without its tensors: tokens, counts, each layer's attention shape, and
    which views it has. Also `run` (the stored run: saved or not, when it expires) and
    `attention`: its state ("kept", "dropped" once its time has passed, or null) and each
    layer's part, with a signed URL when the store signs one. 404 for an ID that isn't the
    user's; 410 with its record for one that has expired.
    """
    capture, refused = await _open_capture(db, current_user.id, activation_id)
    if refused is not None:
        return refused
    return {
        **capture.summary(),
        "run": capture.info,
        "attention": {"state": capture.attention_state, "parts": capture.attention_parts()},
    }


@app.get("/activations/{activation_id}/layer/{layer_idx}")
async def get_layer_activations(
    request: Request,
    activation_id: str,
    layer_idx: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    A layer's attention weights of a stored generation (all that is stored of a layer), as
    JSON. The page reads a layer's part by its signed URL when the summary gives one, and
    from here otherwise (a store that signs nothing, or a capture that couldn't be kept).
    410 with code part_dropped once the capture's attention is no longer kept.
    """
    capture, refused = await _open_capture(db, current_user.id, activation_id)
    if refused is not None:
        return refused
    try:
        result = await capture.layer(layer_idx)
    except captures.AttentionDropped:
        return JSONResponse(status_code=410, content={"detail": "Attention not kept", "code": "part_dropped", "run": capture.info})
    except run_store.RunGone as e:
        return run_gone(e)

    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"Layer {layer_idx} not found for activation {activation_id}"
        )

    return await _tensor_json_response(request, result)


@app.get("/activations/{activation_id}/flow")
async def get_flow_activations(
    request: Request,
    activation_id: str,
    dims: int = Query(default=10, ge=1, le=256),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Get the per-layer residual stream slices the generation flow visualization reads.

    Returns the first `dims` hidden dimensions (at most the 10 that are stored) of each
    layer's post-FFN state and of the input embeddings, with statistics of the full tensors.
    """
    capture, refused = await _open_capture(db, current_user.id, activation_id)
    if refused is not None:
        return refused
    return await _tensor_json_response(request, capture.flow(dims))


@app.get("/activations/{activation_id}/tensor/{tensor_name}")
async def get_tensor_activation(
    request: Request,
    activation_id: str,
    tensor_name: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    What a stored generation keeps by name: top_k_logits, logit_lens (see core.lens.readouts)
    or logit_attribution.

    Returns:
        {"tensor_name", "data"}: the top-k logits, or a readout as a dict of tensors
    """
    if tensor_name not in captures.TENSOR_NAMES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid tensor name: {tensor_name}. Valid options: {list(captures.TENSOR_NAMES)}"
        )
    capture, refused = await _open_capture(db, current_user.id, activation_id)
    if refused is not None:
        return refused
    result = capture.tensor(tensor_name)

    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"Tensor {tensor_name} not found for activation {activation_id}"
        )

    return await _tensor_json_response(request, result)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
