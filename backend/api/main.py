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

from inference import ModelLoader
from services.inference_router import get_inference_router
from services.custom_models import list_custom_model_names, resolve_model
from services.model_specs import model_specs
from services.blobstore import check_configured as check_blobstore
from services.maintenance import run_maintenance
from services.runs.usage import StorageFull
from core.activation_limits import ActivationLimitError, check_fits_context
from core.open_source import OPEN_SOURCE_MODELS
from services.credit_service import (
    calculate_inference_cost,
    charge_flat,
    charge_inference,
    charge_uncommitted,
    min_gpu_request_charge,
    check_sufficient_balance,
    get_credit_balance,
    InsufficientBalanceError,
)
from services.runs import captures, kinds as run_kinds, store as run_store
from api.datasets import router as datasets_router
from api.training import router as training_router
from api.auth import router as auth_router
from api.credits import router as credits_router
from api.payments import router as payments_router
from api.webhooks import router as webhooks_router
from api.open_source import router as open_source_router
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
from core.tokenizer import get_tokenizer
from db import get_db, SessionLocal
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

# Register routers for authentication, datasets, training, credits, payments, webhooks, and open-source models
app.include_router(auth_router)
app.include_router(datasets_router)
app.include_router(training_router)
app.include_router(credits_router)
app.include_router(payments_router)
app.include_router(webhooks_router)
app.include_router(open_source_router)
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
                    "otherwise generate exactly max_tokens",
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


class GenerateResponse(BaseModel):
    text: str
    prompt: str
    model: str
    prompt_tokens: int
    generated_tokens: int
    total_tokens: int
    temperature: float
    top_k: Optional[int]
    top_p: Optional[float]
    finish_reason: Optional[str] = None  # "eos", "length", or "stop"
    run_id: Optional[str] = Field(default=None, description="Its ID in the user's stored runs")
    stored: Optional[dict] = Field(default=None, description="Whether it was kept in the user's account: {kept: true, run_id, bytes, expires_at}, or {kept: false, reason}")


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
    # Health check endpoint — verifies DB connectivity.
    from sqlalchemy import text
    try:
        db = SessionLocal()
        try:
            db.execute(text("SELECT 1"))
        finally:
            db.close()
    except Exception:
        logger.exception("Health check: database unreachable")
        raise HTTPException(status_code=503, detail="Database unreachable")

    return {
        "status": "healthy",
        "available_models": model_loader.list_available_models()
    }


@app.get("/inference-mode")
async def get_inference_mode():
    """
    Get current inference mode configuration.

    Returns:
        Current inference mode ('local' or 'modal')
    """
    return {
        "mode": inference_router.get_inference_mode(),
        "is_modal": inference_router.is_modal_mode(),
    }


@app.post("/generate", response_model=GenerateResponse)
@limiter.limit("10/minute")
async def generate(
    request: Request,
    body: GenerateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Generate text from a prompt.

    Routes to local or Modal inference based on INFERENCE_MODE env var.
    Requires authentication and charges user credits.

    Args:
        request: Generation request parameters
        current_user: Authenticated user
        db: Database session

    Returns:
        Generated text and metadata
    """
    model = resolve_model(db, current_user.id, body.model)

    # Check if user has sufficient balance
    estimated_cost = calculate_inference_cost(
        prompt_tokens=len(body.prompt.split()) * 2,
        generated_tokens=body.max_tokens,
        model_id=body.model,
    )
    if not check_sufficient_balance(db, current_user.id, estimated_cost):
        raise HTTPException(
            status_code=402,
            detail="Insufficient credits. Please add more credits to continue."
        )

    try:
        result = await inference_router.generate(
            model=model,
            prompt=body.prompt,
            max_tokens=body.max_tokens,
            temperature=body.temperature,
            top_k=body.top_k,
            top_p=body.top_p,
            stop_at_eos=body.stop_at_eos,
        )

        # Charge user — fail if charge fails
        charged = charge_inference(
            db=db,
            user_id=current_user.id,
            prompt_tokens=result['prompt_tokens'],
            generated_tokens=result['generated_tokens'],
            model_name=body.model,
        )

        response = GenerateResponse(
            text=result['text'],
            prompt=result['prompt'],
            model=result.get('model', body.model),
            prompt_tokens=result['prompt_tokens'],
            generated_tokens=result['generated_tokens'],
            total_tokens=result['total_tokens'],
            temperature=result['temperature'],
            top_k=result['top_k'],
            top_p=result['top_p'],
            finish_reason=result.get('finish_reason'),
        )

    except InsufficientBalanceError:
        raise HTTPException(status_code=402, detail="Insufficient credits.")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=safe_detail(e, "Invalid request"))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=safe_detail(e, "Resource not found"))
    except HTTPException:
        raise
    except Exception:
        logger.exception("Unhandled error")
        raise HTTPException(status_code=500, detail="Internal server error")

    # Kept in the user's account, like a streamed one: its text, counts and settings
    plan = run_store.text_plan(model, body)
    doc = run_store.text_document(plan["inputs"], response.model, {
        "text": response.text, "prompt": body.prompt, "prompt_tokens": response.prompt_tokens,
        "generated_tokens": response.generated_tokens, "finish_reason": response.finish_reason,
    })
    stored = await run_store.record(
        db, current_user.id, "generation", plan["inputs"], doc, models=plan["models"], cost=-float(charged.amount_usd), view=run_kinds.TEXT,
    )
    response.run_id, response.stored = doc["run_id"], stored
    return response


@app.get("/models", response_model=list[str])
async def list_models(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List the Ozera models the user can run: the base models and their own custom models."""
    return model_loader.list_available_models() + list_custom_model_names(db, current_user.id)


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


@app.post("/models/{model_name}/prepare")
async def prepare_model(
    model_name: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Pre-load a model to ensure it's available for inference.

    For local mode: Downloads from Modal volume if needed and caches locally.
    For Modal mode: Warms up the Modal container with the model.

    This is useful to trigger model loading before the first generation request.
    Charged as a GPU request, since it starts a worker that Modal bills until it idles out.

    Args:
        model_name: Name of the model

    Returns:
        Status and model info
    """
    try:
        model = resolve_model(db, current_user.id, model_name)
        cost = min_gpu_request_charge(model_name)
        if not check_sufficient_balance(db, current_user.id, cost):
            raise HTTPException(status_code=402, detail="Insufficient credits.")

        # Warmup using the inference router
        success = await inference_router.warmup_model(model)

        if not success:
            raise HTTPException(status_code=500, detail=f"Failed to prepare model: {model_name}")

        charge_flat(db, current_user.id, cost, TransactionType.INFERENCE_CHARGE,
                    f"Model warmup ({model_name})")

        specs = await model_specs(db, current_user.id, model_name)

        return {
            "status": "ready",
            "model": model_name,
            "parameters": specs.parameters,
            "layers": specs.layers,
            "inference_mode": inference_router.get_inference_mode(),
        }

    except InsufficientBalanceError:
        raise HTTPException(status_code=402, detail="Insufficient credits.")
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=safe_detail(e, "Invalid request"))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=safe_detail(e, "Resource not found"))
    except Exception:
        logger.exception("Unhandled error")
        raise HTTPException(status_code=500, detail="Failed to prepare model")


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
    model = resolve_model(db, current_user.id, body.model)
    probe = await monitor_probe(db, current_user.id, body.probe_id, body.model) if body.probe_id is not None else None
    plan = run_store.text_plan(model, body)
    charged_usd, hold_id = _charge_before_streaming(db, current_user.id, body, text=plan)

    generation_id = body.generation_id or new_generation_id()
    chunks = inference_router.generate_stream(
        model=model,
        prompt=body.prompt,
        max_tokens=body.max_tokens,
        temperature=body.temperature,
        top_k=body.top_k,
        top_p=body.top_p,
        stop_at_eos=body.stop_at_eos,
        stop_key=stop_key(current_user.id, generation_id),
        probe=probe,
        # The worker records the text under the run's ID, for the sweeper if this process dies
        outcome_key=hold_id,
    )
    return StreamingResponse(
        billed_generation_stream(
            chunks, body.prompt, current_user.id, body.model, charged_usd, generation_id, hold_id=hold_id,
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


async def _check_visualizable(db: Session, user_id: int, body: GenerateRequest) -> None:
    """
    Refuse a visualization of an Ozera model that can't fit its context window.

    Ozera models are only visualized within their context window. The worker checks too;
    checking here first starts no GPU for a request that would fail. Open-ended generation
    (stop_at_eos) is fitted to the window instead, so only the prompt has to leave room.
    """
    if body.model in OPEN_SOURCE_MODELS:
        return
    context_len = (await model_specs(db, user_id, body.model)).max_seq_len
    if context_len is None:
        return
    prompt_tokens = len(get_tokenizer().encode(body.prompt))
    max_tokens = min(body.max_tokens, max(context_len - prompt_tokens, 1)) if body.stop_at_eos else body.max_tokens
    try:
        check_fits_context(body.model, prompt_tokens, max_tokens, context_len)
    except ActivationLimitError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/generate/with-activations")
@limiter.limit("10/minute")
async def generate_with_activations(
    request: Request,
    body: GenerateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Generate text and capture activations for visualization.

    The capture is kept in the user's account under the activation_id in the response
    (`stored` says whether it could be). Requires authentication and charges user credits.
    """
    return await generate_with_activations_for(db, current_user, body)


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
    Generate with activations as the user (the /generate/with-activations route, and the
    assistant's generate tool): checked, run, stored and charged on the tokens it used.

    Charged after it succeeds: its pending row holds no charge, and the charge and the stored
    run are written in one transaction. If this process dies first, the sweeper removes the
    row (nothing was charged, and nobody got the result).

    Returns:
        The generation's result with "activation_id" (the stored run's ID; None if it was
        stopped before generating anything) and "stored" (whether its capture was kept)

    Raises:
        HTTPException: as the route reports it
    """
    model = resolve_model(db, current_user.id, body.model)
    await _check_visualizable(db, current_user.id, body)

    # Check if user has sufficient balance (estimate based on max_tokens, with model-based pricing)
    if not check_sufficient_balance(db, current_user.id, generation_estimate(body)):
        raise HTTPException(
            status_code=402,
            detail="Insufficient credits. Please add more credits to continue."
        )

    user_id = current_user.id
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
    model = resolve_model(db, current_user.id, body.model)
    await _check_visualizable(db, current_user.id, body)
    probe = await monitor_probe(db, current_user.id, body.probe_id, body.model) if body.probe_id is not None else None
    user_id = current_user.id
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


@app.post("/decode-tokens")
async def decode_tokens(request: dict):
    """
    Decode token IDs to their string representations.

    Args:
        request: Dictionary with 'token_ids' list and optional 'model' string

    Returns:
        List of decoded token strings
    """
    try:
        from core.tokenizer import get_tokenizer

        token_ids = request.get('token_ids', [])

        # Use shared tokenizer (all models use the same BPE tokenizer)
        tokenizer = get_tokenizer()

        # Decode each token ID individually
        decoded = [tokenizer.decode([tid]) for tid in token_ids]

        return {'decoded_tokens': decoded}

    except Exception:
        logger.exception("Unhandled error")
        raise HTTPException(status_code=500, detail="Error decoding tokens")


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


@app.delete("/activations/{activation_id}")
async def delete_activations(
    activation_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Delete a stored generation: its run and everything kept of it (as DELETE /runs/{id} does)."""
    deleted = captures.forget(current_user.id, activation_id)
    row = run_store._row(db, current_user.id, activation_id)
    if row is not None and row.kind == "generation":
        deleted = bool(await run_store.delete(db, current_user.id, [activation_id])) or deleted

    if not deleted:
        raise HTTPException(status_code=404, detail=f"Activations not found: {activation_id}")

    return {"status": "deleted", "activation_id": activation_id}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
