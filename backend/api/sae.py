"""
SAE API endpoints.

Proxy endpoints to Modal SAE inference service with authentication and credit deduction.
"""
import logging
import math
import os
import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, status, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from typing import Optional, List

from db import get_db
from middleware.auth_middleware import get_current_user
from middleware.rate_limit import limiter
from services.runs import usage as storage_usage
from models.database import TransactionType, User, UserExternalSAE
from services.runs import store as run_store
from services.credit_service import (
    MIN_SAE_CHARGE,
    SAE_UPLOAD_CHARGE,
    charge_flat,
    charge_sae,
    check_sufficient_balance,
    estimate_sae_cost,
)

# Get SAE API URL and shared secret from environment (both required in production)
SAE_API_URL = os.getenv("SAE_API_URL", "")
SAE_API_SECRET = os.getenv("SAE_API_SECRET", "")
if os.getenv("APP_ENV", "development") == "production":
    if not SAE_API_URL:
        raise RuntimeError("SAE_API_URL must be set in production")
    if not SAE_API_SECRET:
        raise RuntimeError("SAE_API_SECRET must be set in production")


def _require_sae_request_balance(db: Session, user: User) -> None:
    """Check the user can pay MIN_SAE_CHARGE, the minimum for any call that starts the SAE GPU service."""
    if not check_sufficient_balance(db, user.id, MIN_SAE_CHARGE):
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="INSUFFICIENT_CREDITS",
        )


def _charge_sae_request(db: Session, user: User, description: str) -> None:
    """Charge MIN_SAE_CHARGE for a call to the SAE GPU service not priced by tokens."""
    charge_flat(db, user.id, MIN_SAE_CHARGE, TransactionType.SAE_CHARGE, description)


def _owned_external_sae_ids(db: Session, user: User) -> set[str]:
    """IDs of the external SAEs in the user's list."""
    return {sae_id for (sae_id,) in db.query(UserExternalSAE.sae_id).filter_by(user_id=user.id)}


def _require_owned_external_saes(db: Session, user: User, *sae_ids: Optional[str]) -> None:
    """
    404 unless every given external SAE ID is in the user's list.

    The weights live in one volume shared by all users, so without this check users could
    use (and read features of) each other's uploaded SAEs by ID.
    """
    owned = _owned_external_sae_ids(db, user)
    for sae_id in sae_ids:
        if sae_id and sae_id not in owned:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="SAE not found in your list",
            )


def _sae_client(timeout: float, follow_redirects: bool = False) -> httpx.AsyncClient:
    """Build an httpx client pre-configured with the shared-secret auth header."""
    headers = {"X-API-Secret": SAE_API_SECRET} if SAE_API_SECRET else {}
    return httpx.AsyncClient(timeout=timeout, follow_redirects=follow_redirects, headers=headers)


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/sae", tags=["sae"])


# A text's length in characters: an analysis is kept in its user's account with its text, and
# the SAE service reads at most 256 tokens of it
MAX_SAE_TEXT_CHARS = 20_000


async def _keep(db: Session, user: User, kind: str, request: BaseModel, result: dict, raw: bytes, charged, view: Optional[str] = None) -> None:
    """
    Keep an analysis or a comparison in the user's account, with its text: the SAE service's
    response as it arrived (it is large; encoding it again would take seconds). Sets the
    result's run_id and stored. Never raises: the run was paid for.
    """
    models = []
    for field in ("model", "model_a", "model_b"):
        model_id = getattr(request, field, None)
        if model_id and not getattr(request, "sae_id", None) and not getattr(request, field.replace("model", "external_id"), None):
            models.append({"role": field, "id": model_id, "kind": "ozera", "version": None, "revision": None})
    await run_store.record(db, user.id, kind, request, result, models=models, cost=-float(charged.amount_usd), view=view, raw=raw)


# Request/Response models
class SAEAnalyzeRequest(BaseModel):
    model: str = Field(default="nano", description="Model to use ('nano' or 'mini')")
    layer: int = Field(..., ge=0, description="Layer index")
    activation_type: str = Field(..., description="'residual' or 'mlp_output'")
    text: str = Field(..., max_length=MAX_SAE_TEXT_CHARS, description="Text to analyze")
    top_k: int = Field(default=20, ge=1, le=100, description="Top K features to return")


class SAECompareSAEsRequest(BaseModel):
    model_a: str = Field(default="nano")
    layer_a: int = Field(default=0, ge=0)
    activation_type_a: str = Field(default="residual")
    model_b: str = Field(default="nano")
    layer_b: int = Field(default=0, ge=0)
    activation_type_b: str = Field(default="residual")
    external_id_a: Optional[str] = None
    external_id_b: Optional[str] = None
    text: str = Field(..., max_length=MAX_SAE_TEXT_CHARS)
    top_k: int = Field(default=100, ge=1, le=200)


class SAECompareLayersRequest(BaseModel):
    model_a: str = Field(default="nano")
    activation_type_a: str = Field(...)
    model_b: Optional[str] = None
    activation_type_b: Optional[str] = None
    external_id_a: Optional[str] = None
    external_id_b: Optional[str] = None
    text: str = Field(..., max_length=MAX_SAE_TEXT_CHARS)


class SAEAnalyzeBatchRequest(BaseModel):
    model: str = Field(default="nano")
    layer: int = Field(..., ge=0)
    activation_type: str = Field(...)
    texts: List[str] = Field(..., min_length=1, max_length=32)
    top_k_per_text: int = Field(default=10, ge=1, le=50)


@router.get("/list")
async def list_saes(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """
    List available SAEs.

    Requires auth and charges MIN_SAE_CHARGE, since it starts the SAE GPU service.
    External SAEs are limited to the ones in the user's list.
    """
    _require_sae_request_balance(db, user)
    async with _sae_client(timeout=30.0) as client:
        response = await client.get(f"{SAE_API_URL}/sae/list")
        response.raise_for_status()
        result = response.json()

    # The SAE service lists every user's external SAEs
    if "external_saes" in result:
        owned = _owned_external_sae_ids(db, user)
        visible = [sae for sae in result["external_saes"] if sae.get("id") in owned]
        result["total_saes"] = result.get("total_saes", 0) - len(result["external_saes"]) + len(visible)
        result["external_saes"] = visible

    _charge_sae_request(db, user, "SAE list")
    return result


@router.post("/analyze")
async def analyze_text(
    request: SAEAnalyzeRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """
    Analyze text through transformer + SAE.

    Requires authentication. Charges credits based on token count.
    """
    # Estimate cost before running
    estimated_cost = estimate_sae_cost(
        text_length=len(request.text),
        model_id=request.model,
        operation_type="analyze",
    )

    # Check sufficient balance
    if not check_sufficient_balance(db, user.id, estimated_cost * 1.5):  # 1.5x safety margin
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="INSUFFICIENT_CREDITS",
        )

    # Forward request to Modal SAE service
    async with _sae_client(timeout=600.0, follow_redirects=True) as client:
        try:
            response = await client.post(
                f"{SAE_API_URL}/sae/analyze",
                json=request.model_dump(),
            )
            response.raise_for_status()
            result, raw = response.json(), response.content
        except httpx.TimeoutException:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="SAE service timed out. The model may be loading for the first time — please try again.",
            )
        except httpx.HTTPStatusError as e:
            raise HTTPException(
                status_code=e.response.status_code,
                detail="SAE service error",
            )
        except httpx.HTTPError as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="SAE service connection error",
            )

    # Check if there was an error in the response
    if "error" in result:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=result["error"],
        )

    # Charge credits based on actual token count
    num_tokens = result.get("num_tokens", 1)
    charged = charge_sae(
        db=db,
        user_id=user.id,
        num_tokens=num_tokens,
        model_name=request.model,
        operation_type="analyze",
        description=f"SAE analysis: {request.model} L{request.layer} {request.activation_type}",
    )

    await _keep(db, user, "sae_analyze", request, result, raw, charged)
    return result


@router.get("/feature")
async def get_feature_info(
    model: str = Query("nano"),
    layer: int = Query(0, ge=0),
    activation_type: str = Query("residual"),
    feature_id: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """
    Get information about a specific SAE feature.

    Requires authentication. Charges a small fee for feature lookup.
    """
    # This is a cheap operation, charge minimal fee
    min_cost = MIN_SAE_CHARGE  # Feature lookups are charged at least this

    if not check_sufficient_balance(db, user.id, min_cost):
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="INSUFFICIENT_CREDITS",
        )

    # Forward request to Modal SAE service
    async with _sae_client(timeout=30.0) as client:
        try:
            response = await client.get(
                f"{SAE_API_URL}/sae/feature",
                params={
                    "model": model,
                    "layer": layer,
                    "activation_type": activation_type,
                    "feature_id": feature_id,
                },
            )
            response.raise_for_status()
            result = response.json()
        except httpx.HTTPError:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="SAE service error",
            )

    if "error" in result:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=result["error"],
        )

    # Charge minimal fee
    charge_sae(
        db=db,
        user_id=user.id,
        num_tokens=1,
        model_name=model,
        operation_type="feature_info",
        description=f"SAE feature lookup: {model} L{layer} feature {feature_id}",
    )

    return result


@router.post("/analyze-batch")
async def analyze_batch(
    request: SAEAnalyzeBatchRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """
    Analyze multiple texts in batch.

    Requires authentication. Charges credits based on total token count.
    """
    # Estimate cost
    total_text_length = sum(len(text) for text in request.texts)
    estimated_cost = estimate_sae_cost(
        text_length=total_text_length,
        model_id=request.model,
        operation_type="analyze",
    )

    if not check_sufficient_balance(db, user.id, estimated_cost * 1.5):
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="INSUFFICIENT_CREDITS",
        )

    # Forward request
    async with _sae_client(timeout=600.0, follow_redirects=True) as client:
        try:
            response = await client.post(
                f"{SAE_API_URL}/sae/analyze-batch",
                json=request.model_dump(),
            )
            response.raise_for_status()
            result = response.json()
        except httpx.TimeoutException:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="SAE service timed out. The model may be loading for the first time — please try again.",
            )
        except httpx.HTTPStatusError as e:
            raise HTTPException(
                status_code=e.response.status_code,
                detail="SAE service error",
            )
        except httpx.HTTPError as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="SAE service connection error",
            )

    if "error" in result:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=result["error"],
        )

    # Charge based on actual tokens
    total_tokens = sum(r.get("num_tokens", 0) for r in result.get("results", []))
    charge_sae(
        db=db,
        user_id=user.id,
        num_tokens=max(total_tokens, 1),
        model_name=request.model,
        operation_type="analyze",
        description=f"SAE batch analysis: {len(request.texts)} texts",
    )

    return result


@router.post("/compare")
async def compare_saes(
    request: SAECompareSAEsRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """
    Compare features between two SAEs (built-in or external).

    Requires authentication. Charges 2x cost (processing two SAEs).
    Supports external SAEs via external_id_a/external_id_b fields.
    """
    _require_owned_external_saes(db, user, request.external_id_a, request.external_id_b)

    # Estimate cost (2x for comparing two SAEs)
    model_for_cost = "external" if (request.external_id_a or request.external_id_b) else request.model_a
    estimated_cost = estimate_sae_cost(
        text_length=len(request.text),
        model_id=model_for_cost,
        operation_type="compare",
    )

    if not check_sufficient_balance(db, user.id, estimated_cost * 1.5):
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="INSUFFICIENT_CREDITS",
        )

    # Forward request (longer timeout for external SAEs that need to load HF models)
    # follow_redirects=True handles Modal's 303 redirect for long-running requests (>150s)
    async with _sae_client(timeout=600.0, follow_redirects=True) as client:
        try:
            response = await client.post(
                f"{SAE_API_URL}/sae/compare",
                json=request.model_dump(),
            )
            response.raise_for_status()
            result, raw = response.json(), response.content
        except httpx.TimeoutException:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="SAE service timed out. The model may be loading for the first time — please try again.",
            )
        except httpx.HTTPStatusError as e:
            raise HTTPException(
                status_code=e.response.status_code,
                detail="SAE service error",
            )
        except httpx.HTTPError as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="SAE service connection error",
            )

    if "error" in result:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=result["error"],
        )

    # Charge credits
    num_tokens = result.get("num_tokens", 1)
    name_a = request.external_id_a or request.model_a
    name_b = request.external_id_b or request.model_b
    charged = charge_sae(
        db=db,
        user_id=user.id,
        num_tokens=num_tokens,
        model_name=model_for_cost,
        operation_type="compare",
        description=f"SAE comparison: {name_a} vs {name_b}",
    )

    await _keep(db, user, "sae_compare", request, result, raw, charged, view="features")
    return result


@router.post("/compare-layers")
async def compare_layers(
    request: SAECompareLayersRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """
    Compare layers across SAEs.

    Requires authentication. Charges 3x cost (most intensive operation).
    """
    _require_owned_external_saes(db, user, request.external_id_a, request.external_id_b)

    # Estimate cost (3x for layer-by-layer comparison)
    # Use "mini" as cost basis for external SAEs (conservative estimate)
    cost_model = request.model_a if not request.external_id_a else "mini"
    estimated_cost = estimate_sae_cost(
        text_length=len(request.text),
        model_id=cost_model,
        operation_type="compare_layers",
    )

    if not check_sufficient_balance(db, user.id, estimated_cost * 1.5):
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="INSUFFICIENT_CREDITS",
        )

    # Forward request
    async with _sae_client(timeout=600.0, follow_redirects=True) as client:
        try:
            response = await client.post(
                f"{SAE_API_URL}/sae/compare-layers",
                json=request.model_dump(),
            )
            response.raise_for_status()
            result, raw = response.json(), response.content
        except httpx.TimeoutException:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="SAE service timed out. The model may be loading for the first time — please try again.",
            )
        except httpx.HTTPStatusError as e:
            raise HTTPException(
                status_code=e.response.status_code,
                detail="SAE service error",
            )
        except httpx.HTTPError as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="SAE service connection error",
            )

    if "error" in result:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=result["error"],
        )

    # Charge credits
    num_tokens = result.get("num_tokens", 1)
    charged = charge_sae(
        db=db,
        user_id=user.id,
        num_tokens=num_tokens,
        model_name=cost_model,
        operation_type="compare_layers",
        description="SAE layer-by-layer comparison",
    )

    await _keep(db, user, "sae_compare", request, result, raw, charged, view="layers")
    return result


@router.get("/health")
async def health(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """
    Health check endpoint.

    Requires auth and charges MIN_SAE_CHARGE, since it starts the SAE GPU service.
    """
    _require_sae_request_balance(db, user)
    async with _sae_client(timeout=10.0) as client:
        try:
            response = await client.get(f"{SAE_API_URL}/health")
            response.raise_for_status()
            result = response.json()
        except httpx.HTTPError:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="SAE service unhealthy",
            )
    _charge_sae_request(db, user, "SAE service health check")
    return result


# These mirror the SAE service's request models (services/modal_sae_inference.py).
# The service picks the loader (Gemma Scope or generic HuggingFace) from the repo ID itself.

# A HuggingFace repo ID ("org/name"). Anything else would reach the service's loader for
# local .safetensors paths.
HF_REPO_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$"

# The SAE service rejects uploads over 500MB; this is that limit in base64 characters
MAX_SAE_UPLOAD_BYTES = 500 * 1024 * 1024
MAX_SAE_UPLOAD_BASE64_CHARS = 4 * math.ceil(MAX_SAE_UPLOAD_BYTES / 3)


class ExternalSAELoadRequest(BaseModel):
    repo_id: str = Field(..., max_length=200, pattern=HF_REPO_ID_PATTERN, description="HuggingFace or Gemma Scope repo ID")
    hookpoint: Optional[str] = Field(None, max_length=200, description="Hookpoint within the repo")
    name: Optional[str] = Field(None, min_length=1, max_length=200, description="Custom display name")


class ExternalSAEListSourcesRequest(BaseModel):
    repo_id: str = Field(..., max_length=200, pattern=HF_REPO_ID_PATTERN, description="HuggingFace or Gemma Scope repo ID")


class SAEUploadRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=200, description="SAE display name")
    weights_base64: str = Field(..., min_length=1, max_length=MAX_SAE_UPLOAD_BASE64_CHARS, description="Base64-encoded .safetensors file")
    config: Optional[dict] = Field(None, description="Optional SAE config (e.g. model, hookpoint, k)")


class ExternalSAEAnalyzeRequest(BaseModel):
    sae_id: str = Field(..., description="External SAE ID")
    text: str = Field(..., max_length=MAX_SAE_TEXT_CHARS, description="Text to analyze")
    top_k: int = Field(default=20, ge=1, le=100, description="Top K features to return")


@router.post("/external/analyze")
async def analyze_external_sae(
    request: ExternalSAEAnalyzeRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """
    Analyze text using an external SAE.

    Loads the base model from HuggingFace, captures activations,
    and runs through the external SAE.
    Requires authentication. Charges credits based on token count.
    """
    _require_owned_external_saes(db, user, request.sae_id)

    estimated_cost = estimate_sae_cost(
        text_length=len(request.text),
        model_id="external",
        operation_type="analyze",
    )

    if not check_sufficient_balance(db, user.id, estimated_cost * 1.5):
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="INSUFFICIENT_CREDITS",
        )

    async with _sae_client(timeout=600.0, follow_redirects=True) as client:
        try:
            response = await client.post(
                f"{SAE_API_URL}/sae/external/analyze",
                json=request.model_dump(),
            )
            response.raise_for_status()
            result, raw = response.json(), response.content
        except httpx.TimeoutException:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="SAE service timed out. The model may be loading for the first time — please try again.",
            )
        except httpx.HTTPStatusError as e:
            raise HTTPException(
                status_code=e.response.status_code,
                detail="SAE service error",
            )
        except httpx.HTTPError as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="SAE service connection error",
            )

    if "error" in result:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=result["error"],
        )

    num_tokens = result.get("num_tokens", 1)
    charged = charge_sae(
        db=db,
        user_id=user.id,
        num_tokens=num_tokens,
        model_name="external",
        operation_type="analyze",
        description=f"External SAE analysis: {request.sae_id}",
    )

    await _keep(db, user, "sae_analyze", request, result, raw, charged)
    return result


# External SAE endpoints — per-user tracking via Supabase, shared Modal volume storage
@router.post("/external/load")
async def load_external_sae(
    request: ExternalSAELoadRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Load an external SAE from HuggingFace or Gemma Scope.

    Downloads the SAE to shared Modal volume storage (if not already there),
    then creates a per-user reference in the database. Charges MIN_SAE_CHARGE.
    """
    _require_sae_request_balance(db, user)

    # Forward to Modal to download/store the SAE weights
    async with _sae_client(timeout=600.0, follow_redirects=True) as client:
        try:
            response = await client.post(
                f"{SAE_API_URL}/sae/external/load",
                json=request.model_dump(exclude_none=True),
            )
            response.raise_for_status()
            result = response.json()
        except httpx.TimeoutException:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="SAE loading timed out — the SAE may be large. Please try again.",
            )
        except httpx.HTTPError:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="SAE service error",
            )

    if "error" in result:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=result["error"])

    sae_id = result.get("sae_id", "")

    # Check if user already has this SAE referenced
    existing = db.query(UserExternalSAE).filter_by(user_id=user.id, sae_id=sae_id).first()
    if existing:
        if request.name:
            existing.display_name = request.name
    else:
        user_sae = UserExternalSAE(
            user_id=user.id,
            sae_id=sae_id,
            source=result.get("source") or "huggingface",
            source_id=result.get("source_id", request.repo_id),
            display_name=request.name or result.get("display_name") or sae_id,
            base_model=result.get("base_model"),
            hookpoint=result.get("hookpoint"),
            activation_type=result.get("activation_type"),
            d_input=result.get("d_input"),
            d_hidden=result.get("d_hidden"),
        )
        db.add(user_sae)

    # Commits the list entry together with the charge
    _charge_sae_request(db, user, f"External SAE load ({sae_id})")
    return result


@router.post("/external/list-sources")
async def list_external_sae_sources(
    request: ExternalSAEListSourcesRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """List available hookpoints in an external SAE repository. Charges MIN_SAE_CHARGE."""
    _require_sae_request_balance(db, user)
    async with _sae_client(timeout=60.0) as client:
        try:
            response = await client.post(
                f"{SAE_API_URL}/sae/external/list-sources",
                json=request.model_dump(),
            )
            response.raise_for_status()
            result = response.json()
        except httpx.HTTPError:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="SAE service error",
            )
    _charge_sae_request(db, user, f"External SAE source listing ({request.repo_id})")
    return result


@router.get("/external/list-loaded")
async def list_loaded_external_saes(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """List external SAEs for the current user."""
    user_saes = (
        db.query(UserExternalSAE)
        .filter_by(user_id=user.id)
        .order_by(UserExternalSAE.created_at.desc())
        .all()
    )

    external_saes = [
        {
            "id": s.sae_id,
            "path": f"/saes/external/{s.sae_id}",
            "source": s.source,
            "source_id": s.source_id,
            "display_name": s.display_name,
            "base_model": s.base_model,
            "hookpoint": s.hookpoint,
            "activation_type": s.activation_type,
            "d_input": s.d_input,
            "d_hidden": s.d_hidden,
            "created_at": s.created_at.isoformat() if s.created_at else None,
        }
        for s in user_saes
    ]

    return {"external_saes": external_saes, "count": len(external_saes)}


@router.delete("/external/delete")
async def delete_external_sae(
    sae_id: str = Query(...),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Remove an external SAE from the current user's list.

    Removes the user's reference. Shared weights (HuggingFace, Gemma Scope) stay on the
    volume for other users; the user's own upload is theirs alone, so its folder is removed.
    """
    user_sae = db.query(UserExternalSAE).filter_by(user_id=user.id, sae_id=sae_id).first()
    if not user_sae:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="SAE not found in your list")

    uploaded = user_sae.source == "user_upload"
    db.delete(user_sae)
    if uploaded:
        storage_usage.set_slot(db, user.id, "sae", 0)
    db.commit()
    if uploaded:
        await _remove_uploaded_sae(user.id, sae_id)

    return {"status": "deleted", "sae_id": sae_id}


def _own_upload(user_id: int, sae_id: str) -> bool:
    """Whether an SAE ID is one of this user's uploads (upload_sae prefixes the name with the user's ID)."""
    return sae_id.startswith(f"upload__u{user_id}-") and "/" not in sae_id and ".." not in sae_id


async def _remove_uploaded_sae(user_id: int, sae_id: str) -> None:
    """
    Remove an uploaded SAE's folder (its weights, and any atlas built on it) from the SAE
    volume, once no row refers to it. Only ever a folder of this user's own uploads. A failure
    is logged: the row is gone either way, and the folder is then an orphan to collect.
    """
    if not _own_upload(user_id, sae_id):
        logger.error("Not removing %r from the SAE volume: it isn't an upload of user %s", sae_id, user_id)
        return
    try:
        from services import atlas_store

        # The one handle on the SAE volume, which the tests replace with a stand-in
        await atlas_store._saes_volume().remove_file.aio(f"/external/{sae_id}", recursive=True)
    except Exception:
        logger.exception("Couldn't remove the uploaded SAE %s from the SAE volume", sae_id)


@router.get("/external/feature")
async def get_external_feature_info(
    sae_id: str = Query(...),
    feature_id: int = Query(..., ge=0),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Get feature info for an external SAE."""
    _require_owned_external_saes(db, user, sae_id)

    # Charge minimal fee
    min_cost = MIN_SAE_CHARGE  # Feature lookups are charged at least this
    if not check_sufficient_balance(db, user.id, min_cost):
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="INSUFFICIENT_CREDITS",
        )

    async with _sae_client(timeout=30.0) as client:
        try:
            response = await client.get(
                f"{SAE_API_URL}/sae/external/feature",
                params={"sae_id": sae_id, "feature_id": feature_id},
            )
            response.raise_for_status()
            result = response.json()
        except httpx.HTTPError:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="SAE service error",
            )

    if "error" in result:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=result["error"],
        )

    # Charge minimal fee
    charge_sae(
        db=db,
        user_id=user.id,
        num_tokens=1,
        model_name="external",
        operation_type="feature_info",
        description=f"External SAE feature lookup: {sae_id} feature {feature_id}",
    )

    return result


@router.post("/upload")
@limiter.limit("5/hour")
async def upload_sae(
    request: Request,
    body: SAEUploadRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Upload a user SAE (safetensors).

    Limited to 1 uploaded SAE per user. If the user already has an upload,
    the old one is replaced, and its folder removed from the volume. The file takes the
    user's SAE slot: one that wouldn't fit their storage is refused before any charge.
    Charges SAE_UPLOAD_CHARGE: the service request that stores it, and the upload fee.
    """
    size_bytes = len(body.weights_base64 or "") * 3 // 4
    if not storage_usage.slot_fits(db, user.id, "sae", size_bytes):
        refusal = storage_usage.full(db, user.id, "This SAE")
        db.rollback()
        raise refusal
    if not check_sufficient_balance(db, user.id, SAE_UPLOAD_CHARGE):
        raise HTTPException(status_code=status.HTTP_402_PAYMENT_REQUIRED, detail="INSUFFICIENT_CREDITS")

    # The service stores uploads by name in a volume shared by all users; prefix the user's
    # ID so two users' uploads with the same name don't overwrite each other
    payload = body.model_dump(exclude_none=True)
    payload["name"] = f"u{user.id}-{body.name}"

    # Forward to Modal to store the weights
    async with _sae_client(timeout=300.0) as client:
        try:
            response = await client.post(f"{SAE_API_URL}/sae/upload", json=payload)
            response.raise_for_status()
            result = response.json()
        except httpx.TimeoutException:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="SAE upload timed out. Please try again.",
            )
        except httpx.HTTPError:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="SAE service error",
            )

    if "error" in result:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=result["error"])
    result["display_name"] = body.name

    # Replace the user's previous upload reference with the new one (committed with the charge)
    sae_id = result.get("sae_id", "")
    replaced = [s for (s,) in db.query(UserExternalSAE.sae_id).filter_by(user_id=user.id, source="user_upload")]
    db.query(UserExternalSAE).filter_by(user_id=user.id, source="user_upload").delete()
    user_sae = UserExternalSAE(
        user_id=user.id,
        sae_id=sae_id,
        source="user_upload",
        source_id=None,
        display_name=body.name,
        base_model=result.get("base_model"),
        hookpoint=result.get("hookpoint"),
        activation_type=result.get("activation_type"),
        d_input=result.get("d_input"),
        d_hidden=result.get("d_hidden"),
    )
    db.add(user_sae)
    storage_usage.set_slot(db, user.id, "sae", size_bytes)

    charge_flat(db, user.id, SAE_UPLOAD_CHARGE, TransactionType.SAE_CHARGE, f"SAE upload ({sae_id})")
    # The replaced upload's folder, unless the new one has its name (and so took its folder)
    for old_id in replaced:
        if old_id != sae_id:
            await _remove_uploaded_sae(user.id, old_id)
    return result


@router.get("/external/has-upload")
async def has_uploaded_sae(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Check if the current user already has an uploaded SAE."""
    existing = (
        db.query(UserExternalSAE)
        .filter_by(user_id=user.id, source="user_upload")
        .first()
    )
    return {
        "has_upload": existing is not None,
        "upload_name": existing.display_name if existing else None,
        "upload_sae_id": existing.sae_id if existing else None,
    }
