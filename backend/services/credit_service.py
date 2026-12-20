"""
Credit service for managing user credit balances and transactions.
"""
import math
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from decimal import Decimal
from typing import Optional, List, Tuple

from sqlalchemy import and_, case, func, not_, or_, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from core.autointerp import budget as autointerp_budget
from core.autointerp.client import Usage
from core.circuits.budget import MAX_JOB_SECONDS as MAX_CIRCUIT_SECONDS
from core.geometry.budget import MAX_ATLAS_SECONDS
from core.geometry.budget import estimate_run_seconds as estimate_geometry_run_seconds
from core.geometry.budget import estimate_sae_seconds as estimate_geometry_sae_seconds
from core.geometry.budget import estimate_steer_seconds as estimate_geometry_steer_seconds
from core.open_source import get_gpu_tier
from core.probes.budget import estimate_ablation_seconds as estimate_probe_ablation_seconds
from core.probes.budget import estimate_matrix_seconds as estimate_probe_matrix_seconds
from core.probes.budget import estimate_run_seconds as estimate_probe_run_seconds
from core.probes.budget import estimate_sae_seconds as estimate_probe_sae_seconds
from models.database import CreditBalance, TrainingJob, Transaction, TransactionType, User
from services.modal_feature_stats import (
    ATLAS_CPU,
    ATLAS_MEMORY_MB,
    ATLAS_SCALEDOWN_SECONDS,
    ATLAS_TIMEOUT_SECONDS,
    AUTOINTERP_CPU,
    AUTOINTERP_MEMORY_MB,
    AUTOINTERP_SCALEDOWN_SECONDS,
    AUTOINTERP_TIMEOUT_SECONDS,
)
from services.modal_circuits import CIRCUIT_CPU, CIRCUIT_MEMORY_MB, CIRCUIT_TIMEOUT_SECONDS
from services.modal_circuits import SCALEDOWN_WINDOW_SECONDS as CIRCUIT_SCALEDOWN_SECONDS
from services.modal_inference import SCALEDOWN_WINDOW_SECONDS as INFERENCE_SCALEDOWN_SECONDS


class InsufficientBalanceError(Exception):
    """Raised when a user's balance is insufficient for a charge."""
    def __init__(self, required: float, available: float):
        self.required = required
        self.available = available
        super().__init__(f"Insufficient balance: need ${required:.4f}, have ${available:.4f}")


def _to_decimal(value: float) -> Decimal:
    """Convert a float cost to Decimal for safe arithmetic with Numeric DB columns."""
    return Decimal(str(value))


# What the charges and refunds made in the current context add up to (the assistant's run
# tools report what a run's own service charged; see recording_charges)
_recorder: ContextVar[Optional[list]] = ContextVar("charge_recorder", default=None)


@contextmanager
def recording_charges():
    """
    Record the charges (negative) and refunds (positive) made inside the block, in this task:
    `with recording_charges() as charges: ...; charged = -sum(charges)`. Each asyncio task has a
    context of its own, so parallel runs record apart.
    """
    entries: list = []
    token = _recorder.set(entries)
    try:
        yield entries
    finally:
        _recorder.reset(token)


def _note(amount: Decimal) -> None:
    entries = _recorder.get()
    if entries is not None:
        entries.append(float(amount))


# Modal list prices per second (https://modal.com/pricing, checked 2026-09-29).
# Nothing on Ozera may charge below Modal's cost; GPU containers are also billed for CPU and memory.
# Every price is computed from this table. It is not refreshed with Modal's prices, so that no
# price moves when they change: what Modal charges now is MODAL_COST below.
MODAL_GPU_PRICE_PER_SEC = {
    "t4": 0.000164,
    "l4": 0.000222,
    "a10g": 0.000306,
    "a100": 0.000583,  # A100 40GB
}
MODAL_CPU_CORE_PRICE_PER_SEC = 0.0000131
MODAL_MEMORY_GIB_PRICE_PER_SEC = 0.00000222

# What Modal charges now (the same page, read on MODAL_COST_CHECKED). Only the below-cost checks
# read it, so a price that fell behind Modal's fails the import instead of passing against the
# table it was computed from. tests/test_runs.py fails once this is over 120 days old: read the
# page again and update both lines.
MODAL_COST_CHECKED = "2026-12-16"
MODAL_COST = {
    "gpu": {"t4": 0.000150, "l4": 0.000206, "a10g": 0.000275, "a100": 0.000608},
    "cpu_core": 0.0000131,
    "memory_gib": 0.00000222,
}

# Markup over Modal's cost
PRICE_MARKUP = 1.3

# CPU and memory a training container is billed for (the single-process training loop on a
# 50MB dataset stays under this; the markup leaves further headroom)
TRAINING_CPU_CORES = 2
TRAINING_MEMORY_GIB = 8


def container_cost_per_second(gpu_type: str, cpu_cores: float, memory_gib: float) -> float:
    """Modal's cost per second for a container with the given GPU, CPU, and memory."""
    return (
        MODAL_GPU_PRICE_PER_SEC[gpu_type]
        + cpu_cores * MODAL_CPU_CORE_PRICE_PER_SEC
        + memory_gib * MODAL_MEMORY_GIB_PRICE_PER_SEC
    )


def training_hourly_cost(gpu_type: str) -> float:
    """Modal's cost per hour for a training container on the given GPU, at the prices the rates were set from."""
    return container_cost_per_second(gpu_type, TRAINING_CPU_CORES, TRAINING_MEMORY_GIB) * 3600


def current_container_cost_per_second(gpu_type: str, cpu_cores: float, memory_gib: float) -> float:
    """What Modal charges per second now for a container (MODAL_COST), for the below-cost checks."""
    return MODAL_COST["gpu"][gpu_type] + cpu_cores * MODAL_COST["cpu_core"] + memory_gib * MODAL_COST["memory_gib"]


def lone_request_charge(
    gpu_type: str,
    cold_start_seconds: float,
    busy_seconds: float,
    idle_seconds: float,
    cpu_cores: float,
    memory_gib: float,
) -> float:
    """
    Charge that covers a request with a GPU container to itself.

    Modal bills the container's cold start, the request's work, and the warm window it
    idles for afterwards. Returns that cost plus markup, rounded up to the cent.
    """
    seconds = cold_start_seconds + busy_seconds + idle_seconds
    cost = seconds * container_cost_per_second(gpu_type, cpu_cores, memory_gib)
    return math.ceil(cost * PRICE_MARKUP * 100) / 100


# GPU pricing tiers for training (at least PRICE_MARKUP over Modal's cost, enforced below)
GPU_PRICING = {
    "t4": {
        "display_name": "NVIDIA T4",
        "rate_per_hour": 0.98,
        "description": "Budget-friendly option for smaller models",
    },
    "a10g": {
        "display_name": "NVIDIA A10G",
        "rate_per_hour": 1.64,
        "description": "Best price/performance balance (recommended)",
    },
    "a100": {
        "display_name": "NVIDIA A100",
        "rate_per_hour": 3.25,
        "description": "Fastest training for large models",
    },
}

for _gpu_type, _info in GPU_PRICING.items():
    _hourly_cost = current_container_cost_per_second(_gpu_type, TRAINING_CPU_CORES, TRAINING_MEMORY_GIB) * 3600
    if _info["rate_per_hour"] < _hourly_cost * PRICE_MARKUP:
        raise RuntimeError(f"{_gpu_type} training rate ${_info['rate_per_hour']}/h is below Modal's cost plus markup")

# Minimum and maximum credit purchase amounts
MIN_CREDIT_PURCHASE = 5.0
MAX_CREDIT_PURCHASE = 500.0


# Storage (STORAGE_PLAN.md). Storing has no fee, so what is stored is paid from the margin on
# the credits that were bought or spent: every class of stored bytes has a bound per dollar, and
# the checks below fail the import when a store, a price or a limit would let a class cost more
# than its share of the margin floor.
KB, MB, GB = 10**3, 10**6, 10**9

# Stripe's fee on a purchase: a share and a fixed part, plus a share on international cards.
# It isn't in any price; it comes out of the margin, most of all on the smallest purchase.
STRIPE_FEE_SHARE = 0.029
STRIPE_FEE_FIXED_USD = 0.30
STRIPE_INTERNATIONAL_SHARE = 0.015

# The least of a purchased dollar left after Modal's cost and Stripe's fee: 0.1268
NET_MARGIN_FLOOR = (1 - 1 / PRICE_MARKUP) - (
    STRIPE_FEE_SHARE + STRIPE_INTERNATIONAL_SHARE + STRIPE_FEE_FIXED_USD / MIN_CREDIT_PURCHASE
)

# $ per GB-month by where bytes live (vendor pages read 2026-12-01): an object store (R2), a
# Modal volume at list price, and Postgres (provisioned disk with headroom, which never shrinks)
STORAGE_COST = {"object": 0.015, "volume": 0.0838, "postgres": 0.1875}
# Volume files (a custom model, an uploaded SAE, a dataset) count at file size: they cost nothing
# while the account is inside Modal's free 1 TiB (133 GiB used on 2026-12-14). Set this False
# before the TiB runs out: volume bytes then count 5.6 times.
MODAL_VOLUME_FREE_TIER = True
# What a stored byte counts as against a user's limit, so one limit bounds one cost whatever the mix
STORAGE_WEIGHT = {"object": 1, "postgres": 12.5, "volume": 1 if MODAL_VOLUME_FREE_TIER else 5.6}
# Where run payloads live
RUN_STORE = "object"

# $ per GB the backend sends (Railway), and that the GPU workers send (Modal: 0.04 past 1 TiB a month)
BACKEND_EGRESS_PER_GB, MODAL_EGRESS_PER_GB = 0.05, 0.0

# Every run is kept RECENT_DAYS outside the limit, up to this many bytes per dollar it was charged
RECENT_DAYS, RECENT_BYTES_PER_USD = 30, 800 * MB
# An expired run stays listed as a record this long
RECORD_DAYS = 90
# Saved things count against a limit: this much per purchased dollar, within these two bounds
SAVED_BYTES_PER_USD, SAVED_BYTES_MAX, FREE_ACCOUNT_BYTES = 50 * MB, 50 * GB, 100 * MB
SAVED_MONTHS_FUNDED = 36
# Saved runs per user at most, and what a user's chats may count for (8 MB of chat at Postgres's weight)
MAX_SAVED_RUNS = 20_000
CHAT_COUNTED_MAX = 100 * MB
# Inputs a user may have saved under names at most (each picker lists a kind's whole)
MAX_SAVED_INPUTS = 500
# What the backend itself may write to the store per dollar a run was charged (over it, the run isn't kept)
BACKEND_WRITE_BYTES_PER_USD = 250 * MB
# What the backend sends one account of its stored parts in a day; larger reads go by presigned URL.
# A bound per account, not per dollar: an account that reads this much every day costs $0.30 a month.
BACKEND_READ_BYTES_PER_DAY = 200 * MB
# A stored run's row in Postgres while it is kept (a 2 KiB inline result, 4 KiB of inputs, a
# 2 KiB summary and its columns), its record afterwards, and the smallest charge that stores one
RUN_ROW_BYTES, RUN_RECORD_BYTES, MIN_STORED_RUN_CHARGE = 12 * KB, 3 * KB, 0.05
# The fee on an upload that crosses the backend (it pays egress to send the file on): per GB,
# rounded up to the cent, at least UPLOAD_MIN_FEE. Charged on a custom model's file.
UPLOAD_PRICE_PER_GB = 0.07
UPLOAD_MIN_FEE = 0.01

# (class, $ per purchased or charged dollar at its bound, its share of the margin floor)
STORAGE_CLASSES = [
    ("recent runs", STORAGE_COST[RUN_STORE] * RECENT_BYTES_PER_USD / GB * RECENT_DAYS / 30, 0.10),
    ("backend writes", BACKEND_EGRESS_PER_GB * BACKEND_WRITE_BYTES_PER_USD / GB, 0.10),
    (
        "recent runs' rows",
        STORAGE_COST["postgres"] * (RUN_ROW_BYTES * RECENT_DAYS + RUN_RECORD_BYTES * RECORD_DAYS) / 30 / GB / MIN_STORED_RUN_CHARGE,
        0.001,
    ),
    *(
        (
            f"saved, {_store}",
            (0.0 if _store == "volume" and MODAL_VOLUME_FREE_TIER else STORAGE_COST[_store])
            * SAVED_BYTES_PER_USD / STORAGE_WEIGHT[_store] / GB * SAVED_MONTHS_FUNDED,
            0.25,
        )
        for _store in STORAGE_COST
    ),
]

if NET_MARGIN_FLOOR <= 0:
    raise RuntimeError("The smallest purchase leaves no margin after Modal's cost and Stripe's fee")
if RUN_STORE not in STORAGE_COST:
    raise RuntimeError(f"Unknown run store {RUN_STORE}")
for _class, _cost, _share in STORAGE_CLASSES:
    if _cost > _share * NET_MARGIN_FLOOR + 1e-12:
        raise RuntimeError(
            f"Storage class {_class!r} can cost ${_cost:.5f} per dollar, over its {_share:.1%} of the margin floor "
            f"(${_share * NET_MARGIN_FLOOR:.5f})"
        )
if UPLOAD_PRICE_PER_GB < BACKEND_EGRESS_PER_GB * PRICE_MARKUP:
    raise RuntimeError("The upload price is below the backend's egress cost plus markup")


def upload_fee(size_bytes: int) -> float:
    """The fee for an upload of this size that crosses the backend: UPLOAD_PRICE_PER_GB, up to the cent, at least UPLOAD_MIN_FEE."""
    return max(UPLOAD_MIN_FEE, math.ceil(round(size_bytes / GB * UPLOAD_PRICE_PER_GB * 100, 6)) / 100)


def get_credit_balance(db: Session, user_id: int) -> Optional[CreditBalance]:
    """Get user's credit balance."""
    return db.query(CreditBalance).filter(CreditBalance.user_id == user_id).first()


def get_credit_balance_for_update(db: Session, user_id: int) -> Optional[CreditBalance]:
    """
    Get user's credit balance with a row-level lock for safe read-modify-write.

    Callers must commit with no await in between: endpoints run on the event loop with a
    synchronous session, so a lock held across an await makes the next request for the same
    row block the whole server. The lock timeout turns any such wait into an error instead.
    """
    db.execute(text("SET LOCAL lock_timeout = '5s'"))
    return (
        db.query(CreditBalance)
        .filter(CreditBalance.user_id == user_id)
        .with_for_update()
        .first()
    )


# Transactions that put money in: purchases and credits granted. Everything else is usage: the
# charges, and the refunds that settle them (holds and up-front charges give back what went unused).
_ADDED = or_(
    Transaction.transaction_type == TransactionType.CREDIT_PURCHASE,
    and_(Transaction.transaction_type == TransactionType.ADMIN_ADJUSTMENT, Transaction.amount_usd > 0),
)
TRANSACTION_KINDS = ("all", "added", "usage")


def get_user_transactions(
    db: Session, user_id: int, limit: int = 50, offset: int = 0, kind: str = "all"
) -> Tuple[List[Transaction], int]:
    """
    A page of the user's transactions, newest first, and how many there are.

    kind: "all", "added" (purchases and credits granted) or "usage" (charges and their refunds).
    """
    query = db.query(Transaction).filter(Transaction.user_id == user_id)
    if kind == "added":
        query = query.filter(_ADDED)
    elif kind == "usage":
        query = query.filter(not_(_ADDED))
    total = query.count()
    # id breaks ties between rows written in the same instant, so pages don't overlap or skip
    transactions = (
        query.order_by(Transaction.created_at.desc(), Transaction.id.desc())
        .offset(offset).limit(limit).all()
    )
    return transactions, total


def get_transaction_totals(db: Session, user_id: int) -> Tuple[float, float]:
    """All the user's transactions summed: (added, used), used being charges less refunds."""
    added, usage = (
        db.query(
            func.coalesce(func.sum(case((_ADDED, Transaction.amount_usd), else_=0)), 0),
            func.coalesce(func.sum(case((_ADDED, 0), else_=Transaction.amount_usd)), 0),
        )
        .filter(Transaction.user_id == user_id)
        .one()
    )
    return float(added), 0.0 - float(usage)


def _payment_already_credited(db: Session, stripe_payment_intent_id: str) -> bool:
    """Whether a transaction already records this Stripe payment."""
    return (
        db.query(Transaction.id)
        .filter(Transaction.stripe_payment_intent_id == stripe_payment_intent_id)
        .first()
        is not None
    )


def _raise_storage_limit(db: Session, user_id: int) -> None:
    """
    A purchase raises the user's storage limit, in the purchase's own transaction. In a
    savepoint: if it fails the purchase is still credited, and the daily recount sets the limit.
    """
    import logging

    from services.runs import usage

    try:
        with db.begin_nested():
            usage.on_purchase(db, user_id)
    except Exception:
        logging.getLogger(__name__).exception("Couldn't raise the storage limit of user %s after a purchase", user_id)


def add_credits(
    db: Session,
    user_id: int,
    amount_usd: float,
    stripe_payment_intent_id: Optional[str] = None,
    description: Optional[str] = None,
) -> Optional[Transaction]:
    """
    Add credits to user's balance (e.g., from a Stripe payment).

    Idempotent per Stripe payment: the webhook and the frontend's confirm call both credit
    the same payment, usually within a second of each other.

    Args:
        db: Database session
        user_id: User ID
        amount_usd: Amount to add (positive)
        stripe_payment_intent_id: Stripe payment intent ID for reconciliation
        description: Optional description

    Returns:
        Created transaction record, or None if the payment was already credited
    """
    try:
        # Get or create credit balance with row lock for safe concurrent access. A concurrent
        # credit of the same payment waits here, then sees the first one's transaction below.
        credit_balance = get_credit_balance_for_update(db, user_id)
        if not credit_balance:
            credit_balance = CreditBalance(user_id=user_id, balance_usd=0.0, reserved_usd=0.0)
            db.add(credit_balance)
            db.flush()

        if stripe_payment_intent_id and _payment_already_credited(db, stripe_payment_intent_id):
            db.rollback()
            return None

        # Update balance
        credit_balance.balance_usd += _to_decimal(amount_usd)
        credit_balance.updated_at = datetime.utcnow()

        # Create transaction record
        transaction = Transaction(
            user_id=user_id,
            amount_usd=_to_decimal(amount_usd),
            transaction_type=TransactionType.CREDIT_PURCHASE,
            stripe_payment_intent_id=stripe_payment_intent_id,
            description=description or f"Credit purchase: ${amount_usd:.2f}",
        )
        db.add(transaction)
        db.flush()
        _raise_storage_limit(db, user_id)
        db.commit()
    except IntegrityError:
        # The unique index on stripe_payment_intent_id rejected a second credit of the payment
        db.rollback()
        if stripe_payment_intent_id and _payment_already_credited(db, stripe_payment_intent_id):
            return None
        raise

    db.refresh(transaction)
    return transaction


def reserve_credits(
    db: Session, user_id: int, amount_usd: float, job_id: str
) -> bool:
    """
    Reserve credits for a training job.

    Commits together with the session's pending changes, so the new job row and its
    reservation are saved in one transaction (a reservation is only released through its job).

    Args:
        db: Database session
        user_id: User ID
        amount_usd: Amount to reserve
        job_id: Training job ID

    Returns:
        True if reservation successful, False if insufficient balance (nothing is committed)
    """
    # Lock the row to prevent concurrent read-modify-write races
    credit_balance = get_credit_balance_for_update(db, user_id)
    if not credit_balance:
        return False

    if credit_balance.available_balance < amount_usd:
        return False

    credit_balance.reserved_usd += _to_decimal(amount_usd)
    credit_balance.updated_at = datetime.utcnow()
    db.commit()

    return True


def _claim_reservation_release(db: Session, job_id: str) -> bool:
    """
    Mark a training job's credit reservation as released, if it wasn't already.

    Returns False when the reservation was already released (e.g. a failed submission's
    job being cancelled, or a cancelled job reporting completion), so it is never released
    twice. The conditional update locks the job row until commit, so a concurrent claim
    waits and then finds nothing to claim.
    """
    claimed = (
        db.query(TrainingJob)
        .filter(TrainingJob.job_id == job_id, TrainingJob.reservation_released.is_(False))
        .update({TrainingJob.reservation_released: True}, synchronize_session=False)
    )
    return claimed == 1


def charge_credits(
    db: Session,
    user_id: int,
    amount_usd: float,
    reserved_amount: float,
    job_id: str,
    description: Optional[str] = None,
) -> Optional[Transaction]:
    """
    Charge credits for a completed training job and release reservation.

    Args:
        db: Database session
        user_id: User ID
        amount_usd: Actual amount to charge
        reserved_amount: Amount that was reserved
        job_id: Training job ID
        description: Optional description

    Returns:
        Created transaction record, or None if the job's reservation was already released
        (the job was already settled; nothing is charged)
    """
    if not _claim_reservation_release(db, job_id):
        return None

    # Lock the row to prevent concurrent read-modify-write races
    credit_balance = get_credit_balance_for_update(db, user_id)

    # Release reservation
    credit_balance.reserved_usd -= _to_decimal(reserved_amount)

    # Deduct actual cost from balance
    credit_balance.balance_usd -= _to_decimal(amount_usd)
    credit_balance.updated_at = datetime.utcnow()

    # Create charge transaction
    transaction = Transaction(
        user_id=user_id,
        amount_usd=_to_decimal(-amount_usd),  # Negative for deduction
        transaction_type=TransactionType.TRAINING_CHARGE,
        training_job_id=job_id,
        description=description or f"Training job charge: ${amount_usd:.2f}",
    )
    db.add(transaction)

    # If there's a difference (refund), create refund transaction
    # (reserved amounts come back from the DB as Decimal, so do the arithmetic in Decimal)
    refund_amount = _to_decimal(reserved_amount) - _to_decimal(amount_usd)
    if refund_amount > Decimal("0.01"):  # Only if meaningful difference
        refund_transaction = Transaction(
            user_id=user_id,
            amount_usd=_to_decimal(refund_amount),  # Positive for refund
            transaction_type=TransactionType.TRAINING_REFUND,
            training_job_id=job_id,
            description=f"Training job refund (unused reservation): ${refund_amount:.2f}",
        )
        db.add(refund_transaction)

    db.commit()
    db.refresh(transaction)

    return transaction


def refund_credits(
    db: Session,
    user_id: int,
    amount_usd: float,
    reserved_amount: float,
    job_id: str,
    description: Optional[str] = None,
) -> Optional[Transaction]:
    """
    Refund credits for a cancelled/failed training job.

    Args:
        db: Database session
        user_id: User ID
        amount_usd: Partial charge amount (if any work was done)
        reserved_amount: Amount that was reserved
        job_id: Training job ID
        description: Optional description

    Returns:
        Created transaction record, or None if the job's reservation was already released
        (the job was already settled; nothing is charged or refunded)
    """
    if not _claim_reservation_release(db, job_id):
        return None

    # Lock the row to prevent concurrent read-modify-write races
    credit_balance = get_credit_balance_for_update(db, user_id)

    # Release reservation
    credit_balance.reserved_usd -= _to_decimal(reserved_amount)

    # Charge for partial work if any
    if amount_usd > 0:
        credit_balance.balance_usd -= _to_decimal(amount_usd)

    credit_balance.updated_at = datetime.utcnow()

    # Create refund transaction for unused portion
    refund_amount = _to_decimal(reserved_amount) - _to_decimal(amount_usd)
    transaction = Transaction(
        user_id=user_id,
        amount_usd=_to_decimal(refund_amount),  # Positive for refund
        transaction_type=TransactionType.TRAINING_REFUND,
        training_job_id=job_id,
        description=description or f"Training job cancelled - refund: ${refund_amount:.2f}",
    )
    db.add(transaction)

    # If partial charge, also record that
    if amount_usd > 0:
        charge_transaction = Transaction(
            user_id=user_id,
            amount_usd=_to_decimal(-amount_usd),
            transaction_type=TransactionType.TRAINING_CHARGE,
            training_job_id=job_id,
            description=f"Training job partial charge: ${amount_usd:.2f}",
        )
        db.add(charge_transaction)

    db.commit()
    db.refresh(transaction)

    return transaction


def validate_purchase_amount(amount_usd: float) -> bool:
    """
    Validate that a purchase amount is within allowed limits.

    Args:
        amount_usd: Amount in USD

    Returns:
        True if valid, False otherwise
    """
    return MIN_CREDIT_PURCHASE <= amount_usd <= MAX_CREDIT_PURCHASE


def _deduct(
    db: Session,
    user_id: int,
    cost: float,
    transaction_type: TransactionType,
    description: str,
) -> Transaction:
    """
    Deduct a charge from the user's balance and record it, in one committed transaction.

    Credits reserved for training jobs aren't spendable, so the charge must fit in the
    available balance (balance minus reserved), the amount check_sufficient_balance checks.
    Otherwise a job's reservation could be spent and its settlement drive the balance negative.

    Raises:
        InsufficientBalanceError: the available balance doesn't cover the charge (nothing
            is deducted, and the balance row's lock is released)
    """
    cost_decimal = _to_decimal(cost)

    # Lock the row to prevent concurrent read-modify-write races
    credit_balance = get_credit_balance_for_update(db, user_id)
    available = credit_balance.available_balance if credit_balance else 0
    if available < cost_decimal:
        db.rollback()
        raise InsufficientBalanceError(required=cost, available=float(available))

    # Deduct cost from balance
    credit_balance.balance_usd -= cost_decimal
    credit_balance.updated_at = datetime.utcnow()

    # Create transaction record
    transaction = Transaction(
        user_id=user_id,
        amount_usd=-cost_decimal,  # Negative for deduction
        transaction_type=transaction_type,
        description=description,
    )
    db.add(transaction)
    db.commit()
    db.refresh(transaction)
    _note(-cost_decimal)

    return transaction


def check_sufficient_balance(db: Session, user_id: int, required_amount: float) -> bool:
    """
    Check if user has sufficient available balance.

    A plain read, after which the session's transaction is ended (committed) so nothing is
    held open across the GPU call that usually follows. The charge_* functions lock the row
    and re-check the balance when they charge.
    """
    credit_balance = get_credit_balance(db, user_id)
    available = credit_balance.available_balance if credit_balance else None
    db.commit()
    return available is not None and available >= required_amount


# Base inference pricing (per 1000 tokens, 30% markup on Modal GPU costs)
# Set when small models ran on a T4; models now served by the L4 tier are scaled up
# by the GPU rate difference (see get_inference_multiplier)
BASE_INFERENCE_PRICING = {
    "input": 0.05,    # $0.05 per 1000 input tokens ($50 per 1M)
    "output": 0.10,   # $0.10 per 1000 output tokens ($100 per 1M)
}

# Model size multipliers for inference pricing
# Larger models use more GPU memory and compute, so they cost more
# Multipliers based on approximate compute requirements relative to smallest model
MODEL_SIZE_MULTIPLIERS = {
    # Ozera models (small, run on L4)
    "nano": 1.0,
    "mini": 1.5,
    # SmolLM family (instruct variants share the base model's compute)
    "smollm-135m": 1.0,      # 135M params, baseline (L4)
    "smollm-135m-it": 1.0,
    "smollm-360m": 2.0,      # 360M params, ~2.7x compute (L4)
    "smollm-360m-it": 2.0,
    "smollm3-3b": 12.0,      # 3B params (A10G, 2x T4 GPU cost)
    "smollm3-3b-it": 12.0,
    # Qwen family
    "qwen3-0.6b": 3.0,       # 600M params (L4)
    "qwen3-0.6b-it": 3.0,
    "qwen3-1.7b": 5.0,       # 1.7B params (L4)
    "qwen3-1.7b-it": 5.0,
    "qwen3-4b": 16.0,        # 4B params (A10G, 2x T4 GPU cost)
    "qwen3-4b-it": 16.0,
    # Gemma family
    "gemma-3-270m": 1.5,     # 270M params, 262K vocab (L4)
    "gemma-3-270m-it": 1.5,
    "gemma-3-1b": 4.0,       # 1B params, 262K vocab (L4)
    "gemma-3-1b-it": 4.0,
}

# Default multiplier for unknown models
DEFAULT_MODEL_MULTIPLIER = 1.0


# Per-request minimums for the inference workers (L4 and A10G tiers). A request that finds
# no warm container pays for the whole container lifetime Modal bills; per-token charges
# cover the work of requests that share a warm container.
INFERENCE_CPU_CORES = 2
INFERENCE_MEMORY_GIB = 8
INFERENCE_COLD_START_SECONDS = {"l4": 30, "a10g": 60}  # Boot, imports, model load (estimates)
INFERENCE_BUSY_SECONDS = {"l4": 10, "a10g": 20}  # Generation plus activation capture (estimates)


def min_gpu_request_charge(model_id: str, busy_seconds: dict[str, float] = INFERENCE_BUSY_SECONDS) -> float:
    """Minimum charge for a request to the inference worker that serves a model."""
    tier = get_gpu_tier(model_id)
    return lone_request_charge(
        gpu_type=tier,
        cold_start_seconds=INFERENCE_COLD_START_SECONDS[tier],
        busy_seconds=busy_seconds[tier],
        idle_seconds=INFERENCE_SCALEDOWN_SECONDS[tier],
        cpu_cores=INFERENCE_CPU_CORES,
        memory_gib=INFERENCE_MEMORY_GIB,
    )


def get_model_multiplier(model_id: str) -> float:
    """Get the pricing multiplier for a model based on its size."""
    return MODEL_SIZE_MULTIPLIERS.get(model_id, DEFAULT_MODEL_MULTIPLIER)


def get_inference_multiplier(model_id: str) -> float:
    """
    Get the pricing multiplier for GPU inference on a model.

    The size multiplier, scaled by the L4/T4 rate for models on the L4 tier. A10G
    models already carry their GPU cost in their size multiplier.
    """
    multiplier = get_model_multiplier(model_id)
    if get_gpu_tier(model_id) == "l4":
        multiplier *= MODAL_GPU_PRICE_PER_SEC["l4"] / MODAL_GPU_PRICE_PER_SEC["t4"]
    return multiplier


def calculate_inference_cost(prompt_tokens: int, generated_tokens: int, model_id: str = None) -> float:
    """
    Calculate the cost for an inference request.

    Args:
        prompt_tokens: Number of input tokens
        generated_tokens: Number of output tokens
        model_id: Model identifier for size-based pricing (optional)

    Returns:
        Cost in USD (at least the model's per-request minimum, see min_gpu_request_charge)
    """
    multiplier = get_inference_multiplier(model_id)
    input_cost = (prompt_tokens / 1000) * BASE_INFERENCE_PRICING["input"] * multiplier
    output_cost = (generated_tokens / 1000) * BASE_INFERENCE_PRICING["output"] * multiplier
    return max(input_cost + output_cost, min_gpu_request_charge(model_id))


def charge_inference(
    db: Session,
    user_id: int,
    prompt_tokens: int,
    generated_tokens: int,
    model_name: str,
    description: Optional[str] = None,
) -> Transaction:
    """
    Charge credits for an inference request.

    Args:
        db: Database session
        user_id: User ID
        prompt_tokens: Number of input tokens
        generated_tokens: Number of output tokens
        model_name: Name of the model used (also used for size-based pricing)
        description: Optional description

    Returns:
        Created transaction record
    """
    cost = calculate_inference_cost(prompt_tokens, generated_tokens, model_id=model_name)
    return _deduct(
        db, user_id, cost, TransactionType.INFERENCE_CHARGE,
        description or f"Inference ({model_name}): {prompt_tokens} input + {generated_tokens} output tokens",
    )


def settle_inference_uncommitted(
    db: Session,
    user_id: int,
    charged_usd: float,
    actual_usd: float,
    description: str,
) -> float:
    """
    Settle an inference request that was charged up front to what it actually cost, without
    committing: the caller commits it with what the settlement closes (a stream's pending row),
    so neither happens without the other.

    Streaming is charged for max_tokens before it starts. If the request cost less (it
    stopped early, or failed and is owed actual_usd=0, as failed requests aren't charged
    elsewhere either), the difference is refunded. If it cost more (its prompt had more
    tokens than estimated), the rest is charged, up to the available balance so the
    balance never goes negative.

    actual_usd should come from calculate_inference_cost, which keeps the per-request minimum.

    Returns:
        The amount refunded (negative if more was charged; 0 if nothing changed)
    """
    # The ledger stores 4 decimal places
    delta = (_to_decimal(charged_usd) - _to_decimal(actual_usd)).quantize(Decimal("0.0001"))
    if delta == 0:
        return 0.0

    # Lock the row to prevent concurrent read-modify-write races
    credit_balance = get_credit_balance_for_update(db, user_id)
    if credit_balance is None:
        return 0.0

    if delta > 0:
        amount = delta
        transaction_type = TransactionType.INFERENCE_REFUND
    else:
        amount = -min(-delta, max(credit_balance.available_balance, Decimal(0)))
        transaction_type = TransactionType.INFERENCE_CHARGE
        if amount == 0:
            return 0.0

    credit_balance.balance_usd += amount
    credit_balance.updated_at = datetime.utcnow()
    db.add(Transaction(
        user_id=user_id,
        amount_usd=amount,
        transaction_type=transaction_type,
        description=description,
    ))
    return float(amount)


def settle_inference_charge(
    db: Session,
    user_id: int,
    charged_usd: float,
    actual_usd: float,
    description: str,
) -> float:
    """settle_inference_uncommitted, committed at once (the balance row's lock is released either way)."""
    amount = settle_inference_uncommitted(db, user_id, charged_usd, actual_usd, description)
    if amount:
        db.commit()
    else:
        db.rollback()
    return amount


def charge_flat(
    db: Session,
    user_id: int,
    amount_usd: float,
    transaction_type: TransactionType,
    description: str,
) -> Transaction:
    """
    Charge a fixed amount, e.g. the per-request minimum for a GPU call not priced by tokens.

    Args:
        db: Database session
        user_id: User ID
        amount_usd: Amount to charge
        transaction_type: Transaction type to record
        description: Transaction description

    Returns:
        Created transaction record
    """
    return _deduct(db, user_id, amount_usd, transaction_type, description)


# Patching experiment pricing
# Patching is more compute-intensive than regular inference because it:
# 1. Captures activations from source prompt (forward pass with hooks)
# 2. Runs baseline generation (multiple forward passes)
# 3. Runs patched generation (multiple forward passes with activation injection)
# We charge a multiplier on top of regular inference pricing
PATCHING_MULTIPLIER = 3.0  # 3x cost of regular inference

# GPU work per patching experiment: capture, baseline, and patched generation (estimates)
PATCHING_BUSY_SECONDS = {"l4": 20, "a10g": 40}


def calculate_patching_cost(
    source_tokens: int,
    target_tokens: int,
    generated_tokens: int,
    model_id: str,
    num_patches: int = 1,
) -> float:
    """
    Calculate the cost for a patching experiment.

    Args:
        source_tokens: Number of tokens in source prompt
        target_tokens: Number of tokens in target prompt
        generated_tokens: Number of tokens generated (for both baseline and patched)
        model_id: Model identifier for size-based pricing
        num_patches: Number of patches applied (more patches = more compute)

    Returns:
        Cost in USD
    """
    model_multiplier = get_inference_multiplier(model_id)

    # Input cost: source prompt + target prompt (both processed)
    total_input_tokens = source_tokens + target_tokens
    input_cost = (total_input_tokens / 1000) * BASE_INFERENCE_PRICING["input"] * model_multiplier

    # Output cost: 2x generated tokens (baseline + patched generation)
    total_output_tokens = generated_tokens * 2
    output_cost = (total_output_tokens / 1000) * BASE_INFERENCE_PRICING["output"] * model_multiplier

    # Apply patching multiplier (for activation capture and injection overhead)
    base_cost = (input_cost + output_cost) * PATCHING_MULTIPLIER

    # Small additional cost per patch (more hooks = more overhead)
    patch_overhead = num_patches * 0.001 * model_multiplier  # $0.001 per patch

    return max(base_cost + patch_overhead, min_gpu_request_charge(model_id, PATCHING_BUSY_SECONDS))


def estimate_patching_cost(
    source_prompt_length: int,
    target_prompt_length: int,
    max_tokens: int,
    model_id: str,
    num_patches: int = 1,
) -> float:
    """
    Estimate the cost for a patching experiment before running.

    Uses character counts to estimate token counts (rough approximation).

    Args:
        source_prompt_length: Character length of source prompt
        target_prompt_length: Character length of target prompt
        max_tokens: Maximum tokens to generate
        model_id: Model identifier
        num_patches: Number of patches to apply

    Returns:
        Estimated cost in USD
    """
    # Rough estimate: 4 characters per token on average
    estimated_source_tokens = max(source_prompt_length // 4, 1)
    estimated_target_tokens = max(target_prompt_length // 4, 1)

    return calculate_patching_cost(
        source_tokens=estimated_source_tokens,
        target_tokens=estimated_target_tokens,
        generated_tokens=max_tokens,
        model_id=model_id,
        num_patches=num_patches,
    )


def calculate_probe_cost(
    model_id: str,
    parameters: int,
    num_layers: int,
    hidden_dim: int,
    num_examples: int,
    total_tokens: int,
) -> float:
    """
    Cost of a probe training run (a forward pass over every example, then probes fit at every layer).

    Charged like a lone request to the model's inference worker (cold start, the run, and the
    warm window after it), for the GPU time the run is estimated to take: that grows with
    examples × tokens × model size (see core.probes.budget). At least min_gpu_request_charge.

    Args:
        model_id: Model the probes are trained on (picks the GPU tier)
        parameters, num_layers, hidden_dim: The model's size
        num_examples: All examples (train, test and out-of-distribution)
        total_tokens: Tokens over all their sequences (estimated before the run, counted after)
    """
    tier = get_gpu_tier(model_id)
    busy = estimate_probe_run_seconds(tier, parameters, num_layers, hidden_dim, num_examples, total_tokens)
    return min_gpu_request_charge(model_id, {tier: max(busy, INFERENCE_BUSY_SECONDS[tier])})


def calculate_probe_ablation_cost(
    model_id: str,
    parameters: int,
    num_layers: int,
    hidden_dim: int,
    num_examples: int,
    total_tokens: int,
    method: str,
) -> float:
    """
    Cost of a directional ablation run: three forward passes over the dataset with next-token
    logits, and probes refit at every layer (see core.probes.budget.estimate_ablation_seconds).

    Charged like calculate_probe_cost, for the GPU time the run is estimated to take.
    """
    tier = get_gpu_tier(model_id)
    busy = estimate_probe_ablation_seconds(tier, parameters, num_layers, hidden_dim, num_examples, total_tokens, method)
    return min_gpu_request_charge(model_id, {tier: max(busy, INFERENCE_BUSY_SECONDS[tier])})


def calculate_probe_matrix_cost(
    model_id: str,
    parameters: int,
    num_layers: int,
    hidden_dim: int,
    train_sizes: list[int],
    num_models: int,
    num_examples: int,
    total_tokens: int,
) -> float:
    """
    Cost of a generalization run: every dataset through every model (the model, and any
    base/instruct sibling, loaded during the run), then probes fit on each model's copy of
    each dataset (see core.probes.budget.estimate_matrix_seconds).

    Charged like calculate_probe_cost, for the GPU time the run is estimated to take.

    Args:
        train_sizes: Each dataset's training examples
        num_models: 1, or 2 with a sibling model
        num_examples: Examples over all datasets
        total_tokens: Tokens over every model's passes
    """
    tier = get_gpu_tier(model_id)
    busy = estimate_probe_matrix_seconds(
        tier, parameters, num_layers, hidden_dim, train_sizes, num_models, num_examples, total_tokens,
    )
    return min_gpu_request_charge(model_id, {tier: max(busy, INFERENCE_BUSY_SECONDS[tier])})


def calculate_probe_sae_cost(
    model_id: str,
    parameters: int,
    hidden_dim: int,
    num_examples: int,
    total_tokens: int,
    sae_latents: int,
) -> float:
    """
    Cost of an SAE run: loading the SAE, the dataset through the model and the SAE, and
    probes fit at one layer (see core.probes.budget.estimate_sae_seconds).

    Charged like calculate_probe_cost, for the GPU time the run is estimated to take.
    """
    tier = get_gpu_tier(model_id)
    busy = estimate_probe_sae_seconds(tier, parameters, hidden_dim, num_examples, total_tokens, sae_latents)
    return min_gpu_request_charge(model_id, {tier: max(busy, INFERENCE_BUSY_SECONDS[tier])})


def calculate_geometry_cost(
    model_id: str,
    parameters: int,
    num_layers: int,
    hidden_dim: int,
    num_examples: int,
    num_values: int,
    total_tokens: int,
) -> float:
    """
    Cost of a Geometry Lab run: a forward pass over every example (each template with each
    value), then the class means' PCA and the shape tests at every layer (see
    core.geometry.budget.estimate_run_seconds).

    Charged like calculate_probe_cost, for the GPU time the run is estimated to take.

    Args:
        model_id: Model read (picks the GPU tier)
        parameters, num_layers, hidden_dim: The model's size
        num_examples: Templates × values
        num_values: The concept's values
        total_tokens: Tokens over every example (estimated before the run, counted after)
    """
    tier = get_gpu_tier(model_id)
    busy = estimate_geometry_run_seconds(tier, parameters, num_layers, hidden_dim, num_examples, num_values, total_tokens)
    return min_gpu_request_charge(model_id, {tier: max(busy, INFERENCE_BUSY_SECONDS[tier])})


def calculate_geometry_steer_cost(
    model_id: str,
    parameters: int,
    hidden_dim: int,
    num_examples: int,
    total_tokens: int,
    eval_passes: int,
    eval_tokens: int,
    num_values: int,
) -> float:
    """
    Cost of a Geometry Lab steering run: a pass over the concept's examples for the class
    means, then the eval prompt with each value and with each steering method at each step,
    each with next-token logits (see core.geometry.budget.estimate_steer_seconds).

    Charged like calculate_probe_cost, for the GPU time the run is estimated to take.

    Args:
        model_id: Model steered (picks the GPU tier)
        parameters, hidden_dim: The model's size
        num_examples: The concept's templates × values
        total_tokens: Tokens over those examples
        eval_passes, eval_tokens: Passes over the eval prompt, and their tokens
        num_values: The concept's values
    """
    tier = get_gpu_tier(model_id)
    busy = estimate_geometry_steer_seconds(
        tier, parameters, hidden_dim, num_examples, total_tokens, eval_passes, eval_tokens, num_values,
    )
    return min_gpu_request_charge(model_id, {tier: max(busy, INFERENCE_BUSY_SECONDS[tier])})


def calculate_geometry_sae_cost(
    model_id: str,
    parameters: int,
    hidden_dim: int,
    num_examples: int,
    num_values: int,
    total_tokens: int,
    span_tokens: int,
    sae_latents: int,
) -> float:
    """
    Cost of a Geometry Lab SAE run: loading the SAE, a pass over the concept's examples, their
    read spans through the SAE, and the greedy fits (see core.geometry.budget.estimate_sae_seconds).

    Charged like calculate_probe_cost, for the GPU time the run is estimated to take.

    Args:
        model_id: Model read (picks the GPU tier)
        parameters, hidden_dim: The model's size
        num_examples: The concept's templates × values; num_values: its values
        total_tokens: Tokens over those examples
        span_tokens: Tokens in their read spans (through the SAE)
        sae_latents: The SAE's features
    """
    tier = get_gpu_tier(model_id)
    busy = estimate_geometry_sae_seconds(
        tier, parameters, hidden_dim, num_examples, num_values, total_tokens, span_tokens, sae_latents,
    )
    return min_gpu_request_charge(model_id, {tier: max(busy, INFERENCE_BUSY_SECONDS[tier])})


def calculate_attribution_cost(model_id: str, busy_seconds: float) -> float:
    """
    Cost of an Attribution run (a sweep, exact patching, or an ablation), for the GPU time it
    is estimated to take: core.attribution.budget's estimate_sweep_seconds,
    estimate_verify_seconds or estimate_ablate_seconds.

    Charged like calculate_probe_cost: a lone request to the model's inference worker (cold
    start, the run, and the warm window after it), at least min_gpu_request_charge.

    Args:
        model_id: Model run (picks the GPU tier)
        busy_seconds: The run's estimated GPU seconds (from estimated sizes before the run,
            from its real token counts after)
    """
    tier = get_gpu_tier(model_id)
    return min_gpu_request_charge(model_id, {tier: max(busy_seconds, INFERENCE_BUSY_SECONDS[tier])})


def calculate_diff_cost(model_id: str, busy_seconds: float) -> float:
    """
    Cost of a Model Diff run (layers, directions or patch), for the GPU time it is estimated
    to take: core.diff.budget's estimate_layers_seconds, estimate_directions_seconds or
    estimate_patch_seconds, which count both models' passes and the second model's load.

    Charged like calculate_probe_cost: a lone request to the inference worker of the pair's
    tier (cold start, the run, and the warm window after it), at least min_gpu_request_charge.

    Args:
        model_id: The pair's base model (both models are on its GPU tier)
        busy_seconds: The run's estimated GPU seconds (from estimated sizes before the run,
            from its real token counts after)
    """
    tier = get_gpu_tier(model_id)
    return min_gpu_request_charge(model_id, {tier: max(busy_seconds, INFERENCE_BUSY_SECONDS[tier])})


# Atlas jobs run on a GPU container of their own (services/modal_feature_stats.py), billed from
# its cold start (boot and image; loading the model and SAE is in the job's estimate) to its
# scaledown, for the CPU and memory it reserves
ATLAS_COLD_START_SECONDS = 60

if MAX_ATLAS_SECONDS >= ATLAS_TIMEOUT_SECONDS:
    raise RuntimeError("Atlas jobs may be estimated to run past their container's timeout")


def calculate_atlas_cost(model_id: str, seconds: float) -> float:
    """
    Cost of an atlas job estimated (or measured) to keep its GPU busy for `seconds`: the whole
    container lifetime Modal bills, on the model's GPU tier, plus markup.
    """
    return lone_request_charge(
        gpu_type=get_gpu_tier(model_id),
        cold_start_seconds=ATLAS_COLD_START_SECONDS,
        busy_seconds=seconds,
        idle_seconds=ATLAS_SCALEDOWN_SECONDS,
        cpu_cores=ATLAS_CPU,
        memory_gib=ATLAS_MEMORY_MB / 1024,
    )


# Circuit Tracing runs on a worker of its own (services/modal_circuits.py), billed from its cold
# start (boot and the image's imports; loading the model and its transcoders is in each run's
# estimate) through the warm window it idles for afterwards, for the CPU and memory it reserves.
# The cold start is an estimate, not yet measured on a deployed worker.
CIRCUIT_COLD_START_SECONDS = 60

if MAX_CIRCUIT_SECONDS >= CIRCUIT_TIMEOUT_SECONDS:
    raise RuntimeError("Circuit jobs may be estimated to run past their worker's timeout")


def calculate_circuit_cost(model_id: str, busy_seconds: float) -> float:
    """
    Cost of a Circuit Tracing run (a graph or an intervention) estimated, or measured, to keep
    its worker busy for `busy_seconds` (core.circuits.budget): a lone request to the circuits
    worker of the model's GPU tier (cold start, the run, and the warm window after it), plus markup.
    """
    tier = get_gpu_tier(model_id)
    if tier not in CIRCUIT_SCALEDOWN_SECONDS:
        raise ValueError(f"There is no circuits worker on the {tier} tier")
    return lone_request_charge(
        gpu_type=tier,
        cold_start_seconds=CIRCUIT_COLD_START_SECONDS,
        busy_seconds=busy_seconds,
        idle_seconds=CIRCUIT_SCALEDOWN_SECONDS[tier],
        cpu_cores=CIRCUIT_CPU,
        memory_gib=CIRCUIT_MEMORY_MB / 1024,
    )


# Claude API list prices per million tokens (autointerp and the assistant; checked 2026-11-12
# against Anthropic's model tables). Cache reads are a per-model fraction of input (0.05x on
# Opus 5.5 and Sonnet 5.5, 0.1x elsewhere); 5-minute cache writes are 1.25x input and 1-hour
# ones 2x; the Message Batches API halves every token's price, cache reads and writes included.
# Haiku 5.5 has a second rate card for prompts over 100k tokens ("long"). Opus 5, Opus 4.8 and
# Sonnet 5 are where the assistant's server-side refusal fallbacks may run a call.
CLAUDE_PRICES_CHECKED = "2026-11-12"
CLAUDE_PRICES = {
    "claude-haiku-4-5": {"input": 1.00, "output": 5.00, "cache_read": 0.10},
    "claude-haiku-5-5": {
        "input": 0.10, "output": 0.50, "cache_read": 0.01,
        "long": {"above": 100_000, "input": 0.50, "output": 2.50, "cache_read": 0.05},
    },
    "claude-sonnet-5": {"input": 2.00, "output": 10.00, "cache_read": 0.20},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10},
    "claude-opus-4-8": {"input": 5.00, "output": 25.00, "cache_read": 0.50},
    "claude-opus-5": {"input": 5.00, "output": 25.00, "cache_read": 0.50},
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20},
}
CLAUDE_CACHE_WRITE_MULTIPLIER = 1.25
CLAUDE_CACHE_WRITE_1H_MULTIPLIER = 2.0
CLAUDE_BATCH_MULTIPLIER = 0.5

for _model in autointerp_budget.MODELS:
    if _model not in CLAUDE_PRICES:
        raise RuntimeError(f"Autointerp model {_model} has no price in CLAUDE_PRICES")


def claude_cost(model_id: str, usage: Usage, batch: bool = False) -> float:
    """
    What Anthropic bills for a model's usage, in USD (no markup).

    A model with a long-prompt rate card is priced on it when the usage's prompt is over its
    threshold: exact for one request's usage, and never less than the bill for usage summed
    over several requests.
    """
    price = CLAUDE_PRICES[model_id]
    long = price.get("long")
    if long is not None and usage.prompt_tokens > long["above"]:
        price = {**price, **long}
    cost = (
        usage.input_tokens * price["input"]
        + usage.cache_write_tokens * price["input"] * CLAUDE_CACHE_WRITE_MULTIPLIER
        + usage.cache_write_1h_tokens * price["input"] * CLAUDE_CACHE_WRITE_1H_MULTIPLIER
        + usage.cache_read_tokens * price["cache_read"]
        + usage.output_tokens * price["output"]
    ) / 1e6
    return cost * (CLAUDE_BATCH_MULTIPLIER if batch else 1.0)


def calculate_autointerp_cost(usage: dict[str, Usage], batch: bool = False, cpu_seconds: float = 0.0, cpu_cores: float = 1.0, memory_gib: float = 1.0) -> float:
    """
    Charge for autointerp usage (tokens by model), plus any Modal CPU time its stages ran, with
    markup. Settling on reported usage keeps every charge above cost.
    """
    tokens = sum(claude_cost(model_id, u, batch) for model_id, u in usage.items())
    cpu = cpu_seconds * (cpu_cores * MODAL_CPU_CORE_PRICE_PER_SEC + memory_gib * MODAL_MEMORY_GIB_PRICE_PER_SEC)
    return (tokens + cpu) * PRICE_MARKUP


def autointerp_bound(requests: list[tuple[str, int, int]], batch: bool = False, cached: bool = False) -> float:
    """
    The most a set of requests can cost, with markup: each one's exact input and max_tokens of
    output. Requests are (model, input tokens, max_tokens); with cached (requests that mark a
    prefix for caching), input is priced as cache writes, the dearest input.
    """
    usage: dict[str, Usage] = {}
    for model_id, input_tokens, max_tokens in requests:
        tokens = Usage(cache_write_tokens=input_tokens) if cached else Usage(input_tokens=input_tokens)
        usage[model_id] = usage.get(model_id, Usage()) + tokens + Usage(output_tokens=max_tokens)
    return calculate_autointerp_cost(usage, batch)


def estimate_autointerp_cost(explainer: str, scorer: str, features: int = 1, scored: bool = True, batch: bool = False) -> float:
    """The expected charge for explaining (and scoring) features, from the measured tokens per feature."""
    usage = {
        model_id: Usage(input_tokens=t["input"] * features, output_tokens=t["output"] * features)
        for model_id, t in autointerp_budget.estimated_tokens(explainer, scorer, scored).items()
    }
    return calculate_autointerp_cost(usage, batch)


def autointerp_tokens_cost(tokens: dict[str, dict[str, int]], batch: bool = True) -> float:
    """Charge for {model: {"input", "output"}} tokens (e.g. a job's upper bound), with markup."""
    return calculate_autointerp_cost(
        {model_id: Usage(input_tokens=t["input"], output_tokens=t["output"]) for model_id, t in tokens.items()}, batch,
    )


# Autointerp jobs' stages run on CPU containers of their own (services/modal_feature_stats.py),
# each billed from its cold start to its scaledown. A job runs AUTOINTERP_STAGES of them
# (prepare, submit, collect the explanations, collect the scores); its hold covers each one's
# timeout, and it's charged the seconds they report.
AUTOINTERP_STAGES = 4
AUTOINTERP_COLD_START_SECONDS = 15
# Seconds a stage is expected to run, for estimates
AUTOINTERP_STAGE_SECONDS = 60


def autointerp_cpu_cost(seconds: float, stages: int) -> float:
    """Charge for autointerp stages that ran `seconds` in all, with markup."""
    billed = seconds + stages * (AUTOINTERP_COLD_START_SECONDS + AUTOINTERP_SCALEDOWN_SECONDS)
    return calculate_autointerp_cost({}, cpu_seconds=billed, cpu_cores=AUTOINTERP_CPU, memory_gib=AUTOINTERP_MEMORY_MB / 1024)


def autointerp_stage_bound(stages: int) -> float:
    """The most stages can cost: each one running to its timeout."""
    return autointerp_cpu_cost(stages * AUTOINTERP_TIMEOUT_SECONDS, stages)


def estimate_autointerp_job(explainer: str, scorer: str, features: int, scored: int, controls: int) -> tuple[float, float]:
    """
    (expected charge, expected hold) of a job explaining features + controls and scoring scored +
    controls, at batch prices: tokens from the measured tokens per feature, and the hold from
    the same estimate of each request's input with room for any explanation and every
    request's max_tokens of output (the real hold comes from counting the job's prompts).
    """
    explained, scoring = features + controls, scored + controls

    def tokens(per_feature, n_explained: int, n_scored: int) -> dict[str, dict[str, int]]:
        total: dict[str, dict[str, int]] = {}
        for n, scored_too in ((n_scored, True), (n_explained - n_scored, False)):
            for model_id, t in per_feature(explainer, scorer, scored_too).items():
                entry = total.setdefault(model_id, {"input": 0, "output": 0})
                entry["input"] += t["input"] * n
                entry["output"] += t["output"] * n
        return total

    expected = autointerp_tokens_cost(tokens(autointerp_budget.estimated_tokens, explained, scoring))
    expected += autointerp_cpu_cost(AUTOINTERP_STAGES * AUTOINTERP_STAGE_SECONDS, AUTOINTERP_STAGES)
    hold = autointerp_tokens_cost(tokens(autointerp_budget.estimated_bound_tokens, explained, scoring))
    hold += autointerp_stage_bound(AUTOINTERP_STAGES)
    return expected, hold


# One feature explained and scored synchronously is charged its usage, at least this: one
# feature's expected cost at full price on the priciest pair of models allowed for it
MIN_AUTOINTERP_CHARGE = math.ceil(max(
    estimate_autointerp_cost(explainer, scorer)
    for explainer in autointerp_budget.SINGLE_FEATURE_MODELS
    for scorer in autointerp_budget.SINGLE_FEATURE_MODELS
) * 100) / 100


# Testing explanations (AUTOINTERP_PLAN.md, Phase 3)

def estimate_hypothesis_cost(scorer: str, baseline: bool = False) -> float:
    """The expected charge for scoring a user's explanation of a feature (with the token baseline's detection, if it's run too)."""
    t = autointerp_budget.estimated_score_tokens(scorer, baseline)
    return calculate_autointerp_cost({scorer: Usage(input_tokens=t["input"], output_tokens=t["output"])})


# Scoring a hypothesis is charged its usage, at least this: one scoring pass's expected cost on
# the priciest scorer allowed for a single feature
MIN_HYPOTHESIS_CHARGE = math.ceil(max(
    estimate_hypothesis_cost(scorer) for scorer in autointerp_budget.SINGLE_FEATURE_MODELS
) * 100) / 100


def estimate_generation_cost(generator: str) -> float:
    """The expected charge for the request writing a generation test's texts."""
    t = autointerp_budget.estimated_generation_tokens(generator)
    return calculate_autointerp_cost({generator: Usage(input_tokens=t["input"], output_tokens=t["output"])})


def calculate_generation_read_cost(
    model_id: str,
    parameters: int,
    hidden_dim: int,
    num_texts: int,
    total_tokens: int,
    sae_latents: int,
) -> float:
    """
    Cost of a generation test's GPU call: its texts through the model and the SAE on the model's
    inference worker (the code an atlas reads its corpus with, so activations compare with the
    atlas's). Charged like a probe's SAE run, for the GPU time it's estimated to take: at least
    the worker's request minimum, and at least MIN_SAE_CHARGE.
    """
    return max(MIN_SAE_CHARGE, calculate_probe_sae_cost(model_id, parameters, hidden_dim, num_texts, total_tokens, sae_latents))


def generation_read_bound(model_id: str, parameters: int, hidden_dim: int, sae_latents: int) -> float:
    """The most a generation test's GPU call is charged: every text read to its token limit."""
    texts = autointerp_budget.GENERATION_FIRING + autointerp_budget.GENERATION_NEAR_MISSES
    return calculate_generation_read_cost(
        model_id, parameters, hidden_dim, texts, texts * autointerp_budget.GENERATION_TEXT_TOKENS, sae_latents,
    )


# A job naming an atlas's communities runs three stages (prepare, submit, collect)
NAMING_STAGES = 3


def estimate_naming_job(namer: str, communities: int) -> tuple[float, float]:
    """
    (expected charge, expected hold) of a job naming communities, at batch prices: tokens from
    the estimated tokens per name, and the hold from each request's max_tokens of output and
    every stage running to its timeout (the real hold comes from counting the job's prompts).
    """
    def tokens(bound: bool) -> dict[str, dict[str, int]]:
        t = autointerp_budget.estimated_naming_tokens(namer, bound)
        return {namer: {"input": t["input"] * communities, "output": t["output"] * communities}}

    expected = autointerp_tokens_cost(tokens(False)) + autointerp_cpu_cost(NAMING_STAGES * AUTOINTERP_STAGE_SECONDS, NAMING_STAGES)
    hold = autointerp_tokens_cost(tokens(True)) + autointerp_stage_bound(AUTOINTERP_STAGES)
    return expected, hold


def charge_uncommitted(
    db: Session,
    user_id: int,
    amount_usd: float,
    transaction_type: TransactionType,
    description: str,
) -> Transaction:
    """
    Charge an amount from the available balance without committing, so the caller commits it
    with the state it pays for (e.g. a job's next stage), once.

    Raises:
        InsufficientBalanceError: the available balance doesn't cover it (nothing is changed;
            the caller rolls back to release the balance row's lock)
    """
    amount = _to_decimal(round(amount_usd, 4))
    credit_balance = get_credit_balance_for_update(db, user_id)
    available = credit_balance.available_balance if credit_balance else 0
    if credit_balance is None or available < amount:
        raise InsufficientBalanceError(required=amount_usd, available=float(available))
    credit_balance.balance_usd -= amount
    credit_balance.updated_at = datetime.utcnow()
    transaction = Transaction(user_id=user_id, amount_usd=-amount, transaction_type=transaction_type, description=description)
    db.add(transaction)
    _note(-amount)
    return transaction


def credit_refund(
    db: Session,
    user_id: int,
    amount_usd: float,
    transaction_type: TransactionType,
    description: str,
    minimum: float = 0.01,
) -> Optional[Transaction]:
    """
    Give back part of a charge (e.g. a failed atlas job's unused GPU time).

    Doesn't commit: the caller commits it with whatever settles the charge, so a refund is
    recorded exactly once. Returns None (nothing recorded) for amounts under `minimum` (a cent
    by default; the assistant refunds down to the ledger's 4 decimal places, since its holds
    are often only a cent or two).
    """
    if amount_usd < minimum or round(amount_usd, 4) <= 0:
        return None
    credit_balance = get_credit_balance_for_update(db, user_id)
    if credit_balance is None:
        return None
    amount = _to_decimal(round(amount_usd, 4))
    credit_balance.balance_usd += amount
    credit_balance.updated_at = datetime.utcnow()
    transaction = Transaction(
        user_id=user_id,
        amount_usd=amount,
        transaction_type=transaction_type,
        description=description,
    )
    db.add(transaction)
    _note(amount)
    return transaction


# Steering runs read every generation back through the model twice (the probe's score and
# the text's perplexity), on top of generating it
STEERING_MULTIPLIER = 1.5


def calculate_steering_cost(
    model_id: str,
    prompt_tokens: int,
    generated_tokens: int,
    num_generations: int,
) -> float:
    """
    Cost of a steering run: several generations from one prompt (the baseline, one per
    steering strength, and optionally one with the direction ablated), each read back by the
    unsteered model.

    Priced per token like inference, and at least the minimum for a lone request that keeps
    the GPU busy for one generation's worth of time per generation.

    Args:
        model_id: Model steered (size-based pricing and GPU tier)
        prompt_tokens: Tokens in the prompt (processed once per generation)
        generated_tokens: Tokens generated over all generations (max_tokens each, in estimates)
        num_generations: Generations in the run
    """
    multiplier = get_inference_multiplier(model_id)
    input_cost = (num_generations * prompt_tokens / 1000) * BASE_INFERENCE_PRICING["input"] * multiplier
    output_cost = (generated_tokens / 1000) * BASE_INFERENCE_PRICING["output"] * multiplier
    tier = get_gpu_tier(model_id)
    minimum = min_gpu_request_charge(model_id, {tier: num_generations * INFERENCE_BUSY_SECONDS[tier]})
    return max((input_cost + output_cost) * STEERING_MULTIPLIER, minimum)


def charge_patching(
    db: Session,
    user_id: int,
    source_tokens: int,
    target_tokens: int,
    generated_tokens: int,
    model_name: str,
    num_patches: int,
    description: Optional[str] = None,
) -> Transaction:
    """
    Charge credits for a patching experiment.

    Args:
        db: Database session
        user_id: User ID
        source_tokens: Number of tokens in source prompt
        target_tokens: Number of tokens in target prompt
        generated_tokens: Number of tokens generated
        model_name: Name of the model used
        num_patches: Number of patches applied
        description: Optional description

    Returns:
        Created transaction record
    """
    cost = calculate_patching_cost(
        source_tokens=source_tokens,
        target_tokens=target_tokens,
        generated_tokens=generated_tokens,
        model_id=model_name,
        num_patches=num_patches,
    )
    return _deduct(
        db, user_id, cost, TransactionType.PATCHING_CHARGE,
        description or f"Patching ({model_name}): {num_patches} patches, {generated_tokens} tokens generated",
    )


# SAE (Sparse Autoencoder) Analysis pricing
# SAE analysis processes text through transformer + SAE on GPU
# Pricing is based on tokens processed and model complexity
# Increased to match actual Modal GPU costs (previously undercharging by ~4x)
BASE_SAE_PRICING = {
    "per_token": 0.15,  # $0.15 per 1000 tokens ($150 per 1M tokens)
}

# Model multipliers for SAE (Ozera models are small and run on T4/L4 GPUs)
SAE_MODEL_MULTIPLIERS = {
    "nano": 1.0,   # 1M param model, baseline
    "mini": 1.5,   # 10M param model, 1.5x compute
}

# Minimum charge per SAE service request: a lone request pays for the L4 container's cold
# start, its work, and the warm window after it (the service reserves 16 GiB of memory)
SAE_SCALEDOWN_SECONDS = 60  # Must match scaledown_window in services/modal_sae_inference.py
MIN_SAE_CHARGE = lone_request_charge(
    gpu_type="l4",
    cold_start_seconds=45,  # Boot, imports, transformer + SAE load (estimate)
    busy_seconds=5,
    idle_seconds=SAE_SCALEDOWN_SECONDS,
    cpu_cores=2,
    memory_gib=16,
)


# An SAE upload: the service request that stores it, plus the upload fee on the largest file
# as it is sent (500 MB of weights, a third larger as base64)
SAE_UPLOAD_MAX_BYTES = 500 * 1024 * 1024
SAE_UPLOAD_CHARGE = 0.10

if SAE_UPLOAD_CHARGE < MIN_SAE_CHARGE + SAE_UPLOAD_MAX_BYTES * 4 / 3 / GB * UPLOAD_PRICE_PER_GB:
    raise RuntimeError("An SAE upload is charged less than its service request plus the upload fee on the largest file")


def calculate_sae_cost(
    num_tokens: int,
    model_id: str = "nano",
    operation_type: str = "analyze",
) -> float:
    """
    Calculate the cost for an SAE operation.

    Args:
        num_tokens: Number of tokens processed
        model_id: Model identifier ("nano" or "mini")
        operation_type: Type of operation ("analyze", "compare", "compare_layers")

    Returns:
        Cost in USD (at least MIN_SAE_CHARGE per operation)
    """
    # Get model multiplier
    model_multiplier = SAE_MODEL_MULTIPLIERS.get(model_id, 1.0)

    # Base cost per token
    token_cost = (num_tokens / 1000) * BASE_SAE_PRICING["per_token"] * model_multiplier

    # Operation type multipliers
    operation_multipliers = {
        "analyze": 1.0,           # Single SAE analysis
        "feature_info": 0.1,      # Just loading feature weights (very cheap)
        "compare": 2.0,           # Comparing two SAEs (2x work)
        "compare_layers": 3.0,    # Layer-by-layer comparison (most intensive)
    }

    operation_multiplier = operation_multipliers.get(operation_type, 1.0)
    total_cost = token_cost * operation_multiplier

    return max(total_cost, MIN_SAE_CHARGE)


def charge_sae(
    db: Session,
    user_id: int,
    num_tokens: int,
    model_name: str,
    operation_type: str = "analyze",
    description: Optional[str] = None,
) -> Transaction:
    """
    Charge credits for an SAE operation.

    Args:
        db: Database session
        user_id: User ID
        num_tokens: Number of tokens processed
        model_name: Name of the model used
        operation_type: Type of operation ("analyze", "compare", "compare_layers")
        description: Optional description

    Returns:
        Created transaction record
    """
    cost = calculate_sae_cost(
        num_tokens=num_tokens,
        model_id=model_name,
        operation_type=operation_type,
    )
    return _deduct(
        db, user_id, cost, TransactionType.SAE_CHARGE,
        description or f"SAE {operation_type} ({model_name}): {num_tokens} tokens",
    )


def estimate_sae_cost(
    text_length: int,
    model_id: str = "nano",
    operation_type: str = "analyze",
) -> float:
    """
    Estimate the cost for an SAE operation before running.

    Args:
        text_length: Character length of input text
        model_id: Model identifier
        operation_type: Type of operation

    Returns:
        Estimated cost in USD
    """
    # Rough estimate: 4 characters per token on average
    estimated_tokens = max(text_length // 4, 1)

    return calculate_sae_cost(
        num_tokens=estimated_tokens,
        model_id=model_id,
        operation_type=operation_type,
    )
