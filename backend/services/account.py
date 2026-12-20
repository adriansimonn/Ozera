"""
Account deletion (STORAGE_PLAN.md, Phase 7): a user deletes their account, and everything of
theirs is removed but the ledger.

Two steps.

1. The request (request_deletion, DELETE /account) makes the user's row a tombstone in one
   transaction: inactive, deletion_requested_at set, the email replaced by one no login can
   have, the name and settings cleared. It is refused while anything of the user's is running
   (a job, an assistant turn, a generation), and on a backend that couldn't finish it.

2. The sweeper (sweep, a maintenance task under a lease) then removes, for every tombstone that
   isn't finished: the Supabase login; every stored run and input (services/runs/store.py);
   the user's folders on the models, datasets and SAE volumes; and the private rows. Shared
   results stay with no author. deleted_at is set by a pass in which every step succeeded and
   nothing was running, and not before SETTLE has passed since the request: a request that
   was already in flight when the account was deleted can still write, and that pass takes
   what it wrote. A step that fails is logged and the whole account is swept again next pass;
   every step is safe to repeat.

What a token of the deleted login meets (middleware/auth_middleware.py): the tombstone keeps
its Supabase ID for good, so the token always resolves to it and is refused, before the login
is removed and after (an access token is a signed JWT the backend checks without asking
Supabase, so it outlives the login by up to its lifetime). It is never matched by email (the
email is replaced, and a tombstone is never relinked), and never makes a new row. Only a new
Supabase login, which has a new ID, gets an account: a new, empty one, even with the same email.

What stays, as the ledger: the tombstoned users row, credit_balances and transactions (amounts,
types, dates, Stripe payment IDs). A remaining balance is forfeited; the balance row keeps the
amount. Charges' and refunds' descriptions are replaced by the name of their type: some hold
the user's own words (a circuit prompt's first words, model and SAE names, error messages).

Deletion needs the Supabase service-role key (services/supabase_admin.py): a tombstone whose
login lives on is an account its owner can neither use nor sign up again from. And it needs a
backend whose store is the database's own (blobstore.authoritative()): a development backend
pointed at the production database could tombstone a row only production can finish, from a
machine whose store and volumes aren't the account's. Without either, DELETE /account is
refused and nothing is changed.
"""

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

from sqlalchemy import or_
from sqlalchemy.orm import Session

from api.error_utils import CodedError
from core.circuits.store import graph_directory
from core.probes.sae import SAES_ROOT
from db import SessionLocal
from models.database import (
    AssistantChat,
    AssistantFreeUsage,
    AssistantMessage,
    AtlasJob,
    AutointerpJob,
    CircuitJob,
    CommunityName,
    CreditBalance,
    FeatureExplanation,
    FeatureHypothesis,
    GenerationTest,
    JobStatus,
    Probe,
    Run,
    RunBlob,
    StorageUsage,
    TrainingJob,
    Transaction,
    TransactionType,
    UploadedModel,
    User,
    UserExternalSAE,
)
from services import atlas_store, blobstore, modal_volumes, supabase_admin
from services.runs import outcomes, store

logger = logging.getLogger(__name__)

# The longest a request can run is a GPU call's 20 minutes and a little (the frontend's
# GPU_TIMEOUT_MS and AUTOINTERP_GENERATION_TIMEOUT_MS): after this, nothing that was signed in
# before the account was deleted can still be writing
SETTLE = timedelta(minutes=30)
# A worker's record of a generation expires by itself after this long (services/modal_inference.py)
OUTCOME_DAYS = 7

UNAVAILABLE = "Account deletion isn't available right now"

# Transactions whose description the system wrote from fixed words and an amount: kept as they
# are. Every other type's description can hold the user's words, and is replaced by its type
_KEPT_DESCRIPTIONS = (TransactionType.CREDIT_PURCHASE, TransactionType.ADMIN_ADJUSTMENT)

_UPLOAD_NAME = re.compile(r"^[A-Za-z0-9_-]{1,200}$")


class DeletionUnavailable(CodedError):
    def __init__(self):
        super().__init__(503, "DELETION_UNAVAILABLE", UNAVAILABLE)


class EmailMismatch(CodedError):
    def __init__(self):
        super().__init__(400, "EMAIL_MISMATCH", "That isn't this account's email")


class Busy(CodedError):
    """Something of the user's is running: `running` names what."""

    def __init__(self, running: list[str]):
        super().__init__(409, "ACCOUNT_BUSY", f"Wait for these to finish, or cancel them: {', '.join(running)}", running=running)


def unavailable() -> Optional[str]:
    """Why this backend deletes no account (for the log), or None when it can."""
    if not supabase_admin.configured():
        return f"{supabase_admin.KEY_ENV} isn't set, so a login can't be removed"
    if not blobstore.authoritative():
        return "its store isn't the database's own, so it couldn't remove what the account stores"
    return None


def tombstone_email(user_id: int) -> str:
    """What replaces a deleted account's email: unique, and no address (no "@"), so no login's email is ever equal to it."""
    return f"deleted-{int(user_id)}"


def running(db: Session, user_id: int) -> list[str]:
    """What of the user's is running now, in words (empty: nothing). Reads only."""
    found = []

    def count(query) -> int:
        return int(query.count())

    def say(n: int, one: str, many: str) -> None:
        if n:
            found.append(one if n == 1 else f"{n} {many}")

    say(
        count(db.query(TrainingJob).filter(TrainingJob.user_id == user_id, TrainingJob.status.in_((JobStatus.PENDING, JobStatus.QUEUED, JobStatus.RUNNING)))),
        "a training job", "training jobs",
    )
    active = ("queued", "running")
    say(count(db.query(AtlasJob).filter(AtlasJob.user_id == user_id, AtlasJob.status.in_(active))), "an atlas job", "atlas jobs")
    say(count(db.query(AutointerpJob).filter(AutointerpJob.user_id == user_id, AutointerpJob.status.in_(active))), "an autointerp job", "autointerp jobs")
    say(count(db.query(CircuitJob).filter(CircuitJob.user_id == user_id, CircuitJob.status.in_(active))), "a circuit graph", "circuit graphs")
    say(count(db.query(FeatureExplanation).filter(FeatureExplanation.user_id == user_id, FeatureExplanation.status == "running")), "an explanation", "explanations")
    say(count(db.query(AssistantChat).filter(AssistantChat.user_id == user_id, AssistantChat.status == "running")), "an assistant turn", "assistant turns")
    say(count(db.query(Run).filter(Run.user_id == user_id, Run.status == "pending")), "a generation", "generations")
    return found


def status(db: Session, user: User) -> dict:
    """What the Account tab's dialog shows before anything is deleted: whether this backend can, what is running, and the balance that would be lost."""
    balance = db.query(CreditBalance).filter(CreditBalance.user_id == user.id).first()
    reason = unavailable()
    return {
        "available": reason is None,
        "running": running(db, user.id),
        "balance_usd": float(balance.balance_usd) if balance is not None else 0.0,
    }


def request_deletion(db: Session, user: User, email: str, now: Optional[datetime] = None) -> datetime:
    """
    Delete the user's account: check the email typed back, then make the row a tombstone, in one
    transaction with the check that nothing of theirs is running. From its commit on, no request
    signs in to the account. The sweeper does the rest. Returns when it was requested.

    Raises:
        DeletionUnavailable: this backend couldn't finish a deletion (nothing is changed)
        EmailMismatch: the email isn't the account's
        Busy: something of the user's is running
    """
    reason = unavailable()
    if reason is not None:
        logger.warning("Refused to delete account %s: %s", user.id, reason)
        raise DeletionUnavailable()
    if (email or "").strip().lower() != (user.email or "").strip().lower():
        raise EmailMismatch()
    now = now or datetime.utcnow()
    user_id = user.id
    try:
        # The balance row's lock, which every charge takes: a charge in flight is committed
        # (with the job or the pending run it pays for) before the check below reads
        from services.credit_service import get_credit_balance_for_update

        balance = get_credit_balance_for_update(db, user_id)
        forfeited = float(balance.balance_usd) if balance is not None else 0.0
        marked = (
            db.query(User)
            .filter(User.id == user_id, User.is_active.is_(True), User.deletion_requested_at.is_(None))
            .update(
                {
                    "is_active": False, "deletion_requested_at": now, "email": tombstone_email(user_id), "full_name": None,
                    "hashed_password": None, "settings": {}, "last_seen_at": None,
                },
                synchronize_session=False,
            )
        )
        if not marked:
            db.rollback()
            raise DeletionUnavailable()
        busy = running(db, user_id)
        if busy:
            db.rollback()
            raise Busy(busy)
        db.commit()
    except CodedError:
        raise
    except Exception:
        db.rollback()
        raise
    logger.warning("Account %s is deleted at its owner's request ($%.4f forfeited); its data is being removed", user_id, forfeited)
    return now


# The sweeper

@dataclass
class Swept:
    """What one pass did for one account."""

    user_id: int
    done: bool = False
    waiting: list[str] = field(default_factory=list)  # Still running: nothing was removed
    failed: list[str] = field(default_factory=list)  # Steps that raised
    removed: dict = field(default_factory=dict)


def _own_upload_prefix(user_id: int) -> str:
    """The start of the SAE IDs of this user's uploads (api/sae.py: upload_sae names them). It ends at a separator: u1- is not the start of u10-."""
    if type(user_id) is not int or user_id <= 0:
        raise ValueError(f"Not a user ID: {user_id!r}")
    return f"upload__u{user_id}-"


def own_upload(user_id: int, sae_id: str) -> bool:
    """Whether a folder name under the SAE volume's external/ is one of this user's uploads."""
    prefix = _own_upload_prefix(user_id)
    return isinstance(sae_id, str) and sae_id.startswith(prefix) and _UPLOAD_NAME.fullmatch(sae_id[len(prefix):]) is not None


def user_folder(user_id: int) -> str:
    """A user's folder on the models volume and on the datasets volume: the whole of it, by its ID alone."""
    if type(user_id) is not int or user_id <= 0:
        raise ValueError(f"Not a user ID: {user_id!r}")
    return f"/{user_id}"


async def _remove_folder(volume, path: str) -> bool:
    """Remove a folder with everything in it. False when it wasn't there. Raises when the volume can't be reached."""
    try:
        await volume.remove_file.aio(path, recursive=True)
    except Exception as e:
        if modal_volumes.is_missing(e):
            return False
        raise
    return True


async def _has_entries(volume, path: str) -> bool:
    try:
        return bool(await volume.listdir.aio(path))
    except Exception as e:
        if modal_volumes.is_missing(e):
            return False
        raise


async def _remove_login(db: Session, user_id: int) -> bool:
    """Remove the account's Supabase login. True when it was there."""
    supabase_user_id = db.query(User.supabase_user_id).filter(User.id == user_id).scalar()
    db.commit()
    if not supabase_user_id:
        # An account from before Supabase that never signed in since: it has no login
        return False
    admin = supabase_admin.get_admin()
    if admin is None:
        raise RuntimeError(f"{supabase_admin.KEY_ENV} isn't set")
    return await admin.delete_user(supabase_user_id)


async def _remove_outcomes(db: Session, user_id: int, now: datetime) -> None:
    """Drop what workers recorded of the user's recent generations (a text-only one's record holds its prompt and text)."""
    recent = [
        run_id
        for (run_id,) in db.query(Run.id).filter(Run.user_id == user_id, Run.kind == "generation", Run.created_at > now - timedelta(days=OUTCOME_DAYS + 1))
    ]
    db.commit()
    for run_id in recent:
        await outcomes.forget(run_id)


async def _remove_model_and_dataset_folders(user_id: int) -> dict:
    folder = user_folder(user_id)
    removed = {}
    for name, volume in (("models", modal_volumes.models_volume), ("datasets", modal_volumes.datasets_volume)):
        removed[name] = await _remove_folder(volume, folder)
        if await _has_entries(volume, folder):
            raise RuntimeError(f"User {user_id}'s folder is still on the {name} volume")
    return removed


async def _remove_uploaded_saes(db: Session, user_id: int) -> int:
    """
    Remove the user's uploaded SAEs' folders (weights, atlases built on them, their autointerp
    jobs' files) from the SAE volume: every folder under external/ named as this user's upload
    that no other row claims. Returns how many.
    """
    volume = atlas_store._saes_volume()
    try:
        entries = await volume.listdir.aio("/external")
    except Exception as e:
        if not modal_volumes.is_missing(e):
            raise
        entries = []
    names = sorted({entry.path.rstrip("/").split("/")[-1] for entry in entries})
    mine = [name for name in names if own_upload(user_id, name)]
    # A folder someone else lists, or anyone lists as something other than an upload, is not this user's alone
    claimed = {
        sae_id
        for (sae_id,) in db.query(UserExternalSAE.sae_id).filter(
            UserExternalSAE.sae_id.in_(mine), or_(UserExternalSAE.user_id != user_id, UserExternalSAE.source != "user_upload"),
        )
    } if mine else set()
    legacy = [
        sae_id
        for (sae_id,) in db.query(UserExternalSAE.sae_id).filter(UserExternalSAE.user_id == user_id, UserExternalSAE.source == "user_upload")
        if not own_upload(user_id, sae_id)
    ]
    db.commit()
    for sae_id in legacy:
        logger.error(
            "User %s's uploaded SAE %r isn't named as theirs (an upload from before names carried the user's ID): "
            "its folder is left on the SAE volume for the collection report", user_id, sae_id,
        )
    removed = 0
    for name in mine:
        if name in claimed:
            logger.error("Not removing %r from the SAE volume with account %s: another row lists it", name, user_id)
            continue
        directory = f"{SAES_ROOT}/external/{name}"
        removed += bool(await _remove_folder(volume, atlas_store.volume_path(directory)))
        atlas_store.forget(directory)
    return removed


async def _remove_graphs(db: Session, user_id: int) -> int:
    """Remove the user's circuit graphs that are still on the SAE volume (a graph that was moved is a run, and went with the runs)."""
    job_ids = [job_id for (job_id,) in db.query(CircuitJob.job_id).filter(CircuitJob.user_id == user_id, CircuitJob.graph_moved.is_(False))]
    db.commit()
    volume = atlas_store._saes_volume()
    removed = 0
    for job_id in job_ids:
        try:
            directory = graph_directory(job_id)
        except ValueError:
            continue
        removed += bool(await _remove_folder(volume, atlas_store.volume_path(directory)))
        atlas_store.forget(directory)
    return removed


def _forget_in_memory(db: Session, user_id: int) -> None:
    """
    Drop what this process holds of the user in memory besides cached runs, which went with the
    runs (store.delete_everything). Another replica's goes with its own expiry, within hours.
    """
    from services import assistant, autointerp

    chats = [chat_id for (chat_id,) in db.query(AssistantChat.id).filter(AssistantChat.user_id == user_id)]
    db.commit()
    for chat_id in chats:
        assistant._turns.pop(chat_id, None)
    upload = f"{SAES_ROOT}/external/{_own_upload_prefix(user_id)}"
    for key in [k for k in autointerp._communities if str(k[0]).startswith(upload)]:
        autointerp._communities.pop(key, None)


def _delete_rows(db: Session, user_id: int) -> dict:
    """
    One transaction: the user's private rows are deleted, shared results lose their author, and
    the ledger's descriptions lose the user's words. Not committed here. Returns counts.
    """
    upload = f"{SAES_ROOT}/external/{_own_upload_prefix(user_id)}"
    counts = {}

    def delete(name: str, query) -> None:
        counts[name] = counts.get(name, 0) + int(query.delete(synchronize_session=False) or 0)

    def orphan(name: str, model) -> None:
        counts[name] = int(db.query(model).filter(model.user_id == user_id).update({"user_id": None}, synchronize_session=False) or 0)

    # Results on the user's own uploaded SAE are theirs alone (nobody else can list the SAE);
    # results on a shared SAE serve everyone who has it, and stay with no author
    hypotheses = db.query(FeatureHypothesis.id).filter(FeatureHypothesis.user_id == user_id)
    own_explanations = db.query(FeatureExplanation.id).filter(FeatureExplanation.sae_key.startswith(upload, autoescape=True))
    delete("generation_tests", db.query(GenerationTest).filter(GenerationTest.hypothesis_id.in_(hypotheses)))
    delete("generation_tests", db.query(GenerationTest).filter(GenerationTest.explanation_id.in_(own_explanations)))
    delete("generation_tests", db.query(GenerationTest).filter(GenerationTest.sae_key.startswith(upload, autoescape=True)))
    delete("generation_tests", db.query(GenerationTest).filter(
        GenerationTest.user_id == user_id, GenerationTest.explanation_id.is_(None), GenerationTest.hypothesis_id.is_(None),
    ))
    orphan("generation_tests_kept", GenerationTest)
    delete("feature_hypotheses", db.query(FeatureHypothesis).filter(FeatureHypothesis.user_id == user_id))
    delete("feature_explanations", db.query(FeatureExplanation).filter(FeatureExplanation.sae_key.startswith(upload, autoescape=True)))
    orphan("feature_explanations_kept", FeatureExplanation)
    delete("community_names", db.query(CommunityName).filter(CommunityName.sae_key.startswith(upload, autoescape=True)))
    orphan("community_names_kept", CommunityName)
    delete("autointerp_jobs", db.query(AutointerpJob).filter(AutointerpJob.atlas_key.startswith(upload, autoescape=True)))
    orphan("autointerp_jobs_kept", AutointerpJob)
    delete("atlas_jobs", db.query(AtlasJob).filter(AtlasJob.atlas_key.startswith(upload, autoescape=True)))
    orphan("atlas_jobs_kept", AtlasJob)

    delete("circuit_jobs", db.query(CircuitJob).filter(CircuitJob.user_id == user_id))
    delete("probes", db.query(Probe).filter(Probe.user_id == user_id))
    chats = db.query(AssistantChat.id).filter(AssistantChat.user_id == user_id)
    delete("assistant_messages", db.query(AssistantMessage).filter(AssistantMessage.chat_id.in_(chats)))
    delete("assistant_chats", db.query(AssistantChat).filter(AssistantChat.user_id == user_id))
    delete("assistant_free_usage", db.query(AssistantFreeUsage).filter(AssistantFreeUsage.user_id == user_id))
    delete("user_external_saes", db.query(UserExternalSAE).filter(UserExternalSAE.user_id == user_id))
    delete("uploaded_models", db.query(UploadedModel).filter(UploadedModel.user_id == user_id))
    delete("run_blobs", db.query(RunBlob).filter(RunBlob.user_id == user_id))

    # The ledger stays: every row, with its amount, type, date and Stripe payment. A training
    # job's row goes, so its transactions no longer point to it
    db.query(Transaction).filter(Transaction.user_id == user_id, Transaction.training_job_id.isnot(None)).update(
        {"training_job_id": None}, synchronize_session=False,
    )
    scrubbed = 0
    for kind in TransactionType:
        if kind in _KEPT_DESCRIPTIONS:
            continue
        scrubbed += int(
            db.query(Transaction)
            .filter(Transaction.user_id == user_id, Transaction.transaction_type == kind)
            .update({"description": kind.value.replace("_", " ").capitalize()}, synchronize_session=False)
            or 0
        )
    counts["transactions_scrubbed"] = scrubbed
    delete("training_jobs", db.query(TrainingJob).filter(TrainingJob.user_id == user_id))
    delete("storage_usage", db.query(StorageUsage).filter(StorageUsage.user_id == user_id))
    return counts


async def sweep_account(db: Session, user_id: int, now: Optional[datetime] = None) -> Swept:
    """
    One pass over one deleted account: remove its login, its stored runs, its folders on the
    volumes and its rows, each step by itself, so one that fails doesn't keep the others from
    running. The account is done (deleted_at is set) only when nothing was running, every step
    succeeded, and SETTLE has passed since the request. Safe to repeat; never raises.
    """
    now = now or datetime.utcnow()
    swept = Swept(user_id)
    requested_at = None
    try:
        row = db.query(User.deletion_requested_at, User.deleted_at).filter(User.id == user_id).first()
        db.commit()
        if row is None or row.deletion_requested_at is None or row.deleted_at is not None:
            return swept
        requested_at = row.deletion_requested_at
    except Exception:
        db.rollback()
        logger.exception("Couldn't read the deleted account %s", user_id)
        swept.failed.append("read")
        return swept

    async def step(name: str, action) -> None:
        try:
            result = await action()
            if result:
                swept.removed[name] = result
        except Exception:
            try:
                db.rollback()
            except Exception:
                pass
            swept.failed.append(name)
            logger.exception("Deleting account %s: %s failed; it will be tried again", user_id, name)

    # The login goes first, whatever else is running: nobody signs in to the account from here on
    await step("login", lambda: _remove_login(db, user_id))

    try:
        swept.waiting = running(db, user_id)
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Couldn't read what account %s has running", user_id)
        swept.failed.append("running")
        return swept
    if swept.waiting:
        # A job that is still running can still write: its folders and rows go once it has settled
        logger.warning("Deleting account %s waits for: %s", user_id, ", ".join(swept.waiting))
        return swept

    await step("outcomes", lambda: _remove_outcomes(db, user_id, now))
    await step("runs", lambda: store.delete_everything(db, user_id))
    await step("folders", lambda: _remove_model_and_dataset_folders(user_id))
    await step("uploaded_saes", lambda: _remove_uploaded_saes(db, user_id))
    await step("graphs", lambda: _remove_graphs(db, user_id))
    if swept.failed or (swept.removed.get("runs") or {}).get("pending"):
        # Rows last, and only once what they point to is gone: a row is how the next pass finds it
        return swept

    try:
        _forget_in_memory(db, user_id)
        counts = _delete_rows(db, user_id)
        left = db.query(Run).filter(Run.user_id == user_id).count()
        again = running(db, user_id)
        if left or again:
            # Something arrived while this pass ran
            db.rollback()
            swept.waiting = again or [f"{left} runs"]
            return swept
        settled = now - requested_at >= SETTLE
        if settled:
            finished = (
                db.query(User)
                .filter(User.id == user_id, User.deletion_requested_at.isnot(None), User.deleted_at.is_(None))
                .update({"deleted_at": now}, synchronize_session=False)
            )
            swept.done = bool(finished)
        db.commit()
        swept.removed["rows"] = {name: n for name, n in counts.items() if n}
    except Exception:
        db.rollback()
        swept.done = False
        swept.failed.append("rows")
        logger.exception("Deleting account %s: its rows couldn't be removed; it will be tried again", user_id)
    return swept


async def sweep(now: Optional[datetime] = None) -> dict:
    """
    One pass over every account that was deleted and isn't finished (the maintenance task).
    Returns {"accounts", "done", "waiting", "failed"}.

    Raises:
        RuntimeError: a step failed for some account, after every account had its pass, so the
            task is tried again and its row shows it hasn't finished
    """
    now = now or datetime.utcnow()
    report = {"accounts": 0, "done": 0, "waiting": 0, "failed": 0}
    reason = unavailable()
    db = SessionLocal()
    try:
        user_ids = [
            user_id
            for (user_id,) in db.query(User.id)
            .filter(User.deletion_requested_at.isnot(None), User.deleted_at.is_(None))
            .order_by(User.deletion_requested_at)
        ]
        db.commit()
        if not user_ids:
            return report
        if reason is not None:
            # A tombstone this backend can't finish (its key was taken away since): say so every pass
            raise RuntimeError(f"{len(user_ids)} deleted accounts wait to be removed, and this backend can't: {reason}")
        for user_id in user_ids:
            swept = await sweep_account(db, user_id, now)
            report["accounts"] += 1
            report["done"] += swept.done
            report["waiting"] += bool(swept.waiting)
            report["failed"] += bool(swept.failed)
            if swept.done:
                logger.warning("Account %s is removed: %s", user_id, swept.removed)
            elif swept.failed:
                logger.error("Account %s isn't removed yet: %s failed", user_id, ", ".join(swept.failed))
            elif not swept.waiting:
                # At warning, like the request and the end: the default logging shows nothing below it
                logger.warning("Account %s is emptied (%s); it is finished once nothing signed in before can still write", user_id, swept.removed)
    finally:
        db.close()
    if report["failed"]:
        raise RuntimeError(f"{report['failed']} of {report['accounts']} deleted accounts couldn't be removed in full")
    return report
