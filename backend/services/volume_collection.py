"""
Finding, and when told to removing, folders on the Modal volumes that no database row refers
to any more (STORAGE_PLAN.md, "Phase 6: collection and cleanup"). The weekly `collect` task of
services/maintenance.py.

A folder is only ever judged by a rule, and a rule only judges paths its pattern matches whole:

| Rule | Volume | Folder | An orphan when |
| models | ozera-models | <user id>/<model name> | no completed training job and no uploaded model of that user has the name, and no job for it is waiting or running |
| sae_uploads | ozera-saes | external/upload__u<user id>-<name> | no user's SAE list has it, no stored result uses it, and no atlas or autointerp job is working on it |
| atlas_tmp | ozera-saes | <sae>/atlas/<model>--<corpus>.tmp | no atlas job is computing that atlas |
| autointerp_jobs | ozera-saes | <sae>/autointerp_jobs/<job id> | its job ended (completed or failed) over 30 days ago |
| shared_saes | ozera-saes | external/<any other sae id> | no user's SAE list has it and no stored result uses it. Reported only, never removed |

A stored result is a row every user of the SAE reads: a feature explanation, a community name, a
generation test, or a finished atlas job. Its sae_key (or atlas_key) names the SAE's folder.

Everything else is left alone: the base models, the built-in SAEs, the circuit graphs and
transcoders, atlases, the datasets volume and the model cache (never listed), and any path no
rule's pattern matches, which the report counts as unknown.

Every pass writes a report (the task's cursor in maintenance_tasks, and the log): per rule,
each orphan with its size, age and why it is one. Nothing is removed unless all of these hold:

- this backend's store is the database's own (blobstore.authoritative()): a development
  backend pointed at the production database never lists a volume;
- VOLUME_COLLECT_DELETE names the rule (comma-separated rule names; unset, the default, is
  report only). It is never set by the code: a person reads a report first;
- nothing in the folder is newer than the rule's age floor;
- an earlier pass, at least CONFIRM_AFTER ago, reported the same folder as an orphan with the
  same files, bytes and newest time: what is removed is what a report already listed;
- the rule's database check ran in this pass, and runs again, with a fresh listing of the
  folder, right before the removal;
- the rule isn't blocked: when most of the folders a rule judges have no row (MASS_FLOOR or
  more, over MASS_SHARE of them) that is the wrong database or a bug, and none is removed.
  This is for the removing rules whose orphans are folders without a row (models,
  sae_uploads); an unfinished atlas is an orphan by its age alone, a job's folder only by its
  own row, and shared weights, which nobody's list may hold, are never removed (so a share of
  them without a row is no alarm);
- the pass has removed fewer than MAX_DELETES folders.

Volume calls are `.aio` only, and no database transaction is open across one.
"""

import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

from sqlalchemy import func

from db import SessionLocal
from models.database import (
    AtlasJob,
    AutointerpJob,
    CommunityName,
    FeatureExplanation,
    GenerationTest,
    JobStatus,
    MaintenanceTask,
    TrainingJob,
    UploadedModel,
    User,
    UserExternalSAE,
)
from services import blobstore

logger = logging.getLogger(__name__)

TASK = "collect"
# The switch: the rules that may remove what they find, comma-separated. Unset: report only
DELETE_ENV = "VOLUME_COLLECT_DELETE"
# An orphan is removed only when a pass at least this long ago reported it, unchanged (passes are a week apart)
CONFIRM_AFTER = timedelta(days=6)
# A rule removes nothing when at least this many folders, and over this share of the folders it judged, have no row
MASS_FLOOR = 5
MASS_SHARE = 0.5
# Folders removed in one pass, at most
MAX_DELETES = 20
# Orphans (per rule) and unknown paths the report lists; an orphan it doesn't list is never removed
MAX_LISTED = 200
MAX_UNKNOWN = 100

MODELS_VOLUME, SAES_VOLUME = "models", "saes"
VOLUME_NAMES = {MODELS_VOLUME: "ozera-models", SAES_VOLUME: "ozera-saes"}
# Where the SAE volume is mounted in the jobs' containers (core.probes.sae.SAES_ROOT), as rows spell its paths
SAES_MOUNT = "/saes/"

_USER = r"[1-9][0-9]*"
_SAE_ID = r"[A-Za-z0-9][A-Za-z0-9._-]*"
_UPLOAD_ID = rf"upload__u{_USER}-[A-Za-z0-9_-]{{1,200}}"
_BUILTIN_SAE = r"(?:nano|mini)/layer_[0-9]+_(?:residual|mlp_output)"
_SAE_DIR = rf"(?:{_BUILTIN_SAE}|external/{_SAE_ID})"
_NAME = r"[A-Za-z0-9][A-Za-z0-9._-]*"


@dataclass(frozen=True)
class Rule:
    name: str
    volume: str
    pattern: "re.Pattern[str]"  # A folder's whole path in its volume
    floor: timedelta  # Nothing in the folder is newer than this
    removes: bool = True  # False: reported only, whatever the switch says
    # An orphan of this rule is a folder with no row, beside folders that have one: when most
    # have none, the database is the wrong one. Not for a rule whose every old folder is an
    # orphan (an unfinished atlas), nor one whose orphans each have a row saying so (a job's)
    mass: bool = True


RULES = {
    rule.name: rule
    for rule in (
        Rule("models", MODELS_VOLUME, re.compile(rf"({_USER})/([A-Za-z0-9_-]{{1,64}})"), timedelta(days=7)),
        Rule("sae_uploads", SAES_VOLUME, re.compile(rf"external/({_UPLOAD_ID})"), timedelta(days=7)),
        Rule("atlas_tmp", SAES_VOLUME, re.compile(rf"({_SAE_DIR})/atlas/({_NAME}--{_NAME})\.tmp"), timedelta(days=2), mass=False),
        Rule(
            "autointerp_jobs", SAES_VOLUME, re.compile(rf"({_SAE_DIR})/autointerp_jobs/(autointerp_[0-9]{{14}}_[0-9a-f]{{8}})"),
            timedelta(days=30), mass=False,
        ),
        Rule("shared_saes", SAES_VOLUME, re.compile(rf"external/({_SAE_ID})"), timedelta(days=7), removes=False),
    )
}
REMOVING = frozenset(name for name, rule in RULES.items() if rule.removes)
# What is never a rule's: counted in the report, and refused by _remove whatever asks
KEPT, UNKNOWN = "kept", "unknown"
PROTECTED = ("base", "nano", "mini", "circuits", "generic")


def _volumes() -> dict:
    """The volumes a pass walks. The tests replace both handles (tests/conftest.py)."""
    from services import atlas_store, modal_volumes

    return {MODELS_VOLUME: modal_volumes.models_volume, SAES_VOLUME: atlas_store._saes_volume()}


def delete_switch() -> tuple[frozenset, Optional[str]]:
    """(the rules VOLUME_COLLECT_DELETE lets remove, what is wrong with it). A name that isn't a removing rule's turns all of it off."""
    names = {part.strip().lower() for part in os.getenv(DELETE_ENV, "").split(",") if part.strip()}
    unknown = sorted(names - REMOVING)
    if unknown:
        return frozenset(), f"{DELETE_ENV} names {unknown}, and the rules that remove are {sorted(REMOVING)}: nothing is removed"
    return frozenset(names), None


# Listing

@dataclass
class Folder:
    """A folder a rule may judge (or one that is kept or unknown), summed from a listing."""

    path: str
    files: int = 0
    bytes: int = 0
    newest: int = 0  # The newest mtime of anything in it
    own: int = 0  # Its own mtime
    directory: Optional[bool] = None  # None: only seen through what is in it

    def fingerprint(self) -> tuple[int, int, int]:
        """What must be unchanged between the report that listed it and its removal."""
        return (self.files, self.bytes, self.newest)

    def age_from(self) -> int:
        return self.newest or self.own


def place(volume: str, path: str, is_file: bool = False) -> list[tuple[str, str]]:
    """
    Where an entry of a volume's listing counts: (rule name, KEPT or UNKNOWN; the folder's path)
    for each folder it is in or is. [] for the directories that only hold folders. An SAE's
    folder and a job's or an unfinished atlas's folder inside it both count an entry.
    """
    s = path.split("/")
    if len(s) == 1 and is_file:
        # A file at the root is nobody's
        return [(UNKNOWN, s[0])]
    if volume == MODELS_VOLUME:
        if s[0] == "base":
            return [(KEPT, "base")]
        if re.fullmatch(_USER, s[0]):
            if len(s) == 1:
                return []
            folder = "/".join(s[:2])
            return [("models" if RULES["models"].pattern.fullmatch(folder) else UNKNOWN, folder)]
        return [(UNKNOWN, s[0])]

    if s[0] in ("nano", "mini"):
        if len(s) == 1:
            return []
        folder = "/".join(s[:2])
        if not re.fullmatch(_BUILTIN_SAE, folder):
            return [(UNKNOWN, folder)]
        return [(KEPT, s[0])] + _inside_sae(s)
    if s[0] == "external":
        if len(s) == 1:
            return []
        folder = "/".join(s[:2])
        if RULES["sae_uploads"].pattern.fullmatch(folder):
            return [("sae_uploads", folder)] + _inside_sae(s)
        if RULES["shared_saes"].pattern.fullmatch(folder):
            return [("shared_saes", folder)] + _inside_sae(s)
        return [(UNKNOWN, folder)]
    if s[0] == "circuits":
        if len(s) == 1:
            return []
        folder = "/".join(s[:2])
        return [(KEPT if s[1] in ("graphs", "transcoders") else UNKNOWN, folder)]
    return [(UNKNOWN, s[0])]


def _inside_sae(s: list[str]) -> list[tuple[str, str]]:
    """An unfinished atlas's or an autointerp job's folder that a path inside an SAE's folder is in."""
    if len(s) < 4:
        return []
    folder = "/".join(s[:4])
    if s[2] == "atlas" and s[3].endswith(".tmp"):
        return [("atlas_tmp" if RULES["atlas_tmp"].pattern.fullmatch(folder) else UNKNOWN, folder)]
    if s[2] == "autointerp_jobs":
        return [("autointerp_jobs" if RULES["autointerp_jobs"].pattern.fullmatch(folder) else UNKNOWN, folder)]
    return []


async def scan(volume, key: str) -> dict[tuple[str, str], Folder]:
    """One recursive listing of a volume, summed into its folders by (kind, path). Raises when it can't be listed."""
    folders: dict[tuple[str, str], Folder] = {}
    async for entry in volume.iterdir.aio("/", recursive=True):
        path = entry.path.strip("/")
        is_file = int(entry.type) == 1
        for kind, folder_path in place(key, path, is_file):
            folder = folders.setdefault((kind, folder_path), Folder(folder_path))
            if path == folder_path:
                folder.directory, folder.own = not is_file, int(entry.mtime)
                if is_file:
                    folder.files, folder.bytes = 1, int(entry.size)
                continue
            folder.newest = max(folder.newest, int(entry.mtime))
            if is_file:
                folder.files += 1
                folder.bytes += int(entry.size)
    for (kind, _), folder in list(folders.items()):
        if kind in RULES and folder.directory is False:
            # A file where a rule's folder would be isn't that rule's
            folders[(UNKNOWN, folder.path)] = folders.pop((kind, folder.path))
    return folders


async def _relist(volume, path: str) -> Optional[Folder]:
    """A folder as it is now (None: gone)."""
    folder = Folder(path, directory=True)
    try:
        async for entry in volume.iterdir.aio("/" + path, recursive=True):
            folder.newest = max(folder.newest, int(entry.mtime))
            if int(entry.type) == 1:
                folder.files += 1
                folder.bytes += int(entry.size)
    except Exception as e:
        from services.modal_volumes import is_missing

        if is_missing(e):
            return None
        raise
    return folder


# The database's side

@dataclass
class Facts:
    """What the rows say, read in one short transaction."""

    users: set = field(default_factory=set)
    trained: set = field(default_factory=set)  # (user id, model name) of completed jobs
    uploaded: set = field(default_factory=set)  # (user id, model name) of uploaded models
    training: dict = field(default_factory=dict)  # (user id, model name) → "job <id> is <status>", for jobs waiting or running
    ended: dict = field(default_factory=dict)  # (user id, model name) → the newest job that failed or was cancelled
    sae_ids: set = field(default_factory=set)  # Every SAE ID in any user's list
    atlases: dict = field(default_factory=dict)  # An atlas's folder on the volume → the job computing it
    working: dict = field(default_factory=dict)  # An SAE's folder on the volume → a job working in it
    autointerp: dict = field(default_factory=dict)  # Job ID → (status, finished_at)
    results: dict = field(default_factory=dict)  # An SAE's folder on the volume → the stored results that read it, in words


def _on_volume(atlas_key: str) -> tuple[str, str]:
    """(the SAE's folder, the atlas's folder) on the SAE volume, from a job's atlas_key. Raises ValueError."""
    if not atlas_key.startswith(SAES_MOUNT) or "/atlas/" not in atlas_key:
        raise ValueError(f"Not an atlas on the SAE volume: {atlas_key!r}")
    atlas = atlas_key[len(SAES_MOUNT):].strip("/")
    return atlas.split("/atlas/")[0], atlas


def _sae_folder(key: str) -> str:
    """The SAE's folder on the SAE volume from a row's sae_key (/saes/<folder>) or atlas_key (/saes/<folder>/atlas/…). Raises ValueError."""
    parts = key[len(SAES_MOUNT):].strip("/").split("/") if isinstance(key, str) and key.startswith(SAES_MOUNT) else []
    if len(parts) < 2 or not all(parts[:2]):
        raise ValueError(f"Not an SAE on the SAE volume: {key!r}")
    return "/".join(parts[:2])


def _stored_results(db) -> dict[str, str]:
    """Each SAE folder that a stored result reads (an explanation, a community name, a generation test, a finished atlas), with what, in words."""
    found: dict[str, list[str]] = {}
    for model, one, many in (
        (FeatureExplanation, "a feature explanation", "feature explanations"),
        (CommunityName, "a community name", "community names"),
        (GenerationTest, "a generation test", "generation tests"),
    ):
        for sae_key, n in db.query(model.sae_key, func.count()).group_by(model.sae_key):
            found.setdefault(_sae_folder(sae_key), []).append(one if n == 1 else f"{n} {many}")
    for atlas_key, n in db.query(AtlasJob.atlas_key, func.count()).filter(AtlasJob.status == "completed").group_by(AtlasJob.atlas_key):
        found.setdefault(_sae_folder(atlas_key), []).append("a finished atlas")
    return {folder: ", ".join(what) for folder, what in found.items()}


def read_facts() -> Facts:
    """Every row the rules judge by. Raises when the database can't be read or a job's row can't be placed."""
    from services import atlas_jobs, autointerp_jobs

    facts = Facts()
    db = SessionLocal()
    try:
        facts.users = {user_id for (user_id,) in db.query(User.id)}
        jobs = db.query(TrainingJob.user_id, TrainingJob.model_name, TrainingJob.status, TrainingJob.job_id, TrainingJob.completed_at, TrainingJob.created_at)
        for user_id, name, status, job_id, completed_at, created_at in jobs:
            key = (user_id, name)
            if status == JobStatus.COMPLETED:
                facts.trained.add(key)
            elif status in (JobStatus.PENDING, JobStatus.QUEUED, JobStatus.RUNNING):
                facts.training[key] = f"training job {job_id} is {status.value}"
            else:
                when = completed_at or created_at
                if key not in facts.ended or when > facts.ended[key][2]:
                    facts.ended[key] = (job_id, status.value, when)
        facts.uploaded = {(user_id, name) for user_id, name in db.query(UploadedModel.user_id, UploadedModel.name)}
        facts.sae_ids = {sae_id for (sae_id,) in db.query(UserExternalSAE.sae_id)}
        for job_id, atlas_key in db.query(AtlasJob.job_id, AtlasJob.atlas_key).filter(AtlasJob.status.in_(atlas_jobs.ACTIVE)):
            sae, atlas = _on_volume(atlas_key)
            facts.atlases[atlas] = f"atlas job {job_id}"
            facts.working[sae] = f"atlas job {job_id}"
        for job_id, atlas_key, status, finished_at in db.query(AutointerpJob.job_id, AutointerpJob.atlas_key, AutointerpJob.status, AutointerpJob.finished_at):
            facts.autointerp[job_id] = (status, finished_at)
            if status in autointerp_jobs.ACTIVE:
                facts.working[_on_volume(atlas_key)[0]] = f"autointerp job {job_id}"
        facts.results = _stored_results(db)
        db.commit()
    finally:
        db.close()
    return facts


# LEFT: the rule has no row to judge it by, and leaves it
LIVE, BUSY, ORPHAN, LEFT = "live", "busy", "orphan", "left"


def judge(rule: Rule, path: str, facts: Facts, now: datetime) -> tuple[str, str]:
    """(LIVE, BUSY, ORPHAN or LEFT; why) for a folder the rule's pattern matches."""
    match = rule.pattern.fullmatch(path)
    if match is None:
        raise ValueError(f"{path!r} isn't a folder of the rule {rule.name}")

    if rule.name == "models":
        key = (int(match.group(1)), match.group(2))
        if key in facts.trained or key in facts.uploaded:
            return LIVE, "the user's model"
        if key in facts.training:
            return BUSY, facts.training[key]
        if key[0] not in facts.users:
            return ORPHAN, f"no account has the ID {key[0]}"
        why = f"user {key[0]} has no completed training job and no uploaded model named {key[1]}"
        if key in facts.ended:
            job_id, status, when = facts.ended[key]
            why += f"; training job {job_id} {status} on {when:%Y-%m-%d}"
        now_has = sorted(name for user_id, name in facts.trained | facts.uploaded if user_id == key[0])
        return ORPHAN, why + (f"; their model now is {', '.join(now_has)}" if now_has else "; they have no custom model")

    if rule.name in ("sae_uploads", "shared_saes"):
        sae_id = match.group(1)
        if sae_id in facts.sae_ids:
            return LIVE, "in a user's SAE list"
        if path in facts.working:
            return BUSY, f"{facts.working[path]} is working on it"
        if path in facts.results:
            return LIVE, f"in no user's SAE list, but {facts.results[path]} read it"
        return ORPHAN, "no user's SAE list has it and no stored result reads it" + ("" if rule.name == "sae_uploads" else " (shared weights: reported, never removed)")

    if rule.name == "atlas_tmp":
        atlas = path[: -len(".tmp")]
        if atlas in facts.atlases:
            return BUSY, f"{facts.atlases[atlas]} is computing it"
        return ORPHAN, "an unfinished atlas that no job is computing"

    if rule.name == "autointerp_jobs":
        job_id = match.group(2)
        job = facts.autointerp.get(job_id)
        if job is None:
            # Not this rule's to remove: it only takes a job's folder once the job's row says it ended
            return LEFT, "no row for this job"
        status, finished_at = job
        if status not in ("completed", "failed") or finished_at is None:
            return BUSY, f"job {job_id} is {status}"
        if finished_at > now - rule.floor:
            return LIVE, f"job {job_id} {status} on {finished_at:%Y-%m-%d}, under {rule.floor.days} days ago"
        return ORPHAN, f"job {job_id} {status} on {finished_at:%Y-%m-%d}, over {rule.floor.days} days ago"

    raise ValueError(f"No check for the rule {rule.name}")


# A pass

def _seconds(when: datetime) -> float:
    return (when - datetime(1970, 1, 1)).total_seconds()


def _iso(mtime: int) -> Optional[str]:
    return (datetime(1970, 1, 1) + timedelta(seconds=mtime)).isoformat() if mtime else None


def _entry(folder: Folder, reason: str, now: datetime) -> dict:
    return {
        "path": folder.path, "files": folder.files, "bytes": folder.bytes, "newest": _iso(folder.age_from()),
        "age_days": round((_seconds(now) - folder.age_from()) / 86400, 1) if folder.age_from() else None, "reason": reason,
    }


def _same(entry: dict, earlier: dict) -> bool:
    return all(entry.get(k) == earlier.get(k) for k in ("files", "bytes", "newest"))


def _earlier_report() -> dict:
    from services.maintenance import _ensure_row

    db = SessionLocal()
    try:
        _ensure_row(db, TASK)
        cursor = db.get(MaintenanceTask, TASK).cursor
        db.commit()
        return cursor if isinstance(cursor, dict) else {}
    finally:
        db.close()


def _save(report: dict) -> None:
    db = SessionLocal()
    try:
        db.query(MaintenanceTask).filter(MaintenanceTask.name == TASK).update({"cursor": report}, synchronize_session=False)
        db.commit()
    finally:
        db.close()


async def _remove(volume, rule: Rule, path: str) -> None:
    """Remove a rule's folder from its volume. Refuses any path that isn't exactly one the rule may remove."""
    pieces = path.split("/")
    if (
        not rule.removes or rule.pattern.fullmatch(path) is None or path != path.strip("/")
        or any(piece in ("", ".", "..") for piece in pieces)
        or (pieces[0] in PROTECTED and rule.name not in ("atlas_tmp", "autointerp_jobs"))
    ):
        raise RuntimeError(f"Refusing to remove {path!r} for the rule {rule.name}")
    await volume.remove_file.aio("/" + path, recursive=True)


async def collect(now: Optional[datetime] = None, volumes: Optional[dict] = None) -> dict:
    """
    One pass: list the volumes, judge each rule's folders by the rows, write the report, and
    remove what the switch and every guard allow (the module's docstring). Returns the report.
    Raises RuntimeError after writing it when a volume couldn't be listed, the database
    couldn't be read or a removal failed, so the task is tried again.

    Args:
        volumes: {"models": volume, "saes": volume} to walk instead of the real ones (a test
            volume); a volume left out isn't walked and its rules don't run
    """
    if not blobstore.authoritative():
        # Not this backend's volumes to judge: its database may be another's, and it lists nothing
        return {"skipped": "this backend's store isn't the database's own"}

    started = time.monotonic()
    now = now or datetime.utcnow()
    volumes = _volumes() if volumes is None else volumes
    allowed, switch_error = delete_switch()
    earlier = _earlier_report()
    errors: list[str] = [switch_error] if switch_error else []
    if switch_error:
        logger.error("Volume collection: %s", switch_error)
    # What makes the pass one to try again: a volume or the database unreachable, a removal that failed
    failed: list[str] = []

    listings: dict[str, dict] = {}
    for key, volume in volumes.items():
        try:
            listings[key] = await scan(volume, key)
        except Exception as e:
            logger.exception("Volume collection couldn't list %s", VOLUME_NAMES.get(key, key))
            failed.append(f"Couldn't list {VOLUME_NAMES.get(key, key)}: {type(e).__name__}")

    facts: Optional[Facts] = None
    try:
        facts = read_facts()
    except Exception as e:
        logger.exception("Volume collection couldn't read the database: nothing is removed")
        failed.append(f"Couldn't read the database: {type(e).__name__}: {e}"[:300])

    report: dict = {
        "at": now.isoformat(), "removing": sorted(allowed), "rules": {}, "kept": {}, "unknown": [], "errors": errors,
    }
    confirmed: list[tuple[Rule, Folder, dict]] = []
    for rule in RULES.values():
        before = (earlier.get("rules") or {}).get(rule.name) or {}
        out: dict = {
            "volume": VOLUME_NAMES[rule.volume], "pattern": rule.pattern.pattern, "floor_days": rule.floor.days,
            "removes": rule.removes and rule.name in allowed, "blocked": None,
            "live": 0, "busy": 0, "young": 0, "left": 0, "orphans": [], "removed": 0,
        }
        report["rules"][rule.name] = out
        if rule.volume not in volumes:
            out["blocked"] = "not walked"
            continue
        if rule.volume not in listings or facts is None:
            # Not judged this pass: what was reported before stays as it was, so its clock neither starts again nor runs out unseen
            out["blocked"] = "listing" if rule.volume not in listings else "database"
            out["orphans"] = [{**entry, "state": "reported"} for entry in before.get("orphans") or [] if entry.get("state") != "removed"]
            continue

        seen = {entry["path"]: entry for entry in before.get("orphans") or [] if entry.get("state") != "removed"}
        found: list[tuple[Folder, dict]] = []
        for (kind, _), folder in sorted(listings[rule.volume].items()):
            if kind != rule.name:
                continue
            verdict, why = judge(rule, folder.path, facts, now)
            if verdict != ORPHAN:
                out[verdict] += 1
            elif _seconds(now) - folder.age_from() < rule.floor.total_seconds():
                out["young"] += 1
            else:
                found.append((folder, _entry(folder, why, now)))

        candidates = len(found) + out["young"]
        # The guard keeps a rule from removing what the wrong database calls orphans: a rule that removes nothing needs none
        if rule.removes and rule.mass and candidates >= MASS_FLOOR and candidates > MASS_SHARE * (candidates + out["live"] + out["busy"]):
            out["blocked"] = "mass"
            message = (
                f"{candidates} of the {candidates + out['live'] + out['busy']} {rule.name} folders on {out['volume']} have no row: "
                "that is the wrong database or a bug, and none is removed"
            )
            errors.append(message)
            logger.error("Volume collection: %s", message)

        out["more"] = max(0, len(found) - MAX_LISTED)
        for folder, entry in found[:MAX_LISTED]:
            known = seen.get(folder.path)
            entry["first_seen"] = known["first_seen"] if known and _same(entry, known) and known.get("first_seen") else now.isoformat()
            waited = now - datetime.fromisoformat(entry["first_seen"]) >= CONFIRM_AFTER
            entry["state"] = "confirmed" if waited and rule.removes else "reported"
            out["orphans"].append(entry)
            if entry["state"] == "confirmed" and out["removes"] and out["blocked"] is None:
                confirmed.append((rule, folder, entry))

    for key, folders in listings.items():
        kept = report["kept"].setdefault(VOLUME_NAMES.get(key, key), {})
        unknown = []
        for (kind, _), folder in sorted(folders.items()):
            if kind == KEPT:
                kept[folder.path] = {"files": folder.files, "bytes": folder.bytes}
            elif kind == UNKNOWN:
                unknown.append({"volume": VOLUME_NAMES.get(key, key), "path": folder.path, "files": folder.files, "bytes": folder.bytes})
        report["unknown"] += unknown[:MAX_UNKNOWN]
        report["unknown_more"] = report.get("unknown_more", 0) + max(0, len(unknown) - MAX_UNKNOWN)

    # Removals: only what an earlier report listed, checked once more against the rows and the volume
    removed_paths: list[tuple[str, str]] = []
    for rule, folder, entry in confirmed:
        out = report["rules"][rule.name]
        if any(rule.volume == volume and folder.path.startswith(parent + "/") for volume, parent in removed_paths):
            entry["state"], entry["note"] = "removed", "with the SAE's folder it was in"
            continue
        if len(removed_paths) >= MAX_DELETES:
            entry["note"] = f"over the {MAX_DELETES} folders a pass removes: next time"
            continue
        try:
            current = await _relist(volumes[rule.volume], folder.path)
            if current is None:
                entry["state"], entry["note"] = "removed", "already gone"
                continue
            if current.fingerprint() != folder.fingerprint():
                # Reported again as it is now, and waited on again
                current.own = folder.own
                entry.update(_entry(current, entry["reason"], now), state="reported", note="changed since it was listed", first_seen=now.isoformat())
                continue
            verdict, why = judge(rule, folder.path, read_facts(), now)
            if verdict != ORPHAN:
                entry["state"], entry["note"], entry["first_seen"] = "reported", f"no longer an orphan: {why}", now.isoformat()
                continue
            await _remove(volumes[rule.volume], rule, folder.path)
        except Exception as e:
            from services.modal_volumes import is_missing

            if is_missing(e):
                # Removed by its owner's own request between the last look and the removal
                entry["state"], entry["note"] = "removed", "already gone"
                continue
            logger.exception("Volume collection couldn't remove %s from %s", folder.path, out["volume"])
            entry["note"] = f"couldn't be removed: {type(e).__name__}"
            failed.append(f"Couldn't remove {folder.path} from {out['volume']}: {type(e).__name__}")
            continue
        removed_paths.append((rule.volume, folder.path))
        entry["state"] = "removed"
        out["removed"] += 1
        if rule.volume == SAES_VOLUME:
            from services import atlas_store

            atlas_store.forget(SAES_MOUNT + folder.path)
        logger.warning(
            "Volume collection removed %s from %s (%d files, %d bytes): %s", folder.path, out["volume"], folder.files, folder.bytes, entry["reason"],
        )

    errors += failed
    report["took_seconds"] = round(time.monotonic() - started, 1)
    _save(report)
    _log(report)
    if failed:
        raise RuntimeError(f"Volume collection finished with errors: {'; '.join(failed)[:500]}")
    return report


def _log(report: dict) -> None:
    """The report, in the log: a line per rule, and a line per orphan (the first 50 of a rule)."""
    for name, out in report["rules"].items():
        orphans = out["orphans"]
        logger.log(
            logging.WARNING if orphans else logging.INFO,
            "Volume collection, %s on %s: %d orphans (%d bytes), %d removed, %d live, %d busy, %d too new, %d without a row left%s%s",
            name, out["volume"], len(orphans) + out.get("more", 0), sum(e["bytes"] for e in orphans), out["removed"],
            out["live"], out["busy"], out["young"], out["left"],
            f", blocked ({out['blocked']})" if out["blocked"] else "",
            "" if out["removes"] else ", report only",
        )
        for entry in orphans[:50]:
            logger.warning(
                "Volume collection, %s: %s: %s (%d files, %d bytes, %s days old, first reported %s): %s",
                name, entry["state"], entry["path"], entry["files"], entry["bytes"], entry["age_days"], entry["first_seen"][:10], entry["reason"],
            )
    if report["unknown"]:
        logger.warning(
            "Volume collection left %d paths no rule matches: %s",
            len(report["unknown"]) + report.get("unknown_more", 0), [f"{u['volume']}:{u['path']}" for u in report["unknown"][:20]],
        )
