"""
What an answer from Modal may be made of.

Modal's client rebuilds what a container sends (a call's result or error, a stream's items, a Dict's
values) with pickle, which looks up and calls whatever names it finds in the bytes. The workers'
answers are made of dicts, lists, text, numbers and bytes, which need no name at all, and their
errors need only the names of their classes: so those, and nothing else, can be looked up here. A
name that isn't on the list fails the request or job that asked, like any error in its container.

Imported before anything reads from Modal: by api.main, and by the files started with `modal run`.
It replaces two methods of the pinned client's own Unpickler; tests/test_worker_answers.py says so
if an upgrade moves them.
"""

import pickle

from modal._serialization import Unpickler

# The errors a worker raises for its caller to tell apart (Python's own need no entry). A new class
# that leaves a worker goes here too: until it does, the backend sees a general error in its place
WORKER_ERRORS = {
    ("core.activation_limits", "ActivationLimitError"),
    ("core.attribution.budget", "AttributionInputError"),
    ("core.autointerp.budget", "AutointerpInputError"),
    ("core.autointerp.jobs", "JobError"),
    ("core.circuits.budget", "CircuitInputError"),
    ("core.diff.budget", "DiffInputError"),
    ("core.geometry.budget", "GeometryInputError"),
    ("core.input_guard", "RunRefused"),
    ("core.lens.norms", "LensError"),
    ("core.patching.engine", "PatchError"),
    ("core.probes.budget", "ProbeInputError"),
    ("core.transformer.checkpoint", "InvalidCheckpointError"),
    # What a container sends when it can't pickle an error
    ("modal.exception", "SerializationError"),
}


def find_class(self, module: str, name: str):
    if "." not in name and (module == "builtins" or (module, name) in WORKER_ERRORS):
        found = pickle.Unpickler.find_class(self, module, name)
        if isinstance(found, type) and issubclass(found, Exception):
            return found
    raise pickle.UnpicklingError(f"A worker's answer names {module}.{name}, which isn't on the list in services/worker_answers.py")


def persistent_load(self, pid):
    # (Handles of Modal's own objects, which would come with the backend's client in them)
    raise pickle.UnpicklingError("A worker's answer holds a Modal object")


Unpickler.find_class = find_class
Unpickler.persistent_load = persistent_load
