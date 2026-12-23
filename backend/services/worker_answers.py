"""
What an answer from Modal may be made of.

Modal's client rebuilds what a container sends (a call's result or error, a stream's items, a Dict's
values) with pickle, which looks up and calls whatever names it finds in the bytes. The workers'
answers are made of dicts, lists, text, numbers and bytes, which need no name at all, and their
errors need only the names of their classes: so those, and nothing else, can be looked up here. A
name that isn't on the list fails the request or job that asked, like any error in its container.

Imported before anything reads from Modal: by api.main, and by the files started with `modal run`.
It replaces parts of the pinned client itself; tests/test_worker_answers.py says so if an upgrade
moves them.
"""

import pickle

from modal._serialization import Unpickler
from modal._utils import function_utils
from modal.exception import DeserializationError
from modal_proto import api_pb2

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
        # (not ImportError: when one is logged, Python imports the module it names, to suggest another spelling)
        if isinstance(found, type) and issubclass(found, Exception) and not issubclass(found, ImportError):
            return found
    raise pickle.UnpicklingError(f"A worker's answer names {module}.{name}, which isn't on the list in services/worker_answers.py")


def persistent_load(self, pid):
    # (Handles of Modal's own objects, which would come with the backend's client in them)
    raise pickle.UnpicklingError("A worker's answer holds a Modal object")


Unpickler.find_class = find_class
Unpickler.persistent_load = persistent_load

_read = function_utils.deserialize_data_format


def deserialize_data_format(data: bytes, data_format: int, client):
    """
    An answer or a stream's item. The sender chooses its format: a worker sends pickles, and at the
    end of a stream a message of Modal's own. Whatever can't be read is one kind of error, by which
    the readers of background jobs know that asking again won't help.
    """
    if data_format not in (api_pb2.DATA_FORMAT_PICKLE, api_pb2.DATA_FORMAT_GENERATOR_DONE):
        raise DeserializationError(f"A worker's answer came in format {data_format}")
    try:
        return _read(data, data_format, client)
    except DeserializationError:
        raise
    except Exception as e:
        raise DeserializationError(f"A worker's answer can't be read: {e}") from e


function_utils.deserialize_data_format = deserialize_data_format
