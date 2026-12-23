"""
Modal app for cloud GPU inference.

This module provides serverless GPU inference for Ozera models using Modal.
Supports both Ozera custom models and open-source models (SmolLM, Gemma, Qwen).
Separate from the training app to allow independent scaling and deployment.
"""

import functools
import inspect
import os
import threading
import time
import weakref
from contextlib import contextmanager
from typing import Callable, Iterator, Optional

import modal

# Modal app definition
app = modal.App("ozera-inference")

# Reuse the existing models volume
MODELS_VOLUME_NAME = "ozera-models"
models_volume = modal.Volume.from_name(MODELS_VOLUME_NAME, create_if_missing=True)

# HuggingFace models volume for open-source models
HF_VOLUME_NAME = "ozera-hf-models"
hf_volume = modal.Volume.from_name(HF_VOLUME_NAME, create_if_missing=True)

# SAEs (the SAE services' volume): Ozera's under /saes/{model}/, external ones under
# /saes/external/{sae_id}/. Probe runs read them to compare probes with SAE features.
SAES_VOLUME_NAME = "ozera-saes"
saes_volume = modal.Volume.from_name(SAES_VOLUME_NAME, create_if_missing=True)

# HuggingFace token secret for gated models (create with: modal secret create huggingface-secret HF_TOKEN=hf_xxx)
hf_secret = modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])

# Get backend directory path
BACKEND_DIR = os.path.join(os.path.dirname(__file__), "..")

# Docker image with inference dependencies (includes HuggingFace transformers)
inference_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "tiktoken>=0.5.0",
        "safetensors>=0.4.0",
        "packaging>=21.0",
        "transformers>=4.53.0",
        "accelerate>=0.26.0",
        "huggingface_hub>=0.20.0",
    )
    # Bake the GPT-2 BPE files into the image so cold starts don't download them
    .env({"TIKTOKEN_CACHE_DIR": "/root/tiktoken_cache"})
    .run_commands("python -c \"import tiktoken; tiktoken.get_encoding('gpt2')\"")
    # In a layer of its own, so that the ones before it stay as they were built
    .pip_install("tiktoken==0.14.0")
    .add_local_dir(os.path.join(BACKEND_DIR, "core"), remote_path="/app/backend/core")
    .add_local_dir(os.path.join(BACKEND_DIR, "inference"), remote_path="/app/backend/inference")
)

# How long an idle inference container stays warm, per GPU tier. Modal bills this idle
# time, so credit_service's per-request minimum charges are derived from it.
SCALEDOWN_WINDOW_SECONDS = {
    "l4": 300,
    "a10g": 120,
}

# How long Modal lets a request run, waiting for others included, and how much earlier its own code ends it (see
# core.deadline). The margin holds the longest a run goes on without looking at the clock, about seven seconds, on a GPU
# that others use as well
TIME_LIMIT_SECONDS = {"l4": 300, "a10g": 600}
DEADLINE_MARGIN_SECONDS = 20
# A text ends earlier still, so that what it was written for is kept: its capture is made and stored after it
TEXT_MARGIN_SECONDS = 10
CAPTURED_TEXT_MARGIN_SECONDS = 30

# Stop requests for running generations. The backend puts a generation's stop key here
# (services.generation_control); the worker generating it polls for the key and ends early.
# Entries expire after 7 days without reads or writes.
STOP_SIGNALS_DICT_NAME = "ozera-generation-stops"
stop_signals = modal.Dict.from_name(STOP_SIGNALS_DICT_NAME, create_if_missing=True)

# What a finished generation leaves under its run ID, for the backend to settle it by if the
# process that asked for it has died (a Modal call runs to its end whoever is listening): its
# token counts, why it ended, and whether its capture is in the store (core.runs.capture.outcome).
# The backend reads it in services/runs/outcomes.py. Entries expire after 7 days without reads or writes.
RUN_OUTCOMES_DICT_NAME = "ozera-run-outcomes"
run_outcomes = modal.Dict.from_name(RUN_OUTCOMES_DICT_NAME, create_if_missing=True)

# Base model paths in volume
BASE_MODEL_PATHS = {
    "nano": "/models/base/ozera-nano/model.pt",
    "mini": "/models/base/ozera-mini/model.pt",
}


class _StopWatcher:
    """
    Whether a generation has to end, for checking between tokens: it was asked to stop, or its time is up.

    A background thread polls the stop-signal Dict for the generation's key, so checking
    is free for the generation loop. Without a key, only the time can end it.
    """

    POLL_SECONDS = 0.25
    # Longest any request runs (the A10G worker's timeout), so a watcher that's never
    # closed doesn't poll forever
    MAX_WATCH_SECONDS = 600

    def __init__(self, stop_key: Optional[str], margin: float):
        """
        Args:
            margin: How long before its request's deadline (core.deadline) the generation ends
        """
        from core import deadline

        self._key = stop_key
        self._ends = time.monotonic() + deadline.left() - margin
        self._stopped = threading.Event()
        self._closed = threading.Event()
        if stop_key:
            threading.Thread(target=self._poll, daemon=True).start()

    def _poll(self):
        deadline = time.monotonic() + self.MAX_WATCH_SECONDS
        while time.monotonic() < deadline:
            try:
                if stop_signals.contains(self._key):
                    self._stopped.set()
                    stop_signals.pop(self._key, None)
                    return
            except Exception as e:
                # A failed poll only delays the stop to the next one
                print(f"Stop signal poll failed: {e}")
            if self._closed.wait(self.POLL_SECONDS):
                return

    def __call__(self) -> Optional[str]:
        """Why the generation has to end now, or None (core.transformer.sampling.stop_reason)."""
        from core.transformer.sampling import FINISH_STOP, FINISH_TIME

        if self._stopped.is_set():
            return FINISH_STOP
        return FINISH_TIME if time.monotonic() > self._ends else None

    def close(self):
        self._closed.set()


def _check_turn(finish_reason: Optional[str], generated_tokens: int, max_tokens: int) -> None:
    """
    A generation whose time was up before or just after its turn came, before a tenth of what it may
    write, is an error (RunRefused), and refunded: not a few words to pay for.
    """
    from core.deadline import BUSY
    from core.input_guard import RunRefused
    from core.transformer.sampling import FINISH_TIME

    if finish_reason == FINISH_TIME and generated_tokens < max(1, max_tokens / 10):
        raise RunRefused(BUSY)


def _stream_open_source(run: Callable, tokenizer, skip_special_tokens: bool) -> Iterator[str | dict]:
    """
    Run an open-source loader's generation in a thread, yielding its text as it's generated.

    Args:
        run: Called with a streamer; runs the generation and returns its result dict
        tokenizer: The model's tokenizer
        skip_special_tokens: Leave special tokens (e.g. an EOS the generation ran past) out
            of the streamed text

    Yields:
        Text chunks, then {"event": "generated"} once generation is done (run may still be
        working, e.g. capturing activations), then run's result
    """
    from core import deadline
    from transformers import TextIteratorStreamer

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=skip_special_tokens)
    outcome = {}
    ends = time.monotonic() + deadline.left()

    def run_and_end():
        try:
            # (a deadline belongs to a thread)
            with deadline.until(ends):
                outcome["result"] = run(streamer)
        except BaseException as e:
            outcome["error"] = e
        finally:
            # Ends the stream below also when run returns or fails without generating
            streamer.end()

    thread = threading.Thread(target=run_and_end)
    thread.start()

    for text in streamer:
        if text:
            yield text
    yield {"event": "generated"}

    thread.join()
    if "error" in outcome:
        raise outcome["error"]
    yield outcome["result"]


def _method(method: Callable):
    """
    @modal.method(), with what every request of a worker needs around it: a deadline (see
    core.deadline); when it fails, a look at whether the container's GPU still answers (see
    core.gpu); when it ran out of memory, room for the next one (which the models the container
    keeps would otherwise take until it is idle).
    """
    if inspect.isgeneratorfunction(method):
        @functools.wraps(method)
        def run(self, *args, **kwargs):
            from core import deadline

            ends, over = _deadline(self), object()
            items = method(self, *args, **kwargs)
            try:
                while True:
                    with deadline.until(ends):
                        item = next(items, over)
                    if item is over:
                        return
                    yield item
            except Exception as e:
                if not _ran_out_of_memory(e):
                    raise
            finally:
                items.close()
            self._forget_models()
            raise _no_memory()
    else:
        @functools.wraps(method)
        def run(self, *args, **kwargs):
            from core import deadline

            try:
                with deadline.until(_deadline(self)):
                    return method(self, *args, **kwargs)
            except Exception as e:
                if not _ran_out_of_memory(e):
                    raise
            # (outside the except block: the error held on to what the run had put on the GPU)
            self._forget_models()
            raise _no_memory()
    return modal.method()(run)


def _deadline(worker) -> float:
    """When a request that starts now has to be done (time.monotonic())."""
    return time.monotonic() + TIME_LIMIT_SECONDS[worker.gpu_tier] - DEADLINE_MARGIN_SECONDS


def _ran_out_of_memory(error: Exception) -> bool:
    from core import gpu

    if gpu.ran_out(error):
        return True
    gpu.retire_if_broken()
    return False


def _no_memory() -> Exception:
    from core.input_guard import RunRefused

    return RunRefused("The GPU ran out of memory on this run; make it smaller, or try again in a few minutes")


class _InferenceWorker:
    """
    Shared implementation of the GPU inference workers defined below.

    Each GPU tier is its own Modal class (and container pool); they differ only in
    hardware, timeouts, and which open-source models they list.
    """

    gpu_tier = "l4"

    @modal.enter()
    def setup(self):
        """Initialize on container start."""
        self._models = {}  # Ozera models cache, keyed by (model_id, owner_id, version)
        self._os_loaders = {}  # Open-source model loaders cache
        # Every model that was loaded, by the same keys, for as long as something holds it: one that was let go of to
        # make room is still on the GPU while a request runs it
        self._running = weakref.WeakValueDictionary()
        # Concurrent inputs on a cold container would otherwise each load the same model
        self._load_lock = threading.Lock()
        # One probe training run per container at a time: a large run's pooled features take
        # gigabytes of GPU memory
        self._probe_lock = threading.Lock()
        # The last SAE a probe run used, (directory, model, metadata); runs hold _probe_lock
        self._probe_sae = None
        self._tokenizer = None
        import sys
        sys.path.insert(0, "/app/backend")

        # Every package the requests import from, now: when several first requests import a package and its parts side
        # by side, Python can fail one of them
        from core import attribution, diff, geometry, lens, open_source, patching, probes, runs, sae, transformer  # noqa: F401
        from core.tokenizer import get_tokenizer
        self._tokenizer = get_tokenizer()

    def _is_open_source_model(self, model_id: str) -> bool:
        """Check if model_id is an open-source model."""
        from core.open_source import OPEN_SOURCE_MODELS
        return model_id in OPEN_SOURCE_MODELS

    def _forget_models(self, keep: Optional[str] = None) -> None:
        """
        Let go of every cached model but one (keep: an open-source model's ID) and give their memory
        back. A request that runs one holds it itself until it ends, so nobody's run loses its model.
        """
        from core import gpu

        kept = self._os_loaders.get(keep)
        self._models, self._os_loaders, self._probe_sae = {}, {} if kept is None else {keep: kept}, None
        gpu.release()

    def _with_room(self, load: Callable):
        """
        load(), and once more without the cached models if the GPU is too full for it.

        Raises:
            RunRefused: what other requests are running leaves no room for it, or no time (a load
                can't be ended once it runs)
        """
        from core import deadline, gpu
        from core.input_guard import RunRefused
        from core.probes.budget import MODEL_LOAD_SECONDS

        for make_room in (self._forget_models, gpu.release):
            deadline.check(MODEL_LOAD_SECONDS[self.gpu_tier])
            try:
                return load()
            except RuntimeError as e:
                if not gpu.ran_out(e):
                    raise
                # Leaving this block lets go of what the failed load had already put on the GPU
            make_room()
        raise RunRefused("The GPU worker has no room for this model or SAE beside the runs it's busy with; try again in a few minutes")

    def _get_open_source_loader(self, model_id: str):
        """Get or load an open-source model loader."""
        from core import deadline

        # Each cache is read once: another request may let go of its models in between (_forget_models)
        loader = self._os_loaders.get(model_id)
        if loader is not None:
            return loader

        with deadline.held(self._load_lock):
            loader = self._os_loaders.get(model_id)
            if loader is None and (loader := self._running.get(model_id)) is not None:
                self._os_loaders[model_id] = loader
            if loader is None:
                loader = self._running[model_id] = self._with_room(lambda: self._load_open_source_model(model_id))
            return loader

    def _load_open_source_model(self, model_id: str):
        """Load an open-source model loader into the cache (caller holds _load_lock)."""
        from core.input_guard import check_model_input
        from core.open_source import OPEN_SOURCE_MODELS, get_loader_for_model
        from core.open_source.base import precision_of_its_own

        if model_id not in OPEN_SOURCE_MODELS:
            raise ValueError(f"Unknown open-source model: {model_id}")

        config = OPEN_SOURCE_MODELS[model_id]
        cache_dir = f"/hf_cache/{config.hf_id.replace('/', '--')}"

        print(f"Loading open-source model '{model_id}' from {cache_dir}")

        loader = get_loader_for_model(model_id)
        with precision_of_its_own():
            loader.load(cache_dir)
        check_model_input(loader.model.get_input_embeddings(), config.display_name)
        loader.make_room = lambda: self._forget_models(keep=model_id)

        self._os_loaders[model_id] = loader
        print(f"Open-source model '{model_id}' loaded ({config.parameters:,} params)")

        return loader

    def _get_model(self, model_id: str, owner_id: Optional[int] = None, version: Optional[str] = None):
        """
        Get or load an Ozera model (base, or custom in .pt or safetensors format).

        Custom models are named by their owner and version as well as their name: the
        backend resolves which user's model a request may run, and the version changes
        whenever the model is retrained or re-uploaded under the same name.
        """
        from core import deadline

        # Check if it's an open-source model
        if self._is_open_source_model(model_id):
            # Return None for model/config - caller should use _get_open_source_loader
            raise ValueError(f"Use _get_open_source_loader for open-source model: {model_id}")

        key = (model_id, owner_id, version)
        cached = self._models.get(key)
        if cached is not None:
            return cached

        with deadline.held(self._load_lock):
            cached = self._models.get(key)
            if cached is None and (model := self._running.get(key)) is not None:
                cached = self._models[key] = (model, model.config)
            if cached is None:
                cached = self._with_room(lambda: self._load_model(model_id, owner_id, version))
                self._running[key] = cached[0]
            return cached

    def _load_model(self, model_id: str, owner_id: Optional[int], version: Optional[str]):
        """Load an Ozera model into the cache (caller holds _load_lock)."""
        # Determine checkpoint path
        if owner_id is None:
            if model_id not in BASE_MODEL_PATHS:
                raise ValueError(f"Model '{model_id}' not found")
            checkpoint_path = BASE_MODEL_PATHS[model_id]
        else:
            checkpoint_path = self._custom_model_path(model_id, owner_id)

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Model checkpoint not found at {checkpoint_path}")

        print(f"Loading model '{model_id}' from {checkpoint_path}")

        from core.input_guard import check_model_input
        from core.transformer.model_torch import TransformerLM, load_checkpoint

        if checkpoint_path.endswith(".safetensors"):
            # Load safetensors format (uploaded models)
            model, config = self._load_safetensors_model(checkpoint_path)
        else:
            # Load .pt format (trained models)
            checkpoint = load_checkpoint(checkpoint_path, "cuda")
            config = checkpoint["config"]
            model = TransformerLM(config).to("cuda")
            model.load_state_dict(checkpoint["model_state_dict"])

        model.eval()
        check_model_input(model.token_embedding, model_id, config.max_seq_len)

        # Drop older versions of the same model; requests still using one keep their reference
        for key in [k for k in self._models if k[:2] == (model_id, owner_id)]:
            self._models.pop(key, None)
        self._models[(model_id, owner_id, version)] = (model, config)
        print(f"Model '{model_id}' loaded ({config.count_parameters():,} params)")

        return model, config

    def _load_safetensors_model(self, checkpoint_path: str):
        """Load a model from safetensors format."""
        from safetensors.torch import load_file
        from safetensors import safe_open

        from core.transformer.model_torch import TransformerLM
        from core.transformer.checkpoint import check_tensors, config_from_checkpoint, model_tensors

        state_dict = load_file(checkpoint_path)
        with safe_open(checkpoint_path, framework="pt") as f:
            metadata = f.metadata() or {}

        # The backend reports the model's specs from the same config (see core.transformer.checkpoint)
        shapes = {key: list(t.shape) for key, t in state_dict.items()}
        config = config_from_checkpoint(metadata, shapes, os.path.getsize(checkpoint_path))

        # Map state dict keys if needed
        tensors = model_tensors(config)
        mapped_state_dict = self._map_safetensors_state_dict(state_dict, tensors)
        check_tensors({key: list(t.shape) for key, t in mapped_state_dict.items()}, tensors)

        # Create model and load state dict
        model = TransformerLM(config).to("cuda")
        model.load_state_dict(mapped_state_dict, strict=False)

        return model, config

    def _map_safetensors_state_dict(self, state_dict: dict, tensors: dict) -> dict:
        """Map safetensors state dict keys to our model's expected keys (tensors: its model_tensors)."""
        model_keys = set(tensors)

        # If keys already match, return as-is
        if set(state_dict.keys()) == model_keys:
            return state_dict

        # Try common mappings
        mapped = {}
        for key, tensor in state_dict.items():
            # Direct match
            if key in model_keys:
                mapped[key] = tensor
                continue

            # Try common renames
            new_key = key

            # GPT-2 style mappings
            if key.startswith("transformer."):
                new_key = key.replace("transformer.", "")

            # Handle h.0.attn -> layers.0.attention style
            new_key = new_key.replace("h.", "layers.")
            new_key = new_key.replace(".attn.", ".attention.")
            new_key = new_key.replace(".mlp.", ".ffn.")
            new_key = new_key.replace(".ln_1.", ".norm1.")
            new_key = new_key.replace(".ln_2.", ".norm2.")
            new_key = new_key.replace("ln_f.", "final_norm.")
            new_key = new_key.replace("wte.", "token_embedding.")
            new_key = new_key.replace("wpe.", "position_embedding.")
            new_key = new_key.replace("lm_head.", "output_projection.")

            if new_key in model_keys:
                mapped[new_key] = tensor
            else:
                # Store with original key, strict=False will ignore
                mapped[key] = tensor

        return mapped

    def _custom_model_path(self, model_id: str, owner_id: int) -> str:
        """Checkpoint path of a user's custom model (.safetensors, or legacy .pt)."""
        from core.model_names import model_folder

        folder = os.path.join("/models", model_folder(owner_id, model_id))

        # Reload volume to ensure we see newly trained or uploaded weights
        models_volume.reload()

        # Custom models are stored at /models/{user_id}/{model_name}/model.safetensors or model.pt
        for filename in ("model.safetensors", "model.pt"):
            path = os.path.join(folder, filename)
            if os.path.exists(path):
                return path

        raise FileNotFoundError(f"Model '{model_id}' not found")

    def _ozera_tokens(
        self,
        model_id: str,
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_k: Optional[int],
        top_p: Optional[float],
        owner_id: Optional[int],
        version: Optional[str],
        stop_at_eos: bool,
        should_stop: Optional[Callable[[], bool]] = None,
        for_capture: bool = False,
        fit_to_context: bool = False,
        monitor=None,
    ):
        """
        Set up an Ozera model's generation.

        Args:
            for_capture: Activations of the whole sequence will be captured, so it has to
                fit the model's context window (raises ActivationLimitError otherwise)
            fit_to_context: With for_capture, lower max_tokens to what fits the context
                window instead of refusing the request
            monitor: A core.probes.monitor.ProbeMonitor to read the generation with

        Returns:
            (model, prompt token IDs, TokenStream to iterate)
        """
        import torch
        from core.transformer.sampling import TokenStream

        model, config = self._get_model(model_id, owner_id, version)
        prompt_ids = self._tokenizer.encode(prompt)

        if for_capture:
            from core.activation_limits import check_fits_context

            if fit_to_context and len(prompt_ids) < config.max_seq_len:
                max_tokens = min(max_tokens, config.max_seq_len - len(prompt_ids))
            # The whole sequence has to fit the context window for the capture to match the tokens
            check_fits_context(model_id, len(prompt_ids), max_tokens, config.max_seq_len)

        stream_model = model
        if monitor is not None:
            stream_model = monitor.ozera_model(model, lambda: stream.input_ids.size(1))
        stream = TokenStream(
            stream_model,
            torch.tensor([prompt_ids], dtype=torch.long).to("cuda"),
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            vocab_size=self._tokenizer.vocab_size,
            eos_token_id=self._tokenizer.eos_token_id if stop_at_eos else None,
            should_stop=should_stop,
        )
        return model, prompt_ids, stream

    def _probe_monitor(self, model_id: str, probe: Optional[dict]):
        """
        A core.probes.monitor.ProbeMonitor for a generation, or None.

        Args:
            probe: {"layer", "weights", "bias"} of the probe to read the generation with, or None
        """
        if not probe:
            return None
        from core.probes.monitor import ProbeMonitor

        tokenizer = (
            self._get_open_source_loader(model_id).tokenizer
            if self._is_open_source_model(model_id)
            else self._tokenizer
        )
        return ProbeMonitor(probe["layer"], probe["weights"], probe["bias"], lambda i: tokenizer.decode([i]))

    def _lab(self):
        """The container's one lab run at a time (waiting for it no longer than the request has)."""
        from core import deadline

        return deadline.held(self._probe_lock)

    @staticmethod
    @contextmanager
    def _watching(loader, monitor, should_stop):
        """Hold an open-source model while a monitor reads its generation (nothing without a monitor)."""
        if monitor is None:
            yield
            return
        with loader.turn(should_stop), monitor.watch_open_source(loader):
            yield

    @staticmethod
    def _text_ids(token_list: list[int], finish_reason: Optional[str]) -> list[int]:
        """An Ozera sequence's token IDs to show as text: without the EOS that ended it."""
        from core.transformer.sampling import FINISH_EOS

        return token_list[:-1] if finish_reason == FINISH_EOS else token_list

    @_method
    def generate_stream(
        self,
        model_id: str,
        prompt: str,
        max_tokens: int = 200,
        temperature: float = 0.8,
        top_k: Optional[int] = 40,
        top_p: Optional[float] = None,
        owner_id: Optional[int] = None,
        version: Optional[str] = None,
        report_usage: bool = False,
        stop_at_eos: bool = False,
        stop_key: Optional[str] = None,
        probe: Optional[dict] = None,
        outcome_key: Optional[str] = None,
    ) -> Iterator[str | dict]:
        """
        Stream text generation token by token.

        Yields text chunks. With report_usage, the last item is instead a dict of the
        request's real token counts ({"prompt_tokens", "generated_tokens"}) and why it
        ended ("finish_reason"), which the backend bills by.

        With stop_at_eos, generation ends at the model's end-of-sequence token (which isn't
        streamed); otherwise it generates max_tokens, streaming any EOS it runs past. Either way
        it ends when the request's time is up, and with a stop_key once the backend puts that key
        in the stop signals.
        With a probe ({"layer", "weights", "bias"}), the probe's score of each token is
        streamed too, as {"event": "probe", ...} items (see core.probes.monitor).
        With an outcome_key (the run the backend keeps the generation as), its text, token
        counts and why it ended are recorded under that key when it ends, so a backend that
        died meanwhile can still be settled for it and keep it.
        """
        for item in self._generate_stream(
            model_id, prompt, max_tokens, temperature, top_k, top_p, owner_id, version, outcome_key is not None or report_usage,
            stop_at_eos, stop_key, probe,
        ):
            if isinstance(item, dict) and "event" not in item:
                # The generation's usage: the last item
                if outcome_key is not None:
                    self._record_text(outcome_key, prompt, item)
                if report_usage:
                    yield {key: item[key] for key in ("prompt_tokens", "generated_tokens", "finish_reason")}
            else:
                yield item

    @staticmethod
    def _record_text(outcome_key: str, prompt: str, usage: dict) -> None:
        """Record a text-only generation's outcome under its run's ID (the sweeper's, if the backend died)."""
        try:
            run_outcomes.put(outcome_key, {
                "kind": "text", "prompt": prompt, "text": usage.get("text") or "",
                "prompt_tokens": usage["prompt_tokens"], "generated_tokens": usage["generated_tokens"],
                "finish_reason": usage.get("finish_reason"), "probe": usage.get("probe"),
            })
        except Exception as e:
            # The backend that is listening settles from the stream itself
            print(f"Couldn't record the outcome of run {outcome_key}: {e}")

    def _generate_stream(
        self, model_id, prompt, max_tokens, temperature, top_k, top_p, owner_id, version, report_usage,
        stop_at_eos, stop_key, probe,
    ) -> Iterator[str | dict]:
        """
        generate_stream's items; with report_usage the last one is the generation's usage, with
        the text that was streamed ("text") and a monitoring probe's trace ("probe").
        """
        should_stop = _StopWatcher(stop_key, TEXT_MARGIN_SECONDS)
        pieces: list[str] = []
        try:
            monitor = self._probe_monitor(model_id, probe)
            # Handle open-source models with HuggingFace streamer
            if self._is_open_source_model(model_id):
                loader = self._get_open_source_loader(model_id)

                def run(streamer):
                    with self._watching(loader, monitor, should_stop):
                        return loader.generate(
                            prompt=prompt,
                            max_new_tokens=max_tokens,
                            temperature=temperature,
                            top_k=top_k,
                            top_p=top_p,
                            do_sample=temperature > 0,
                            stop_at_eos=stop_at_eos,
                            should_stop=should_stop,
                            streamer=streamer,
                        )

                for item in _stream_open_source(run, loader.tokenizer, skip_special_tokens=stop_at_eos):
                    if monitor is not None:
                        yield from monitor.take_events()
                    if isinstance(item, str):
                        pieces.append(item)
                        yield item
                    elif "event" not in item:
                        _check_turn(item["finish_reason"], item["generated_tokens"], max_tokens)
                        if not report_usage:
                            continue
                        yield {
                            "prompt_tokens": item["prompt_tokens"],
                            "generated_tokens": item["generated_tokens"],
                            "finish_reason": item["finish_reason"],
                            "text": "".join(pieces),
                            "probe": monitor.trace() if monitor is not None else None,
                        }
                return

            # Handle Ozera models
            from core.transformer.sampling import TextDeltas

            _, prompt_ids, stream = self._ozera_tokens(
                model_id, prompt, max_tokens, temperature, top_k, top_p, owner_id, version,
                stop_at_eos, should_stop, monitor=monitor,
            )
            deltas = TextDeltas(self._tokenizer)
            for token in stream:
                if monitor is not None:
                    yield from monitor.take_events()
                if stream.eos_token_id is not None and token == stream.eos_token_id:
                    continue  # The EOS that ends the generation isn't part of its text
                new_text = deltas.push(token)
                if new_text:
                    pieces.append(new_text)
                    yield new_text
            if monitor is not None:
                yield from monitor.take_events()

            generated_tokens = stream.input_ids.size(1) - len(prompt_ids)
            _check_turn(stream.finish_reason, generated_tokens, max_tokens)
            if report_usage:
                yield {
                    "prompt_tokens": len(prompt_ids),
                    "generated_tokens": generated_tokens,
                    "finish_reason": stream.finish_reason,
                    "text": "".join(pieces),
                    "probe": monitor.trace() if monitor is not None else None,
                }
        finally:
            should_stop.close()

    @_method
    def generate_with_activations(
        self,
        model_id: str,
        prompt: str,
        max_tokens: int = 200,
        temperature: float = 0.8,
        top_k: Optional[int] = 40,
        top_p: Optional[float] = None,
        owner_id: Optional[int] = None,
        version: Optional[str] = None,
        stop_at_eos: bool = False,
        fit_to_limit: bool = False,
        capture: Optional[dict] = None,
    ) -> dict:
        """
        Generate text and return activations for visualization (Ozera or open-source).

        With capture (core.runs.capture), the activations are packed for the store and written
        to it, and the result carries "capture" in place of "activations".
        """
        for item in self._generate_with_activations(
            model_id, prompt, max_tokens, temperature, top_k, top_p, owner_id, version,
            stop_at_eos, fit_to_limit, stop_key=None, capture=capture,
        ):
            if isinstance(item, dict) and "event" not in item:
                return item
        raise RuntimeError("Generation ended without a result")

    @_method
    def generate_with_activations_stream(
        self,
        model_id: str,
        prompt: str,
        max_tokens: int = 200,
        temperature: float = 0.8,
        top_k: Optional[int] = 40,
        top_p: Optional[float] = None,
        owner_id: Optional[int] = None,
        version: Optional[str] = None,
        stop_at_eos: bool = False,
        fit_to_limit: bool = False,
        stop_key: Optional[str] = None,
        probe: Optional[dict] = None,
        capture: Optional[dict] = None,
    ) -> Iterator[str | dict]:
        """
        Generate text with activation capture, streaming the text as it's generated.

        Yields text chunks, then {"event": "generated"} when generation is done and the
        capture starts, then the result (as generate_with_activations returns it).
        A generation stopped (via stop_key) is captured as far as it got; one stopped before
        generating anything has no "activations". With a probe, its score of each token is
        streamed too, as for generate_stream (the capture pass scores the last token).
        """
        yield from self._generate_with_activations(
            model_id, prompt, max_tokens, temperature, top_k, top_p, owner_id, version,
            stop_at_eos, fit_to_limit, stop_key, probe, capture,
        )

    def _generate_with_activations(
        self,
        model_id: str,
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_k: Optional[int],
        top_p: Optional[float],
        owner_id: Optional[int],
        version: Optional[str],
        stop_at_eos: bool,
        fit_to_limit: bool,
        stop_key: Optional[str],
        probe: Optional[dict] = None,
        capture: Optional[dict] = None,
    ) -> Iterator[str | dict]:
        """
        Generate with activation capture: yields text chunks, {"event": "generated"}, then
        the result dict (with a probe, its {"event": "probe"} items in between).

        With stop_at_eos, generation ends at the model's end-of-sequence token; otherwise it
        generates max_tokens, or as many as it has time for. With fit_to_limit, max_tokens is lowered to what can
        be visualized (the context window for Ozera models, the capture limit for open-source
        ones) instead of the request being refused.

        With capture ({"format", "run", "sink", ...}, see core.runs.capture) the capture is
        packed for the store: attention at half precision, the generation flow's slice, the
        top-k logits and the readouts, without the hidden states nothing reads. Its parts are
        written to the sink, what happened is recorded under the run ID, and the result
        carries "capture" in place of "activations". Without it the result is the inline
        payload it always was, so a backend from before stored captures keeps working.
        """
        from core.runs import capture as run_capture

        packing = run_capture.wanted(capture)
        settings = {
            "temperature": temperature, "top_k": top_k, "top_p": top_p,
            "max_tokens": max_tokens, "stop_at_eos": stop_at_eos,
        }
        should_stop = _StopWatcher(stop_key, CAPTURED_TEXT_MARGIN_SECONDS)
        try:
            monitor = self._probe_monitor(model_id, probe)
            # Handle open-source models
            if self._is_open_source_model(model_id):
                loader = self._get_open_source_loader(model_id)

                def run(streamer):
                    with self._watching(loader, monitor, should_stop):
                        return loader.generate_with_activations(
                            prompt=prompt,
                            max_new_tokens=max_tokens,
                            temperature=temperature,
                            top_k=top_k,
                            top_p=top_p,
                            do_sample=temperature > 0,
                            stop_at_eos=stop_at_eos,
                            should_stop=should_stop,
                            streamer=streamer,
                            fit_to_capture_limit=fit_to_limit,
                            pack=packing,
                        )

                for item in _stream_open_source(run, loader.tokenizer, skip_special_tokens=stop_at_eos):
                    if monitor is not None:
                        yield from monitor.take_events()
                    if isinstance(item, dict) and "event" not in item:
                        _check_turn(item["finish_reason"], item["generated_tokens"], min(max_tokens, loader._capture_token_limit() - item["prompt_tokens"]))
                        item["model"] = model_id
                        item["top_k"] = top_k
                        item["top_p"] = top_p
                        item["temperature"] = temperature
                        if packing:
                            self._deliver_capture(item, capture, settings, monitor)
                    yield item
                return

            # Handle Ozera models
            import torch
            from core.transformer.sampling import FINISH_STOP, TextDeltas

            model, prompt_ids, stream = self._ozera_tokens(
                model_id, prompt, max_tokens, temperature, top_k, top_p, owner_id, version,
                stop_at_eos, should_stop, for_capture=True, fit_to_context=fit_to_limit,
                monitor=monitor,
            )
            deltas = TextDeltas(self._tokenizer)
            for token in stream:
                if monitor is not None:
                    yield from monitor.take_events()
                if stream.eos_token_id is not None and token == stream.eos_token_id:
                    continue  # The EOS that ends the generation isn't part of its text
                new_text = deltas.push(token)
                if new_text:
                    yield new_text
            yield {"event": "generated"}

            input_ids = stream.input_ids
            token_list = input_ids[0].cpu().tolist()
            _check_turn(stream.finish_reason, len(token_list) - len(prompt_ids), stream.max_new_tokens)
            result = {
                "text": self._tokenizer.decode(self._text_ids(token_list, stream.finish_reason)),
                "prompt": prompt,
                "model": model_id,
                "prompt_tokens": len(prompt_ids),
                "generated_tokens": len(token_list) - len(prompt_ids),
                "total_tokens": len(token_list),
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "finish_reason": stream.finish_reason,
            }
            if stream.finish_reason == FINISH_STOP and len(token_list) == len(prompt_ids):
                # Stopped before generating anything: nothing to capture
                if packing:
                    self._deliver_capture(result, capture, settings, monitor)
                yield result
                return

            # Final forward pass with activations, over the whole sequence (it also gives the
            # monitor the last token)
            capture_model = model if monitor is None else monitor.ozera_model(model, lambda: input_ids.size(1))
            with torch.no_grad():
                _, _, activations = capture_model.forward(
                    input_ids, return_attention=True, capture_activations=True
                )
            if monitor is not None:
                yield from monitor.take_events()

            if packing:
                result["tokens"] = token_list
                result["decoded_tokens"] = [self._tokenizer.decode([t]) for t in token_list]
                result["capture"] = run_capture.pack_ozera(model, self._tokenizer, activations, token_list, result)
                del activations
                self._deliver_capture(result, capture, settings, monitor)
                yield result
                return

            # Extract logits for top-K computation before serializing other activations
            logits_tensor = activations.pop("logits", None)
            serialized_activations = self._serialize_value(activations)

            # Add compact top-K logits instead of full tensor
            if logits_tensor is not None:
                serialized_activations["top_k_logits"] = self._logits_to_topk_data(
                    logits_tensor, token_list, k=20
                )
                # The logit lens and logit attribution, from the same pass
                from core.lens import ozera_readouts

                serialized_activations.update(
                    ozera_readouts(model, self._tokenizer, activations, logits_tensor, token_list)
                )

            result["tokens"] = token_list
            result["decoded_tokens"] = [self._tokenizer.decode([t]) for t in token_list]
            result["activations"] = serialized_activations
            yield result
        finally:
            should_stop.close()

    @staticmethod
    def _deliver_capture(result: dict, capture: dict, settings: dict, monitor) -> None:
        """
        Finish a generation that was asked for a stored capture: seal the packed capture in
        the result (none if it was stopped before generating anything), hand its parts to
        their sink, and record the outcome under the run ID before the result goes back.
        """
        from core.runs import capture as run_capture

        packed = result.pop("capture", None)
        delivered = None
        if packed is not None:
            parts = run_capture.seal(
                packed, model=result.get("model"), metadata=settings,
                probe=monitor.trace() if monitor is not None else None,
            )
            delivered = run_capture.deliver(parts, capture)
            result["capture"] = delivered
        run_id = capture.get("run")
        if run_id:
            try:
                run_outcomes.put(run_id, run_capture.outcome(result, delivered))
            except Exception as e:
                # The backend that is listening settles from the result itself
                print(f"Couldn't record the outcome of run {run_id}: {e}")

    def _serialize_value(self, value):
        """Recursively encode tensors in a value for transport (see core.tensor_codec)."""
        import torch
        from core.tensor_codec import encode_tensor

        if isinstance(value, torch.Tensor):
            return encode_tensor(value)
        elif isinstance(value, dict):
            return {k: self._serialize_value(v) for k, v in value.items()}
        elif isinstance(value, list):
            return [self._serialize_value(v) for v in value]
        else:
            # Primitive type (int, float, str, bool, None)
            return value

    def _logits_to_topk_data(self, logits_tensor, token_list: list, k: int = 20) -> dict:
        """
        Convert full logits tensor to compact top-K format with decoded tokens.

        Args:
            logits_tensor: Logits tensor of shape [1, seq_len, vocab_size]
            token_list: Token IDs for decoding
            k: Number of top predictions per position

        Returns:
            Dict with indices, values, probabilities, and decoded tokens
        """
        logits = logits_tensor[0] if logits_tensor.dim() == 3 else logits_tensor  # [seq_len, vocab_size]
        seq_len, vocab_size = logits.shape
        actual_k = min(k, vocab_size)

        # Ties in token ID order, as the logit lens's rows are
        from core.lens import top_k_table

        top_indices, top_values, top_probs = top_k_table(logits, actual_k)

        top_indices_list = top_indices.cpu().tolist()
        top_values_list = top_values.cpu().tolist()
        top_probs_list = top_probs.cpu().tolist()

        # Decode all unique token IDs
        unique_ids = set()
        for pos_indices in top_indices_list:
            unique_ids.update(pos_indices)

        id_to_token = {}
        for token_id in unique_ids:
            id_to_token[token_id] = self._tokenizer.decode([token_id])

        decoded_tokens = [
            [id_to_token[tid] for tid in pos_indices]
            for pos_indices in top_indices_list
        ]

        return {
            "indices": top_indices_list,
            "values": top_values_list,
            "probabilities": top_probs_list,
            "decoded_tokens": decoded_tokens,
            "k": actual_k,
            "seq_len": seq_len,
        }

    @_method
    def list_models(self) -> list:
        """
        List the shared models this worker serves (base and open-source).

        Custom models aren't listed: they belong to individual users, and the backend lists
        each user's own from the database.
        """
        available = []

        # Add open-source models
        from core.open_source import OPEN_SOURCE_MODELS
        for model_id, config in OPEN_SOURCE_MODELS.items():
            # Only include models that match this worker's GPU tier
            if config.gpu_tier == self.gpu_tier:
                # Check if model is cached
                cache_path = f"/hf_cache/{config.hf_id.replace('/', '--')}"
                is_cached = os.path.exists(cache_path)
                available.append({
                    "id": model_id,
                    "type": "open_source",
                    "family": config.family.value,
                    "display_name": config.display_name,
                    "parameters": config.parameters,
                    "cached": is_cached,
                })

        # Check base models
        for model_id, path in BASE_MODEL_PATHS.items():
            if os.path.exists(path):
                available.append({"id": model_id, "type": "base"})

        return available

    @_method
    def run_patching_experiment(
        self,
        model_id: str,
        source_prompt: Optional[str],
        target_prompt: str,
        patches: list[dict],
        max_tokens: int = 50,
        temperature: float = 0.0,
        owner_id: Optional[int] = None,
        version: Optional[str] = None,
    ) -> dict:
        """
        Run a patching experiment (capture source activations, run baseline, run patched).

        Args:
            model_id: Model ID (Ozera or open-source)
            source_prompt: Prompt to capture source activations from (optional for ablation)
            target_prompt: Prompt to run generation on
            patches: List of patch configurations (layer, patch_type, positions, intervention_type, etc.)
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0 = deterministic)

        Returns:
            Dict with baseline and patched outputs
        """
        from core import deadline
        from core.patching import get_patching_engine, PatchConfig

        engine = get_patching_engine()

        # Convert patch dicts to PatchConfig objects (including intervention_type)
        patch_configs = [
            PatchConfig(
                layer=p['layer'],
                patch_type=p['patch_type'],
                positions=p.get('positions'),
                heads=p.get('heads'),
                neurons=p.get('neurons'),
                blend_factor=p.get('blend_factor', 1.0),
                intervention_type=p.get('intervention_type', 'patch'),
            )
            for p in patches
        ]

        # Check if any patches require source activations (patch intervention type)
        requires_source = any(p.get('intervention_type', 'patch') == 'patch' for p in patches)

        # The engine keeps captures (GPU tensors) until they're deleted, so each one is
        # dropped once this request is done with it
        captured = None
        try:
            if self._is_open_source_model(model_id):
                loader = self._get_open_source_loader(model_id)

                # Hold the model for the whole experiment: capture reads the loader's hook
                # state, and patch hooks must not fire in other requests' generations
                with deadline.held(loader.lock):
                    # Only capture source activations if needed
                    if source_prompt and requires_source:
                        captured = engine.capture_source_activations(
                            prompt=source_prompt,
                            model_loader=loader,
                            model_type="open_source",
                            model_id=model_id,
                        )

                    # Run patched generation
                    result = engine.run_patched_generation(
                        target_prompt=target_prompt,
                        source_activation_id=captured.id if captured else None,
                        patches=patch_configs,
                        model_loader=loader,
                        model_type="open_source",
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                    )
            else:
                # Ozera model
                model, config = self._get_model(model_id, owner_id, version)

                # Only capture source activations if needed
                if source_prompt and requires_source:
                    captured = engine.capture_source_activations(
                        prompt=source_prompt,
                        model_loader=model,
                        model_type="ozera",
                        model_id=model_id,
                        tokenizer=self._tokenizer,
                    )

                # Run patched generation
                result = engine.run_patched_generation(
                    target_prompt=target_prompt,
                    source_activation_id=captured.id if captured else None,
                    patches=patch_configs,
                    model_loader=model,
                    model_type="ozera",
                    tokenizer=self._tokenizer,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                )
        finally:
            if captured is not None:
                engine.delete_captured_activations(captured.id)

        # Convert to serializable format
        return {
            "baseline_output": result.baseline_output,
            "patched_output": result.patched_output,
            "baseline_tokens": result.baseline_tokens,
            "patched_tokens": result.patched_tokens,
            "baseline_decoded": result.baseline_decoded,
            "patched_decoded": result.patched_decoded,
            "source_activation_id": result.source_activation_id if result.source_activation_id else "",
            "patches_applied": [p.to_dict() for p in result.patches_applied],
            "effect_summary": result.effect_summary,
        }

    def _probe_target(self, model_id: str, owner_id: Optional[int], version: Optional[str]):
        """The model to probe, wrapped for core.probes."""
        from core.probes.runner import OpenSourceTarget, OzeraTarget

        if self._is_open_source_model(model_id):
            return OpenSourceTarget(self._get_open_source_loader(model_id))
        model, config = self._get_model(model_id, owner_id, version)
        return OzeraTarget(model, config, self._tokenizer)

    @_method
    def train_probes(
        self,
        model_id: str,
        texts: list[str],
        labels: list[int],
        n_train: int,
        n_test: int,
        train_groups: list[int],
        chat_template: bool = False,
        read_span: str = "text",
        seed: int = 0,
        owner_id: Optional[int] = None,
        version: Optional[str] = None,
    ) -> dict:
        """
        Fit probes at every position of a model's residual stream, with baselines.

        Only the residual stream is hooked, each layer's hidden states are pooled on the GPU as
        they're produced, and probes are fit here: only metrics, scores and probe weights are
        returned, never activations.

        Args:
            texts, labels: All examples, ordered train, then test, then any out-of-distribution set
            n_train, n_test: How many are train and test (the rest are out-of-distribution)
            train_groups: Each training example's group (see core.probes.split)
            chat_template: Read the texts as user messages in an instruct model's chat template
            read_span: "text" (the text's own tokens) or "prompt" (on to the end of the template)
            seed: Seed for the validation split, control task and PCA

        Returns:
            core.probes.sweep.run_sweep's result with tensors encoded for transport, plus
            "num_layers", "hidden_dim" and "total_tokens"

        Raises:
            ProbeInputError: an example is too long, or the run too large for this worker
        """
        from core.probes.budget import check_run_size, estimate_run_seconds
        from core.probes.runner import collect_features, encode_texts
        from core.probes.sweep import run_sweep

        target = self._probe_target(model_id, owner_id, version)
        with self._lab():
            with target.lock():
                encoded = encode_texts(target, texts, chat_template, read_span)
                total_tokens = sum(len(e.ids) for e in encoded)
                check_run_size(self.gpu_tier, model_id, estimate_run_seconds(
                    self.gpu_tier, target.parameters, len(target.layers), target.hidden_dim,
                    len(texts), total_tokens,
                ))
                features = collect_features(target, encoded)
            # Fitting doesn't use the model, so other requests can run it meanwhile
            try:
                result = self._serialize_value(run_sweep(features, labels, n_train, n_test, train_groups, seed))
            finally:
                del features

        result["num_layers"] = len(target.layers)
        result["hidden_dim"] = target.hidden_dim
        result["total_tokens"] = total_tokens
        return result

    @_method
    def score_probe(
        self,
        model_id: str,
        texts: list[str],
        layer: int,
        weights: list[float],
        bias: float,
        pooling: str,
        chat_template: bool = False,
        read_span: str = "text",
        owner_id: Optional[int] = None,
        version: Optional[str] = None,
    ) -> list[dict]:
        """
        Score texts with a probe at every token (see core.probes.runner.score_texts).

        Args:
            layer: The decoder layer whose output the probe reads
            weights, bias: The probe, on raw activations
            pooling, chat_template, read_span: How the probe was trained
        """
        from core.probes.runner import encode_texts, score_texts

        target = self._probe_target(model_id, owner_id, version)
        with target.lock():
            encoded = encode_texts(target, texts, chat_template, read_span)
            return score_texts(target, encoded, layer, weights, bias, pooling)

    @_method
    def steer_probe(
        self,
        model_id: str,
        prompt: str,
        layer: int,
        weights: list[float],
        bias: float,
        pooling: str,
        vector: list[float],
        alphas: list[float],
        ablate: bool = False,
        generated_only: bool = False,
        max_tokens: int = 40,
        temperature: float = 0.0,
        seed: int = 0,
        chat_template: bool = False,
        read_span: str = "text",
        owner_id: Optional[int] = None,
        version: Optional[str] = None,
        controls: int = 0,
    ) -> dict:
        """
        Generate with a probe's direction added at its layer, at each α, next to an unsteered
        baseline (and optionally the direction ablated everywhere, and random control
        directions at the same α); see core.probes.steering.run_steering.

        Args:
            layer, weights, bias, pooling, chat_template, read_span: The probe (it scores
                every generation)
            vector: The steering vector for α = 1
        """
        from core.probes.steering import ScoringProbe, run_steering

        target = self._probe_target(model_id, owner_id, version)
        probe = ScoringProbe(layer, weights, bias, pooling, chat_template, read_span)
        with target.lock():
            return run_steering(
                target, prompt, probe, vector, alphas, ablate=ablate, generated_only=generated_only,
                max_tokens=max_tokens, temperature=temperature, seed=seed, controls=controls,
            )

    @_method
    def ablate_probe(
        self,
        model_id: str,
        texts: list[str],
        labels: list[int],
        n_train: int,
        n_test: int,
        train_groups: list[int],
        layer: int,
        direction: list[float],
        pooling: str,
        method: str,
        chat_template: bool = False,
        read_span: str = "text",
        seed: int = 0,
        owner_id: Optional[int] = None,
        version: Optional[str] = None,
    ) -> dict:
        """
        Project a probe's direction (and, separately, control directions) out of the residual
        stream everywhere, and measure what changes over a dataset: the model's next-token
        predictions, and how well probes at every layer read the concept (see
        core.probes.ablation).

        Args:
            texts, labels: Examples ordered train, then test
            layer: The probe's decoder layer; direction: its weights (any length)
            pooling, method: How the probes are fit (as the probe being tested was)

        Returns:
            core.probes.ablation.evaluate_ablation's result, plus "behaviour" (see
            run_ablation_passes), "compared_tokens", "num_layers", "hidden_dim" and
            "total_tokens"

        Raises:
            ProbeInputError: an example is too long, or the run too large for this worker
        """
        from core.probes.ablation import evaluate_ablation, run_ablation_passes
        from core.probes.budget import ProbeInputError, check_run_size, estimate_ablation_seconds
        from core.probes.directions import unit_vector
        from core.probes.runner import encode_texts

        target = self._probe_target(model_id, owner_id, version)
        if not 0 <= layer < len(target.layers):
            raise ProbeInputError(f"Layer {layer} is out of range for this model ({len(target.layers)} layers)")
        if len(direction) != target.hidden_dim:
            raise ProbeInputError(f"The direction has {len(direction)} values; this model's activations have {target.hidden_dim}")
        unit = unit_vector(direction, device=target.device)

        with self._lab():
            with target.lock():
                encoded = encode_texts(target, texts, chat_template, read_span)
                total_tokens = sum(len(e.ids) for e in encoded)
                check_run_size(self.gpu_tier, model_id, estimate_ablation_seconds(
                    self.gpu_tier, target.parameters, len(target.layers), target.hidden_dim,
                    len(texts), total_tokens, method,
                ))
                features, behaviour, compared = run_ablation_passes(
                    target, encoded, n_train, layer, pooling, unit, seed,
                )
            # Fitting doesn't use the model, so other requests can run it meanwhile
            try:
                result = evaluate_ablation(features, labels, n_train, n_test, train_groups, method, seed)
            finally:
                del features

        result.update(
            behaviour=behaviour,
            compared_tokens=compared,
            num_layers=len(target.layers),
            hidden_dim=target.hidden_dim,
            total_tokens=total_tokens,
        )
        return result


    @_method
    def generalize_probes(
        self,
        model_id: str,
        texts: list[str],
        labels: list[int],
        datasets: list[dict],
        pooling: str,
        transfer_model_id: Optional[str] = None,
        chat_template: bool = False,
        read_span: str = "text",
        seed: int = 0,
        owner_id: Optional[int] = None,
        version: Optional[str] = None,
    ) -> dict:
        """
        Train probes on each dataset and test them on every dataset (and, with a transfer
        model, on both models); see core.probes.transfer.run_matrix.

        Args:
            texts, labels: Every dataset's examples, dataset by dataset, each one's training
                split then its test split
            datasets: Per dataset, {"name", "n_train", "n_test", "train_groups"}
            pooling: The one pooling probes are fit with
            transfer_model_id: An open-source model with the same shapes (the base or instruct
                sibling) whose activations the probes are also trained and tested on
            chat_template: Instruct models read texts in their chat template (base models
                always read them as plain text)

        Returns:
            run_matrix's result, plus "num_layers", "hidden_dim" and "total_tokens" (over
            every model's passes)

        Raises:
            ProbeInputError: an example is too long, or the run too large for this worker
        """
        from core.probes.budget import ProbeInputError, check_run_size, estimate_matrix_seconds
        from core.probes.runner import collect_features, encode_texts
        from core.probes.transfer import MatrixDataset, run_matrix

        targets = [self._probe_target(model_id, owner_id, version)]
        if transfer_model_id is not None:
            if not self._is_open_source_model(transfer_model_id):
                raise ProbeInputError(f"Unknown transfer model: {transfer_model_id}")
            targets.append(self._probe_target(transfer_model_id, None, None))
            if (len(targets[1].layers), targets[1].hidden_dim) != (len(targets[0].layers), targets[0].hidden_dim):
                raise ProbeInputError(f"{transfer_model_id} doesn't have {model_id}'s shape")

        matrix_datasets = []
        start = 0
        for dataset in datasets:
            matrix_datasets.append(MatrixDataset(
                dataset["name"], start, dataset["n_train"], dataset["n_test"], dataset["train_groups"],
            ))
            start += dataset["n_train"] + dataset["n_test"]
        if start != len(texts) or len(labels) != len(texts):
            raise ProbeInputError("The datasets don't cover the examples")

        with self._lab():
            features = []
            total_tokens = 0
            try:
                for i, target in enumerate(targets):
                    instruct = target.model_type == "open_source" and target.loader.config.is_instruct
                    with target.lock():
                        encoded = encode_texts(target, texts, chat_template and instruct, read_span if instruct else "text")
                        tokens = sum(len(e.ids) for e in encoded)
                        if i == 0:
                            # The models share a tokenizer, so each reads about as many tokens
                            check_run_size(self.gpu_tier, model_id, estimate_matrix_seconds(
                                self.gpu_tier, target.parameters, len(target.layers), target.hidden_dim,
                                [d.n_train for d in matrix_datasets], len(targets), len(texts), tokens * len(targets),
                            ))
                        total_tokens += tokens
                        features.append(collect_features(target, encoded, poolings=(pooling,))[pooling])
                # Fitting doesn't use the models, so other requests can run them meanwhile
                result = run_matrix(features, labels, matrix_datasets, seed)
            finally:
                del features

        result["num_layers"] = len(targets[0].layers)
        result["hidden_dim"] = targets[0].hidden_dim
        result["total_tokens"] = total_tokens
        return result

    def _load_probe_sae(self, ref: dict, hidden_dim: int, device):
        """
        An SAE from the SAE volume for a probe run (caller holds _probe_lock).

        Keeps the last one loaded: SAEs reach gigabytes, and a researcher usually runs one
        several times in a row.
        """
        from core.probes.budget import ProbeInputError
        from core.probes.sae import load_sae, sae_directory

        directory = sae_directory(ref)
        cached = self._probe_sae
        if cached is not None and cached[0] == directory:
            return cached[1], cached[2]
        self._probe_sae = cached = None

        if not os.path.exists(os.path.join(directory, "config.json")):
            # Loaded by the SAE service since this container started
            saes_volume.reload()
            if not os.path.exists(os.path.join(directory, "config.json")):
                raise ProbeInputError("This SAE isn't on the SAE volume; load it again from the SAE page")

        model, metadata = self._with_room(lambda: load_sae(directory, hidden_dim, device))
        self._probe_sae = (directory, model, metadata)
        return model, metadata

    @_method
    def sae_probe(
        self,
        model_id: str,
        texts: list[str],
        labels: list[int],
        n_train: int,
        n_test: int,
        train_groups: list[int],
        layer: int,
        direction: list[float],
        pooling: str,
        sae: dict,
        chat_template: bool = False,
        read_span: str = "text",
        seed: int = 0,
        owner_id: Optional[int] = None,
        version: Optional[str] = None,
    ) -> dict:
        """
        Compare a probe with an SAE at its layer: the SAE features nearest its direction, and
        sparse probes on a few SAE features against a dense probe (see core.probes.sae).

        Args:
            texts, labels: Examples ordered train, then test, then any out-of-distribution set
            layer: The probe's decoder layer (the SAE reads its output); direction: its weights
            pooling, chat_template, read_span: How the probe reads texts
            sae: Which SAE (see core.probes.sae.sae_directory)

        Returns:
            core.probes.sae.sae_analysis's result, plus "num_layers", "hidden_dim" and "total_tokens"

        Raises:
            ProbeInputError: the SAE doesn't fit, an example is too long, or the run is too large
        """
        import torch

        from core.probes.budget import ProbeInputError, check_run_size, estimate_sae_seconds
        from core.probes.runner import encode_texts
        from core.probes.sae import read_sae_features, sae_analysis

        target = self._probe_target(model_id, owner_id, version)
        if not 0 <= layer < len(target.layers):
            raise ProbeInputError(f"Layer {layer} is out of range for this model ({len(target.layers)} layers)")
        if len(direction) != target.hidden_dim:
            raise ProbeInputError(f"The direction has {len(direction)} values; this model's activations have {target.hidden_dim}")

        with self._lab():
            sae_model, _ = self._load_probe_sae(sae, target.hidden_dim, target.device)
            with target.lock():
                encoded = encode_texts(target, texts, chat_template, read_span)
                total_tokens = sum(len(e.ids) for e in encoded)
                check_run_size(self.gpu_tier, model_id, estimate_sae_seconds(
                    self.gpu_tier, target.parameters, target.hidden_dim, len(texts), total_tokens, sae_model.d_hidden,
                ))
                readout = read_sae_features(target, encoded, layer, pooling, sae_model)
            # Fitting doesn't use the model, so other requests can run it meanwhile
            try:
                result = sae_analysis(
                    readout, sae_model, torch.tensor(direction), labels, n_train, n_test, train_groups, seed,
                )
            finally:
                del readout

        result["num_layers"] = len(target.layers)
        result["hidden_dim"] = target.hidden_dim
        result["total_tokens"] = total_tokens
        return result

    @_method
    def concept_geometry(
        self,
        model_id: str,
        concept: dict,
        read: str = "value_last",
        chat_template: bool = False,
        seed: int = 0,
        owner_id: Optional[int] = None,
        version: Optional[str] = None,
    ) -> dict:
        """
        The shape a concept's values take at every position of a model's residual stream,
        with shape tests against their baselines (see core.geometry).

        One forward pass over every example (each template with each value) reads the
        residual stream at the chosen read position; only projections and metrics come
        back, never activations.

        Args:
            concept: The concept (see core.geometry.concepts.validate_concept)
            read: "value_last", "value_mean" or "template_last"
            chat_template: Read the examples as user messages in an instruct model's chat template
            seed: Seed for the shape tests' folds and shuffles

        Returns:
            core.geometry.shapes.analyze's result with tensors encoded for transport, plus
            "value_tokens", "num_layers", "hidden_dim" and "total_tokens"

        Raises:
            GeometryInputError: the concept or its templates can't be used, or the run is too
                large for this worker
        """
        from core.geometry.budget import check_run_size, estimate_run_seconds
        from core.geometry.concepts import validate_concept
        from core.geometry.encoding import encode_concept
        from core.geometry.shapes import analyze
        from core.probes.runner import collect_features

        concept = validate_concept(concept)
        target = self._probe_target(model_id, owner_id, version)
        with self._lab():
            with target.lock():
                encoded, value_tokens = encode_concept(
                    target, concept["values"], concept["templates"], read, chat_template,
                )
                total_tokens = sum(len(e.ids) for e in encoded)
                check_run_size(self.gpu_tier, model_id, estimate_run_seconds(
                    self.gpu_tier, target.parameters, len(target.layers), target.hidden_dim,
                    len(encoded), len(concept["values"]), total_tokens,
                ))
                features = collect_features(target, encoded, poolings=("mean",))["mean"]
            # The analysis doesn't use the model, so other requests can run it meanwhile
            try:
                result = self._serialize_value(analyze(features, concept, seed))
            finally:
                del features

        result.update(
            value_tokens=value_tokens,
            num_layers=len(target.layers),
            hidden_dim=target.hidden_dim,
            total_tokens=total_tokens,
        )
        return result

    @_method
    def steer_manifold(
        self,
        model_id: str,
        concept: dict,
        position: int,
        dims: int,
        source: int,
        target_value: int,
        eval_template: str,
        steps: int = 16,
        read: str = "value_last",
        chat_template: bool = False,
        owner_id: Optional[int] = None,
        version: Optional[str] = None,
    ) -> dict:
        """
        Walk an eval prompt from a source value to a target value at one layer, along the
        concept's manifold and along a straight line, reading the next-token distribution at
        every step (see core.geometry.steering).

        One pass over the concept's examples up to the layer recomputes its class means; the
        eval prompt then runs with each value unedited and with each method at each step.
        Forward passes only; distributions are summarized here.

        Args:
            concept: The concept (see core.geometry.concepts.validate_concept)
            position: Residual stream position the class means are read and edits made at
            dims: Subspace size (the class means' top components)
            source, target_value: Value indices the walk starts and ends at
            eval_template: A template ending where the model would say a value
            steps: Steps of the walk (steps + 1 points per method)
            read, chat_template: How the run being steered read its examples

        Returns:
            core.geometry.steering.run_steering's result, plus "num_layers", "hidden_dim",
            "concept_tokens", "eval_tokens" and "total_tokens"

        Raises:
            GeometryInputError: the run can't be done as asked, or is too large for this worker
        """
        from core.geometry.budget import check_run_size, estimate_steer_seconds
        from core.geometry.concepts import validate_concept
        from core.geometry.steering import plan_steering, run_steering

        concept = validate_concept(concept)
        target = self._probe_target(model_id, owner_id, version)
        with target.lock():
            plan = plan_steering(
                target, concept, read, chat_template, position, dims, source, target_value, steps, eval_template,
            )
            check_run_size(self.gpu_tier, model_id, estimate_steer_seconds(
                self.gpu_tier, target.parameters, target.hidden_dim, len(plan.examples), plan.concept_tokens,
                plan.eval_passes, plan.eval_tokens, len(concept["values"]),
            ))
            result = run_steering(target, plan)

        result.update(
            num_layers=len(target.layers),
            hidden_dim=target.hidden_dim,
            concept_tokens=plan.concept_tokens,
            eval_tokens=plan.eval_tokens,
            total_tokens=plan.concept_tokens + plan.eval_tokens,
        )
        return result

    @_method
    def sae_geometry(
        self,
        model_id: str,
        concept: dict,
        layer: int,
        sae: dict,
        read: str = "value_last",
        chat_template: bool = False,
        seed: int = 0,
        owner_id: Optional[int] = None,
        version: Optional[str] = None,
    ) -> dict:
        """
        How an SAE breaks up a concept's shape at the layer it reads: tuning curves,
        restricted-support R² against random and decoder-cosine baselines, and a verdict
        (see core.geometry.sae).

        One pass over the concept's examples up to the layer reads the residual stream and the
        SAE's latents at each example's read span; only the analysis comes back.

        Args:
            concept: The concept (see core.geometry.concepts.validate_concept)
            layer: The decoder layer whose output the SAE reads
            sae: Which SAE (see core.probes.sae.sae_directory)
            read, chat_template: How the run being broken up read its examples
            seed: Seed for the random-feature baseline

        Returns:
            core.geometry.sae.analyze_sae's result with tensors encoded for transport, plus
            "num_layers", "hidden_dim" and "total_tokens"

        Raises:
            GeometryInputError / ProbeInputError: the concept or SAE can't be used, or the run is
                too large for this worker
        """
        from core.geometry.budget import GeometryInputError, check_run_size, estimate_sae_seconds
        from core.geometry.concepts import validate_concept
        from core.geometry.encoding import encode_concept
        from core.geometry.sae import analyze_sae
        from core.probes.sae import read_sae_features

        concept = validate_concept(concept)
        target = self._probe_target(model_id, owner_id, version)
        if not 0 <= layer < len(target.layers):
            raise GeometryInputError(f"Layer {layer} is out of range for this model ({len(target.layers)} layers)")

        with self._lab():
            sae_model, _ = self._load_probe_sae(sae, target.hidden_dim, target.device)
            with target.lock():
                encoded, _ = encode_concept(target, concept["values"], concept["templates"], read, chat_template)
                total_tokens = sum(len(e.ids) for e in encoded)
                check_run_size(self.gpu_tier, model_id, estimate_sae_seconds(
                    self.gpu_tier, target.parameters, target.hidden_dim, len(encoded), len(concept["values"]),
                    total_tokens, sum(e.end - e.start for e in encoded), sae_model.d_hidden,
                ))
                readout = read_sae_features(target, encoded, layer, "mean", sae_model)
            # The analysis doesn't use the model, so other requests can run it meanwhile
            try:
                result = self._serialize_value(analyze_sae(readout, sae_model, concept, seed))
            finally:
                del readout

        result.update(num_layers=len(target.layers), hidden_dim=target.hidden_dim, total_tokens=total_tokens)
        return result

    @_method
    def feature_activations(
        self,
        model_id: str,
        texts: list[str],
        layer: int,
        sae: dict,
        feature: int,
        owner_id: Optional[int] = None,
        version: Optional[str] = None,
    ) -> dict:
        """
        One SAE feature's activation on every token of a few texts, read the way an atlas reads
        its corpus (see core.geometry.atlas.read_feature_on_texts), for autointerp's generation
        test: does a feature fire on texts written from its explanation?

        Args:
            texts: Plain texts (each read up to an atlas's sequence length)
            layer: The decoder layer whose output the SAE reads
            sae: Which SAE (see core.probes.sae.sae_directory)
            feature: The feature

        Returns:
            {"texts": [{"tokens": [str], "acts": [float], "read": [bool]}], "width",
            "total_tokens", "num_layers", "hidden_dim"}

        Raises:
            ProbeInputError: the SAE or the feature can't be used, or the run is too large
        """
        from core.geometry.atlas import SEQ_LEN, read_feature_on_texts
        from core.probes.budget import ProbeInputError, check_run_size, estimate_sae_seconds

        target = self._probe_target(model_id, owner_id, version)
        if not 0 <= layer < len(target.layers):
            raise ProbeInputError(f"Layer {layer} is out of range for this model ({len(target.layers)} layers)")

        with self._lab():
            sae_model, _ = self._load_probe_sae(sae, target.hidden_dim, target.device)
            if not 0 <= feature < sae_model.d_hidden:
                raise ProbeInputError(f"This SAE has {sae_model.d_hidden} features")
            # Each text is read up to SEQ_LEN tokens
            check_run_size(self.gpu_tier, model_id, estimate_sae_seconds(
                self.gpu_tier, target.parameters, target.hidden_dim, len(texts), len(texts) * SEQ_LEN, sae_model.d_hidden,
            ))
            with target.lock():
                read = read_feature_on_texts(target, sae_model, layer, texts, feature)
        total_tokens = sum(len(entry["tokens"]) for entry in read)

        return {
            "texts": read,
            "width": sae_model.d_hidden,
            "total_tokens": total_tokens,
            "num_layers": len(target.layers),
            "hidden_dim": target.hidden_dim,
        }

    def _attribution_result(self, result: dict) -> dict:
        """An attribution run's result for transport: tensors encoded, attention patterns as raw bytes."""
        attention = result.pop("attention", None)
        out = self._serialize_value(result)
        if attention is not None:
            out["attention"] = {
                "pairs": attention["pairs"],
                "patterns": [{"shape": list(p.shape), "data": p.numpy().tobytes()} for p in attention["patterns"]],
            }
        return out

    @_method
    def attribution_sweep(
        self,
        model_id: str,
        pairs: dict,
        metric: Optional[str] = None,
        owner_id: Optional[int] = None,
        version: Optional[str] = None,
    ) -> dict:
        """
        Attribution patching over a set of prompt pairs: a gradient-based estimate of what
        patching each component from the clean run into the corrupted run would do to the
        metric (see core.attribution.sweep).

        Two forward passes and one backward pass per pair. The model's parameters are frozen
        (for good: the workers never train) and gradients are only taken with respect to
        activations; only effects, attention patterns of the first pairs and token texts
        come back.

        Args:
            pairs: {"rows": [{"clean", "corrupted", "correct", "incorrect", "group"}]} or
                {"induction": {"n", "seed"}} (see core.attribution.pairs.prepare)
            metric: "logit_diff" or "kl"; None picks logit difference when every pair has answers

        Returns:
            core.attribution.sweep's result with tensors encoded for transport, plus "hidden_dim"

        Raises:
            AttributionInputError: the pairs can't be used on this model, or the run is too
                large for this worker
        """
        from core import attribution

        target = self._probe_target(model_id, owner_id, version)
        with self._lab():
            with target.lock():
                result = attribution.sweep(target, self.gpu_tier, model_id, pairs, metric)
        result["hidden_dim"] = target.hidden_dim
        return self._attribution_result(result)

    @_method
    def attribution_verify(
        self,
        model_id: str,
        pairs: dict,
        cells: list[dict],
        metric: Optional[str] = None,
        pairs_key: Optional[str] = None,
        owner_id: Optional[int] = None,
        version: Optional[str] = None,
    ) -> dict:
        """
        Exact activation patching: the corrupted prompt run with one activation at a time
        replaced by the clean run's, over the pairs each cell applies to (see
        core.attribution.patching). Forward passes only.

        Args:
            pairs, metric: As attribution_sweep's
            cells: [{"kind", "layer", "head", "position", "pair", "cls"}] to patch
            pairs_key: The sweep's, to check these are the same pairs

        Returns:
            core.attribution.verify's result, plus "num_layers" and "num_heads"

        Raises:
            AttributionInputError: the pairs or cells can't be used, or the run is too large
        """
        from core import attribution

        target = self._probe_target(model_id, owner_id, version)
        with self._lab():
            with target.lock():
                result = attribution.verify(target, self.gpu_tier, model_id, pairs, cells, metric, expected_key=pairs_key)
        result.update(num_layers=len(target.layers), num_heads=target.num_heads)
        return result

    @_method
    def attribution_ablate(
        self,
        model_id: str,
        pairs: dict,
        components: list[dict],
        methods: list[str],
        metric: Optional[str] = None,
        seed: int = 0,
        pairs_key: Optional[str] = None,
        owner_id: Optional[int] = None,
        version: Optional[str] = None,
    ) -> dict:
        """
        Ablate chosen components on the clean prompts (zero, mean over the pair set, or
        resampled from the corrupted prompt), next to random sets of as many components (see
        core.attribution.ablation). Forward passes only.

        Args:
            pairs, metric, pairs_key: As attribution_verify's
            components: [{"kind": "head" | "attn" | "mlp", "layer", "head"}], ablated together
            methods: Among "zero", "mean", "resample"
            seed: Seed of the random sets

        Returns:
            core.attribution.ablate's result, plus "num_layers" and "num_heads"

        Raises:
            AttributionInputError: the pairs or components can't be used, or the run is too large
        """
        from core import attribution

        target = self._probe_target(model_id, owner_id, version)
        with self._lab():
            with target.lock():
                result = attribution.ablate(
                    target, self.gpu_tier, model_id, pairs, components, methods, metric, seed=seed, expected_key=pairs_key,
                )
        result.update(num_layers=len(target.layers), num_heads=target.num_heads)
        return result

    def _gpu_room(self, needed_bytes: float, what: str) -> None:
        """
        Raise DiffInputError if the GPU can't hold what a Model Diff run is about to put on it.

        A container keeps every model it has served, and a diff needs two at once: running
        out of memory would fail every request the container is serving, not just this one.
        """
        from core import gpu
        from core.diff.budget import DiffInputError

        free = gpu.free_bytes()
        if free is not None and free < needed_bytes <= gpu.own_bytes():
            self._forget_models()  # The run holds its own models
            free = gpu.free_bytes()
        if free is not None and free < needed_bytes:
            raise DiffInputError(f"This worker's GPU has no room for {what} right now; try again in a few minutes")

    def _diff_targets(self, base_id: str, other_id: str, owner_id: Optional[int], version: Optional[str]):
        """
        The two models of a Model Diff run, wrapped for core.probes: the shared base model,
        and the other one (its instruct sibling, or the caller's custom model).
        """
        from core.open_source import OPEN_SOURCE_MODELS

        base = self._probe_target(base_id, None, None)
        if self._is_open_source_model(other_id) and other_id not in self._os_loaders and self._running.get(other_id) is None:
            # Half-precision weights, and some room to run them
            self._gpu_room(OPEN_SOURCE_MODELS[other_id].parameters * 2 * 1.15, "the second model")
        return base, self._probe_target(other_id, owner_id, version)

    @_method
    def diff_layers(
        self,
        base_id: str,
        other_id: str,
        texts: list[str],
        chat_template: bool = False,
        owner_id: Optional[int] = None,
        version: Optional[str] = None,
    ) -> dict:
        """
        Compare two models of the same shape on the same tokens: per residual stream position
        the relative distance between their activations, linear CKA and Procrustes R², and per
        token the KL between their next-token predictions (see core.diff.profile).

        One pass of each model over the texts. Activations are reduced to sums on the GPU as
        each layer produces them; only the measures, the tokens and their distances come back.

        Args:
            base_id: A shared model (an open-weight base model, or Ozera nano or mini)
            other_id: The model it's compared with: its instruct sibling, or a custom model
                (owner_id and version name the caller's)
            texts: The texts both models read
            chat_template: Read each text as a user message in the instruct model's chat template

        Returns:
            core.diff.profile' result with tensors encoded for transport

        Raises:
            DiffInputError: the models or texts can't be compared, or the run is too large
        """
        from core import diff
        from core.diff.budget import similarity_bytes, similarity_halves

        base, other = self._diff_targets(base_id, other_id, owner_id, version)
        layers, width = len(base.layers), base.hidden_dim
        with self._lab():
            self._gpu_room(similarity_bytes(layers, width, similarity_halves(layers, width)) * 1.25, "this comparison")
            with base.lock(), other.lock():
                result = diff.layers(base, other, self.gpu_tier, (base_id, other_id), texts, chat_template)
        return self._serialize_value(result)

    @_method
    def diff_directions(
        self,
        base_id: str,
        other_id: str,
        texts: list[str],
        layer: int,
        chat_template: bool = False,
        seed: int = 0,
        owner_id: Optional[int] = None,
        version: Optional[str] = None,
    ) -> dict:
        """
        The directions two models differ along at one residual stream position, and what
        adding each to the base model does to its predictions, next to random directions
        carrying as much (see core.diff.components). Forward passes only.

        Args:
            base_id, other_id, texts, chat_template: As diff_layers'
            layer: Residual stream position (0: the embeddings, i: layer i-1's output)
            seed: Seed of the random directions

        Returns:
            core.diff.components' result

        Raises:
            DiffInputError: the models or texts can't be compared, or the run is too large
        """
        from core import diff

        base, other = self._diff_targets(base_id, other_id, owner_id, version)
        with self._lab():
            with base.lock(), other.lock():
                return diff.directions(base, other, self.gpu_tier, (base_id, other_id), texts, layer, chat_template, seed)

    @_method
    def diff_patch(
        self,
        base_id: str,
        other_id: str,
        prompt: str,
        donor: str = "other",
        kind: str = "resid",
        chat_template: bool = False,
        owner_id: Optional[int] = None,
        version: Optional[str] = None,
    ) -> dict:
        """
        Patch one model's activations into the other on one prompt, at every layer and
        position, and read the KL from the donor's next-token prediction (see
        core.diff.patching). Forward passes only.

        Args:
            base_id, other_id, chat_template: As diff_layers'
            prompt: The prompt both models read
            donor: "other" (its activations go into the base model) or "base"
            kind: "resid", "attn" or "mlp": what's patched

        Returns:
            core.diff.patching's result

        Raises:
            DiffInputError: the models or prompt can't be used, or the run is too large
        """
        from core import diff

        base, other = self._diff_targets(base_id, other_id, owner_id, version)
        with self._lab():
            with base.lock(), other.lock():
                return diff.patch(base, other, self.gpu_tier, (base_id, other_id), prompt, donor, kind, chat_template)


@app.cls(
    image=inference_image,
    volumes={"/models": models_volume, "/hf_cache": hf_volume, "/saes": saes_volume},
    secrets=[hf_secret],
    gpu="L4",
    timeout=TIME_LIMIT_SECONDS["l4"],
    scaledown_window=SCALEDOWN_WINDOW_SECONDS["l4"],  # Keep warm for 5 minutes
)
@modal.concurrent(max_inputs=10)
class InferenceWorkerL4(_InferenceWorker):
    """Inference worker for small/medium models on L4 GPU."""

    gpu_tier = "l4"


@app.cls(
    image=inference_image,
    volumes={"/models": models_volume, "/hf_cache": hf_volume, "/saes": saes_volume},
    secrets=[hf_secret],
    gpu="A10G",
    timeout=TIME_LIMIT_SECONDS["a10g"],
    scaledown_window=SCALEDOWN_WINDOW_SECONDS["a10g"],
)
@modal.concurrent(max_inputs=5)
class InferenceWorkerA10G(_InferenceWorker):
    """Inference worker for larger models on A10G GPU."""

    gpu_tier = "a10g"


_worker_refs: dict[str, modal.Cls] = {}


def get_inference_worker(gpu_tier: str = "l4"):
    """
    Get a reference to a deployed inference worker.

    References are cached so the lookup against Modal happens once per process
    instead of on every request.

    Args:
        gpu_tier: GPU tier ('l4' or 'a10g')

    Returns:
        Modal class reference
    """
    worker_classes = {
        "l4": "InferenceWorkerL4",
        "a10g": "InferenceWorkerA10G",
    }
    class_name = worker_classes.get(gpu_tier, "InferenceWorkerL4")
    if class_name not in _worker_refs:
        _worker_refs[class_name] = modal.Cls.from_name("ozera-inference", class_name)
    return _worker_refs[class_name]


if __name__ == "__main__":
    print("Deploying Ozera inference app to Modal...")
    print("Run: modal deploy backend/services/modal_inference.py")
