"""
Downloads a HuggingFace model to the ozera-hf-models volume, by hand and ahead of time (the
inference workers fetch a model that is missing themselves). Nothing calls it, so it isn't
deployed:

    modal run backend/services/modal_hf_download.py --model-id "HuggingFaceTB/SmolLM2-135M"

`modal volume ls ozera-hf-models` lists the models on the volume, and
`modal volume rm -r ozera-hf-models <folder>` removes one.
"""

import os

import modal

if modal.is_local():
    # `modal run` reads its containers' answers in this process (see services/worker_answers.py)
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from services import worker_answers  # noqa: F401

# Modal app definition
app = modal.App("ozera-hf-download")

# Volume for HuggingFace model cache
HF_VOLUME_NAME = "ozera-hf-models"
hf_volume = modal.Volume.from_name(HF_VOLUME_NAME, create_if_missing=True)

# HuggingFace token secret (create with: modal secret create huggingface-secret HF_TOKEN=hf_xxx)
hf_secret = modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])

# Docker image with download dependencies
download_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "transformers>=4.53.0",
        "torch>=2.0.0",
        "huggingface_hub>=0.20.0",
        "accelerate>=0.26.0",
        "safetensors>=0.4.0",
    )
)


@app.function(
    image=download_image,
    volumes={"/hf_cache": hf_volume},
    secrets=[hf_secret],
    timeout=1800,  # 30 minutes for large models
)
def download_model(hf_model_id: str) -> dict:
    """
    Download a HuggingFace model to the volume cache. What is there already isn't downloaded
    again: the library compares its files with HuggingFace's.

    Args:
        hf_model_id: HuggingFace model ID (e.g., "HuggingFaceTB/SmolLM2-135M")

    Returns:
        Dict with status and cache path
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Create cache path from model ID
    cache_path = f"/hf_cache/{hf_model_id.replace('/', '--')}"

    print(f"Downloading {hf_model_id} to {cache_path}...")

    # Get HF token if available (for gated models)
    token = os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get("HF_TOKEN")

    try:
        # Download tokenizer
        print(f"Downloading tokenizer for {hf_model_id}...")
        AutoTokenizer.from_pretrained(
            hf_model_id,
            cache_dir=cache_path,
            token=token,
            trust_remote_code=False,
        )

        # Download model
        print(f"Downloading model weights for {hf_model_id}...")
        AutoModelForCausalLM.from_pretrained(
            hf_model_id,
            cache_dir=cache_path,
            token=token,
            trust_remote_code=False,
            torch_dtype="auto",  # Let it choose optimal dtype
        )

        # Commit the volume to persist changes
        hf_volume.commit()

        print(f"Successfully downloaded {hf_model_id}")
        return {
            "status": "downloaded",
            "path": cache_path,
            "hf_id": hf_model_id,
        }

    except Exception as e:
        print(f"Error downloading {hf_model_id}: {e}")
        return {
            "status": "error",
            "error": str(e),
            "hf_id": hf_model_id,
        }


@app.local_entrypoint()
def main(model_id: str = "HuggingFaceTB/SmolLM2-135M"):
    """
    CLI entrypoint for downloading models.

    Usage:
        modal run backend/services/modal_hf_download.py --model-id "HuggingFaceTB/SmolLM2-135M"
    """
    print(f"Downloading model: {model_id}")
    result = download_model.remote(model_id)
    print(f"Result: {result}")
