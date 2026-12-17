![Ozera Logo](frontend/src/assets/logos/LogoBannerAnimated.gif)

A workbench for interpretability research on language models

**Live at [ozera.app](https://ozera.app)**

## Overview

Ozera lets you run interpretability experiments on a language model from the browser, with no code to write. You can inspect activations and attention layer by layer, patch and ablate them, trace circuits through transcoder features, read sparse autoencoder (SAE) features, train linear probes, map the shape a concept takes inside the model, and compare a model with its fine-tuned sibling. It works on Ozera's own from-scratch models, on popular open-source models, and on models you train or upload. Runs go to serverless GPUs and are paid for with prepaid credits.

## Features

### Instruments

- **Generate:** Stream a completion with temperature, top-k and top-p controls, then open it up: the top predictions at each position, attention heatmaps, a logit lens over every layer, and logit attribution by layer and head. A saved probe can score each token as it is generated.
- **Attribution:** Find which heads and layers a behaviour runs through. Over a set of prompt pairs (a clean prompt and a minimally changed one that flips the answer), attribution patching estimates every component's effect in one pass, exact activation patching verifies the cells that matter, and ablations (zero, mean, resample) are compared with random components. Built-in tasks (indirect object, induction, agreement, capitals) or your own pairs. You can also generate with patches applied and compare the two texts.
- **Circuit Tracing:** See how a model gets to its next word as an attribution graph: the direct effects between the prompt's tokens, the transcoder features active on it, and the target token, with error nodes for what the transcoders miss and scores for how much of the answer the features explain. Then test the graph: ablate or scale its nodes in the model and read the target again, against matched control features. Runs on the models with public transcoders (Gemma 3 270M and 1B, through Gemma Scope 2), with the [circuit-tracer](https://github.com/decoderesearch/circuit-tracer) library.
- **SAE Analysis:** See which features fire on each token of a text, browse an SAE's features with corpus statistics and top contexts, check reconstruction quality, and compare two SAEs or layers. Load SAEs from HuggingFace or Gemma Scope, or upload your own.
- **Probe Lab:** Fit linear probes at every layer of the residual stream, with shuffled-label controls. Then score text token by token, test generalization across datasets and between base and instruct models, steer with the probe's direction, ablate it, or compare it with SAE features.
- **Geometry Lab:** Find the shape a concept (days, months, numbers, or your own) takes in the residual stream, test it against circle, line and cluster hypotheses, steer the model along it, and see how an SAE breaks it up. The atlas reads a corpus through an SAE and groups its features into communities.
- **Model Diff:** See where two models of the same shape differ on the same tokens: a base model and its instruct sibling, or an Ozera model and the one you trained from it. Layer by layer, the distance between their activations, linear CKA and Procrustes, each checked on two halves of the texts, and token by token the KL between their predictions. Then the directions the difference lies along at a layer, tested by adding each to the base model against random directions, and one model's activations patched into the other on a prompt.

### Around them

- **Custom models:** Train the Ozera architecture on your own text with the cost estimated up front, or upload model weights. Custom models work in every instrument, and Model Diff compares one with the model it started from.
- **Assistant:** A side panel on every page, powered by Claude. Ask in plain language and it sets up and runs experiments for you, then explains the results. It asks for approval before each step by default, and a chat can have a spending limit.
- **Autointerp:** Claude writes an explanation for an SAE feature from its activating contexts, and a second model scores that explanation on held-out contexts against baselines. Run it on one feature or a whole SAE, or test your own hypotheses.
- **Figure export:** Publication-ready figures (PNG, PDF, SVG) with presets for NeurIPS, ICLR, ICML and Nature, one at a time or as a batch ZIP.
- **Credits:** Stripe-powered prepaid credits. You pay only for what you run, and longer jobs show an estimate first.
- **Runs kept:** Every run is kept in your account for 30 days and reopens on its page at no charge. Save the ones you need: saved runs share a storage limit that grows with the credits you buy.

## Models

### Ozera Models (built from scratch, trained on OpenWebText)

| Model | Parameters | Layers | Heads | Hidden Dim |
|-------|-----------|--------|-------|------------|
| Ozera-Nano | 12.4M | 6 | 6 | 192 |
| Ozera-Mini | 51.2M | 8 | 8 | 512 |

Both come with SAEs trained on the residual stream and MLP output of every layer.

### Open-Source Models

| Model | Parameters | Family |
|-------|-----------|--------|
| SmolLM2 135M | 135M | SmolLM |
| SmolLM2 360M | 360M | SmolLM |
| SmolLM3 3B | 3B | SmolLM |
| Gemma 3 270M | 270M | Gemma |
| Gemma 3 1B | 1B | Gemma |
| Qwen3 0.6B | 600M | Qwen |
| Qwen3 1.7B | 1.7B | Qwen |
| Qwen3 4B | 4B | Qwen |

Each open-source model is also available as an instruction-tuned variant; prompts to those are wrapped in the model's chat template.

Users can also upload their own model weights, or train Ozera models on their own data.

## Project Structure

```
ozera/
├── backend/
│   ├── api/              # FastAPI routes, one file per feature
│   ├── core/             # Model and analysis code (also runs on the GPU workers)
│   │   ├── transformer/  # Ozera model architecture (NumPy reference + PyTorch)
│   │   ├── math_primitives/  # Pure math implementations of attention, activations, positional encoding
│   │   ├── training/     # Training loop, optimizer, data pipeline
│   │   ├── tokenizer/    # BPE tokenizer
│   │   ├── open_source/  # SmolLM, Gemma, Qwen loaders with activation hooks
│   │   ├── patching/     # Patched generation engine and intervention hooks
│   │   ├── attribution/  # Attribution patching, exact patching, ablation over prompt pairs
│   │   ├── circuits/     # Attribution graphs on transcoders (circuit-tracer) and interventions on them
│   │   ├── diff/         # Model Diff: two models compared by layer, by direction, and by patching
│   │   ├── sae/          # Sparse autoencoders: training, analysis, external loaders
│   │   ├── probes/       # Linear probes: sweeps, steering, ablation, transfer
│   │   ├── geometry/     # Concept shapes, manifold steering, feature atlas
│   │   ├── autointerp/   # Feature explanations and scoring with Claude
│   │   ├── assistant/    # Assistant tools, prompt, and turn loop
│   │   └── export/       # Figure generation
│   ├── inference/        # Model loading, activation store, text generation
│   ├── services/         # Modal workers, Stripe, Supabase, credit system, job orchestration
│   ├── middleware/       # Supabase auth, rate limiting
│   ├── models/           # SQLAlchemy ORM models (DB schema)
│   ├── alembic/          # Database migrations
│   ├── scripts/          # Training, data upload, and calibration scripts
│   └── tests/
├── frontend/
    └── src/
        ├── pages/        # Home, Generate, Attribution, Circuit Tracing, SAE, Probe Lab, Geometry Lab, Model Diff, Custom Models, Settings, Auth
        ├── components/   # Per feature: visualization, attribution, circuits, diff, patching, sae, autointerp, probes, geometry, assistant, training, payments
        ├── hooks/        # Data and state hooks per feature
        ├── stores/       # Auth, settings, and assistant state (Zustand)
        └── api/          # API client
```

## Deployment

- **Frontend**: Vercel
- **Backend**: Railway (Dockerized FastAPI)
- **Database**: Supabase (PostgreSQL + auth)
- **GPU Compute**: Modal (serverless L4 and A10G workers for inference; T4, A10G or A100 for training)
- **Storage**: Cloudflare R2 (stored runs), Modal Volumes (model weights, SAEs, transcoders, feature atlases, datasets)
- **LLM**: Anthropic API (the assistant and autointerp)
- **Payments**: Stripe
