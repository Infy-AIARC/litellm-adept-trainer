# ADEPT End-to-End Workflow

This document walks through every step from zero to a running ADEPT deployment —
from the first request all the way to traffic being served by a task-specific SLM.

---

## Architecture overview

```
 ┌─────────────────────────────────────────────────────────────────────────┐
 │  Your agent / tool                                                      │
 │  Makes OpenAI-compatible calls with a fixed system prompt +             │
 │  XML-tagged variable content  (e.g. <doc>...</doc>)                     │
 └──────────────────────────┬──────────────────────────────────────────────┘
                            │  POST /v1/chat/completions
                            ▼
 ┌─────────────────────────────────────────────────────────────────────────┐
 │  LiteLLM Proxy  (ADEPT router)                                         │
 │                                                                         │
 │  Phase A — Learning (no target_model yet)                               │
 │    1. Hash(system_prompt + masked_user_skeleton) → template_id          │
 │    2. Forward to default model (e.g. GPT-4o)                            │
 │    3. Store {prompt, response, cost, latency} in Postgres               │
 │    4. Increment conversation_count for this template                    │
 │    5. When count reaches threshold → POST trainer/run-workflow/:id      │
 │                                                                         │
 │  Phase B — Routing (target_model is set)                                │
 │    1. Hash → template_id → look up target_model in Postgres             │
 │    2. Forward directly to the SLM (vLLM LoRA adapter)                   │
 │    3. Store conversation, increment count                               │
 │    4. At 2×, 3×, … threshold → trigger retraining                      │
 └──────────────────────────┬──────────────────────────────────────────────┘
        stores + triggers   │              ▲ reads target_model
                            │              │
                            ▼              │
 ┌──────────────────────────┴──────────────┴───────────────────────────────┐
 │  Postgres                                                               │
 │  Tables:  adept_templates  (template_id, target_model, conversation_count)
 │           adept_conversations  (template_id, prompt, response, …)       │
 └──────────────────────────┬──────────────────────────────────────────────┘
                            │  POST /run-workflow/:template_id
                            ▼
 ┌─────────────────────────────────────────────────────────────────────────┐
 │  adept-trainer  (this repo)                                             │
 │                                                                         │
 │  trainer-api  (FastAPI, port 9000)               │
 │    • Receives webhook, enqueues Celery task, returns 202                │
 │                                                                         │
 │  trainer-worker  (Celery + Redis)                                       │
 │    1. Acquire Redis lock  (prevents concurrent runs per template)       │
 │    2. Fetch conversations from Postgres                                 │
 │    3. Format into instruction-tuning dataset                            │
 │    4. Fine-tune LoRA adapter on Gemma (4-bit quant, rank 16)            │
 │    5. POST /v1/load_lora_adapter → vLLM  (no restart!)                  │
 │    6. POST /model/new → LiteLLM proxy                                   │
 │    7. UPDATE templates SET target_model → Postgres                      │
 └──────────────────────────┬──────────────────────────────────────────────┘
                            │  writes adapter to shared /adapters volume
                            ▼
 ┌─────────────────────────────────────────────────────────────────────────┐
 │  vLLM  (host process, GPU)                                              │
 │  Base model: google/gemma-4-E2B-it  (stays resident)                      │
 │  Adapters:   /adapters/{template_id}/  (loaded on demand)              │
 │  --gpu-memory-utilization 0.70   (leaves 30% for training)             │
 │  --max-loras 20                  (20 adapters in VRAM at once)         │
 └─────────────────────────────────────────────────────────────────────────┘
```

---

## Step-by-step setup

### Prerequisites

| Requirement | Minimum |
|---|---|
| GPU VRAM | 24 GB (A10G, RTX 3090, L40) |
| Docker + Compose | latest stable |
| Python | 3.11+ |
| vLLM | ≥ 0.4.x (tested on 0.14.x) |

---

### Step 1 — Start vLLM on the host

vLLM must run directly on the host to access the GPU.
The trainer Docker container will call it over HTTP.

```bash
pip install vllm

VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 vllm serve google/gemma-4-E2B-it \
  --enable-lora \
  --max-loras 20 \
  --max-lora-rank 64 \
  --gpu-memory-utilization 0.70 \
  --port 8000
```

> **`VLLM_ALLOW_RUNTIME_LORA_UPDATING=1` is required.**
> Without it, vLLM silently does not register the `/v1/load_lora_adapter` endpoint
> and all dynamic load calls will receive `404 Not Found`.

Verify it's up:
```bash
curl http://localhost:8000/health
# → 200 OK
curl http://localhost:8000/v1/models
# → {"data":[{"id":"google/gemma-4-E2B-it", ...}]}
```

---

### Step 2 — Configure the trainer

```bash
cd adept-trainer
cp .env.example .env
```

Edit `.env`:

```bash
DB_URL=postgresql://adept:adept@localhost:5432/adept
REDIS_URL=redis://localhost:6379/0
VLLM_URL=http://localhost:8000        # must be reachable from the container
LITELLM_URL=http://localhost:4000      # your LiteLLM proxy
LITELLM_API_KEY=sk-your-admin-key
ADAPTER_DIR=/adapters                  # shared with vLLM — see note below
BASE_MODEL=google/gemma-4-E2B-it          # must match what vLLM is serving
MIN_TRAINING_SAMPLES=50                # conversations before first training run
```

**Adapter dir note:** The trainer container writes adapters to `ADAPTER_DIR`.
vLLM reads from the same path.
The `./adapters` host directory is mounted as `/adapters` in the container —
point both at the same host directory so vLLM can find what the trainer writes.

---

### Step 3 — Start the trainer services

```bash
docker-compose up --build
```

This starts four services:
- `redis` — Celery broker and result backend
- `postgres` — training data storage (shared with LiteLLM)
- `trainer-api` — FastAPI webhook receiver on port 9000
- `trainer-worker` — Celery worker that runs the training job

Health check:
```bash
curl http://localhost:9000/health
# → {"status":"ok"}
```

---

### Step 4 — Configure LiteLLM to use the ADEPT router

In your LiteLLM `config.yaml`:

```yaml
model_list:
  - model_name: my-adept-router
    litellm_params:
      model: adept/my-adept-router
      adept_router_default_model: gpt-4o
      adept_router_trainer_url: http://localhost:9000
      adept_router_conversations_threshold: 1000
      adept_router_pg_host: localhost
      adept_router_pg_database: adept
      adept_router_pg_user: adept
      adept_router_pg_password: adept
```

Start the proxy:
```bash
litellm --config config.yaml --port 4000
```

---

### Step 5 — Route traffic through the ADEPT router

Your agent/tool calls LiteLLM exactly like it calls any OpenAI-compatible API.
No changes to the calling code.

**Recommended:** use XML tags for variable content so the skeleton is always identical.

```python
import openai

client = openai.OpenAI(
    base_url="http://localhost:4000/v1",
    api_key="sk-anything"  # your LiteLLM key
)

response = client.chat.completions.create(
    model="my-adept-router",
    messages=[
        {
            "role": "system",
            "content": "You are an IT incident reporter. Convert the input into a formal incident report."
        },
        {
            "role": "user",
            "content": "<incident>server crashed, rebooted, now fine</incident>"
        }
    ]
)
```

What happens on this call:
1. ADEPT hashes `system_prompt + masked_user_skeleton`
2. No template found → forwards to `gpt-4o`
3. Stores `{prompt, response, cost, latency}` in Postgres
4. `conversation_count` = 1 for this template

---

### Step 6 — Wait for the data flywheel to spin up

**Nothing else to do.** ADEPT collects conversations automatically.

At `conversation_count == conversations_threshold` (and every multiple after):
- ADEPT calls `POST http://localhost:9000/run-workflow/{template_id}`
- Trainer enqueues a Celery job and returns 202 immediately
- The worker runs the full training pipeline

Monitor job progress:
```bash
curl http://localhost:9000/status/{template_id}
# {"template_id": "...", "state": "STARTED", "result": null}
# → PENDING | STARTED | SUCCESS | FAILURE | RETRY
```

---

### Step 7 — After training completes

The worker has:
1. Saved the LoRA adapter to `/adapters/{template_id}/`
2. Called `POST /v1/load_lora_adapter` on vLLM (no restart!)
3. Registered the model in LiteLLM via `POST /model/new`
4. Updated `target_model = "{template_id}"` in Postgres

From the **very next request**, ADEPT routes directly to the SLM.
No restart. No config change. No redeployment.

Verify the routing switch:
```bash
# Check vLLM model list — adapter should appear
curl http://localhost:8000/v1/models | jq '.data[].id'

# Check LiteLLM model list — new model should appear
curl http://localhost:4000/model/info | jq '.data[].model_name'

# Check Postgres — target_model should be set
psql postgresql://adept:adept@localhost:5432/adept \
  -c "SELECT id, target_model, conversation_count FROM adept_templates;"
```

---

## What the training job does (inside the worker)

```
fetch_conversations(template_id)
    ↓  reads from Postgres: prompt, response, system_prompt
format_dataset()
    ↓  [{role: system, content: system_prompt},
        {role: user,   content: prompt},
        {role: assistant, content: response}]
_train_lora()
    ↓  BitsAndBytesConfig(load_in_4bit=True)   ← fits in 30% VRAM headroom
       LoraConfig(r=16, lora_alpha=32)
       SFTTrainer(batch_size=1, gradient_checkpointing=True)
       saves adapter to ADAPTER_DIR/{template_id}/
POST /v1/load_lora_adapter  {"lora_name": template_id, "lora_path": "..."}
    ↓  vLLM loads adapter without restarting
POST /model/new  (idempotent — skips if model already exists)
    ↓  LiteLLM registers "hosted_vllm/{template_id}"
UPDATE adept_templates SET target_model = template_id
    ↓  ADEPT picks this up on the next request
```

---

## Retraining (at 2×, 3×, … threshold)

ADEPT fires the trainer webhook at every multiple of the threshold.
The Celery deduplication lock prevents a second job starting while the first is still running.

Each retraining run:
- Trains on the **full accumulated dataset** (not just new conversations)
- Overwrites the adapter at `ADAPTER_DIR/{template_id}/`
- Calls `load_lora_adapter` again (vLLM reloads the updated adapter)

**Current limitation:** no version history. Each run overwrites. See CONTEXT.md for known limitations.

---

## Observability

| What to check | How |
|---|---|
| Job state | `GET /status/{template_id}` → PENDING/STARTED/SUCCESS/FAILURE |
| Loaded adapters | `GET http://localhost:8000/v1/models` |
| Registered LiteLLM models | `GET http://localhost:4000/model/info` |
| Template routing state | `SELECT id, target_model, conversation_count FROM adept_templates` |
| Worker logs | `docker-compose logs -f trainer-worker` |
| Training output | Celery task result via `GET /status/{template_id}` when state=SUCCESS |

---

## GPU memory budget

```
Total GPU VRAM (24GB L40 / A10G / RTX 3090)
├── vLLM:   0.70 × 24GB = ~16.8 GB   (base model + KV cache + loaded adapters)
└── Trainer: ~7.2 GB available
    ├── Base model (4-bit quantized): ~1.2 GB
    ├── LoRA gradients + optimizer:   ~3–4 GB
    └── Headroom:                     ~2–3 GB
```

If you see OOM errors:
- Reduce `--gpu-memory-utilization` to `0.65`
- Reduce `LORA_RANK` from 16 to 8 in `.env`
- Or use a separate GPU for training (`CUDA_VISIBLE_DEVICES=1 vllm serve ...`)

---

## Seeding known templates (skip the cold-start period)

If you already know a tool's system prompt and want routing to start immediately
without waiting for `conversations_threshold`:

```python
from litellm import Router

router = Router(model_list=[{
    "model_name": "my-adept-router",
    "litellm_params": {
        "model": "adept/my-adept-router",
        "adept_router_default_model": "gpt-4o",
        "adept_router_seed_config": [
            {
                "system_prompt": "You are an IT incident reporter...",
                "target_model": "gpt-4o-mini"   # or a pre-trained vLLM adapter
            }
        ]
    }
}])
```

This pre-registers the template so routing starts on the first request.
The trainer still accumulates data and will improve the adapter over time.

---

## Quick reference: all environment variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `DB_URL` | yes | — | Postgres connection string |
| `REDIS_URL` | yes | — | Redis connection string |
| `VLLM_URL` | yes | `http://localhost:8000` | vLLM server URL |
| `LITELLM_URL` | yes | `http://localhost:4000` | LiteLLM proxy URL |
| `LITELLM_API_KEY` | yes | — | LiteLLM admin key |
| `ADAPTER_DIR` | yes | `/adapters` | Where adapters are saved |
| `BASE_MODEL` | yes | `google/gemma-4-E2B-it` | Must match vLLM's served model |
| `MIN_TRAINING_SAMPLES` | no | `50` | Min conversations before training |
| `LORA_RANK` | no | `16` | LoRA rank (higher = more capacity, more VRAM) |
| `LORA_ALPHA` | no | `32` | LoRA scaling factor (typically 2× rank) |
| `LORA_DROPOUT` | no | `0.05` | Dropout in LoRA layers |
| `TRAIN_EPOCHS` | no | `3` | Training epochs per job |
