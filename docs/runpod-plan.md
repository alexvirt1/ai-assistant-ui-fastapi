# Custom model on RunPod: plan

Status: **planning** on branch `runpod-provider` (2026-12-09). Nothing built yet. Target release: 1.14.0.

## Goal

Chat with a custom Hugging Face model that runs on a rented RunPod GPU, from the same chat that
uses the local Ollama models and Claude today. Two hosting modes:

- **Serverless**: a RunPod endpoint with the vLLM worker. It scales to zero and is billed per
  second while a worker runs. The first request after idle waits for a cold start.
- **GPU Pod**: a rented GPU machine running vLLM. It answers at once while it runs and is billed
  per hour until it is stopped, whether used or not.

The user can see which model answered, what its GPU time costs, and whether the endpoint or pod is
ready, cold, starting or stopped. Nothing goes to RunPod unless the chat's mode allows it, as with
Claude.

## What we build on

| Already there | Use for RunPod |
|---|---|
| `backend/cloud_models.yaml` + `app/cloud/` (hybrid mode): per-chat mode Local / Auto / Cloud, hand-over in the agent loop, usage log, monthly budget, cost badge | RunPod models become cloud models: a new `provider: runpod` entry type. Per-chat Cloud mode, labels, budget and privacy rules carry over. |
| `make_model_selector` in `app/langgraph/agent.py` resolves the model on every step | Returns a `ChatOpenAI` bound to the RunPod URL for a turn routed to RunPod. |
| `langchain-openai` 1.4.1 (installed) | vLLM serves an OpenAI-compatible API, so `ChatOpenAI(base_url=…)` is the chat connector. **No new dependency for chat.** |
| `httpx` 0.28 (installed, transitive) | RunPod REST API and Hugging Face Hub API calls. Declaring it directly in `pyproject.toml` is a formality (asked below). |
| `app_settings` table (model choice survives restarts) | Same pattern for the RunPod settings the GUI edits. |
| Model picker in the header (Ollama only) | Gets a "Cloud GPU" group. |

Missing: there is **no settings page** in the GUI yet. All configuration is `.env` and YAML today.
This project adds the first one.

## Serverless or Pod

| | Serverless (vLLM worker) | GPU Pod (vLLM) |
|---|---|---|
| Billing | Per second of worker time; nothing while scaled to zero | Per hour while running, used or not |
| First answer after idle | Cold start: container start + model load, from ~30 s (small model, cached) to several minutes (large model, first pull) | Immediate while running; 2–10 min to start a stopped pod |
| Fits | Occasional use, a few chats a day | Long sessions, evals, steady use |
| URL | Fixed: `https://api.runpod.ai/v2/<endpoint_id>/openai/v1` | `https://<pod_id>-<port>.proxy.runpod.net/v1` |
| Auth | RunPod API key as Bearer (the worker ignores `VLLM_API_KEY`) | vLLM `--api-key` (our own key), since the proxy URL is public |
| Limits | 2000 requests / 10 s, 400 concurrent on `/openai/*` | Cloudflare proxy cuts a request at **100 s** (error 524): answers must stream |
| Lifecycle the app controls | Warm-up ping; optionally min workers 0↔1 | Start, stop, auto-stop after idle |
| Risk | Cold start in the middle of a chat | A forgotten running pod costs money all night |

**Recommendation:** Serverless first (phase 1), Pod second (phase 3). Both share the same chat
connector (OpenAI-compatible); they differ only in URL, auth and lifecycle.

## Connectors

Four, each a small module under `backend/app/runpod/`:

1. **Inference** (`inference.py`): `ChatOpenAI` with `base_url`, `api_key`, `model` = the served
   model name, `max_tokens`, `temperature`, timeouts. Tool calling needs vLLM started with automatic
   tool choice and the parser matching the model family (`hermes` for Qwen, `llama3_json` for
   Llama 3, `mistral` for Mistral). Streaming as for Ollama.
2. **RunPod management** (`control.py`): RunPod REST API v2 (`https://api.runpod.io/v2`; v1 is
   retired) with `RUNPOD_API_KEY` as Bearer:
   - pods: `POST /v2/pods` (create), `GET /v2/pods/{id}` (status, hourly `cost`, `runtime`),
     `POST /v2/pods/{id}/action` with `start` / `stop` / `restart` / `terminate`. Status goes
     PROVISIONING → STARTING → RUNNING, and EXITED when stopped (disk kept, only the volume billed).
     RUNNING does not mean vLLM has loaded the model, so readiness is `GET /v1/models` on the pod.
   - serverless: `POST /v2/serverless` (create); `GET https://api.runpod.ai/v2/{id}/health`
     (workers and queue) on the inference host.
   - `GET /v2/catalog/gpus` for the GPU list and serverless pool ids.
   - Rate limits come back in `RateLimit` headers (for example 180/min); the client honours them
     and `Retry-After` on 429. Errors 400 (no capacity: try the next GPU), 402 (balance too low),
     409 (wrong state or tier limit) become plain messages in the GUI.
3. **Hugging Face Hub** (`hf.py`): check a repo id before deploying: exists, gated or private (needs
   a token), size of the weights, parameter count, architecture, quantization, whether it has a chat
   template and a tool-calling template. Gives the form a VRAM estimate and a GPU suggestion. Plain
   HTTPS to the Hub API with `httpx`, so no `huggingface_hub` package.
   Tool parser suggestion by family: `hermes` (Qwen 2.5/3), `qwen3_coder`, `llama3_json`,
   `llama4_json`, `mistral`, `deepseek_v3`, `granite`, `phi4_mini_json`; reasoning parser `qwen3` or
   `deepseek_r1` for thinking models.
4. **Health and cost** (`status.py`): one status per deployment, cached for a few seconds:
   `ready` / `cold` (serverless, no worker up) / `starting` / `stopped` / `error`, plus cost per hour
   and this month's spend. Feeds the picker, the settings page and the cold-start message in chat.
   RunPod's billing and metrics endpoints are not confirmed yet, so cost is counted app-side: pod
   `cost` per hour × running time, serverless per-second GPU price × worker time (approximated by
   request time plus the idle timeout). Checked against the RunPod bill after the first month.

## Settings

Secrets stay in `backend/.env`, as the standing rules require; the GUI only shows whether each is
set. Everything else is stored in Postgres (a `runpod_deployments` table) so the GUI can edit it
without a restart. A `runpod_models.yaml` seed file is read at startup if present, for setups
without a database.

### Secrets (`.env`, names go in `.env.example`)

| Variable | Used for |
|---|---|
| `RUNPOD_API_KEY` | Management API, and the Bearer token for serverless inference. A key restricted to the needed scopes if RunPod allows it. |
| `HF_TOKEN` | Only for gated or private models, for the Hub check. On RunPod it is stored once as a RunPod secret and referenced from the endpoint / pod env (`{{ RUNPOD_SECRET_hf_token }}`), so the app never sends it. |
| `RUNPOD_POD_API_KEY` | Pod mode: the `--api-key` vLLM requires, since the proxy URL is reachable by anyone. Generated by the owner. |

### Per deployment (Postgres, edited in the GUI)

**Connection**

| Setting | Mode | Default | Notes |
|---|---|---|---|
| Name, label | both | | `qwen-ft-7b`, "My Qwen fine-tune" |
| Hosting | both | serverless | serverless / pod |
| Endpoint id | serverless | | Paste an existing one, or filled in when the app creates it |
| Pod id, port | pod | port 8000 | Same |
| Served model name | both | HF repo id | What vLLM answers to (`model` in the request) |
| Base URL | both | derived | Shown read-only; an override field for other OpenAI-compatible hosts |

**Model** (used when the app creates or updates the endpoint / pod; read-only for one connected
as-is)

| Setting | Default | Notes |
|---|---|---|
| Hugging Face repo id, revision | | `org/model`, branch or commit |
| Gated / private | detected | Requires `HF_TOKEN` |
| Quantization | detected | none / awq / gptq / fp8 / bitsandbytes |
| Max context length | from model, capped | Drives the chat history budget, as `OLLAMA_NUM_CTX` does locally |
| dtype | auto | |
| GPU memory utilization | 0.95 (worker default) | |
| Tool calling | on, parser from model family | Off = chat-only model; the agent's tools are not bound |
| Chat template override | none | `CUSTOM_CHAT_TEMPLATE`, for fine-tunes without a template |
| Extra vLLM flags | none | `VLLM_EXTRA_ARGS`; any `vllm serve` flag also works as an upper-case env var |
| Reasoning parser | none | For thinking models, so thinking does not leak into the answer |

**Compute**

| Setting | Mode | Default | Notes |
|---|---|---|---|
| GPU types, in priority order | both | suggested from the VRAM estimate | With price per hour |
| GPU count | both | 1 | |
| Cloud type | both | secure | secure / community |
| Container disk, volume | both | sized from the weights | A network volume caches the weights, which shortens cold starts |
| Region / data centre | both | any | Must match the network volume |
| Workers min / max | serverless | 0 / 1 | RunPod's default max is 3. min 1 keeps one warm, at full cost |
| Idle timeout | serverless | 60 s | RunPod default 5–10 s. The worker is billed while idle but a message in that window has no cold start; a chat's next turn usually comes within a minute |
| Execution timeout | serverless | 600 s | |
| Init timeout | serverless | 1200 s | Model download and load; RunPod default 420 s is short for a first pull |
| Scaling | serverless | request count, 1 | RunPod recommends request-count scaling for LLMs |
| FlashBoot | serverless | on | Off by default through the API, on in the console |
| Auto-stop after idle | pod | 30 min | App-side: the app stops the pod after no chat turn for this long |
| Hard stop | pod | 4 h after start | RunPod's own `stopAt`, so a pod stops even if the app is down |
| Image | pod | `vllm/vllm-openai` | Command `--model … --port 8000 --api-key …`, port `8000/http` (to verify on the first pod) |
| Start on first message | pod | ask | ask / automatic / never |

**In chat**

| Setting | Default | Notes |
|---|---|---|
| Temperature, max output tokens | 0.7 / 4000 | |
| Cold-start policy | wait up to 180 s | Then: show "still starting" and keep waiting, or answer locally this turn |
| Documents allowed | per chat | Reuses the hybrid `cloud_documents` switch |
| Price | from the API | Manual override; serverless per second, pod per hour |
| Budget | shares `CLOUD_BUDGET_USD` | Or its own (open decision) |

## GUI

Phone first, like the rest of the app.

### 1. Settings page (new): `/settings`, section "Cloud GPU (RunPod)"

Reached from a gear icon in the header. One card per deployment:

```
┌──────────────────────────────────────┐
│ My Qwen fine-tune         ● Ready    │
│ Serverless · A40 48 GB · $0.00044/s  │
│ This month: $3.12                    │
│ [Test] [Warm up] [Edit] [⋯]          │
└──────────────────────────────────────┘
[+ Add a RunPod model]
API key: ✓ set   HF token: ✗ not set
```

Status chip: Ready (green), Cold (grey), Starting (amber, with seconds), Stopped, Error (with the
message). A pod card has [Start] / [Stop] instead of [Warm up], and the auto-stop countdown.

### 2. Add / edit form

Two paths at the top:

- **Connect existing**: paste an endpoint or pod id. The app reads the rest from RunPod (model,
  GPU, workers) and shows it read-only. Then only the "In chat" settings. Shortest way to a working
  chat.
- **Create on RunPod**: the app creates the endpoint or pod. Four steps:
  1. **Hosting**: serverless / pod; key status; [Test connection].
  2. **Model**: HF repo id → [Check] shows parameters, weight size, gated, quantization, chat and
     tool templates, a VRAM estimate and a warning when tools are unlikely to work.
  3. **Compute**: GPU list filtered to what fits, with price per hour; serverless workers and
     timeouts, or pod disk and auto-stop. A cost line: "≈ $0.69/h while a worker runs".
  4. **In chat**: context, temperature, tools, cold-start policy, budget.

[Save] stores the settings; [Save and deploy] also calls RunPod, then shows progress until the
first test answer comes back.

### 3. Model picker in the header

A "Cloud GPU" group under the Ollama models, with each deployment's status. Choosing a stopped pod
asks: "Start pod? ≈ $0.69/h, about 4 minutes."

### 4. Per-chat Cloud mode

The hybrid mode dropdown lists RunPod models next to Claude: "Cloud: My Qwen fine-tune".

### 5. In the chat

- While cold: "Waking the RunPod worker… 42 s" in place of the typing indicator.
- Answer badge: "☁ My Qwen fine-tune · 18 s GPU · ≈ $0.008".

## Backend API

| Method and path | Does |
|---|---|
| `GET /api/runpod/deployments` | List with status |
| `POST /api/runpod/deployments` | Add (connect existing, or save a draft to create) |
| `PUT` / `DELETE /api/runpod/deployments/{id}` | Edit; remove from the app (asks separately whether to delete on RunPod too) |
| `POST /api/runpod/deployments/{id}/test` | Connection check and a one-line completion |
| `POST /api/runpod/deployments/{id}/deploy` | Create or update on RunPod |
| `POST /api/runpod/deployments/{id}/start`, `/stop` | Pod lifecycle |
| `POST /api/runpod/deployments/{id}/warm` | Serverless: start a worker ahead of the first message |
| `GET /api/runpod/deployments/{id}/status` | Status and cost |
| `POST /api/runpod/hf/check` | Hub check for `{repo, revision}` |
| `GET /api/runpod/gpu-types` | GPU list with VRAM and prices |
| `GET /api/runpod/secrets` | Which secrets are set (booleans only) |

## Safety and cost guardrails

- **Who may change settings:** the chat is reachable from the internet through
  `chat.homelabx.dev` (Authentik). Starting GPUs costs money, so the write endpoints need a guard
  beyond the shared login (open decision).
- **Keys:** never in the database, the repo, logs or API responses. The pod's vLLM key protects the
  public proxy URL.
- **Runaway cost:** pod auto-stop, RunPod's `stopAt` as a hard limit, the monthly budget, a daily
  check that stops any pod the app started and left running, a warning in the header while a pod
  runs. Note: RunPod lowers an unused endpoint's max workers to 2 after 7 days and 0 after 14; the
  status shows that as "scaled down by RunPod".
- **Privacy:** a chat routed to RunPod sends its history to RunPod's machines. Same rules as Claude:
  only in Cloud or Auto mode, documents only when allowed per chat, every answer labelled.
- **Failures:** a timeout, cold start beyond the policy, or vLLM error falls back to the local model
  with a note. Pod turns always stream, because the proxy cuts a silent request at 100 s; tool
  calls (which are not streamed) must finish within that.
- **Ollama and AI-1 unaffected:** RunPod turns do not use AI-1's GPU.

## Tests

- **Backend, offline:** settings validation, URL derivation per mode, the RunPod and Hub clients
  against recorded responses, status mapping, cold-start policy, cost calculation, fallback,
  secrets never returned. RunPod and the Hub are mocked.
- **Frontend:** settings cards, the form steps and their validation, picker group, cold-start
  message, badge.
- **Live, short and cheap:** one small model (for example a 1–3B instruct model) on the smallest
  GPU: connect, cold start time, a few turns with and without tools, scale to zero; then the
  owner's model. The tool-calling check reuses the model-compare harness.

## Phases

| # | Work | Result |
|---|---|---|
| 1 | Serverless connector: `provider: runpod` in `cloud_models.yaml`, `ChatOpenAI` on the endpoint, cold-start wait and message, per-second cost in the usage log | A pasted endpoint id answers in Cloud mode (config files only, no GUI yet) |
| 2 | `runpod_deployments` table, settings page, "Connect existing" form, test, status, picker group | Set up and watch it from the phone |
| 3 | Pod mode: proxy URL, vLLM key, start / stop, auto-stop, running-pod warning | Pods usable safely |
| 4 | "Create on RunPod": Hub check, GPU list, create endpoint / pod | No RunPod console needed |
| 5 | Docs, CHANGELOG, `.env.example`, runbook | Release 1.14.0 |

## Still to confirm in RunPod's docs or on a first endpoint

- The `/health` response fields, and the billing and metrics endpoints (for real cost figures).
- Tool calls through `/openai/v1/chat/completions` with `ENABLE_AUTO_TOOL_CHOICE` set: the docs say
  only "depends on the model".
- The vLLM image and command for a pod, and long streams through the pod proxy.

## Open decisions

1. **Hosting:** serverless first, then pod (recommended), or only one of them?
2. **The model:** which Hugging Face repo (and is it gated or private)? Its size decides the GPU and
   the price, and its family the tool parser.
3. **Where it appears:** per-chat Cloud mode like Claude (recommended) and also the header picker,
   or only one?
4. **Create from the app:** "Connect existing" only at first (recommended; you create the endpoint
   in the RunPod console), or "Create on RunPod" from phase 2?
5. **Who may change settings and start GPUs** behind the public login: an admin flag, LAN only, or
   anyone who can log in?
6. **Budget:** share `CLOUD_BUDGET_USD` with Claude, or a separate RunPod budget, and how much?
7. **Dependency:** declare `httpx` (already installed through other packages) directly in
   `pyproject.toml`. No other new packages planned.
