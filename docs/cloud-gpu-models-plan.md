# Cloud GPU models (RunPod and other OpenAI-compatible endpoints): implementation plan

**Status:** plan, not started. Written 2026-12-10 for a new chat session to pick up.
**Branch:** `cloud-gpu-plan` (this file only). Build on a new feature branch, `cloud-gpu-models`, from `main`.
**Target release:** 1.14.0.

## Why

Local models on AI-1's RTX 3060 (12 GB) are capped by compression, and the benchmarks show it:

- qwen3.6 35B-A3B at ~2-bit is the best local chat model: 47–49/59 questions, every tool call right, 55 tok/s.
- Less-compressed builds are more accurate, but they invent tool results or run slowly here:
  - Qwen4 Balanced on Strata scored 56/59, but invented results in 2 of 14 tool cases and writes at 20 tok/s;
  - qwen3.6 at 4-bit writes 8–12 tok/s on AI-1's CPU.

  See `backend/evals/model_compare/results/README.md` on branch `model-compare`.
- A rented cloud GPU, for example an RTX PRO 6000 with 96 GB, runs the same open models at 8-bit or full precision, with no compression losses.

The chatbot's hybrid mode already hands turns to a cloud model (Claude), with approval, a monthly budget and document-sharing rules. This plan adds **OpenAI-compatible endpoints** as a second kind of cloud model, so a RunPod endpoint serving an open model appears beside Claude.

## Decisions for the owner (Alex), before building

| # | Question | Options | Suggested default |
|---|---|---|---|
| D1 | RunPod mode | **Serverless** (pay per second while running, scales to zero, cold starts); **Pod** (an always-on server billed per hour) | Serverless, flex workers, max 1 worker |
| D2 | First model | qwen3.6-35B-A3B at FP8 (~36 GB) or BF16 (~70 GB); Qwen4-35B-A3B at FP8; others later | qwen3.6 FP8: same family as local, known to call tools well |
| D3 | GPU class | 48 GB (A6000/A40, ~$1.22/h flex), 80 GB (A100/H100), 96 GB (RTX PRO 6000; serverless availability unconfirmed) | the smallest class that fits the model plus 32K context |
| D4 | Budget | Today the app has one monthly limit for all cloud use (`CLOUD_BUDGET_USD`, $10); RunPod also has account spend limits | Raise to $20; set a RunPod spend limit too |
| D5 | Keeping a worker warm | 0 active workers (cold starts of tens of seconds to minutes) or 1 active worker (billed 24/7) | 0; check the cold-start time first (phase 4) |
| D6 | Which chats may use it | Same as Claude: Local / Auto (ask first) / always this model, per chat. Documents and reference photos only with the chat's Docs box | as for Claude |
| D7 | Other providers through the same door | OpenRouter, DeepSeek API, a vLLM Pod, a vLLM on a future second GPU at home | design for any OpenAI-compatible URL; configure RunPod only |

## What exists today (main at 1.13.2)

**`backend/app/cloud/`**

- **`models.py`:**
  - `cloud_models.yaml` holds the entries: name, label, provider, model, api_key_env, effort, max_tokens, price_per_mtok;
  - `available_models()` filters to `provider == "anthropic"`;
  - `default_model()` (`CLOUD_MODEL` or the first) is the only model the UI and routing know;
  - `make_chat_model()` builds a `ChatAnthropic`.
- **`usage.py`:** a `cloud_usage` table (one row per answer: model, tokens, cost_usd) and `month_total()` against `CLOUD_BUDGET_USD`.
- **`routes.py`:** `GET /api/cloud` returns `{configured, model, budget_usd, month_spent_usd}` for the single default model.
- **`history.py`:** what a cloud model sees. Earlier turns go as text only; the current turn with its tool calls.

**`backend/app/add_langgraph_route.py`**

- **`decide_route()`:** chat mode (local/auto/cloud from `chat_threads.cloud_mode`), the `escalate` flag, budget check, then `route = {answer_with, cloud_model, cloud_label, ...}`.
- **Streaming:** `is_streamed_delta()` treats a chunk as a cloud delta only when the provider is `anthropic`.
- **Failures:** `is_cloud_failure()` and `cloud_failure_note()` are written against `anthropic.*` exceptions. On a cloud failure the turn falls back to the local model with a note.
- **Usage:** `record_cloud_turn()` logs usage and emits the `cloud_answer` badge (model, tokens, cost).
- **Reference photos:** they go to the cloud model only with Docs, via `route["reference_images"]`. `agent._attach_images()` builds **Anthropic** image blocks.

**`backend/app/langgraph/agent.py`**

- **Model per step:** `make_model_selector()` picks `cloud_models.make_chat_model(route["cloud_model"])` for cloud turns.
- **Prompt:** `cloud_prompt()` builds the cloud view.
- **Tools:** `tools_for()` drops `escalate` and, without Docs, the document tools.

**Elsewhere**

- **`backend/app/tools/builtin/escalate.py`:** the escalate tool exists when `default_model()` exists.
- **`backend/app/chats/store.py`:** `chat_threads.cloud_mode` and `cloud_documents`.
- **`frontend/components/cloud/HybridControls.tsx`:** one select with Local only / Auto (ask before *label*) / *label*, and a Docs checkbox. `lib/hybrid.ts` sends `mode`, `allowCloudDocuments` and `escalate` with each request.
- **`frontend/components/cloud/CloudCards.tsx`:** the escalation card and the cloud badge.
- **Dependencies:** `langchain-openai` 1.4.1 is **already a dependency**, so no new package is needed.

## Design

### 1. Configuration: one entry per cloud model

`backend/cloud_models.yaml` gains a provider `openai_compatible`:

```yaml
- name: runpod-qwen36-fp8
  label: Qwen3.6 FP8 (RunPod)
  provider: openai_compatible
  model: qwen3.6-35b-a3b-fp8          # vLLM's --served-model-name
  base_url_env: RUNPOD_QWEN36_BASE_URL  # https://api.runpod.ai/v2/<endpoint-id>/openai/v1
  api_key_env: RUNPOD_API_KEY
  max_tokens: 4000
  temperature: 0.7                      # or omit for the server default
  extra_body:                           # passed through to vLLM
    chat_template_kwargs: {enable_thinking: false}
    top_p: 0.8
    top_k: 20
  timeout_seconds: 600                  # first token after a cold start
  vision: false                         # true when the served model takes images
  pricing:
    per_gpu_hour: 1.22                  # RunPod flex rate of the endpoint's GPU class
```

- **Secrets and endpoint URLs** stay in the gitignored `backend/.env`. The base URL carries the endpoint id, so it goes there too: the repo is public. Add the variable names to `.env.example` and ask Alex to set the values.
- **Pricing:** either `price_per_mtok` (Claude) or `pricing.per_gpu_hour` (RunPod), one of the two.

### 2. Backend

1. **`cloud/models.py`**
   - `CloudModel` gains: `base_url_env`, `temperature`, `extra_body`, `timeout_seconds`, `vision`, `per_gpu_hour`.
   - **Availability:** `available` requires the base URL variable as well as the key, for openai_compatible entries.
   - **`available_models()`:** every provider, not only anthropic.
   - **`make_chat_model()`:** branch on the provider:
     ```python
     ChatOpenAI(model=..., base_url=os.environ[spec.base_url_env], api_key=os.environ[spec.api_key_env],
                max_tokens=..., temperature=..., timeout=spec.timeout_seconds, max_retries=1,
                stream_usage=True, extra_body=spec.extra_body)
     ```
   - **`cost()`:** per token when `price_per_mtok` is set. Otherwise `per_gpu_hour × seconds / 3600`, with the turn's wall-clock seconds passed in. This is an estimate: RunPod bills worker time, including cold start and idle timeout. The badge says "≈".
   - **`by_name()`:** a new helper; keep `default_model()`.
2. **Per-chat choice of cloud model**
   - **Database:** `chat_threads.cloud_model TEXT NULL`, an `ALTER ... ADD COLUMN IF NOT EXISTS` in `chats/store.py`. NULL means the default.
   - **Request:** `ChatRequest.cloudModel: Optional[str]`, stored like `mode` in `decide_route()`.
   - **Routing:** `decide_route()` resolves the chat's model with `by_name()`, falling back to `default_model()`. It refuses unknown or unavailable names with a note, then answers locally.
   - **Status:** `GET /api/cloud` → `{configured, models: [describe()...], default, budget_usd, month_spent_usd}`. Keep `model` for one release, so an older frontend still works.
   - **Chat endpoint:** `GET /api/chats/{id}` returns `cloudModel`, and `PATCH` accepts it.
3. **Streaming and badges**
   - **`is_streamed_delta()`:** true for `ls_provider in {"anthropic", "openai"}`. Better: compare against the route's provider, held in config, as `route["cloud_provider"]`.
   - **`record_cloud_turn()`:**
     - takes the measured seconds;
     - reads tokens from `usage_metadata`, which vLLM returns with `stream_usage`;
     - computes the cost from the pricing basis;
     - writes `cloud_usage`: add a `seconds` column (`ADD COLUMN IF NOT EXISTS`) and a `billing` column (`'tokens'` or `'gpu_seconds'`).
4. **Failures and fallback**
   - **`is_cloud_failure()`:** also true for `openai.APIError` (connection, timeout, 401/403, 404, 429, 5xx). Exclude `openai.BadRequestError`, as is done for Anthropic.
   - **`cloud_failure_note()`:** gets matching messages:
     - "the cloud GPU did not answer in time (cold start?)";
     - "the endpoint rejected the API key";
     - "no worker available".
   - **Unchanged:** the fallback to the local model.
5. **Reference photos**
   - **Builder by provider:** `_attach_images()` builds blocks by provider. Anthropic keeps base64 `image` blocks; OpenAI-compatible gets `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`.
   - **Vision models only:** images go only when `spec.vision` is true, else none. The reference block still lists photo names.
6. **Escalate tool and auto mode**
   - **Unchanged:** the escalate tool exists while any cloud model is available. "Auto" asks before the chat's chosen cloud model, or the default.
7. **Cold-start awareness** (optional, phase 3)
   - **Health check:** RunPod serverless reports worker state at `GET https://api.runpod.ai/v2/<id>/health` (`workers.idle`, `workers.running`, `jobs.inQueue`).
   - **"Waking" note:** before a RunPod turn, if no worker is idle or running, the stream starts with "_Waking the cloud GPU (cold start, up to a few minutes)…_". The heartbeat already keeps the stream alive.
   - **Warm-up:** optionally, a warm-up request when a chat switches to that model.

### 3. Frontend

- **`lib/hybrid.ts`:**
  - `CloudStatus` gains `models[]` and `default`;
  - the per-chat state gains `cloudModel`;
  - `requestFields` sends `cloudModel`;
  - `fetchChatHybrid` and `saveChatHybrid` carry it.
- **`HybridControls.tsx`:**
  - **One cloud model:** keep the current select.
  - **Several:** a second select, "which cloud model", shown when the mode isn't "Local only". Its options are the models' labels, defaulting to the backend's default.
  - **Phones:** keep the narrow layout; reuse the existing classes and wrap.
- **`CloudCards.tsx`:**
  - the badge shows the model label, and cost as "≈ $0.004 (12 s GPU)" for GPU-second billing;
  - the escalation card names the chosen model.
- **Tests:** vitest for the select, the request fields and the badge formatting.

### 4. RunPod side (Alex, in the RunPod console; not in this repo)

1. **Network volume:** in the data centre with the chosen GPU class. Download the model weights to it once, e.g. `Qwen/Qwen3.6-35B-A3B-FP8`, or whichever repo D2 picks.
2. **Serverless endpoint:** from the Hub's **vLLM worker**.
   - **Model:** the model path on the volume, or the HF id; `--served-model-name` as in the YAML.
   - **Context:** `MAX_MODEL_LEN=32768`.
   - **Tool calling:** `ENABLE_AUTO_TOOL_CHOICE=true`, and `TOOL_CALL_PARSER` as vLLM's docs say for the model (Qwen3.x: `hermes` or `qwen3_coder`; check the model card).
   - **Template:** the reasoning parser or chat template defaults as the model card advises.
   - **Workers and costs:** max workers 1, active workers 0 (D5), idle timeout ~5 min, FlashBoot on, a spend limit on the account.
3. **Credentials:**
   - **API key:** create a RunPod API key scoped to this endpoint, if possible, and put it in `backend/.env` as `RUNPOD_API_KEY`.
   - **Base URL:** `RUNPOD_QWEN36_BASE_URL=https://api.runpod.ai/v2/<endpoint-id>/openai/v1`.
4. **Smoke test** from ai-2: `curl $BASE/models` and one chat completion with a tool. Do it without printing the key: read it into the request from the environment of a short script, never echo it.

**Pod alternative (D1):** a Pod running `vllm serve ... --api-key <key> --enable-auto-tool-choice --tool-call-parser ...`. It's reached through RunPod's HTTPS proxy URL. Same YAML; billing is per hour (`per_gpu_hour` with wall-clock time is then misleading). Start and stop the Pod by hand or with `runpodctl`.

### 5. Privacy and security

- **Same rules as Claude:** chats in local mode never leave the homelab. Earlier turns go as text only. Documents, search results and reference photos go only with the chat's Docs box.
- **Data leaving home:** the chats themselves go to RunPod. For serverless, prompts sit in RunPod's job queue while being processed. Mention that on the release notes and in the UI tooltip.
- **No secrets in the repo:** keys and the endpoint URL live in `.env` only. The secret-scan pre-commit hook must pass, and must never be bypassed.
- **Not touched:** AI-1. Nothing in this feature uses AI-1's GPU, so no GPU coordination with the AI-1 agent is needed, except for the local fallback, which already works.

## Phases

| # | Work | Done when |
|---|---|---|
| 0 | D1–D7 decided; RunPod endpoint created by Alex; smoke test from ai-2 (models list, one tool call) | an OpenAI-compatible call with a tool succeeds |
| 1 | Backend provider: config fields, `ChatOpenAI` branch, availability, errors and fallback, streaming flag, costs by GPU-seconds, usage columns; tests with a mocked OpenAI server | unit tests pass; one live turn through the route |
| 2 | Per-chat cloud model: DB column, request field, `/api/cloud` list, chat GET/PATCH; frontend select, badge, escalation card; vitest | in a browser on the :3100 test copy with a fake backend, two cloud models are selectable |
| 3 | Cold start: health check, "waking" note, timeouts; vision images for OpenAI-compatible models | a cold turn shows the note and completes |
| 4 | Benchmark the endpoint with the harness (branch `model-compare`; its `openai:` backend already exists; add `--api-key-env` for the bearer token): speed incl. cold start, 59 questions, tools ×2 with reply text | a results table against qwen3.6 local and Claude |
| 5 | Docs (backend README hybrid section, `.env.example`), CHANGELOG, runbook (agentic-ai-runbook: new env vars, RunPod setup notes), release 1.14.0 via dev → main with Alex's OK, deploy | live, one Claude turn and one RunPod turn checked |

## Tests

- **Backend** (offline; OpenAI-compatible server mocked with `httpx.MockTransport` or a FastAPI stub):
  - YAML loading for both providers;
  - availability needing the key and the URL;
  - `make_chat_model` building `ChatOpenAI` with `extra_body` and timeout;
  - `is_cloud_failure` for `openai` exceptions, and the fallback note;
  - streaming deltas counted once;
  - cost by tokens and by GPU-seconds;
  - the per-chat model stored and restored;
  - unknown model → local plus a note;
  - images as `image_url` only for vision models;
  - `/api/cloud` listing.
- **Frontend:** the model select appears only with 2+ models; `cloudModel` is sent; the badge shows "≈" GPU-second costs.
- **Live, short:**
  - one Claude turn and one RunPod turn;
  - a turn with a tool call (current_time);
  - a cold-start turn, timed;
  - a failed endpoint (wrong key in a test env) → local fallback with a note.

## Risks

- **Cold starts:** a 36–70 GB model from a network volume can take one to several minutes. Measure in phase 4; if they're too slow, D5 (an active worker) or a Pod.
- **Tool-call parser:** vLLM needs the right parser and template per model. A wrong one gives tool calls as plain text, which is the failure we saw locally. The phase-0 smoke test covers it.
- **Cost estimate vs. bill:** GPU-second costs are estimated from wall-clock time and miss idle-timeout seconds. Compare with RunPod's billing after a week, and adjust the factor if needed.
- **GPU availability:** a network volume pins the endpoint to one data centre. Choose one with good supply of the GPU class.
- **Thinking models:** with `enable_thinking: false` in `extra_body`, check in phase 4 that no reasoning leaks. The harness records it.

## Cost picture (from the 2026-12-09 research; check the console)

| Setup | Rate | Example |
|---|---:|---|
| Serverless flex, 48 GB class | ~$1.22/h while running | 30 turns/day × ~40 s ≈ $12/month, plus cold starts |
| Serverless flex, 80 GB class (A100) | ~$2.72/h | ≈ $27/month at the same use |
| Pod, RTX PRO 6000 96 GB, Secure Cloud | ~$2.69/h | 2 h/day ≈ $160/month |
| Network volume | $0.07/GB/month | 70 GB ≈ $5/month |
| Claude Sonnet 5.5 (today) | per token | ~$0.013 per short question |

## Starting in a new chat

- **Read first:**
  - this file;
  - `backend/app/cloud/*.py`;
  - `decide_route`, `is_cloud_failure`, `record_cloud_turn` and `is_streamed_delta` in `backend/app/add_langgraph_route.py`;
  - `make_model_selector`, `cloud_prompt` and `_attach_images` in `backend/app/langgraph/agent.py`;
  - `frontend/components/cloud/*`, `frontend/lib/hybrid.ts`.
- **Workflow:** worktree `/opt/ai-agent-lab/worktrees/ai-assistant-ui-hybrid`, new branch `cloud-gpu-models` from `main`.
  - Backend tests: `cd backend && .venv/bin/python -m pytest -q -p no:warnings tests/`.
  - Frontend: `npx vitest run`, `npx tsc --noEmit`, `npx eslint`.
  - Browser checks: on the :3100 test copy with a fake backend, never `next build` in the live checkout.
- **Standing rules:**
  - commit and push after every commit;
  - no secrets in the repo;
  - no new packages without asking (none expected);
  - announce restarts;
  - releases to main only with Alex's OK.
