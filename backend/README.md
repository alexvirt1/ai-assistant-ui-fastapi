# Backend — LangGraph agent on FastAPI

A LangGraph ReAct agent served over FastAPI, streaming to an assistant-ui
frontend via [assistant-stream](https://github.com/assistant-ui/assistant-ui).
The model is a local Ollama model (`qwen3:8b` by default); tools come from an
auto-discovering registry under `app/tools/`.

For the project-level overview and the frontend, see the [root README](../README.md).

## Layout

```
backend/
├── app/
│   ├── server.py              # FastAPI app, lifespan, entrypoint (uvicorn :8000)
│   ├── add_langgraph_route.py # POST /api/chat — LangGraph <-> assistant-stream bridge
│   ├── langgraph/agent.py     # model + create_react_agent graph
│   ├── chats/                 # chat registry, history replay, PDF export
│   │   ├── export.py          #   transcript -> PDF (fpdf2)
│   │   ├── pdf_math.py        #   LaTeX for the PDF: SVG display math, text inline math
│   │   └── fonts/             #   bundled DejaVu fonts (with licence)
│   ├── documents/             # upload, indexing, retrieval, map-reduce summaries
│   ├── models/                # model roles, Ollama inventory, chat-model selection
│   └── tools/                 # tool registry (see root README for the full map)
├── .env.example               # copy to .env
├── mcp_servers.example.yaml   # copy to mcp_servers.yaml to add MCP servers
└── rest_tools.example.yaml    # copy to rest_tools.yaml to add REST tools
```

## Running

```bash
poetry install
poetry run python -m app.server      # serves 0.0.0.0:8000
```

Poetry is configured with `virtualenvs.in-project`, so dependencies land in
`backend/.venv`. For development with auto-reload, or to run a second instance
alongside one already on port 8000:

```bash
.venv/bin/uvicorn app.server:app --host 127.0.0.1 --port 8001 --reload
```

`load_dotenv()` is called without `override=True`, so a variable already
present in the real environment wins over the same key in `.env`. That matters
when the app runs under systemd with an `Environment=` or override file — the
unit's value takes precedence, and a manual shell run falls through to `.env`.

## Tests

```bash
poetry run pytest
```

The suite is **offline by design** — no Ollama VM, no Postgres, no outbound
HTTP — so it runs in under half a minute and needs nothing configured. Most of
that time is the PDF tests, which build real PDFs and read them back with
pypdf. It covers the
pure logic where the subtle bugs have actually been: model role resolution and
fallback, the history-trimming window, tool registration and self-disabling, and
REST tool construction with `{arg}` / `${ENV_VAR}` interpolation.

Anything needing a live model, the VM, or a real HTTP endpoint stays a manual
check (`python -m app.models`, or a second backend on port 8001) rather than
being mocked into the suite.

Two conventions worth keeping. `conftest.py` clears `OLLAMA_MODEL`,
`ENABLED_TOOLS`, `MODELS_CONFIG` and `REST_TOOLS_CONFIG` for every test, so a
developer's `.env` cannot change the result. And the trimming tests sweep a
range of token budgets rather than asserting at one: a single budget can land on
a safe boundary by luck and pass even when the guard being tested is gone —
which is exactly what happened while writing them.

## Configuration

Copy `.env.example` to `.env`. The model and server variables:

| Variable | Effect |
| --- | --- |
| `OLLAMA_MODEL` | Model name (default `qwen3:8b`). |
| `OLLAMA_BASE_URL` | Ollama endpoint. |
| `OLLAMA_NUM_CTX` | Context window passed to the model (`.env.example`: `24576`). `qwen3:8b` needs about 6.7 GB at `24576` and 7.3 GB at `32768`; both fit a free 12 GB GPU, and `24576` leaves more room next to ComfyUI. Check that `ollama ps` shows 100% GPU: a model loaded while the GPU was busy stays partly on the CPU until it is unloaded. |
| `HISTORY_MAX_TOKENS` | Token budget for conversation history (defaults to a third of `OLLAMA_NUM_CTX`, so the two scale together). |
| `OLLAMA_KEEP_ALIVE` | How long the VM holds a model in memory (default `30m`). |
| `MODELS_CONFIG` | Path to the model-roles YAML (default `backend/models.yaml`). |
| `DATABASE_URL` | When set, enables per-thread conversation persistence. |
| `CHECKPOINTER_POOL_SIZE` | Maximum connections in the checkpointer's pool (default `5`). |

Tool-related variables (`ENABLED_TOOLS`, provider API keys, YAML config paths)
are documented in the [root README](../README.md).

### Hybrid mode

A turn can be answered by a cloud model instead of the local one. Configured in
`cloud_models.yaml` (Claude Sonnet 5.5, via `langchain-anthropic`); a model is offered only when
its key variable (`ANTHROPIC_API_KEY`) is set. The code is in `app/cloud/`.

| Chat mode | Who answers |
| --- | --- |
| `local` (default) | The local model, as before. |
| `auto` | The local model, which may call `escalate`; the chat shows an approval card, and "Ask" sends the next turn to the cloud model. |
| `cloud` | The cloud model, every turn. |

A cloud turn runs the same agent loop and tools. Earlier turns are sent as text only, without
their tool results, trimmed to `CLOUD_HISTORY_MAX_TOKENS` (8000). Attached documents and
`search_document` are given to the cloud model only when the chat allows it. Usage and cost go to
the `cloud_usage` table; over `CLOUD_BUDGET_USD` (10) a month, or without a key, turns stay local
with a note. The mode and document permission are stored per chat (`PATCH /api/chats/{id}` with
`mode`, `allowCloudDocuments`).

| Endpoint | |
| --- | --- |
| `GET /api/cloud` | Whether a cloud model is configured, its price, the budget and this month's spend. |
| `GET /api/chats/{id}` | One chat's summary, including its mode. |

`evals/hybrid_modes` compares local, consult, hand-over and auto on the self-judgment questions;
`--dry-run` prints the cost estimate.

### Images

Text-to-image runs on ComfyUI (`COMFYUI_BASE_URL`), through the
`generate_image` tool; the code is in `app/images/`. The workflows for each
model are built in Python (`comfyui.py`), and a model is offered only when
ComfyUI has its files and nodes. The GPU is shared with Ollama, so the chat
model is unloaded before an image and reloaded after the last one of a batch,
once ComfyUI has released its memory. Another client's job on ComfyUI makes the
request fail at once instead of queueing.

**Nothing is left on the GPU host.** The workflows end in `SaveImageWebsocket`.
Each job opens ComfyUI's websocket with its own client id
(`ai-assistant-ui-<job>`) before queueing, and receives the PNG as a binary
frame; no file is written. Afterwards the job is deleted from ComfyUI's history,
so the prompt does not stay in its memory. The stored PNG is then the only
copy, and `DELETE /api/images/{id}` removes it for good.

**Handing the GPU back.** After the last image of a batch, the chat model is
preloaded only once the card has `IMAGE_HANDBACK_FREE_BYTES` (9.5 GB) free for
other processes, measured as `vram_free - torch_vram_free` from ComfyUI's
`/system_stats`. If it still lands partly on the CPU, it is unloaded and loaded
once more.

**Self-heal.** Before a local chat turn, if the chat model is resident but
partly on the CPU (something else, such as another ComfyUI client, left a
model on the GPU), the app frees ComfyUI, waits for the hand-back threshold
and reloads the chat model once, logging "chat model was partly on CPU". It
does nothing during AI-1's reservation, during our own image jobs, while
another client's ComfyUI job runs, or more than once per
`CHAT_MODEL_HEAL_INTERVAL` seconds (default 300).

**A chat model as large as the GPU** (e.g. `qwen3.6-ud:35b-a3b-iq2_m`, 11.4 GB
of the 12.5 GB card at `num_ctx` 8192). A chat model over `BIG_CHAT_MODEL_BYTES`
(8 GB) leaves no room for anything else, so:

- **After images:** the hand-back waits for the model's size plus
  `CHAT_MODEL_FIT_MARGIN_BYTES` (1.6 GB), capped at `vram_total` −
  `GPU_IDLE_RESERVE_BYTES` (0.4 GB, ComfyUI's own context), i.e. until ComfyUI
  holds nothing. Measured: released in 9 s, then loaded fully in 12 s.
- **During AI-1's reservation:** the big model is never loaded. The turn says
  local chat is busy until the reservation ends (`RESERVED_GPU_CHAT=busy`). With
  `cpu`, it answers with `RESERVED_GPU_FALLBACK_MODEL` (qwen3:8b) on
  `RESERVED_GPU_CPU_THREADS` CPU threads instead; measured at 3.7 tok/s on AI-1.
- **Document questions:** matched by keywords (BM25) only. AI-1's Ollama keeps one
  model loaded (`OLLAMA_MAX_LOADED_MODELS=1`), so an embedding call, even with
  `num_gpu` 0, would unload the chat model and cost a ~10 s reload. Indexing
  still uses the GPU.

Agreed with the AI-1 agent: its GPU jobs take a reservation, however short, and
unload Ollama's models when they do.

**Per-model chat settings** (`chat_models.yaml`, re-read when it changes):
`num_ctx` and `temperature` per Ollama tag. A number, or `model` to leave the
Modelfile's sampling in charge; other models use `CHAT_TEMPERATURE` (0). The
hand-back preload uses the same context, so the model is not reloaded on the
next turn.

**Tool loops.** One answer may take `MAX_TOOL_ROUNDS` (8) tool steps, and
calling a tool again with the same arguments ends tool use. Either way the next
model call has no tools and is told to answer from what it has. If the current
turn grows past the history budget, its oldest tool steps are dropped, never
the user's message, staying under half the context. (Seen: 23 identical calls
filled the context, Ollama cut the user's message, and the model's renderer
refused with "no user query found in messages".) Every finished model call is
logged with `done_reason` and `eval_count`.

**Sharing the GPU host with its owner.** The AI-1 agent can reserve the GPU by
writing ComfyUI userdata `gpu-reservation.json`
(`{"holder": "ai-1", "until": "2026-11-21T18:00:00Z", "reason": "..."}`, UTC).
While it is in force the app generates no images ("AI-1's GPU is reserved
until 13:00 (...)") and makes no Ollama load or unload calls of its own; chat
turns still run, and one that starts during a reservation is logged as a
conflict. A missing or expired file means free; an unreadable one counts as
reserved until fixed. After images, the chat model is preloaded only once the
card has `IMAGE_HANDBACK_FREE_BYTES` free (default 9.5 GB), waiting up to 30 s.

Images are stored in the `chat_images` table and deleted with their chat.

| Endpoint | |
| --- | --- |
| `GET /api/images/models` | Image models available now, and the default. |
| `GET /api/images/{id}` | The PNG; 404 if not yours, 410 once deleted. |
| `DELETE /api/images/{id}` | Delete for good (the row stays as a tombstone, without the bytes). |

### Reference photos

Photos attached to a message (PNG, JPEG, GIF or WebP, up to 20 MB) make a
generated image look like them; the code is in `app/references/`.

- **Cleaning on upload:** the first frame of a GIF, the EXIF orientation
  applied and then all metadata dropped (phone photos lose their GPS position),
  transparency flattened onto white, at most 2048 px, stored as PNG in the
  `chat_references` table. Deleted with their chat.
- **What the model sees:** the message carries
  `<reference-image id="…" name="…" />` instead of the picture, and the system
  prompt lists the chat's photos. `qwen3:8b` can't see images; it passes the ids
  to `generate_image(reference_ids=[…])`.
- **Generation:** with references the model is always FLUX.2 Klein. Each photo
  is uploaded to ComfyUI's temp folder just before the job, under a unique name,
  and fed through a `ReferenceLatent` chain. At most 4 photos and 2 MP in total
  (1 MP each for 1–2 photos, 0.5 MP each for 3–4); 1–2 work best. AI-1 deletes
  temp files after an hour.
- **Captions (1.11.0):** Klein follows the text: a referenced subject the prompt
  does not describe comes out generic, and the chat model can't see photos. So
  the first image that uses a photo has `REFERENCE_CAPTION_MODEL`
  (`qwen3-vl:8b` on the Ollama host) describe it in one sentence, stored in
  `chat_references.caption`. The image prompt gets "Image 1 shows: …" per
  photo, and later turns list the caption for the chat model. It runs while the
  chat model is unloaded anyway: ComfyUI is freed, the vision model answers
  with `keep_alive` 0 and is unloaded, then Klein loads. About 6 s to load
  plus 3 s per photo. An empty thinking block is prefilled, since qwen3-vl
  otherwise reasons until its token limit and answers nothing. If captioning
  fails, the photo is used without one.
- **Claude (hybrid mode):** sees the photos (at most 1024 px) only when the
  chat's Docs box is ticked; generation always stays on AI-1.

| Endpoint | |
| --- | --- |
| `POST /api/references` | Upload (multipart `file`, `threadId`); 413 too large, 415 not an image, 403 someone else's chat. |
| `GET /api/references/{id}` | The PNG; 404 if not yours, 410 once deleted. |
| `DELETE /api/references/{id}` | Delete for good (tombstone kept). |
| `GET /api/chats/{id}/references` | The chat's photos. |

### Model roles

Code asks for a *role* rather than an Ollama tag, so which model runs a given
piece of work is deployment configuration. Roles are declared in `models.yaml`
(copy `models.example.yaml`) and resolved by `app/models/`:

```python
from ..models import make_chat_model
model = make_chat_model("deep")     # planning / synthesis
```

`OLLAMA_MODEL` still wins for the default `fast` role, so existing `.env` files
behave exactly as before. A role whose tag the VM does not serve falls back to
`fast` rather than failing — the same degradation the tool registry uses for a
missing API key.

Inspect roles, VM inventory and what is currently loaded:

```bash
poetry run python -m app.models
```

**The VM serves one model at a time.** Loading a second evicts the first, and a
cold load costs roughly 6s for an 8B and 19s for a 14B against 0.3s once warm.
Group work by model rather than alternating; `OLLAMA_KEEP_ALIVE` (default `30m`,
against Ollama's own 5m) stops an idle conversation re-paying that load.

### Large documents

`app/documents/` is phase 1 of the map-reduce pipeline: everything needed to
accept a large file and say what processing it would cost, **without any model
calls**.

```bash
curl -F "file=@handbook.txt" http://127.0.0.1:8000/api/documents
```

```json
{"id": "…", "reused": false,
 "scope": {"tokens": 1310720, "chunks": 87, "estimated_minutes": 78.3,
           "tier": "consider_retrieval",
           "message": "87 chunks, about 78 minutes. If you want to ask targeted
                       questions rather than summarise the whole document,
                       retrieval answers in seconds instead."}}
```

A large document deliberately does **not** travel through the chat message:
inlined text is persisted into the LangGraph checkpoint and re-sent on every
later turn, so a 5 MB attachment would poison the thread permanently. It is
stored in `documents` / `document_chunks` and the conversation carries only a
reference.

- **Chunking** (`chunker.py`) is token-aware, prefers paragraph boundaries, and
  overlaps consecutive chunks so a fact spanning a boundary is not lost to both
  neighbours. No chunk may exceed the budget — that invariant is what the tests
  guard hardest.
- **Sizing** (`scope.py`) is arithmetic, so a 5 MB file is sized in
  milliseconds. Tiers: `single_pass` (fits one window — skip the pipeline
  entirely), `quick`, `confirm` (warn first), `consider_retrieval`. Throughput
  constants default to this deployment's measured figures (317 tok/s prompt,
  57 tok/s generation) and are env-overridable.
- **Storage** (`store.py`) deduplicates by SHA-256, so re-uploading the same
  file reuses its chunks — and, once phase 2 lands, the per-chunk summaries that
  cost 80 minutes to produce.

Requires `DATABASE_URL`; without it the tables are not created and uploads
return 503, matching how conversation persistence already degrades.

**The map step** (`mapper.py`) summarises chunks one at a time into a structured
record — `topic`, `findings`, `entities`, `uncertain` — because merging 87
freeform paragraphs produces mush while merging 87 aligned records produces a
document map.

- **Sequential by design.** Independent chunks look like an obvious parallel
  fan-out, but the VM serves one model on one GPU, so concurrent calls would
  queue at Ollama for no gain while complicating progress and cancellation.
- **Three attempts, decreasing strictness**: structured, structured with an
  explicit JSON reminder, then unvalidated prose flagged `degraded`. Over 87
  chunks a small model will fail a schema occasionally, and the job must not die
  on chunk 61.
- **Cached per chunk**, keyed by `(document_id, idx, model, prompt_version)` and
  written as each chunk completes. Measured: a re-run is **106x faster** and
  entirely cache-served, and bumping `PROMPT_VERSION` invalidates cleanly rather
  than serving summaries produced by older wording.
- **Model access is injected**, so validation, repair, degradation, caching and
  cancellation are all tested without a VM. `callers.py` holds the only code
  that talks to Ollama, using the `fast` role so a whole job stays on one model
  and pays no swap cost.

The per-chunk instruction spells out each field explicitly rather than relying
on the schema's descriptions. Tested against qwen3:8b, descriptions alone
returned an empty `entities` list for text naming five people and companies, and
a `topic` that echoed the document title instead of the section's own subject.

**The reduce step** (`reducer.py`, `reduce.py`) combines chunk summaries into a
`DocumentSummary` — `overview`, `key_findings`, `outline`, `entities`, `gaps`.

The design decision worth knowing: **the model is asked to do as little as
possible**. Entities, the outline and the gap report are merged
deterministically in code; the model writes only the prose that needs judgement.
Asked to merge 87 entity lists a model silently drops some, and under
hierarchical reduce that loss compounds at every level. Computed in code, a name
appearing once in chunk 3 reaches the final summary however many levels it
passes through — a property the tests assert directly.

Reduce runs on the `deep` role (qwen2.5:14b), worth one model swap for the
output a person actually reads, and recurses only when summaries overflow one
window — 87 chunks at ~300 tokens fit a single pass, so the recursion exists for
documents several times larger.

Two failure modes are handled explicitly. A malformed reduce response stitches
the inputs together rather than discarding an hour of map work. And the reduce
prompt insists that every number, threshold and identifier be carried through:
without that instruction, qwen2.5:14b dropped a calibration constant that the
map step had correctly captured, producing a shorter, better-reading summary
that had lost the single most important value in the document.

**Running a summary** is a detached job — a 78-minute pipeline cannot be an HTTP
request:

```bash
# start; returns immediately with a job id
curl -X POST http://127.0.0.1:8000/api/documents/$ID/summarize

# poll (cheap enough every second)
curl http://127.0.0.1:8000/api/documents/jobs/$JOB
# {"status":"running","phase":"map","completed":12,"total":87,
#  "fraction":0.138,"eta_seconds":3900,"description":"map: 12/87, ~65 min remaining"}

# stop it; already-computed chunk summaries are kept
curl -X POST http://127.0.0.1:8000/api/documents/jobs/$JOB/cancel
```

- A **completed summary is served from `document_summaries`**, so asking twice
  costs nothing. `?force=true` re-runs it.
- Starting a second job for the same document **returns the running one**: two
  concurrent jobs would compete for the same single-model VM and double the
  wait for nothing.
- The **ETA comes from the observed rate**, not the pre-flight estimate — after
  a few chunks the measured rate accounts for cache hits and this document's
  actual content.
- **Job state is in-memory by design.** The expensive artefacts live in
  Postgres, so a restart loses the tracking but not the work: restarting a job
  replays it from cache in seconds. Persisting job rows would add schema and
  lifecycle for very little gain.

### Retrieval

Summarising and question-answering are different jobs, and the pipeline treats
them that way:

```bash
curl -X POST http://127.0.0.1:8000/api/documents/$ID/index    # ~1 min for 5 MB
curl -X POST http://127.0.0.1:8000/api/documents/$ID/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the reactor calibration constant?"}'
# -> "The reactor calibration constant is 8.472 kelvin-seconds."  (~10s)
```

Measured on the same 5 MB document: **59s to index, ~10s per question**, against
**43 minutes** for a full map-reduce pass — and retrieval answered two questions
that map-reduce could not, because a summary compresses ~130:1 and isolated
facts do not survive that.

**Retrieval re-chunks the document at its own granularity** (~400 tokens, versus
16 000 for summarising) rather than reusing the summarisation chunks. This is
the part that decides whether retrieval works at all:

- A 64 KB chunk embeds to a vector dominated by whatever is most common in it,
  so one sentence contributes almost nothing. With coarse chunks every score sat
  between 0.44 and 0.50 — no discrimination. With fine chunks the correct chunk
  scores 0.61 against 0.50 for the rest.
- Truncating a coarse chunk to fit the embedding model is worse still. An
  earlier version cut at 8 000 characters, and the two facts under test sat at
  offsets 11 440 and 18 795 — they were never embedded at all.

Vectors are stored as JSONB and cosine similarity is computed in Python:
pgvector is not installed here and needs OS-level access, and at ~5 000 chunks
of 768 dimensions the maths costs milliseconds. Past roughly 20 000 chunks in
one corpus, numpy would be worth adding.

**Each question costs ~9s of model swapping**, because the VM does not hold the
embedding model and the chat model at once — embedding evicts qwen3:8b and
answering loads it back. Setting `OLLAMA_MAX_LOADED_MODELS=2` on the Ollama
service would remove that: the two are 0.6 GB and 6 GB against an 11.75 GB
ceiling.

### History trimming

The checkpointer keeps every message in a thread forever, but the context
window is fixed. Ollama truncates an oversized prompt **from the front**, which
is where the system prompt lives — so a long thread silently loses its tool
instructions while stale assistant answers, being recent, survive. The model
then repeats old answers instead of calling tools.

`agent.py` therefore passes `create_react_agent` a `prompt` **callable** rather
than a string. On every model call it prepends the composed system prompt and
appends a `trim_messages` window of recent history bounded by
`HISTORY_MAX_TOKENS`. The window uses `start_on="human"` so a `ToolMessage` can
never be sent without the `AIMessage` that called it, and falls back to the most
recent message if a single turn exceeds the whole budget.

This has to live in the agent, not in `add_langgraph_route`: the route passes
only the newest human message, and everything before it is loaded from the
checkpointer inside the graph.

Trimming changes only what the model sees. Nothing is deleted from Postgres, so
the stored transcript stays complete.

### Conversation state

If `DATABASE_URL` is set, the lifespan hook opens an `AsyncPostgresSaver` on a
connection pool, runs its `setup()` to create the checkpoint tables, and builds
the graph with it as the checkpointer. The pool checks each connection before
use and replaces a dead one. Before 1.6.0 it held a single connection, and a
PostgreSQL restart (unattended-upgrades does this) broke every turn with "the
connection is closed" until the backend itself was restarted. Conversation
history is then keyed by the `threadId` the frontend sends with each request.
Without `DATABASE_URL` the graph runs without a checkpointer and every request
starts from an empty history.

### Markdown export

`GET /api/chats/{id}/export.md` returns the conversation as Markdown: answers as
written, attached files named, generated images as their prompts, reference photos
by name, Claude answers marked. Same ownership check as the PDF; `Cache-Control:
no-store`.

### PDF export

`GET /api/chats/{id}/export.pdf` returns a conversation as one PDF, built from
the same replayed transcript the frontend restores from. It is behind the same
ownership check as `/messages`, so another user's chat is a 404.

```bash
curl -OJ http://127.0.0.1:8000/api/chats/$THREAD/export.pdf   # saves "<title>.pdf"
```

`POST` to the same path exports with Mermaid diagrams, which the backend has
no way to draw: the frontend draws them and sends
`{"diagrams": [{"source", "png" (base64), "width", "height" (CSS px)}]}`.

- **Answers** are parsed with markdown-it-py plus GFM tables, strikethrough and
  `$` math, matching the chat's remark-gfm and remark-math, then adapted to
  what fpdf2 can lay out (`_prepare_tables`, `_tighten_lists` in `export.py`).
- **LaTeX**: display math (`$$…$$` at the top level) is typeset by ziamath into
  an SVG and placed centred. Inline math is converted to text via
  latex2mathml, because fpdf2 cannot put an image inside a line. Malformed
  LaTeX shows its source.
- **Mermaid**: a top-level ```` ```mermaid ```` block whose trimmed source
  matches a posted diagram is replaced by its PNG, centred and shrunk to the
  page width or one page. Otherwise, including every `GET`, it stays a code
  block. Uploads must be PNGs (checked with Pillow), at most 40 per request.
- **Left out on purpose**: tool results (a search returns ~11 000 tokens),
  attached file contents (named on one line instead), and images (alt text
  only, because fpdf2 would fetch the URL itself).
- **Never fails on content**: an answer fpdf2 rejects is printed as plain
  text. Characters outside DejaVu (CJK, emoji) are dropped with a warning.

## The `/api/chat` streaming contract

`add_langgraph_route` converts the frontend's message format into LangChain
messages, runs `graph.astream(..., stream_mode="messages")`, and translates
what comes back into an assistant-stream `DataStreamResponse`:

- **Text** is appended through a deduplicating helper. Some providers resend
  the full message rather than a delta, so each new payload is diffed against
  what has already been emitted before anything is written.
- **Tool calls** become stream parts via `controller.add_tool_call(name, id)`,
  with argument text appended as it arrives. This is what lets the frontend
  render live per-tool indicators while a call is in flight.
- **Tool results** are matched back to their call by `tool_call_id` and
  attached with `set_result`, which completes the part and dismisses the
  indicator.

### Tool-call accumulation keys

Providers disagree on how tool calls arrive, and the bridge handles both:

- **Incremental (OpenAI-style)** — a call is streamed across several chunks
  that share an integer `index`, with arguments accumulating over time. The
  `index` keys the accumulation.
- **Single-shot (Ollama)** — `langchain-ollama` builds
  `AIMessageChunk(tool_calls=...)`, and langchain-core derives the chunk with
  **`index: None`**. `agent.py` also sets `disable_streaming="tool_calling"`,
  so a tool-calling turn is not streamed at all and the call arrives complete
  in one message.

Because of this, accumulation falls back to the tool call id when `index` is
absent. Reinstating an `index is None` guard here silently drops every Ollama
tool call: the tool still executes and the answer is still correct, but the
client receives a text-only stream and no tool UI can render. This was the bug
fixed in 1.1.0.

Note that `langchain-ollama` mints a fresh `uuid4()` each time it parses a
response, so ids are not stable across repeated parses of the same call.

## Adding a tool

Add one module under `app/tools/`; `app/tools/__init__.py` walks the package
and imports everything, and each module registers itself on import:

```python
from langchain_core.tools import tool
from ..base import ToolSpec, register

@tool
def my_tool(query: str) -> str:
    """One-line description the model sees."""
    return do_something(query)

register(ToolSpec(
    tool=my_tool,
    prompt_hint="Use my_tool to ...",
    required_env=("MY_API_KEY",),
))
```

`required_env` makes the tool self-disabling: if a key is missing it is
skipped at startup rather than breaking the app. `prompt_hint` is folded into
the system prompt, deduplicated, for the enabled set only — so the prompt
always describes the tools actually available. No agent code changes.

Tools can also be added without Python at all, through `rest_tools.yaml`
(declarative REST) or `mcp_servers.yaml` (MCP servers); see the example files
and the root README.
