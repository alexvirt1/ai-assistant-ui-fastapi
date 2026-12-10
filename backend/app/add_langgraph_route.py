import asyncio
import base64
import json
import logging
from io import BytesIO
from uuid import uuid4
from typing import Any, List, Literal, Optional, Union

import anthropic
import openai
from PIL import Image
from assistant_stream import RunController, create_run
from assistant_stream.serialization import DataStreamResponse
from fastapi import Depends, FastAPI, HTTPException
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from pydantic import BaseModel

from .chats import store as chat_store
from .chats.messages import content_to_text
from .identity import current_user_id
from .cloud import models as cloud_models
from .cloud import usage as cloud_usage
from .images import service as image_service
from .images.comfyui import reservation as comfyui_reservation
from .references import store as reference_store
from .langgraph.agent import render_document_block, render_reference_block

logger = logging.getLogger(__name__)


class LanguageModelTextPart(BaseModel):
    type: Literal["text"]
    text: str
    providerMetadata: Optional[Any] = None


class LanguageModelImagePart(BaseModel):
    type: Literal["image"]
    image: str
    mimeType: Optional[str] = None
    providerMetadata: Optional[Any] = None


class LanguageModelFilePart(BaseModel):
    type: Literal["file"]
    data: str
    mimeType: str
    providerMetadata: Optional[Any] = None


class LanguageModelToolCallPart(BaseModel):
    type: Literal["tool-call"]
    toolCallId: str
    toolName: str
    # Optional: a call streamed with no argument text (the cloud_answer badge,
    # or a tool that takes no arguments) comes back from the browser without
    # `args`, and requiring it rejected the user's next message with a 422.
    args: Any = None
    providerMetadata: Optional[Any] = None


class LanguageModelToolResultContentPart(BaseModel):
    type: Literal["text", "image"]
    text: Optional[str] = None
    data: Optional[str] = None
    mimeType: Optional[str] = None


class LanguageModelToolResultPart(BaseModel):
    type: Literal["tool-result"]
    toolCallId: str
    toolName: str
    result: Any
    isError: Optional[bool] = None
    content: Optional[List[LanguageModelToolResultContentPart]] = None
    providerMetadata: Optional[Any] = None


class LanguageModelSystemMessage(BaseModel):
    role: Literal["system"]
    content: str


class LanguageModelUserMessage(BaseModel):
    role: Literal["user"]
    content: List[
        Union[LanguageModelTextPart, LanguageModelImagePart, LanguageModelFilePart]
    ]


class LanguageModelAssistantMessage(BaseModel):
    role: Literal["assistant"]
    content: List[Union[LanguageModelTextPart, LanguageModelToolCallPart]]


class LanguageModelToolMessage(BaseModel):
    role: Literal["tool"]
    content: List[LanguageModelToolResultPart]


LanguageModelV1Message = Union[
    LanguageModelSystemMessage,
    LanguageModelUserMessage,
    LanguageModelAssistantMessage,
    LanguageModelToolMessage,
]


def convert_to_langchain_messages(
    messages: List[LanguageModelV1Message],
) -> List[BaseMessage]:
    result: List[BaseMessage] = []

    for msg in messages:
        if msg.role == "system":
            result.append(SystemMessage(content=msg.content))

        elif msg.role == "user":
            content = []
            for p in msg.content:
                if isinstance(p, LanguageModelTextPart):
                    # NUL can't be stored: Postgres rejects it in text and
                    # JSONB, so registering the chat failed and the chat was
                    # never listed (a photo sent as a "text file" in 1.9.4).
                    content.append({"type": "text", "text": p.text.replace("\x00", "")})
                elif isinstance(p, LanguageModelImagePart):
                    content.append({"type": "image_url", "image_url": p.image})
            result.append(HumanMessage(content=content))

        elif msg.role == "assistant":
            text_parts = [
                p for p in msg.content if isinstance(p, LanguageModelTextPart)
            ]
            text_content = " ".join(p.text for p in text_parts)
            tool_calls = [
                {
                    "id": p.toolCallId,
                    "name": p.toolName,
                    "args": p.args if p.args is not None else {},
                }
                for p in msg.content
                if isinstance(p, LanguageModelToolCallPart)
            ]
            result.append(AIMessage(content=text_content, tool_calls=tool_calls))

        elif msg.role == "tool":
            for tool_result in msg.content:
                result.append(
                    ToolMessage(
                        content=str(tool_result.result),
                        tool_call_id=tool_result.toolCallId,
                    )
                )

    return result


class FrontendToolCall(BaseModel):
    name: str
    description: Optional[str] = None
    parameters: dict[str, Any]


class AttachedDocument(BaseModel):
    id: str
    name: Optional[str] = None
    sections: Optional[int] = None


class ChatRequest(BaseModel):
    id: Optional[str] = None
    threadId: Optional[str] = None
    system: Optional[str] = ""
    tools: Optional[List[FrontendToolCall]] = []
    # Sent on every turn, not just the one carrying the attachment: the
    # reference has to reach the system prompt, because a reference living in
    # the conversation is trimmed away as the thread grows.
    documents: Optional[List[AttachedDocument]] = []
    messages: List[LanguageModelV1Message]
    # Hybrid mode (app/cloud). The chat's mode and document permission are
    # stored on the thread when sent; `escalate` sends this one turn to the
    # cloud model (the user approved an escalation in auto mode).
    mode: Optional[Literal["local", "auto", "cloud"]] = None
    allowCloudDocuments: Optional[bool] = None
    escalate: Optional[bool] = None
    # Which cloud model answers in Cloud mode (cloud_models.yaml name); "" =
    # the default. Stored on the thread like the mode.
    cloudModel: Optional[str] = None


# Seconds between heartbeats on a running turn's stream.
HEARTBEAT_SECONDS = 30


async def decide_route(request: "ChatRequest", thread_id: str, user_id: str) -> tuple[dict, str | None]:
    """Which model answers this turn, and a note to show if not the one asked for.

    Returns the hybrid-mode keys for the run's configurable (see turn_route in
    app/langgraph/agent.py). Stores the chat's mode and document permission
    when the request carries them.
    """
    mode, allow_documents = request.mode, request.allowCloudDocuments
    chosen = request.cloudModel
    thread = None
    if chat_store.database_url():
        try:
            if mode is not None or allow_documents is not None or chosen is not None:
                thread = await chat_store.update_thread(
                    thread_id, user_id, cloud_mode=mode, cloud_documents=allow_documents,
                    cloud_model=chosen)
            else:
                thread = await chat_store.get_thread(thread_id, user_id)
        except Exception:
            logger.exception("could not read or store hybrid settings for %s", thread_id)
    if thread is not None:
        mode, allow_documents, chosen = thread.cloud_mode, thread.cloud_documents, thread.cloud_model
    mode, allow_documents = mode or "local", bool(allow_documents)

    # Cloud mode: the chat's own cloud model if it still has a key, else the
    # default. An Auto-mode escalation goes to the default, which is the model
    # its approval card named (tools/builtin/escalate.py).
    spec = cloud_models.for_chat(chosen) if mode == "cloud" else cloud_models.default_model()
    wants_cloud = mode == "cloud" or bool(request.escalate)
    route = {"answer_with": "local", "chat_mode": mode if spec else "local",
             "allow_documents": allow_documents}
    if not wants_cloud:
        return route, None
    if spec is None:
        return route, "_No cloud model is configured (its API key is not set), so this was answered locally._\n\n"
    spent, budget = await cloud_usage.month_total(user_id), cloud_usage.budget_usd()
    if spent >= budget:
        return route, (f"_This month's cloud budget is used up (${spent:.2f} of ${budget:.2f}), "
                       "so this was answered locally._\n\n")
    route.update(answer_with="cloud", cloud_model=spec.name, cloud_label=spec.label)
    return route, None


def is_streamed_delta(msg, metadata: dict) -> bool:
    """Whether a streamed message is a delta from a cloud model (Claude, Kimi).

    Cloud models stream real deltas; the local Ollama path does not, so its
    messages are de-duplicated against what was already shown instead.
    """
    return isinstance(msg, AIMessageChunk) and (
        (metadata or {}).get("ls_provider") in ("anthropic", "openai")
        or cloud_models.is_cloud_answer(msg.response_metadata)
    )


async def record_cloud_turn(controller, route: dict, thread_id: str, user_id: str,
                            tokens: dict) -> None:
    """Log a cloud answer's usage and show its badge (the cloud_answer card)."""
    spec = next((m for m in cloud_models.load_models() if m.name == route.get("cloud_model")), None)
    cost = spec.cost(tokens["input"], tokens["output"], tokens.get("cached", 0)) if spec else 0.0
    try:
        await cloud_usage.record(thread_id=thread_id, user_id=user_id,
                                 model=spec.model if spec else "?", input_tokens=tokens["input"],
                                 output_tokens=tokens["output"], cost_usd=cost)
    except Exception:
        logger.exception("could not record cloud usage for %s", thread_id)
    badge = await controller.add_tool_call("cloud_answer", f"cloud-{uuid4().hex[:12]}")
    # Without argument text the browser keeps the call without `args` and
    # sends it back that way with the next message.
    badge.append_args_text("{}")
    badge.set_result(json.dumps({"model": spec.label if spec else route.get("cloud_label"),
                                 "input_tokens": tokens["input"],
                                 "output_tokens": tokens["output"], "cost_usd": round(cost, 4)}))


# Reference photos shown to a cloud model per turn, and their size: enough to
# see a face or an object, small enough to keep the turn's tokens modest.
MAX_CLOUD_IMAGES = 4
CLOUD_IMAGE_SIDE = 1024


async def load_thread_references(thread_id: str, user_id: str) -> list:
    """The chat's reference photos, or none if they cannot be read."""
    if not reference_store.database_url():
        return []
    try:
        return await reference_store.list_for_thread(thread_id, user_id)
    except Exception:
        logger.exception("could not load reference photos for %s", thread_id)
        return []


def png_for_cloud(png: bytes) -> str:
    """A reference photo as base64 PNG, scaled down for a cloud model."""
    with Image.open(BytesIO(png)) as image:
        image = image.convert("RGB")
        image.thumbnail((CLOUD_IMAGE_SIDE, CLOUD_IMAGE_SIDE))
        out = BytesIO()
        image.save(out, format="PNG", optimize=True)
    return base64.b64encode(out.getvalue()).decode("ascii")


def is_cloud_failure(exc: BaseException) -> bool:
    """A failure on the cloud provider's side, worth answering locally instead.

    Not a malformed request (400): that would be a bug here, and hiding it
    behind a local answer would keep it from being seen.
    """
    if isinstance(exc, anthropic.APIError):
        return not isinstance(exc, anthropic.BadRequestError)
    # OpenAI-compatible providers (Kimi) raise the openai SDK's errors.
    return isinstance(exc, openai.APIError) and not isinstance(exc, openai.BadRequestError)


def cloud_failure_note(exc: BaseException, route: dict | None = None) -> str:
    """What the user is told before the local model answers instead."""
    if isinstance(exc, openai.APIError):
        return openai_failure_note(exc, route or {})
    if isinstance(exc, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)):
        why = ("Claude rejected the API key. Check ANTHROPIC_API_KEY in backend/.env "
               "(a Console key starting sk-ant-api03-).")
    elif isinstance(exc, anthropic.NotFoundError):
        why = "This API key has no access to the configured Claude model."
    elif isinstance(exc, anthropic.RateLimitError):
        why = "Claude's rate limit for this API key was reached."
    elif isinstance(exc, (anthropic.OverloadedError, anthropic.InternalServerError)):
        why = "Claude is overloaded or unavailable right now."
    elif isinstance(exc, anthropic.APIConnectionError):
        why = "Claude could not be reached."
    else:
        why = "Claude could not answer."
    return f"_{why} Answered by the local model instead._\n\n"


def openai_failure_note(exc: BaseException, route: dict) -> str:
    """The same for an OpenAI-compatible provider, named by its label."""
    label = route.get("cloud_label") or "The cloud model"
    spec = next((m for m in cloud_models.load_models() if m.name == route.get("cloud_model")), None)
    key = spec.api_key_env if spec else "its API key"
    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        why = f"{label} rejected the API key. Check {key} in backend/.env."
    elif isinstance(exc, openai.NotFoundError):
        why = f"{label}: the model was not found for this API key."
    elif isinstance(exc, openai.RateLimitError):
        why = f"{label}: rate limit or credit balance reached."
    elif isinstance(exc, openai.APITimeoutError):
        why = f"{label} did not answer in time."
    elif isinstance(exc, openai.APIConnectionError):
        why = f"{label} could not be reached."
    elif isinstance(exc, openai.InternalServerError):
        why = f"{label} is unavailable right now."
    else:
        why = f"{label} could not answer."
    return f"_{why} Answered by the local model instead._\n\n"


async def note_reservation_conflict(thread_id: str) -> None:
    """Log a chat turn that starts while AI-1 holds a GPU reservation.

    The turn goes ahead - chat requests are allowed during a reservation - but
    it loads the chat model on AI-1, which can evict the model AI-1 reserved
    the GPU for. Agreed with the AI-1 agent: such conflicts get reported, and
    this line is what to report from.
    """
    try:
        held = await comfyui_reservation()
    except Exception:
        return
    if held is not None:
        logger.warning("chat turn during a GPU reservation on AI-1 (%s); the chat model "
                       "will be loaded there. Report this to the AI-1 agent.", held.describe())


def log_model_step(msg, thread_id: str) -> None:
    """One line per finished local model call: why it stopped, and how much it wrote.

    Asked for by the AI-1 agent while tracing a tool loop: llama-server does not
    log done_reason, and calls ending at exactly 128 tokens could have been cut
    off (done_reason "length") rather than finished.
    """
    meta = getattr(msg, "response_metadata", None) or {}
    reason = meta.get("done_reason")
    if not reason:
        return
    level = logging.WARNING if reason == "length" else logging.INFO
    logger.log(level, "model step %s: done_reason=%s eval_count=%s prompt_eval_count=%s "
               "tool_calls=%d", thread_id, reason, meta.get("eval_count"),
               meta.get("prompt_eval_count"), len(getattr(msg, "tool_calls", None) or []))


class EndsOnText:
    """The run controller, keeping the reply from ending on a tool call.

    assistant-ui ends a streamed message whose last part is a tool call with
    every result in as "requires action: tool-calls", and then sends the
    conversation again by itself (shouldContinue). Seen 2026-11-29: every
    Claude answer ends with its cost badge (the cloud_answer tool call), and
    the browser posted a second request - rejected with 422, but it would
    otherwise have run a second, paid Claude turn. A local reply that stops
    right after a tool would do the same. finish() adds an invisible line
    break after a trailing tool call, so the message ends on text.
    """

    def __init__(self, controller: RunController):
        self._controller = controller
        self._last_was_tool = False

    def append_text(self, text_delta: str) -> None:
        self._controller.append_text(text_delta)
        if text_delta:
            self._last_was_tool = False

    async def add_tool_call(self, *args, **kwargs):
        self._last_was_tool = True
        return await self._controller.add_tool_call(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._controller, name)

    async def finish(self) -> None:
        if not self._last_was_tool:
            return
        # A tool call's chunks reach the stream through a reader task of
        # assistant_stream, text directly: let those readers run first, or the
        # line break goes out ahead of the tool call it has to follow.
        for _ in range(20):
            await asyncio.sleep(0.005)
        self._controller.append_text("\n")
        self._last_was_tool = False


# Chats with a turn running now (one backend process).
ACTIVE_TURNS: set[str] = set()

BUSY_NOTE = ("_A reply is still being written in this chat, so this message was not sent "
             "to the model. Wait for it to finish, then send again._")


async def keep_alive(controller: RunController) -> None:
    """Send a data chunk every HEARTBEAT_SECONDS until cancelled.

    A turn can be silent for minutes: with tools bound, the model's reply is not
    streamed (disable_streaming="tool_calling"), and an image takes a minute to
    generate. The Next.js proxy's fetch (undici) aborts a response body that
    sends nothing for 300 s, and the chat then shows an empty answer while the
    backend carries on - seen live when qwen3:8b ran on the CPU and took five
    minutes to call generate_image. assistant-ui's decoder ignores data chunks
    ("2:", a TODO in assistantDecoderStream), so these change nothing on screen.
    """
    while True:
        await asyncio.sleep(HEARTBEAT_SECONDS)
        controller.add_data({"heartbeat": True})


def add_langgraph_route(app: FastAPI, graph, path: str):
    async def chat_completions(
        request: ChatRequest,
        user_id: str = Depends(current_user_id),
    ):
        # inputs = convert_to_langchain_messages(request.messages)
        all_inputs = convert_to_langchain_messages(request.messages)

        inputs = []
        for message in reversed(all_inputs):
            if getattr(message, "type", None) == "human":
                inputs = [message]
                break

        if not inputs and all_inputs:
            inputs = [all_inputs[-1]]

        thread_id = request.threadId or request.id or str(uuid4())
        print(f"REQUEST id={request.id} threadId={request.threadId} LANGGRAPH thread_id={thread_id}",
              flush=True,
        )

        # Registers the thread on its first turn and verifies ownership on
        # every later one. The thread id is client-supplied and the
        # checkpointer will load whatever it is handed, so this is what stops
        # one user's id from pulling another's transcript into the context.
        prompt_text = content_to_text(inputs[0].content) if inputs else ""
        try:
            await chat_store.claim_thread(
                thread_id,
                user_id,
                title=chat_store.derive_title(prompt_text),
                preview=prompt_text,
            )
        except chat_store.ThreadOwnershipError:
            raise HTTPException(status_code=403, detail="Not your chat")
        except Exception:
            # The registry is a sidebar, not the conversation. If Postgres is
            # unreachable the answer should still stream - the chat simply
            # will not be listed.
            logger.exception("could not register thread %s", thread_id)

        # Attach whatever the client says is on this conversation, then take
        # the authoritative list back from the database.
        #
        # The client is the only thing that knows a file was just uploaded, so
        # it still sends the list - but it must not be the only thing that
        # remembers. Reading it back means a document attached ten turns ago
        # stays reachable after a reload, in a second tab, or from a browser
        # that has never seen it, and a client cannot announce a document that
        # was never attached to this thread.
        documents = [d.model_dump() for d in (request.documents or [])]
        if chat_store.database_url():
            try:
                await chat_store.attach_documents(
                    thread_id, [str(d["id"]) for d in documents if d.get("id")]
                )
                documents = await chat_store.list_thread_documents(thread_id, user_id)
            except Exception:
                # Falls back to what the client sent, which is what this did
                # before the association existed.
                logger.exception("could not resolve documents for %s", thread_id)
        route, route_note = await decide_route(request, thread_id, user_id)
        to_cloud = route["answer_with"] == "cloud"
        # AI-1 holds the GPU and the chat model would need all of it: answer on
        # the CPU with a small model, or not at all (images/service.py).
        reserved = None if to_cloud else await image_service.reserved_gpu_plan()
        if reserved is not None and reserved.action == "cpu":
            route.update(local_model=reserved.model, local_num_gpu=reserved.num_gpu,
                         local_num_thread=reserved.num_thread)
            route_note = (route_note or "") + reserved.note
        references = await load_thread_references(thread_id, user_id)
        reference_block = render_reference_block(references)
        if to_cloud and route.get("allow_documents") and references:
            # Passed in the run's config, not its state, so the images are
            # never written to the checkpoint.
            route["reference_images"] = [
                {"name": r.name, "data": png_for_cloud(r.png)} for r in references[:MAX_CLOUD_IMAGES]
            ]

        async def run_turn(controller: RunController):
            tool_calls = {}
            # (message id, chunk index) -> call id, for providers that stream a
            # tool call in pieces: only the first piece carries the id and name.
            call_ids_by_index: dict = {}
            emitted_text = ""
            cloud_tokens = {"input": 0, "output": 0, "cached": 0}
            if route_note:
                controller.append_text(route_note)

            def content_to_text(content: Any) -> str:
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    parts = []
                    for part in content:
                        if isinstance(part, str):
                            parts.append(part)
                        elif isinstance(part, dict) and part.get("type") == "text":
                            parts.append(str(part.get("text", "")))
                    return "".join(parts)
                return ""

            def append_deduped_text(text: str):
                nonlocal emitted_text

                if not text:
                    return

                if text == emitted_text:
                    return

                if text.startswith(emitted_text):
                    delta = text[len(emitted_text):]
                    if delta:
                        controller.append_text(delta)
                        emitted_text += delta
                    return

                controller.append_text(text)
                emitted_text += text

            document_block = render_document_block(documents)

            configurable = {
                "thread_id": thread_id,
                # For tools that store per-user data (images).
                "user_id": user_id,
                "system": request.system,
                "frontend_tools": request.tools,
                **route,
            }

            async def consume(graph_input, configurable: dict) -> None:
                """Stream one graph run into the controller."""
                nonlocal emitted_text
                async for msg, metadata in graph.astream(
                    graph_input,
                    {"configurable": configurable},
                    stream_mode="messages",
                ):
                    if isinstance(msg, ToolMessage):
                        tool_controller = tool_calls.get(msg.tool_call_id)
                        if tool_controller is not None:
                            tool_controller.set_result(str(msg.content))
                        continue

                    if isinstance(msg, AIMessageChunk) or isinstance(msg, AIMessage):
                        log_model_step(msg, thread_id)
                        streamed = is_streamed_delta(msg, metadata)
                        if streamed:
                            # A cloud model streams deltas: each piece is new
                            # text, never the whole reply so far.
                            delta = content_to_text(msg.content)
                            if delta:
                                controller.append_text(delta)
                                emitted_text += delta
                            usage = getattr(msg, "usage_metadata", None) or {}
                            cloud_tokens["input"] += usage.get("input_tokens", 0) or 0
                            cloud_tokens["output"] += usage.get("output_tokens", 0) or 0
                            details = usage.get("input_token_details") or {}
                            cloud_tokens["cached"] += details.get("cache_read", 0) or 0
                        else:
                            append_deduped_text(content_to_text(msg.content))

                        for chunk in getattr(msg, "tool_call_chunks", []) or []:
                            idx = chunk.get("index")
                            call_id = chunk.get("id")
                            name = chunk.get("name")
                            args = chunk.get("args") or ""

                            # Ollama delivers each call whole, with its id. A
                            # streaming provider (Claude) sends the id and name
                            # in the first piece only; later pieces carry just
                            # the index and more argument text.
                            if call_id and name:
                                call_ids_by_index[(msg.id, idx)] = call_id
                                if call_id not in tool_calls:
                                    tool_calls[call_id] = await controller.add_tool_call(
                                        name, call_id
                                    )
                            else:
                                call_id = call_ids_by_index.get((msg.id, idx))
                                if call_id is None:
                                    continue

                            if args:
                                tool_calls[call_id].append_args_text(str(args))

            try:
                try:
                    await consume({"messages": inputs, "documents": document_block,
                                   "references": reference_block}, configurable)
                except Exception as exc:
                    if not (to_cloud and is_cloud_failure(exc)):
                        raise
                    # Claude failed on its side (bad key, limits, outage): say
                    # so plainly and let the local model answer the same turn.
                    # Re-running with no input resumes from the checkpoint, so
                    # the step that failed runs again, now locally.
                    logger.warning("cloud turn failed, answering locally: %s", exc)
                    controller.append_text(cloud_failure_note(exc, route))
                    emitted_text = ""
                    await consume(None, {**configurable, "answer_with": "local"})
            except Exception as exc:
                # Without this the run dies mid-stream and the user gets an
                # assistant message with no content at all - a blank bubble with
                # no hint that anything went wrong. Seen live when the embedding
                # model hit cudaMalloc out of memory: the tool node raised, the
                # graph aborted, and the UI simply showed nothing.
                logger.exception("chat run failed")
                # Not str(exc).splitlines()[0] - an exception with an empty
                # message ("".splitlines() == []) would raise IndexError here,
                # inside the handler, and write nothing at all. TimeoutError()
                # and ValueError() both do that.
                message = str(exc).strip()
                reason = message.splitlines()[0][:200] if message else type(exc).__name__
                controller.append_text(
                    f"\n\n_Something went wrong while answering: {reason}_"
                )

            if to_cloud and (cloud_tokens["input"] or cloud_tokens["output"]):
                await record_cloud_turn(controller, route, thread_id, user_id, cloud_tokens)

            # Outside the except, so a turn that failed still counts: it
            # happened, it is in the transcript, and the chat should sort as
            # recently used. Failing to record it must not break the answer
            # that was just streamed.
            try:
                await chat_store.touch_thread(thread_id, user_id)
            except Exception:
                logger.exception("could not touch thread %s", thread_id)

        async def run(controller: RunController):
            # One turn per chat at a time. Two at once (a second Send while
            # photos uploaded, or two tabs) wrote to the same checkpoint and
            # raced for the GPU: one generated an image while the other loaded
            # the chat model and ran out of memory. Checked and claimed with
            # no await in between, so two requests can't both pass.
            if thread_id in ACTIVE_TURNS:
                controller.append_text(BUSY_NOTE)
                return
            ACTIVE_TURNS.add(thread_id)
            guarded = EndsOnText(controller)
            try:
                await run_with_heartbeat(guarded)
            finally:
                try:
                    await guarded.finish()
                finally:
                    ACTIVE_TURNS.discard(thread_id)

        async def run_with_heartbeat(controller: RunController):
            asyncio.create_task(note_reservation_conflict(thread_id))
            heartbeat = asyncio.create_task(keep_alive(controller))
            try:
                if reserved is not None and reserved.action == "busy":
                    controller.append_text(reserved.note)
                    return
                if not to_cloud:
                    # A chat model left partly on the CPU makes this reply
                    # several times slower; reload it first if so.
                    await image_service.heal_chat_model()
                await run_turn(controller)
            finally:
                heartbeat.cancel()

        return DataStreamResponse(create_run(run))

    app.add_api_route(path, chat_completions, methods=["POST"])
