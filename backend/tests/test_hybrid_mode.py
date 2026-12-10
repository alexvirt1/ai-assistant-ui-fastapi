"""Hybrid mode: cloud model config, routing, what Claude is shown, streaming.

No network: the Anthropic API is never called. Streaming is exercised through
the real chat route with a fake graph that emits what langchain-anthropic does.
"""

import json

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from app import add_langgraph_route as route_mod
from app.chats.messages import to_core_messages
from app.cloud import models as cloud_models
from app.cloud import usage as cloud_usage
from app.cloud.history import cloud_view
from app.langgraph import agent


@pytest.fixture
def cloud_config(tmp_path, monkeypatch):
    path = tmp_path / "cloud_models.yaml"
    path.write_text(
        "- name: claude-sonnet\n  label: Claude Sonnet 5.5\n  provider: anthropic\n"
        "  model: claude-sonnet-5-5\n  api_key_env: TEST_ANTHROPIC_KEY\n  effort: medium\n"
        "  max_tokens: 8000\n  price_per_mtok: {input: 2.0, output: 10.0}\n")
    monkeypatch.setenv("CLOUD_MODELS_CONFIG", str(path))
    monkeypatch.delenv("CLOUD_MODEL", raising=False)
    cloud_models.make_chat_model.cache_clear()
    yield path
    cloud_models.make_chat_model.cache_clear()


# --- config ----------------------------------------------------------------

def test_model_offered_only_with_its_key(cloud_config, monkeypatch):
    monkeypatch.delenv("TEST_ANTHROPIC_KEY", raising=False)
    assert cloud_models.default_model() is None
    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "sk-test")
    spec = cloud_models.default_model()
    assert spec.name == "claude-sonnet" and spec.label == "Claude Sonnet 5.5"


def test_cost_and_lookup(cloud_config):
    spec = cloud_models.load_models()[0]
    assert spec.cost(4000, 1000) == pytest.approx(0.018)
    assert cloud_models.by_model_id("claude-sonnet-5-5").name == "claude-sonnet"
    assert cloud_models.by_model_id("qwen3:8b") is None


def test_shipped_config_is_sonnet_5_5(monkeypatch):
    monkeypatch.delenv("CLOUD_MODELS_CONFIG", raising=False)
    spec = cloud_models.load_models()[0]
    assert (spec.model, spec.api_key_env) == ("claude-sonnet-5-5", "ANTHROPIC_API_KEY")


def test_claude_request_settings(cloud_config, monkeypatch):
    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "sk-test")
    model = cloud_models.make_chat_model("claude-sonnet")
    payload = model._get_request_payload([SystemMessage("s"), HumanMessage("hi")])
    assert payload["model"] == "claude-sonnet-5-5"
    assert payload["output_config"] == {"effort": "medium"}
    assert payload["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in payload["betas"]
    # Current Claude models reject non-default sampling settings.
    assert "temperature" not in payload


# --- what Claude is shown --------------------------------------------------

def test_cloud_view_keeps_text_and_drops_old_tool_traffic():
    messages = [
        HumanMessage("summarise my contract"),
        AIMessage("", tool_calls=[{"id": "c1", "name": "search_document", "args": {"query": "x"}}]),
        ToolMessage("SECRET PASSAGE FROM THE CONTRACT", tool_call_id="c1"),
        AIMessage("It is a lease for 2 years."),
        HumanMessage("what is 467521 x 278985?"),
        AIMessage("", tool_calls=[{"id": "c2", "name": "escalate", "args": {"reason": "exact arithmetic"}}]),
        ToolMessage('{"proposed": true}', tool_call_id="c2"),
        AIMessage("I suggest asking the cloud model."),
        HumanMessage("Answer my last question with Claude."),
    ]
    view = cloud_view(messages)
    text = " ".join(str(m.content) for m in view)
    assert "SECRET PASSAGE" not in text
    assert not any(isinstance(m, ToolMessage) for m in view)
    assert "suggested handing this question to a cloud model: exact arithmetic" in text
    assert [type(m).__name__ for m in view] == ["HumanMessage", "AIMessage", "HumanMessage",
                                                "AIMessage", "HumanMessage"]
    assert view[-1].content == "Answer my last question with Claude."


def test_cloud_view_keeps_the_current_turn_whole():
    call = {"id": "t1", "name": "current_time", "args": {}}
    messages = [HumanMessage("time?"), AIMessage("", tool_calls=[call]),
                ToolMessage("12:00", tool_call_id="t1")]
    view = cloud_view(messages)
    assert isinstance(view[-1], ToolMessage) and view[1].tool_calls[0]["id"] == "t1"


@tool
def search_document(query: str) -> str:
    """Search."""
    return ""


@tool
def escalate(reason: str) -> str:
    """Escalate."""
    return ""


@tool
def current_time() -> str:
    """Time."""
    return ""


TOOLS = [search_document, escalate, current_time]


@pytest.mark.parametrize("route, expected", [
    ({}, {"search_document", "current_time"}),
    ({"answer_with": "local", "chat_mode": "local"}, {"search_document", "current_time"}),
    ({"answer_with": "local", "chat_mode": "auto"}, {"search_document", "escalate", "current_time"}),
    ({"answer_with": "cloud", "chat_mode": "cloud"}, {"current_time"}),
    ({"answer_with": "cloud", "chat_mode": "auto", "allow_documents": True},
     {"search_document", "current_time"}),
])
def test_tools_per_route(route, expected):
    assert {t.name for t in agent.tools_for(route, TOOLS)} == expected


def test_cloud_prompt_documents_only_when_allowed():
    messages = [HumanMessage("question")]
    block = "Documents attached to this conversation: id=1"
    denied = agent.cloud_prompt("BASE", messages, block,
                                {"cloud_label": "Claude Sonnet 5.5", "allow_documents": False})
    allowed = agent.cloud_prompt("BASE", messages, block,
                                 {"cloud_label": "Claude Sonnet 5.5", "allow_documents": True})
    assert denied[0].content.startswith("You are Claude Sonnet 5.5.")
    assert "Documents attached" not in denied[0].content
    assert "Documents attached" in allowed[0].content


# --- routing ---------------------------------------------------------------

class Req:
    def __init__(self, mode=None, escalate=None, docs=None, cloud_model=None):
        self.mode, self.escalate, self.allowCloudDocuments = mode, escalate, docs
        self.cloudModel = cloud_model


@pytest.fixture
def routing(cloud_config, monkeypatch):
    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "sk-test")
    state = {"spent": 0.0}

    async def month_total(user_id):
        return state["spent"]

    monkeypatch.setattr(cloud_usage, "month_total", month_total)
    monkeypatch.setenv("CLOUD_BUDGET_USD", "10")
    return state


@pytest.mark.parametrize("req, answer_with", [
    (Req("local"), "local"), (Req("auto"), "local"), (Req("cloud"), "cloud"),
    (Req("auto", escalate=True), "cloud"), (Req("local", escalate=True), "cloud"),
])
async def test_decide_route(routing, req, answer_with):
    route, note = await route_mod.decide_route(req, "t1", "alice")
    assert route["answer_with"] == answer_with and note is None
    if answer_with == "cloud":
        assert route["cloud_model"] == "claude-sonnet" and route["cloud_label"] == "Claude Sonnet 5.5"


async def test_over_budget_stays_local(routing):
    routing["spent"] = 10.5
    route, note = await route_mod.decide_route(Req("cloud"), "t1", "alice")
    assert route["answer_with"] == "local" and "budget is used up" in note


async def test_no_key_stays_local(routing, monkeypatch):
    monkeypatch.delenv("TEST_ANTHROPIC_KEY")
    route, note = await route_mod.decide_route(Req("cloud"), "t1", "alice")
    assert route["answer_with"] == "local" and route["chat_mode"] == "local"
    assert "No cloud model is configured" in note


# --- streaming through the real chat route ----------------------------------

ANTHROPIC = {"ls_provider": "anthropic"}


def chunk(msg_id, content="", tool_call_chunks=None, usage=None):
    return AIMessageChunk(id=msg_id, content=content, tool_call_chunks=tool_call_chunks or [],
                          usage_metadata=usage,
                          response_metadata={"model_provider": "anthropic"})


class FakeCloudGraph:
    async def astream(self, inputs, config, stream_mode):
        self.config = config
        u = lambda i, o: {"input_tokens": i, "output_tokens": o, "total_tokens": i + o}  # noqa: E731
        # Step 1: a tool call streamed in pieces, as Claude sends it.
        yield chunk("m1", [], usage=u(1200, 0)), ANTHROPIC
        yield chunk("m1", tool_call_chunks=[{"id": "toolu_1", "name": "current_time", "args": "", "index": 1}]), ANTHROPIC
        yield chunk("m1", tool_call_chunks=[{"id": None, "name": None, "args": '{"tz": ', "index": 1}]), ANTHROPIC
        yield chunk("m1", tool_call_chunks=[{"id": None, "name": None, "args": '"UTC"}', "index": 1}], usage=u(0, 20)), ANTHROPIC
        yield ToolMessage("12:00", tool_call_id="toolu_1"), {}
        # Step 2: the answer, streamed as deltas - two identical in a row.
        yield chunk("m2", [{"type": "text", "text": "a", "index": 0}], usage=u(1300, 0)), ANTHROPIC
        yield chunk("m2", [{"type": "text", "text": "a", "index": 0}]), ANTHROPIC
        yield chunk("m2", [{"type": "text", "text": " it is noon", "index": 0}], usage=u(0, 30)), ANTHROPIC


def run_route(graph, body, monkeypatch, routing_state=None):
    recorded = []

    async def record(**kw):
        recorded.append(kw)

    monkeypatch.setattr(cloud_usage, "record", record)
    app = FastAPI()
    route_mod.add_langgraph_route(app, graph, "/api/chat")

    async def go():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            res = await client.post("/api/chat", json=body)
            return res.text

    return go(), recorded


async def test_cloud_turn_streams_text_tools_and_badge(routing, monkeypatch):
    graph = FakeCloudGraph()
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "time?"}]}],
            "threadId": "t1", "tools": [], "mode": "cloud"}
    coro, recorded = run_route(graph, body, monkeypatch)
    text = await coro
    lines = [ln for ln in text.splitlines() if ln]
    deltas = "".join(json.loads(ln[2:]) for ln in lines if ln.startswith("0:"))
    # The trailing "\n" keeps the message from ending on the badge's tool call,
    # which made assistant-ui send the conversation again (EndsOnText).
    assert deltas == "aa it is noon\n"
    badge_at = next(i for i, ln in enumerate(lines) if ln.startswith("b:") and "cloud_answer" in ln)
    assert lines.index('0:"\\n"') > badge_at      # the last part is text, after the badge
    args = "".join(json.loads(ln[2:])["argsTextDelta"] for ln in lines if ln.startswith("c:")
                   and json.loads(ln[2:])["toolCallId"] == "toolu_1")
    assert args == '{"tz": "UTC"}'
    begins = [json.loads(ln[2:]) for ln in lines if ln.startswith("b:")]
    assert [b["toolName"] for b in begins] == ["current_time", "cloud_answer"]
    badge = next(json.loads(json.loads(ln[2:])["result"]) for ln in lines if ln.startswith("a:")
                 and json.loads(ln[2:])["toolCallId"].startswith("cloud-"))
    assert badge == {"model": "Claude Sonnet 5.5", "input_tokens": 2500, "output_tokens": 50,
                     "cost_usd": round((2500 * 2 + 50 * 10) / 1e6, 4)}
    # The badge carries "{}" as its arguments: without any, the browser kept
    # the call without `args` and the next message was rejected (422).
    badge_id = next(json.loads(ln[2:])["toolCallId"] for ln in lines if ln.startswith("b:")
                    and "cloud_answer" in ln)
    assert "".join(json.loads(ln[2:])["argsTextDelta"] for ln in lines if ln.startswith("c:")
                   and json.loads(ln[2:])["toolCallId"] == badge_id) == "{}"
    assert recorded and recorded[0]["input_tokens"] == 2500 and recorded[0]["model"] == "claude-sonnet-5-5"
    assert graph.config["configurable"]["answer_with"] == "cloud"


async def test_budget_note_streams_first(routing, monkeypatch):
    routing["spent"] = 99

    class LocalGraph:
        async def astream(self, inputs, config, stream_mode):
            self.config = config
            yield AIMessage("local answer"), {}

    graph = LocalGraph()
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            "threadId": "t1", "tools": [], "mode": "cloud"}
    coro, recorded = run_route(graph, body, monkeypatch)
    text = await coro
    deltas = "".join(json.loads(ln[2:]) for ln in text.splitlines() if ln.startswith("0:"))
    assert deltas.startswith("_This month's cloud budget is used up") and deltas.endswith("local answer")
    assert graph.config["configurable"]["answer_with"] == "local" and not recorded


# --- replay ---------------------------------------------------------------

def test_replay_shows_cloud_badge_and_escalation(cloud_config):
    messages = [
        HumanMessage("big multiplication"),
        AIMessage("", tool_calls=[{"id": "e1", "name": "escalate", "args": {"reason": "exact"}}]),
        ToolMessage('{"proposed": true, "model": "Claude Sonnet 5.5"}', tool_call_id="e1"),
        HumanMessage("Answer my last question with Claude."),
        AIMessage("It is 130431346185.", usage_metadata={"input_tokens": 900, "output_tokens": 40,
                                                         "total_tokens": 940},
                  response_metadata={"model_provider": "anthropic", "model_name": "claude-sonnet-5-5"}),
    ]
    out = to_core_messages(messages)
    assert [m["role"] for m in out] == ["user", "assistant", "user", "assistant"]
    assert out[1]["content"][0]["toolName"] == "escalate"   # kept although it has no text
    badge = out[3]["content"][-1]
    assert badge["toolName"] == "cloud_answer"
    assert json.loads(badge["result"])["model"] == "Claude Sonnet 5.5"



# --- cloud failures fall back to the local model -----------------------------

import anthropic  # noqa: E402


def api_error(cls, status):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("boom", response=httpx.Response(status, request=request), body=None)


class FailingCloudGraph:
    """Fails like Claude on the first run; answers locally when resumed."""

    def __init__(self, error):
        self.error, self.calls = error, []

    async def astream(self, graph_input, config, stream_mode):
        self.calls.append((graph_input, dict(config["configurable"])))
        if graph_input is not None:
            raise self.error
            yield  # pragma: no cover - makes this an async generator
        yield AIMessage("local answer"), {}


def body(mode="cloud"):
    return {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            "threadId": "t1", "tools": [], "mode": mode}


def reply_text(text):
    return "".join(json.loads(ln[2:]) for ln in text.splitlines() if ln.startswith("0:"))


@pytest.mark.parametrize("cls, status, says", [
    (anthropic.AuthenticationError, 401, "Claude rejected the API key"),
    (anthropic.RateLimitError, 429, "rate limit"),
    (anthropic.InternalServerError, 500, "overloaded or unavailable"),
])
async def test_cloud_failure_answers_locally(routing, monkeypatch, cls, status, says):
    graph = FailingCloudGraph(api_error(cls, status))
    coro, recorded = run_route(graph, body(), monkeypatch)
    text = reply_text(await coro)
    assert says in text and text.endswith("Answered by the local model instead._\n\nlocal answer")
    first, second = graph.calls
    assert first[1]["answer_with"] == "cloud"
    assert second == (None, {**first[1], "answer_with": "local"})   # resumed, now local
    assert not recorded                                              # nothing billed


async def test_bad_request_is_not_hidden(routing, monkeypatch):
    graph = FailingCloudGraph(api_error(anthropic.BadRequestError, 400))
    coro, _ = run_route(graph, body(), monkeypatch)
    text = reply_text(await coro)
    assert "Something went wrong while answering" in text and "local answer" not in text
    assert len(graph.calls) == 1


async def test_local_turn_errors_are_unchanged(routing, monkeypatch):
    graph = FailingCloudGraph(api_error(anthropic.AuthenticationError, 401))
    coro, _ = run_route(graph, body("local"), monkeypatch)
    text = reply_text(await coro)
    assert "Something went wrong while answering" in text and len(graph.calls) == 1


# --- reference photos: prompt block and Claude's view -------------------------

import uuid as _uuid  # noqa: E402
from datetime import datetime as _dt, timezone as _tz  # noqa: E402
from io import BytesIO as _BytesIO  # noqa: E402

from PIL import Image as _Image  # noqa: E402

from app.references.store import StoredReference  # noqa: E402


def a_reference(name="dog.jpg"):
    buf = _BytesIO()
    _Image.new("RGB", (1600, 1200), (120, 80, 40)).save(buf, "PNG")
    return StoredReference(id=_uuid.uuid4(), thread_id="t1", name=name, width=1600, height=1200,
                           png=buf.getvalue(), created_at=_dt.now(_tz.utc), deleted_at=None)


def test_reference_block_lists_ids_and_names_only():
    ref = a_reference()
    block = agent.render_reference_block([ref])
    assert f"id={ref.id}" in block and 'name="dog.jpg"' in block and "reference_ids" in block
    assert agent.render_reference_block([]) == ""


def test_claude_sees_reference_images_only_when_given():
    messages = [HumanMessage("draw this dog as an astronaut")]
    block = agent.render_reference_block([a_reference()])
    names_only = agent.cloud_prompt("BASE", messages, None, {"cloud_label": "Claude"}, block)
    assert "dog.jpg" in names_only[0].content and isinstance(names_only[-1].content, str)

    route = {"cloud_label": "Claude", "allow_documents": True,
             "reference_images": [{"name": "dog.jpg", "data": "aGVsbG8="}]}
    with_images = agent.cloud_prompt("BASE", messages, None, route, block)
    last = with_images[-1].content
    assert last[0] == {"type": "text", "text": "draw this dog as an astronaut"}
    assert last[1]["type"] == "image" and last[1]["source"]["data"] == "aGVsbG8="


class CaptureGraph:
    async def astream(self, graph_input, config, stream_mode):
        self.input, self.config = graph_input, dict(config["configurable"])
        yield AIMessage("ok"), {}


@pytest.mark.parametrize("mode, docs, expect_images", [
    ("cloud", True, True), ("cloud", False, False), ("local", True, False),
])
async def test_route_passes_reference_photos(routing, monkeypatch, mode, docs, expect_images):
    ref = a_reference()

    async def load(thread_id, user_id):
        return [ref]

    monkeypatch.setattr(route_mod, "load_thread_references", load)
    graph = CaptureGraph()
    payload = {**body(mode), "allowCloudDocuments": docs}
    coro, _ = run_route(graph, payload, monkeypatch)
    await coro
    assert str(ref.id) in graph.input["references"]
    images = graph.config.get("reference_images")
    if expect_images:
        assert images and images[0]["name"] == "dog.jpg"
        shown = _Image.open(_BytesIO(__import__("base64").b64decode(images[0]["data"])))
        assert max(shown.size) == route_mod.CLOUD_IMAGE_SIDE   # scaled down for Claude
    else:
        assert not images


# --- the message after a cloud answer ----------------------------------------

def test_tool_call_without_args_is_accepted():
    """What the browser sends back after a streamed cloud answer (seen 2026-12-10)."""
    request = route_mod.ChatRequest(threadId="t1", messages=[
        {"role": "user", "content": [{"type": "text", "text": "time?"}]},
        {"role": "assistant", "content": [
            {"type": "tool-call", "toolCallId": "c1", "toolName": "current_time"},
            {"type": "text", "text": "noon"},
            {"type": "tool-call", "toolCallId": "cloud-1", "toolName": "cloud_answer"},
        ]},
        {"role": "user", "content": [{"type": "text", "text": "thanks"}]},
    ])
    converted = route_mod.convert_to_langchain_messages(request.messages)
    assert [c["args"] for c in converted[1].tool_calls] == [{}, {}]
