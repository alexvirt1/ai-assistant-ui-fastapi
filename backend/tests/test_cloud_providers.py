"""OpenAI-compatible cloud providers (Kimi on Moonshot's API) beside Claude.

Offline: the provider is never called. What is checked is the configuration,
the request the model would send, the reasoning_content round trip a Kimi tool
loop needs, per-chat model choice, cost with cached input, and the fallback to
the local model when the provider fails.
"""

import json

import httpx
import openai
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app import add_langgraph_route as route_mod
from app.chats.messages import to_core_messages
from app.cloud import models as cloud_models
from app.cloud import usage as cloud_usage
from app.cloud.openai_compat import ChatOpenAICompatible

from test_hybrid_mode import FailingCloudGraph, Req, body, reply_text, run_route

CONFIG = """
- name: claude-sonnet
  label: Claude Sonnet 5.5
  provider: anthropic
  model: claude-sonnet-5-5
  api_key_env: TEST_ANTHROPIC_KEY
  price_per_mtok: {input: 2.0, output: 10.0}
- name: kimi-k3
  label: Kimi K3
  provider: openai_compatible
  base_url: https://api.moonshot.ai/v1/
  model: kimi-k3
  api_key_env: TEST_MOONSHOT_KEY
  price_per_mtok: {input: 3.0, output: 15.0}
- name: kimi-k3.1-pro
  label: Kimi K3.1 Pro
  provider: openai_compatible
  base_url: https://api.moonshot.ai/v1
  model: kimi-k3.1-pro
  api_key_env: TEST_MOONSHOT_KEY
  reasoning_effort: low
  fixed_sampling: true
  temperature: 0.3
  max_tokens: 8000
  price_per_mtok: {input: 2.0, output: 10.0, cached_input: 0.2}
  privacy_note: May train on what you send.
"""


@pytest.fixture
def providers(tmp_path, monkeypatch):
    path = tmp_path / "cloud_models.yaml"
    path.write_text(CONFIG)
    monkeypatch.setenv("CLOUD_MODELS_CONFIG", str(path))
    monkeypatch.delenv("CLOUD_MODEL", raising=False)
    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "sk-test")
    monkeypatch.setenv("TEST_MOONSHOT_KEY", "sk-moon")
    cloud_models.make_chat_model.cache_clear()
    yield path
    cloud_models.make_chat_model.cache_clear()


@pytest.fixture
def routing(providers, monkeypatch):
    async def month_total(user_id):
        return 0.0

    monkeypatch.setattr(cloud_usage, "month_total", month_total)
    monkeypatch.setenv("CLOUD_BUDGET_USD", "10")


# --- configuration -----------------------------------------------------------

def test_openai_compatible_offered_with_its_key(providers, monkeypatch):
    names = [m.name for m in cloud_models.available_models()]
    assert names == ["claude-sonnet", "kimi-k3", "kimi-k3.1-pro"]
    assert cloud_models.default_model().name == "claude-sonnet"     # first entry
    monkeypatch.delenv("TEST_MOONSHOT_KEY")
    assert [m.name for m in cloud_models.available_models()] == ["claude-sonnet"]


def test_unknown_provider_and_missing_base_url_are_not_offered(tmp_path, monkeypatch):
    path = tmp_path / "c.yaml"
    path.write_text("- {name: a, provider: mystery, model: m, api_key_env: K}\n"
                    "- {name: b, provider: openai_compatible, model: m, api_key_env: K}\n")
    monkeypatch.setenv("CLOUD_MODELS_CONFIG", str(path))
    monkeypatch.setenv("K", "x")
    assert cloud_models.available_models() == []


def test_describe_carries_provider_and_privacy_note(providers):
    kimi = cloud_models.get_available("kimi-k3.1-pro")
    assert kimi.describe() == {
        "name": "kimi-k3.1-pro", "label": "Kimi K3.1 Pro", "model": "kimi-k3.1-pro",
        "provider": "openai_compatible", "privacy_note": "May train on what you send.",
        "price_per_mtok": {"input": 2.0, "output": 10.0, "cached_input": 0.2},
    }


def test_cost_counts_cached_input_at_its_price(providers):
    kimi = cloud_models.get_available("kimi-k3.1-pro")
    # 10k input of which 8k cached, 1k output: 2k*2 + 8k*0.2 + 1k*10 per million.
    assert kimi.cost(10_000, 1_000, 8_000) == pytest.approx((4000 + 1600 + 10000) / 1e6)
    claude = cloud_models.get_available("claude-sonnet")
    assert claude.cost(10_000, 1_000, 8_000) == claude.cost(10_000, 1_000)  # no cached price


def test_lookup_by_model_id_prefers_exact_then_longest_prefix(providers):
    assert cloud_models.by_model_id("kimi-k3.1-pro").name == "kimi-k3.1-pro"
    assert cloud_models.by_model_id("kimi-k3").name == "kimi-k3"
    assert cloud_models.by_model_id("kimi-k3.1-pro-0101").name == "kimi-k3.1-pro"
    assert cloud_models.by_model_id("claude-sonnet-5-5-20260101").name == "claude-sonnet"


def test_for_chat_falls_back_to_the_default(providers, monkeypatch):
    assert cloud_models.for_chat("kimi-k3.1-pro").name == "kimi-k3.1-pro"
    assert cloud_models.for_chat(None).name == "claude-sonnet"
    assert cloud_models.for_chat("gone").name == "claude-sonnet"
    monkeypatch.delenv("TEST_MOONSHOT_KEY")
    assert cloud_models.for_chat("kimi-k3.1-pro").name == "claude-sonnet"


def test_cloud_answer_detection():
    assert cloud_models.is_cloud_answer({"model_provider": "openai"})
    assert cloud_models.is_cloud_answer({"model_provider": "anthropic"})
    assert not cloud_models.is_cloud_answer({"model_provider": "ollama"})
    assert not cloud_models.is_cloud_answer(None)


# --- the request Kimi gets ---------------------------------------------------

def test_kimi_request_settings(providers):
    model = cloud_models.make_chat_model("kimi-k3.1-pro")
    assert isinstance(model, ChatOpenAICompatible)
    assert model.openai_api_base == "https://api.moonshot.ai/v1"
    payload = model._get_request_payload([SystemMessage("s"), HumanMessage("hi")])
    assert payload["model"] == "kimi-k3.1-pro"
    assert payload["reasoning_effort"] == "low"
    assert payload["max_completion_tokens"] == 8000
    assert [m["role"] for m in payload["messages"]] == ["system", "user"]   # Chat Completions
    # Moonshot fixes these and rejects any other value: none is sent, even
    # though the entry names a temperature.
    for key in ("temperature", "top_p", "presence_penalty", "frequency_penalty", "n"):
        assert key not in payload


def test_temperature_is_sent_when_sampling_is_not_fixed(tmp_path, monkeypatch):
    path = tmp_path / "c.yaml"
    path.write_text("- {name: v, provider: openai_compatible, base_url: 'http://x/v1', model: m,"
                    " api_key_env: K, temperature: 0.6,"
                    " extra_body: {chat_template_kwargs: {enable_thinking: false}}}\n")
    monkeypatch.setenv("CLOUD_MODELS_CONFIG", str(path))
    monkeypatch.setenv("K", "x")
    cloud_models.make_chat_model.cache_clear()
    payload = cloud_models.make_chat_model("v")._get_request_payload([HumanMessage("hi")])
    cloud_models.make_chat_model.cache_clear()
    assert payload["temperature"] == 0.6
    assert payload["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


# --- reasoning_content round trip ---------------------------------------------

def kimi():
    return ChatOpenAICompatible(model="kimi-k3.1-pro", base_url="http://x/v1", api_key="k")


def test_reasoning_content_kept_from_a_whole_response():
    response = {"model": "kimi-k3.1-pro", "choices": [{"index": 0, "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": "", "reasoning_content": "think",
                            "tool_calls": [{"id": "c1", "type": "function", "function": {
                                "name": "current_time", "arguments": "{}"}}]}}]}
    message = kimi()._create_chat_result(response).generations[0].message
    assert message.additional_kwargs["reasoning_content"] == "think"
    assert message.tool_calls[0]["name"] == "current_time"


def test_reasoning_content_concatenates_across_stream_chunks():
    model = kimi()
    parts = []
    for piece in ("thin", "king"):
        chunk = {"model": "kimi-k3.1-pro", "choices": [{"index": 0, "delta": {
            "role": "assistant", "content": "", "reasoning_content": piece}}]}
        from langchain_core.messages import AIMessageChunk
        parts.append(model._convert_chunk_to_generation_chunk(chunk, AIMessageChunk, {}).message)
    merged = parts[0] + parts[1]
    assert merged.additional_kwargs["reasoning_content"] == "thinking"
    assert merged.content == ""          # thinking never becomes chat text


def test_reasoning_content_sent_back_on_assistant_messages():
    tool_call = {"id": "c1", "name": "current_time", "args": {}}
    messages = [
        HumanMessage("time?"),
        AIMessage("", tool_calls=[tool_call], additional_kwargs={"reasoning_content": "think"}),
        ToolMessage("noon", tool_call_id="c1"),
        AIMessage("earlier answer without reasoning"),
    ]
    sent = kimi()._get_request_payload(messages)["messages"]
    assert sent[1]["role"] == "assistant" and sent[1]["reasoning_content"] == "think"
    assert "reasoning_content" not in sent[0] and "reasoning_content" not in sent[2]
    assert "reasoning_content" not in sent[3]


# --- routing -----------------------------------------------------------------

async def test_cloud_mode_uses_the_chats_model(routing):
    route, note = await route_mod.decide_route(Req("cloud", cloud_model="kimi-k3.1-pro"), "t1", "a")
    assert note is None and route["answer_with"] == "cloud"
    assert (route["cloud_model"], route["cloud_label"]) == ("kimi-k3.1-pro", "Kimi K3.1 Pro")


async def test_unusable_choice_falls_back_to_default(routing, monkeypatch):
    monkeypatch.delenv("TEST_MOONSHOT_KEY")
    route, _ = await route_mod.decide_route(Req("cloud", cloud_model="kimi-k3.1-pro"), "t1", "a")
    assert route["cloud_model"] == "claude-sonnet"


async def test_auto_escalation_goes_to_the_default(routing):
    # The approval card named the default model; the chat's Cloud-mode pick
    # must not silently replace it.
    route, _ = await route_mod.decide_route(
        Req("auto", escalate=True, cloud_model="kimi-k3.1-pro"), "t1", "a")
    assert route["cloud_model"] == "claude-sonnet"


def test_openai_deltas_count_as_streamed():
    from langchain_core.messages import AIMessageChunk

    assert route_mod.is_streamed_delta(AIMessageChunk(content="x"), {"ls_provider": "openai"})
    assert route_mod.is_streamed_delta(
        AIMessageChunk(content="x", response_metadata={"model_provider": "openai"}), {})
    assert not route_mod.is_streamed_delta(AIMessageChunk(content="x"), {"ls_provider": "ollama"})


# --- failures fall back to the local model -----------------------------------

def openai_error(cls, status):
    request = httpx.Request("POST", "https://api.moonshot.ai/v1/chat/completions")
    return cls("boom", response=httpx.Response(status, request=request), body=None)


@pytest.mark.parametrize("cls, status, says", [
    (openai.AuthenticationError, 401, "Kimi K3.1 Pro rejected the API key. Check TEST_MOONSHOT_KEY"),
    (openai.RateLimitError, 429, "rate limit or credit balance"),
    (openai.InternalServerError, 500, "unavailable right now"),
])
async def test_kimi_failure_answers_locally(routing, monkeypatch, cls, status, says):
    graph = FailingCloudGraph(openai_error(cls, status))
    coro, recorded = run_route(graph, {**body(), "cloudModel": "kimi-k3.1-pro"}, monkeypatch)
    text = reply_text(await coro)
    assert says in text and text.endswith("Answered by the local model instead._\n\nlocal answer")
    assert graph.calls[1][1]["answer_with"] == "local" and not recorded


async def test_kimi_bad_request_is_not_hidden(routing, monkeypatch):
    graph = FailingCloudGraph(openai_error(openai.BadRequestError, 400))
    coro, _ = run_route(graph, {**body(), "cloudModel": "kimi-k3.1-pro"}, monkeypatch)
    text = reply_text(await coro)
    assert "Something went wrong while answering" in text and "local answer" not in text


# --- replay ------------------------------------------------------------------

def test_replay_badge_for_a_kimi_answer(providers):
    messages = [
        HumanMessage("hi"),
        AIMessage("hello", response_metadata={"model_provider": "openai",
                                              "model_name": "kimi-k3.1-pro"},
                  usage_metadata={"input_tokens": 10_000, "output_tokens": 1_000,
                                  "total_tokens": 11_000,
                                  "input_token_details": {"cache_read": 8_000}}),
    ]
    core = to_core_messages(messages)
    badge = next(p for p in core[-1]["content"] if p.get("toolName") == "cloud_answer")
    result = json.loads(badge["result"])
    assert result["model"] == "Kimi K3.1 Pro"
    assert result["cost_usd"] == pytest.approx(round((4000 + 1600 + 10000) / 1e6, 4))
