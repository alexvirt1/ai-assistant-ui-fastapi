"""Tool loops, in-turn trimming and per-model chat settings (2026-12-01 failure)."""

import logging

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

from app.documents.chunker import count_message_tokens
from app.langgraph import agent
from app.models import chat_settings


def call(i, name="web_search", args=None):
    return AIMessage(content="", tool_calls=[{"id": f"c{i}", "name": name,
                                              "args": args if args is not None else {"q": f"q{i}"}}])


def result(i, text="ok"):
    return ToolMessage(content=text, tool_call_id=f"c{i}")


def turn(*rounds):
    msgs = [HumanMessage("earlier"), AIMessage("earlier answer"), HumanMessage("find jobs")]
    for r in rounds:
        msgs += r
    return msgs


# --- tool loops ----------------------------------------------------------------

def test_a_repeated_identical_call_stops_tool_use():
    msgs = turn([call(1, args={"q": "jobs"}), result(1)], [call(2, args={"q": "jobs"}), result(2)])
    assert "same arguments" in agent.tool_stop_reason(msgs)


def test_different_calls_go_on_until_the_limit(monkeypatch):
    monkeypatch.setattr(agent, "MAX_TOOL_ROUNDS", 3)
    assert agent.tool_stop_reason(turn([call(1), result(1)], [call(2), result(2)])) is None
    msgs = turn([call(1), result(1)], [call(2), result(2)], [call(3), result(3)])
    assert "3 tool steps" in agent.tool_stop_reason(msgs)


def test_calls_in_earlier_turns_do_not_count():
    msgs = [HumanMessage("a"), call(1, args={"q": "x"}), result(1), AIMessage("done"),
            HumanMessage("b"), call(2, args={"q": "x"}), result(2)]
    assert agent.tool_stop_reason(msgs) is None


def test_the_model_gets_no_tools_and_is_told_to_answer(monkeypatch):
    from langchain_core.tools import tool

    @tool
    def web_search(q: str) -> str:
        """Search."""
        return "r"

    monkeypatch.setattr(agent, "turn_route", lambda: {})
    monkeypatch.setattr(agent, "current_tag", lambda: "qwen3:8b")
    select = agent.make_model_selector([web_search])
    looping = {"messages": turn([call(1, args={"q": "x"}), result(1)],
                                [call(2, args={"q": "x"}), result(2)])}
    normal = {"messages": turn([call(1), result(1)])}
    assert not hasattr(select(looping, None), "kwargs")        # a bare model, no tools bound
    assert select(normal, None).kwargs.get("tools")
    prompt = agent.make_prompt("SYSTEM")(looping)
    assert "Do not call any more tools" in prompt[0].content


# --- in-turn trimming ------------------------------------------------------------

def test_a_long_tool_loop_keeps_the_question_and_the_newest_rounds():
    big = "word " * 900
    rounds = [[call(i), result(i, big)] for i in range(8)]
    current = [HumanMessage("find jobs")] + [m for r in rounds for m in r]
    fitted = agent.fit_turn(current, 3000)
    assert isinstance(fitted[0], HumanMessage) and fitted[0].content == "find jobs"
    assert count_message_tokens(fitted) <= 3000
    assert fitted[-1].tool_call_id == "c7"                     # newest round kept
    calls = {m.tool_calls[0]["id"] for m in fitted if isinstance(m, AIMessage)}
    results = {m.tool_call_id for m in fitted if isinstance(m, ToolMessage)}
    assert calls == results                                    # no orphans


def test_the_prompt_never_grows_past_the_turn_budget(monkeypatch):
    monkeypatch.setattr(agent, "HISTORY_MAX_TOKENS", 1000)
    monkeypatch.setattr(agent, "current_tag", lambda: "qwen3:8b")
    monkeypatch.setattr(agent, "turn_route", lambda: {})
    monkeypatch.setenv("OLLAMA_NUM_CTX", "4096")
    big = "word " * 600
    msgs = turn(*[[call(i), result(i, big)] for i in range(12)])
    out = agent.make_prompt("SYSTEM")({"messages": msgs})
    assert any(isinstance(m, HumanMessage) and m.content == "find jobs" for m in out)
    assert count_message_tokens(out[1:]) <= 2048


# --- per-model settings -------------------------------------------------------------

@pytest.fixture
def config(tmp_path, monkeypatch):
    path = tmp_path / "chat_models.yaml"
    monkeypatch.setenv("CHAT_MODELS_CONFIG", str(path))
    monkeypatch.setenv("OLLAMA_NUM_CTX", "24576")
    monkeypatch.delenv("CHAT_TEMPERATURE", raising=False)
    return path


def test_per_model_context_and_temperature(config):
    config.write_text("big:iq3:\n  num_ctx: 8192\n  temperature: model\nwarm:\n  temperature: 0.7\n")
    assert chat_settings.num_ctx("big:iq3") == 8192
    assert chat_settings.num_ctx("other") == 24576
    assert chat_settings.temperature("big:iq3") is None       # Modelfile decides
    assert chat_settings.temperature("warm") == 0.7
    assert chat_settings.temperature("other") == 0.0          # CHAT_TEMPERATURE default


def test_default_temperature_from_env(config, monkeypatch):
    config.write_text("")
    monkeypatch.setenv("CHAT_TEMPERATURE", "model")
    assert chat_settings.temperature("anything") is None


def test_the_factory_follows_the_model(config):
    from app.models.factory import make_chat_model

    config.write_text("big:iq3:\n  num_ctx: 8192\n  temperature: model\n")
    big = make_chat_model(model="big:iq3")
    usual = make_chat_model(model="qwen3:8b")
    assert (big.num_ctx, big.temperature) == (8192, None)
    assert (usual.num_ctx, usual.temperature) == (24576, 0.0)


def test_the_shipped_config_shrinks_the_big_uncensored_model(monkeypatch):
    monkeypatch.delenv("CHAT_MODELS_CONFIG", raising=False)
    assert chat_settings.num_ctx("qwen3.8-27b-uncensored:iq3_xxs") == 8192


# --- self-heal and logging ------------------------------------------------------------

async def test_a_model_that_never_fits_is_healed_once(monkeypatch):
    from app.images import comfyui, service
    from app.models.ollama import ResidentModel

    calls = []

    async def resident():
        return [ResidentModel("big:iq3", 12_000_000_000, "", 10_400_000_000)]   # always 87%

    async def unload(tag):
        calls.append("unload")
        return True

    async def hand_back():
        calls.append("hand back")

    async def nothing():
        return None

    async def idle():
        return False

    monkeypatch.setenv("COMFYUI_BASE_URL", "http://comfy")
    monkeypatch.setattr(service.ollama, "resident", resident)
    monkeypatch.setattr(service.ollama, "unload", unload)
    monkeypatch.setattr(service, "_return_gpu_to_chat", hand_back)
    monkeypatch.setattr(service, "current_tag", lambda: "big:iq3")
    monkeypatch.setattr(comfyui, "reservation", nothing)
    monkeypatch.setattr(comfyui, "queue_busy", idle)
    monkeypatch.setattr(service, "_cannot_fit", set())
    monkeypatch.setattr(service, "_pending", 0)
    monkeypatch.setattr(service, "HEAL_INTERVAL", 0)
    for _ in range(3):
        monkeypatch.setattr(service, "_last_heal", float("-inf"))
        await service.heal_chat_model()
    assert calls == ["unload", "hand back"]


def test_model_steps_are_logged_with_their_done_reason(caplog):
    from app.add_langgraph_route import log_model_step

    # The app logger may not propagate (app/server.py configures it), so listen on it directly.
    app_log = logging.getLogger("app")
    app_log.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger="app"):
            log_model_step(AIMessageChunk(content="", response_metadata={
                "done_reason": "length", "eval_count": 128, "prompt_eval_count": 9000}), "t1")
            log_model_step(AIMessageChunk(content="partial"), "t1")      # mid-stream: nothing
    finally:
        app_log.removeHandler(caplog.handler)
    assert "done_reason=length eval_count=128" in caplog.text
    steps = {(r.levelno, r.getMessage()) for r in caplog.records}   # may arrive twice via root
    assert len(steps) == 1 and next(iter(steps))[0] == logging.WARNING
