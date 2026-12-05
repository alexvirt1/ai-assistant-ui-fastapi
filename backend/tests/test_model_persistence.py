"""The chosen chat model survives a backend restart (store mocked, no Postgres)."""

import pytest

from app.models import selection, selection_store


@pytest.fixture
def stored(monkeypatch):
    state = {"value": None, "saves": []}

    async def load():
        return state["value"]

    async def save(tag):
        state["saves"].append(tag)
        state["value"] = tag

    monkeypatch.setattr(selection_store, "load", load)
    monkeypatch.setattr(selection_store, "save", save)
    monkeypatch.setattr(selection, "default_tag", lambda: "qwen3:8b")
    selection.reset()
    yield state
    selection.reset()


def vm(monkeypatch, tags):
    async def list_available():
        return tags

    async def capabilities(tag):
        return frozenset({"completion", "tools"})

    monkeypatch.setattr(selection.ollama, "list_available", list_available)
    monkeypatch.setattr(selection.ollama, "capabilities", capabilities)


async def test_a_choice_is_saved_and_restored_after_a_restart(stored, monkeypatch):
    vm(monkeypatch, ["qwen3:8b", "qwen3.6-ud:35b-a3b-iq2_m"])
    assert await selection.select("qwen3.6-ud:35b-a3b-iq2_m") == "qwen3.6-ud:35b-a3b-iq2_m"
    assert stored["saves"] == ["qwen3.6-ud:35b-a3b-iq2_m"]
    selection.reset()                                   # the restart
    assert selection.current_tag() == "qwen3:8b"
    await selection.restore()
    assert selection.current_tag() == "qwen3.6-ud:35b-a3b-iq2_m"


async def test_choosing_the_default_clears_the_saved_choice(stored, monkeypatch):
    vm(monkeypatch, ["qwen3:8b", "qwen3.6-ud:35b-a3b-iq2_m"])
    await selection.select("qwen3.6-ud:35b-a3b-iq2_m")
    await selection.select("default")
    assert stored["value"] is None
    await selection.select("qwen3:8b")                  # the default by name
    assert stored["value"] is None


async def test_a_model_gone_from_the_vm_is_not_restored(stored, monkeypatch, caplog):
    stored["value"] = "removed:model"
    vm(monkeypatch, ["qwen3:8b"])
    assert await selection.restore() is None
    assert selection.current_tag() == "qwen3:8b"


async def test_kept_while_the_vm_is_unreachable(stored, monkeypatch):
    stored["value"] = "qwen3.6-ud:35b-a3b-iq2_m"
    vm(monkeypatch, [])
    await selection.restore()
    assert selection.current_tag() == "qwen3.6-ud:35b-a3b-iq2_m"


async def test_without_a_database_nothing_is_stored(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    await selection_store.setup()
    await selection_store.save("x")
    assert await selection_store.load() is None
