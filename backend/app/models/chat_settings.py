"""Per-model settings for the chat agent, from backend/chat_models.yaml.

    qwen3.8-27b-uncensored:iq3_xxs:
      num_ctx: 8192          # this model's context; default OLLAMA_NUM_CTX
      temperature: model     # use the Modelfile's sampling; or a number

Why per model: one OLLAMA_NUM_CTX does not suit every model. At 24576
qwen3.8-27b-uncensored put 13% of itself on the CPU and wrote 6.9 tok/s, at
8192 about 13.5 (measured on AI-1, 2026-12-01). And Qwen3.x models are made
for sampling (temp 1, top_k 20, top_p 0.95 in their Modelfiles); the app's
greedy temperature 0 can make them loop.

CHAT_TEMPERATURE sets the default for models not listed: a number, or "model"
for the Modelfile's own sampling. The file is re-read when it changes.
"""

import os
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).parents[2] / "chat_models.yaml"
_cache: dict = {"key": None, "data": {}}


def _path() -> Path:
    return Path(os.getenv("CHAT_MODELS_CONFIG") or DEFAULT_PATH)


def _load() -> dict:
    path = _path()
    try:
        key = (str(path), path.stat().st_mtime)
    except OSError:
        return {}
    if _cache["key"] != key:
        try:
            data = yaml.safe_load(path.read_text()) or {}
        except (OSError, yaml.YAMLError):
            data = {}
        _cache.update(key=key, data=data if isinstance(data, dict) else {})
    return _cache["data"]


def settings(tag: str) -> dict:
    data = _load()
    entry = data.get(tag)
    if entry is None and tag.endswith(":latest"):
        entry = data.get(tag.removesuffix(":latest"))
    return entry if isinstance(entry, dict) else {}


def num_ctx(tag: str) -> int:
    value = settings(tag).get("num_ctx")
    if isinstance(value, int) and value > 0:
        return value
    return int(os.getenv("OLLAMA_NUM_CTX", "8192"))


def _parse_temperature(value) -> float | None:
    if value is None or (isinstance(value, str) and value.strip().lower() == "model"):
        return None
    return float(value)


def temperature(tag: str) -> float | None:
    """The temperature to send; None leaves the Modelfile's sampling in charge."""
    entry = settings(tag)
    if "temperature" in entry:
        return _parse_temperature(entry["temperature"])
    return _parse_temperature(os.getenv("CHAT_TEMPERATURE", "0"))
