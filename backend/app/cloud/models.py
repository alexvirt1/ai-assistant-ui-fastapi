"""Cloud models a turn can be handed over to (hybrid mode).

Configured in backend/cloud_models.yaml (or CLOUD_MODELS_CONFIG). An entry is
offered only when its API key variable is set, so with no key the app behaves
exactly as before: everything stays local.

Two providers:

- `anthropic`: Claude, through langchain-anthropic (the official `anthropic`
  SDK underneath).
- `openai_compatible`: any OpenAI-style Chat Completions API at `base_url`
  (Kimi on Moonshot's API; later a vLLM endpoint on RunPod), through
  ChatOpenAICompatible, which keeps the provider's `reasoning_content`.

The agent loop and its tools work unchanged with either.
"""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

_DEFAULT_CONFIG = Path(__file__).parents[2] / "cloud_models.yaml"

PROVIDERS = ("anthropic", "openai_compatible")
# response_metadata["model_provider"] of an answer from a cloud model; the
# local models report "ollama".
MESSAGE_PROVIDERS = ("anthropic", "openai")


@dataclass(frozen=True)
class CloudModel:
    name: str
    label: str
    provider: str
    model: str
    api_key_env: str
    effort: str = "medium"  # Claude's thinking effort (anthropic)
    max_tokens: int = 8000
    price_input: float = 0.0  # USD per million tokens
    price_output: float = 0.0
    # Price of input read from the provider's prompt cache; None = same as input.
    price_cached_input: float | None = None
    # openai_compatible only.
    base_url: str = ""
    # Sent as the top-level reasoning_effort (Kimi: low / high / max).
    reasoning_effort: str | None = None
    # The provider fixes temperature and top_p and rejects other values (Kimi
    # K3): send none. Otherwise `temperature`, when set, is sent.
    fixed_sampling: bool = False
    temperature: float | None = None
    # Extra JSON merged into each request, e.g. chat_template_kwargs for vLLM.
    extra_body: dict | None = None
    # One line shown with the model in the mode picker, e.g. a data-use warning.
    privacy_note: str = ""

    @property
    def available(self) -> bool:
        if self.provider not in PROVIDERS or not os.getenv(self.api_key_env):
            return False
        return self.provider != "openai_compatible" or bool(self.base_url)

    def cost(self, input_tokens: int, output_tokens: int, cached_input_tokens: int = 0) -> float:
        """USD for one answer. input_tokens includes any cached ones, as providers report it."""
        cached = min(max(cached_input_tokens, 0), input_tokens)
        cached_price = self.price_input if self.price_cached_input is None else self.price_cached_input
        return ((input_tokens - cached) * self.price_input + cached * cached_price
                + output_tokens * self.price_output) / 1e6

    def describe(self) -> dict:
        price = {"input": self.price_input, "output": self.price_output}
        if self.price_cached_input is not None:
            price["cached_input"] = self.price_cached_input
        return {"name": self.name, "label": self.label, "model": self.model,
                "provider": self.provider, "privacy_note": self.privacy_note,
                "price_per_mtok": price}


def load_models(path: str | None = None) -> list[CloudModel]:
    path = Path(path or os.getenv("CLOUD_MODELS_CONFIG", str(_DEFAULT_CONFIG)))
    if not path.exists():
        return []
    models = []
    for entry in yaml.safe_load(path.read_text()) or []:
        price = entry.get("price_per_mtok") or {}
        cached = price.get("cached_input")
        temperature = entry.get("temperature")
        models.append(CloudModel(
            name=entry["name"], label=entry.get("label", entry["name"]),
            provider=entry["provider"], model=entry["model"], api_key_env=entry["api_key_env"],
            effort=entry.get("effort", "medium"), max_tokens=int(entry.get("max_tokens", 8000)),
            price_input=float(price.get("input", 0)), price_output=float(price.get("output", 0)),
            price_cached_input=None if cached is None else float(cached),
            base_url=str(entry.get("base_url", "")).rstrip("/"),
            reasoning_effort=entry.get("reasoning_effort"),
            fixed_sampling=bool(entry.get("fixed_sampling", False)),
            temperature=None if temperature is None else float(temperature),
            extra_body=entry.get("extra_body") or None,
            privacy_note=str(entry.get("privacy_note", "")).strip(),
        ))
    return models


def available_models() -> list[CloudModel]:
    return [m for m in load_models() if m.available]


def get_available(name: str | None) -> CloudModel | None:
    """A configured model with its key set, by name; None if not usable."""
    return next((m for m in available_models() if m.name == name), None) if name else None


def for_chat(name: str | None) -> CloudModel | None:
    """The cloud model a chat uses: its own choice if still usable, else the default."""
    return get_available(name) or default_model()


def default_model() -> CloudModel | None:
    """The cloud model hand-over uses: CLOUD_MODEL if set and available, else the first."""
    models = available_models()
    wanted = os.getenv("CLOUD_MODEL")
    for m in models:
        if m.name == wanted:
            return m
    return models[0] if models else None


def by_model_id(model_id: str | None) -> CloudModel | None:
    """The config entry for a provider model id, e.g. from response metadata."""
    if not model_id:
        return None
    models = load_models()
    exact = next((m for m in models if m.model == model_id), None)
    if exact:
        return exact
    # Providers may answer with a dated or suffixed id ("claude-sonnet-5-5-2026...").
    # The longest prefix wins, so "kimi-k3.1-pro" is not taken for "kimi-k3".
    prefixed = [m for m in models if model_id.startswith(m.model)]
    return max(prefixed, key=lambda m: len(m.model)) if prefixed else None


def is_cloud_answer(response_metadata: dict | None) -> bool:
    """Whether an AIMessage with this metadata came from a cloud model."""
    return (response_metadata or {}).get("model_provider") in MESSAGE_PROVIDERS


@lru_cache(maxsize=8)
def make_chat_model(name: str):
    """The LangChain chat model for a configured cloud model."""
    spec = next(m for m in load_models() if m.name == name)
    if spec.provider == "openai_compatible":
        return _openai_compatible(spec)
    return _anthropic(spec)


def _openai_compatible(spec: CloudModel):
    from .openai_compat import ChatOpenAICompatible

    settings: dict = dict(
        model=spec.model,
        base_url=spec.base_url,
        api_key=os.environ[spec.api_key_env],
        max_tokens=spec.max_tokens,
        # Token usage on the last streamed chunk, for the cost badge and budget.
        stream_usage=True,
        timeout=180,
        max_retries=2,
    )
    if spec.reasoning_effort:
        settings["reasoning_effort"] = spec.reasoning_effort
    if not spec.fixed_sampling and spec.temperature is not None:
        settings["temperature"] = spec.temperature
    if spec.extra_body:
        settings["extra_body"] = spec.extra_body
    return ChatOpenAICompatible(**settings)


def _anthropic(spec: CloudModel):
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(
        model=spec.model,
        api_key=os.environ[spec.api_key_env],
        max_tokens=spec.max_tokens,
        # Effort sets thinking depth and token spend; no temperature, which
        # current Claude models reject at non-default values.
        output_config={"effort": spec.effort},
        # If Claude's safety classifiers decline, the API retries the request
        # on the recommended fallback model server-side.
        betas=["server-side-fallback-2026-07-01"],
        model_kwargs={"fallbacks": "default"},
        default_request_timeout=180,
        max_retries=2,
    )
