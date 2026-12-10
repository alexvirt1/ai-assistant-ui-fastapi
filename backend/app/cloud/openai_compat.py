"""ChatOpenAI for OpenAI-compatible providers that return their reasoning.

Kimi (Moonshot) and vLLM's reasoning parsers send the model's thinking as a
separate `reasoning_content` field, beside `content`. ChatOpenAI targets
OpenAI's own API and drops that field both ways (see the warning at the top of
langchain_openai.chat_models.base). For display that is what we want - the
thinking never reaches the chat - but Kimi requires each assistant message of a
tool loop to come back *with* its reasoning_content, and rejects or degrades
the turn otherwise.

So this subclass keeps the field in the message's additional_kwargs (where
streamed chunks concatenate it like any other string) and puts it back on the
assistant messages of the next request. Nothing else changes.
"""

from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI

REASONING_KEY = "reasoning_content"


class ChatOpenAICompatible(ChatOpenAI):
    """ChatOpenAI that keeps `reasoning_content` across a tool loop."""

    def _create_chat_result(self, response: Any, generation_info: dict | None = None) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        choices = (response if isinstance(response, dict) else response.model_dump()).get("choices") or []
        for generation, choice in zip(result.generations, choices):
            reasoning = (choice.get("message") or {}).get(REASONING_KEY)
            if reasoning and isinstance(generation.message, AIMessage):
                generation.message.additional_kwargs[REASONING_KEY] = reasoning
        return result

    def _convert_chunk_to_generation_chunk(
        self, chunk: dict, default_chunk_class: type, base_generation_info: dict | None
    ) -> ChatGenerationChunk | None:
        generation = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info)
        choices = chunk.get("choices") or chunk.get("chunk", {}).get("choices") or []
        if generation is not None and choices:
            reasoning = (choices[0].get("delta") or {}).get(REASONING_KEY)
            if reasoning:
                generation.message.additional_kwargs[REASONING_KEY] = reasoning
        return generation

    def _get_request_payload(self, input_: Any, *, stop: list[str] | None = None, **kwargs: Any) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        messages = self._convert_input(input_).to_messages()
        sent = payload.get("messages")
        # Chat Completions only: one payload entry per input message, in order.
        if isinstance(sent, list) and len(sent) == len(messages):
            for message, entry in zip(messages, sent):
                reasoning = isinstance(message, AIMessage) and message.additional_kwargs.get(REASONING_KEY)
                if reasoning and entry.get("role") == "assistant":
                    entry[REASONING_KEY] = reasoning
        return payload
