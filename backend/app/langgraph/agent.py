import os

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    trim_messages,
)
from langgraph.config import get_config
from langgraph.prebuilt import create_react_agent
from langgraph.prebuilt.chat_agent_executor import AgentState

from ..cloud import models as cloud_models
from ..cloud.history import cloud_view
from ..documents.chunker import count_message_tokens
from ..models import DEFAULT_ROLE, chat_settings, make_chat_model
from ..models.selection import current_tag
from ..tools import compose_prompt, get_enabled_specs
from ..tools.builtin.escalate import ESCALATE_HINT

load_dotenv()


def make_model(role: str = DEFAULT_ROLE):
    """The chat model for a role.

    Construction moved to app/models/factory.py so planner and executor nodes
    can request other roles later. Behaviour for the default role is unchanged
    apart from an explicit keep_alive; OLLAMA_MODEL still overrides it.
    """
    return make_chat_model(role)


# --- hybrid mode -------------------------------------------------------------
#
# Each turn's route comes from the chat route through the run's config:
#   answer_with      "local" or "cloud" - which model answers this turn
#   chat_mode        the chat's mode: "local", "auto" or "cloud"
#   cloud_model      name of the cloud model (app/cloud/models.py)
#   cloud_label      its display name
#   allow_documents  whether the chat's documents may go to the cloud model

# Bound only to the local model in auto mode.
AUTO_ONLY_TOOLS = {"escalate"}
# Bound to a cloud model only when the chat allows its documents to be sent.
DOCUMENT_TOOLS = {"search_document"}

CLOUD_PREAMBLE = (
    "You are {label}. The user's private assistant normally runs a small local model; this "
    "turn has been handed over to you because it needs a stronger model. Answer the user's "
    "latest message directly and completely, in the user's language. Earlier turns are shown "
    "as text only. The user's attached documents are not shared with you unless they allowed "
    "it for this chat.\n\n"
)

# History sent to a cloud model, in tokens: it is paid for on every turn.
CLOUD_HISTORY_MAX_TOKENS = int(os.getenv("CLOUD_HISTORY_MAX_TOKENS", "8000"))


def turn_route() -> dict:
    """This run's hybrid-mode settings (empty outside a graph run)."""
    try:
        config = get_config()
    except RuntimeError:
        return {}
    return dict((config or {}).get("configurable") or {})


def tools_for(route: dict, tools: list) -> list:
    """The tools the model answering this turn may call."""
    to_cloud = route.get("answer_with") == "cloud"
    chosen = []
    for t in tools:
        if t.name in AUTO_ONLY_TOOLS and (to_cloud or route.get("chat_mode") != "auto"):
            continue
        if to_cloud and t.name in DOCUMENT_TOOLS and not route.get("allow_documents"):
            continue
        chosen.append(t)
    return chosen


# --- tool loops -------------------------------------------------------------
#
# Seen 2026-12-01 (qwen3.8-27b-uncensored): the model called the same tool with
# the same arguments 23 times in one turn, each round adding ~500 tokens, until
# the prompt reached num_ctx; Ollama then dropped the oldest messages, the
# user's among them, and the model's renderer refused ("no user query found in
# messages"). So a turn gets at most MAX_TOOL_ROUNDS tool rounds, and a repeat
# of a call already made in the turn ends the tool use: the next model call has
# no tools and is told to answer from what it has.

MAX_TOOL_ROUNDS = int(os.getenv("MAX_TOOL_ROUNDS", "8"))


def current_turn(messages: list) -> list:
    """The messages from the latest human message on (the turn being answered)."""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return messages[i:]
    return list(messages)


def _call_key(call: dict) -> tuple:
    import json

    return call.get("name"), json.dumps(call.get("args") or {}, sort_keys=True, default=str)


def tool_stop_reason(messages: list) -> str | None:
    """Why the next model call must answer without tools, or None."""
    rounds = [m for m in current_turn(messages) if isinstance(m, AIMessage) and m.tool_calls]
    seen: set = set()
    for message in rounds:
        for call in message.tool_calls:
            key = _call_key(call)
            if key in seen:
                return (f"You called {call.get('name')} again with the same arguments; its result "
                        "is already above. Do not call any more tools. Answer the user now from "
                        "what you have, and say what you could not find.")
            seen.add(key)
    if len(rounds) >= MAX_TOOL_ROUNDS:
        return (f"You have used {len(rounds)} tool steps for this message, the limit. Do not call "
                "any more tools. Answer the user now from what you have, and say what is missing.")
    return None


def make_model_selector(tools: list):
    """The agent's model, re-resolved on every step from the selection.

    A callable rather than a model so a switch takes effect on the next model
    call without rebuilding the graph - including mid-turn, right after the
    switch_model tool returns. Bound models are cached per model and tool set,
    since binding the tool schemas on every step would be repeated work.

    A turn routed to the cloud (hybrid mode) gets the configured cloud model
    with the same tools, minus the ones it may not use (see tools_for).
    """
    bound = {}

    def select_model(state, runtime):
        route = turn_route()
        chosen = tools_for(route, tools)
        messages = state.get("messages", []) if hasattr(state, "get") else []
        if tool_stop_reason(messages):
            chosen = []     # answer now: see tool_stop_reason
        names = tuple(sorted(t.name for t in chosen))
        if route.get("answer_with") == "cloud" and route.get("cloud_model"):
            key = ("cloud", route["cloud_model"], names)
            if key not in bound:
                bound[key] = cloud_models.make_chat_model(route["cloud_model"]).bind_tools(chosen)
            return bound[key]
        # During AI-1's reservation a big chat model is replaced for the turn
        # by a small one on the CPU (images/service.reserved_gpu_plan).
        tag = route.get("local_model") or current_tag()
        extra = {k: route[f"local_{k}"] for k in ("num_gpu", "num_thread")
                 if route.get(f"local_{k}") is not None}
        key = (tag, names, tuple(sorted(extra.items())))
        if key not in bound:
            model = make_chat_model(DEFAULT_ROLE, model=tag, **extra)
            bound[key] = model.bind_tools(chosen) if chosen else model
        return bound[key]

    return select_model


BASE_PROMPT = (
    "You are a private local assistant. "
    # The frontend renders math with remark-math, which recognises $...$ and
    # $$...$$ only. Left to itself the model often emits \\(...\\) or \\[...\\],
    # which would show up as literal backslashes.
    "Write any mathematics as LaTeX: $...$ for inline math and $$...$$ on its "
    "own lines for displayed equations. Do not use \\( \\) or \\[ \\]. "
    # The frontend draws ```mermaid fences as diagrams (MermaidDiagram.tsx).
    # Without this the model answers "draw a flowchart" with ASCII art or a
    # list of steps. Worded as "when asked or clearly useful" so it does not
    # start decorating every answer with a diagram.
    "When the user asks for a diagram, flowchart, sequence, or other chart, or "
    "one would clearly help, draw it in a ```mermaid code block; the chat "
    "renders it as a diagram."
)

# Token budget for conversation history handed to the model, excluding the
# system prompt and the tool schemas. Kept well under OLLAMA_NUM_CTX so there is
# room for both of those plus the response.
#
# The default is derived from the context window rather than fixed, because the
# two have to move together: raising OLLAMA_NUM_CTX alone leaves the extra
# window unused, and raising this alone overflows it. A third of the window
# matches the ratio this ran at before (3000 of 8192).
HISTORY_MAX_TOKENS = int(
    os.getenv("HISTORY_MAX_TOKENS")
    or int(os.getenv("OLLAMA_NUM_CTX", "8192")) // 3
)


def history_budget(tag: str) -> int:
    """History tokens for `tag`: a third of its own context when chat_models.yaml
    gives it one (and HISTORY_MAX_TOKENS is not set), else HISTORY_MAX_TOKENS."""
    if chat_settings.settings(tag).get("num_ctx") and not os.getenv("HISTORY_MAX_TOKENS"):
        return chat_settings.num_ctx(tag) // 3
    return HISTORY_MAX_TOKENS


def turn_budget(tag: str) -> int:
    """Most the current turn may take when it alone is over the history budget.

    Half the context: room is left for the system prompt and tool schemas
    (~6K tokens) and the answer, so Ollama never has to cut messages itself.
    """
    return max(history_budget(tag), chat_settings.num_ctx(tag) // 2)


def fit_turn(turn: list, budget: int) -> list:
    """The current turn within `budget` tokens, dropping its oldest tool rounds.

    The human message always stays, and a tool round (the AIMessage with its
    calls and their ToolMessages) goes as a whole, so no result is orphaned.
    The latest round always stays.
    """
    if not turn or count_message_tokens(turn) <= budget:
        return turn
    head, rest = turn[:1], turn[1:]
    rounds: list[list] = []
    for message in rest:
        if isinstance(message, AIMessage) or not rounds:
            rounds.append([message])
        else:
            rounds[-1].append(message)
    while len(rounds) > 1 and count_message_tokens(head + [m for r in rounds for m in r]) > budget:
        rounds.pop(0)
    return head + [m for r in rounds for m in r]


class DocumentAwareState(AgentState, total=False):
    """Agent state plus a block describing any attached documents.

    Carried in state rather than in the conversation because the conversation
    is trimmed. An attached-document reference sent as a chat message sits in
    the *oldest* turn, which is exactly what HISTORY_MAX_TOKENS discards first -
    measured at 121 messages, the reference was gone and the agent could no
    longer reach a document it had been given. Pinned to the system prompt it
    survives any thread length.
    """

    documents: str
    # Reference photos attached to the conversation (render_reference_block).
    references: str


def render_reference_block(references: list) -> str:
    """The reference photos, by id and name, for the system prompt; empty if none.

    The model never gets the image data here: qwen3:8b cannot see images. It
    only needs the ids to pass to generate_image.
    """
    if not references:
        return ""
    lines = [f'- id={r.id} name="{r.name}" {r.width}x{r.height}'
             + (f' shows: {r.caption}' if getattr(r, "caption", None) else "")
             for r in references]
    return (
        "Reference photos attached to this conversation:\n" + "\n".join(lines)
        + "\n\nWhen the user wants an image that looks like one of them, call "
        "generate_image with its id in reference_ids; the first id you pass is image 1, "
        "the second image 2, and the prompt names each subject by that number with a "
        "short description (use what a photo shows, when listed; a photo without it is "
        "described to the image model automatically). A message that attaches a photo "
        "contains <reference-image id=\"...\" name=\"...\" />; unless the user says "
        "otherwise, use the photos of their latest message that has any. You cannot "
        "see these photos; never describe what is in them unless the user told you."
    )


def render_document_block(documents: list[dict]) -> str:
    """The reminder appended to the system prompt, or empty if none."""
    if not documents:
        return ""
    lines = [
        f'- id={d.get("id")} name="{d.get("name", "?")}" '
        f'sections={d.get("sections", "?")}'
        for d in documents
    ]
    return (
        "Documents attached to this conversation:\n"
        + "\n".join(lines)
        + "\n\nTheir text is NOT in this conversation. Call search_document with "
        "the matching id to answer ANY question about them, including follow-up "
        "questions - passages already in the conversation were retrieved for an "
        "earlier question and will not answer a new one. Measured: with a large "
        "set of passages from a previous question filling the context, the model "
        "reached for web_search instead and answered from the internet. Never "
        "use web_search or fetch_page for a question about an attached document, "
        "and never tell the user you lack the document or ask for its id - it is "
        "listed above."
    )


STALE_TOOL_RESULT = (
    "[Passages from an earlier question in this conversation. They have been "
    "removed because they were retrieved for that question, not this one. "
    "Call search_document again to answer the current question.]"
)


def _retire_stale_tool_results(messages: list) -> list:
    """Blank tool results from turns before the current one.

    A document search returns ~11 000 tokens of passages. Left in the history
    they are both the largest thing in the context and stale by construction -
    chosen to answer a question that has already been answered. Measured with
    one such result in the history, the agent stopped calling search_document
    for the next question: it answered from those passages, reached for
    web_search instead, and on one run invented a section number that appeared
    nowhere in them.

    The message itself is kept and only its content replaced. Dropping it would
    orphan the AIMessage tool call that produced it, which providers reject.

    Only results from *earlier* turns are retired; everything from the current
    human turn onward is what the model is working with right now.
    """
    last_human = -1
    for i, message in enumerate(messages):
        if isinstance(message, HumanMessage):
            last_human = i
    if last_human <= 0:
        return messages

    out = list(messages)
    for i in range(last_human):
        message = out[i]
        if isinstance(message, ToolMessage) and message.content != STALE_TOOL_RESULT:
            out[i] = ToolMessage(
                content=STALE_TOOL_RESULT,
                tool_call_id=message.tool_call_id,
                name=getattr(message, "name", None),
            )
    return out


def _minimal_tail(messages: list) -> list:
    """Smallest suffix still valid to send when the budget trims to nothing.

    Taking just the final message is not safe: mid-ReAct-loop that message is
    often a ToolMessage, and a tool result whose calling AIMessage is absent is
    rejected by the provider. A tool returning a payload larger than the whole
    budget is enough to reach this.

    Prefers the last human turn onward. Exceeding the budget here is deliberate
    — an over-long prompt gets truncated by the provider, an invalid one errors.
    """
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return messages[i:]

    # No human turn in range: keep a trailing tool result with its call.
    last = messages[-1] if messages else None
    if isinstance(last, ToolMessage):
        for i in range(len(messages) - 2, -1, -1):
            message = messages[i]
            if isinstance(message, AIMessage) and any(
                call["id"] == last.tool_call_id for call in message.tool_calls or []
            ):
                return messages[i:]
    return messages[-1:]


def make_prompt(system_prompt: str):
    """Build the callable that assembles the model's input from graph state.

    The full conversation lives in the checkpointer and grows without bound,
    while the context window does not. Ollama truncates an oversized prompt
    from the front — exactly where the system prompt sits — so a long thread
    silently loses its tool instructions while stale assistant answers, being
    recent, survive. The model then repeats old answers instead of calling
    tools.

    Trimming here rather than in the route matters: the route only passes the
    newest human message, so by the time a request arrives the history has
    already been loaded from the checkpointer inside the graph. This runs on
    every model call, including each step of the ReAct loop.

    Trimming affects only what the model sees. Nothing is deleted from the
    checkpointer, so the stored transcript stays complete.
    """
    system = SystemMessage(system_prompt)

    def prompt(state) -> list:
        messages = state["messages"]
        # Appended per call, so an attached document stays reachable however
        # long the thread grows.
        attached = state.get("documents") if hasattr(state, "get") else None
        references = state.get("references") if hasattr(state, "get") else None
        route = turn_route()

        if route.get("answer_with") == "cloud":
            return cloud_prompt(system_prompt, messages, attached, route, references)

        base = system_prompt
        if route.get("chat_mode") == "auto":
            base = f"{system_prompt}\n- {ESCALATE_HINT}"
        stop = tool_stop_reason(messages)
        if stop:
            base = f"{base}\n\n{stop}"
        tag = route.get("local_model") or current_tag()
        extras = "\n\n".join(block for block in (attached, references) if block)
        active_system = (
            SystemMessage(f"{base}\n\n{extras}") if extras
            else (system if base is system_prompt else SystemMessage(base))
        )
        # Before trimming, not after: retiring these frees the single largest
        # block in the context, so the budget goes to actual conversation.
        messages = _retire_stale_tool_results(messages)
        trimmed = trim_messages(
            messages,
            max_tokens=history_budget(tag),
            # Script-aware, unlike count_tokens_approximately: on Russian that
            # one undercounts by ~1.94x, so the trimmer kept nearly double its
            # budget and could overflow the real context window. Identical on
            # ASCII, so English threads trim exactly as before.
            token_counter=count_message_tokens,
            strategy="last",
            # Never begin on an orphaned ToolMessage: a tool result whose
            # calling AIMessage was trimmed away is rejected by the provider.
            start_on="human",
            # The system prompt is prepended explicitly, so keep it out of
            # both the window and the budget.
            include_system=False,
            allow_partial=False,
        )
        # A single turn larger than the budget can trim to nothing; sending
        # only a system prompt would lose the user's question entirely.
        if not trimmed:
            trimmed = _minimal_tail(messages)
            # The current turn alone is over budget (a long tool loop): drop
            # its oldest tool rounds rather than let it reach num_ctx.
            if trimmed and isinstance(trimmed[0], HumanMessage):
                trimmed = fit_turn(list(trimmed), turn_budget(tag))
        return [active_system] + list(trimmed)

    return prompt


def cloud_prompt(system_prompt: str, messages: list, attached: str | None, route: dict,
                 references: str | None = None) -> list:
    """What a cloud model is sent for a handed-over turn.

    Earlier turns as text only (app/cloud/history.py), trimmed to
    CLOUD_HISTORY_MAX_TOKENS; the document block only when the chat allows it.
    Reference photos: always their ids and names (so it can call
    generate_image with them); the images themselves only when the chat allows
    documents, attached to the current question. They come from the run's
    config, not the state, so they are never written to the checkpoint.
    """
    text = CLOUD_PREAMBLE.format(label=route.get("cloud_label") or "a cloud model") + system_prompt
    if attached and route.get("allow_documents"):
        text += f"\n\n{attached}"
    if references:
        text += f"\n\n{references}"
        if route.get("reference_images"):
            text += ("\n\nThe reference photos are attached to the user's latest message, "
                     "in the order listed, so you can see them; describe what matters for "
                     "the image in the generate_image prompt.")
    view = cloud_view(messages)
    trimmed = trim_messages(
        view,
        max_tokens=CLOUD_HISTORY_MAX_TOKENS,
        token_counter=count_message_tokens,
        strategy="last",
        start_on="human",
        include_system=False,
        allow_partial=False,
    )
    out = [SystemMessage(text)] + list(trimmed or _minimal_tail(view))
    images = route.get("reference_images") or []
    if images:
        out = _attach_images(out, images)
    return out


def _attach_images(messages: list, images: list[dict]) -> list:
    """Add images to the last user message, as Anthropic image blocks."""
    from ..chats.messages import content_to_text

    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            blocks = [{"type": "text", "text": content_to_text(messages[i].content)}] + [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": image["data"]}}
                for image in images
            ]
            return messages[:i] + [HumanMessage(content=blocks)] + messages[i + 1:]
    return messages


def build_graph(checkpointer=None):
    specs = get_enabled_specs()
    tools = [spec.tool for spec in specs]
    return create_react_agent(
        model=make_model_selector(tools),
        tools=tools,
        prompt=make_prompt(compose_prompt(BASE_PROMPT, specs)),
        state_schema=DocumentAwareState,
        checkpointer=checkpointer,
    )
