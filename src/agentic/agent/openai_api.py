"""OpenAI-compatible API: ``GET /v1/models`` and ``POST /v1/chat/completions``.

This is the interface most clients (Open WebUI, LibreChat, the ``openai`` SDK,
LangChain, curl) use, so it follows the OpenAI Chat Completions contract closely:

- **Non-streaming** responses are a ``chat.completion`` with the answer in
  ``message.content``, the agent's activity in ``message.reasoning_content``,
  and token ``usage``.
- **Streaming** responses are Server-Sent Events: a role chunk, then
  ``delta.reasoning_content`` chunks while the agent works (thinking, tool calls
  and results, delegated agents' activity), then the answer in
  ``delta.content``, a ``finish_reason: "stop"`` chunk, an optional usage chunk
  (``stream_options.include_usage``), and ``data: [DONE]``. SSE comment lines
  keep idle connections open while tools run.
- **Errors** use the OpenAI error shape ``{"error": {"message", "type",
  "code"}}``. A failure after streaming has started is sent as an ``error``
  event (the ``openai`` SDK raises ``APIError``) — a failed run never looks
  like an empty answer. Agent failures carry ``x-should-retry: false`` so SDK
  retries don't re-run tools with side effects.

The conversation is stateless: clients send the full history each time.
``reasoning_content`` (and Open WebUI's ``<think>`` blocks) in assistant
messages is dropped so the agent's activity isn't fed back to the model.

**Callers cannot change the agent's instructions.** The agent's instructions
come only from `agent.yaml`. Caller-supplied ``system`` and ``developer``
messages are dropped and logged as a prompt-injection attempt (a ``SECURITY:``
warning with the full attempted text). Chat UIs that send a per-model system
prompt (e.g. Open WebUI's "System Prompt" setting) trigger this too.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, NamedTuple

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse
from opentelemetry import metrics, trace
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError
from pydantic_ai.messages import (
    BinaryContent,
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserContent,
    UserPromptPart,
)
from pydantic_ai.settings import ModelSettings

from .a2a_client import AgentDeps
from .runtime import Snapshot
from .streaming import (
    HEARTBEAT,
    Activity,
    Answer,
    activities,
    render,
    visible,
    with_heartbeat,
)

log = logging.getLogger(__name__)

_blocked_injections = metrics.get_meter(__name__).create_counter(
    "agent.security.prompt_injection.blocked",
    unit="{message}",
    description="Caller-supplied system/developer messages dropped by the agent.",
)

#: Reasoning that chat UIs send back inside assistant messages: ``<think>`` blocks
#: and Open WebUI's ``<details type="reasoning">`` blocks.
_REASONING_BLOCKS = re.compile(
    r"<think>.*?</think>\s*|<details\b[^>]*type=[\"']reasoning[\"'][^>]*>.*?</details>\s*",
    re.DOTALL | re.IGNORECASE,
)
_NO_RETRY = {"x-should-retry": "false"}
_DISCONNECT_POLL_SECONDS = 1.0


def failure_message(exc: BaseException) -> str:
    """Client-facing description of a failed run (details stay in the server log)."""
    return f"The agent failed ({type(exc).__name__}); see the agent's logs for details."


class OpenAIError(Exception):
    """An error returned to the client in the OpenAI error format."""

    def __init__(
        self,
        message: str,
        status_code: int = 400,
        type: str = "invalid_request_error",
        code: str | None = None,
        param: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.type = type
        self.code = code
        self.param = param
        self.headers = headers or {}

    def body(self) -> dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": self.type,
                "param": self.param,
                "code": self.code,
            }
        }

    def response(self) -> JSONResponse:
        return JSONResponse(
            self.body(), status_code=self.status_code, headers=self.headers
        )


# --------------------------------------------------------------------------------------
# Request model
# --------------------------------------------------------------------------------------


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="allow")
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    """The subset of the Chat Completions request this server acts on.

    Unknown fields are accepted and ignored, as the OpenAI API does for fields a
    model doesn't support. Client-side ``tools`` are ignored: the agent uses its
    own configured tools.
    """

    model_config = ConfigDict(extra="allow")

    model: str = ""
    messages: list[dict[str, Any]] = Field(min_length=1)
    stream: bool = False
    stream_options: StreamOptions | None = None
    n: int = 1
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    seed: int | None = None
    stop: str | list[str] | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    conversation_id: str | None = Field(default=None, max_length=256)

    # Set by the route from the request's headers (see `end_user_headers_from`). Private, so a
    # caller cannot supply headers for the agent's model calls in the request body.
    _end_user_headers: dict[str, str] = PrivateAttr(default_factory=dict)

    def model_settings(self) -> ModelSettings | None:
        """Sampling parameters to apply on top of the agent's own settings."""
        settings: dict[str, Any] = {
            "extra_headers": self._end_user_headers or None,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_completion_tokens or self.max_tokens,
            "seed": self.seed,
            "presence_penalty": self.presence_penalty,
            "frequency_penalty": self.frequency_penalty,
            "stop_sequences": [self.stop] if isinstance(self.stop, str) else self.stop,
        }
        settings = {k: v for k, v in settings.items() if v is not None}
        return ModelSettings(**settings) if settings else None


# --------------------------------------------------------------------------------------
# OpenAI messages → Pydantic AI prompt + history (pure)
# --------------------------------------------------------------------------------------


def _text_of(content: Any) -> str:
    """Plain text of a message's content (string or list of content parts)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            (p.get("text") or "")
            for p in content
            if isinstance(p, dict) and p.get("type") in ("text", "input_text")
        )
    return str(content)


def _user_content(content: Any) -> str | list[UserContent]:
    """Convert user message content, keeping images (URLs and data URIs)."""
    if not isinstance(content, list):
        return _text_of(content)
    parts: list[UserContent] = []
    for p in content:
        if not isinstance(p, dict):
            continue
        kind = p.get("type")
        if kind in ("text", "input_text"):
            parts.append(p.get("text") or "")
        elif kind in ("image_url", "input_image"):
            image = p.get("image_url")
            url = image.get("url") if isinstance(image, dict) else image
            if not isinstance(url, str) or not url:
                raise OpenAIError("image_url content part has no url", param="messages")
            parts.append(
                BinaryContent.from_data_uri(url)
                if url.startswith("data:")
                else ImageUrl(url)
            )
        else:
            raise OpenAIError(
                f"unsupported content part type '{kind}'", param="messages"
            )
    if all(isinstance(p, str) for p in parts):
        return "\n".join(parts)  # type: ignore[arg-type]
    return parts


def _strip_reasoning(text: str) -> str:
    return _REASONING_BLOCKS.sub("", text).strip()


class DroppedInstruction(NamedTuple):
    """A caller-supplied instruction message that was removed from the request.

    Attributes:
        index: Position of the message in the request's ``messages`` list.
        role: ``system`` or ``developer``.
        content: The message content exactly as the caller sent it.
    """

    index: int
    role: str
    content: Any


class ChatInput(NamedTuple):
    """A chat request converted for Pydantic AI.

    Attributes:
        prompt: The new user prompt (the last message).
        history: The earlier conversation as Pydantic AI messages.
        dropped: Caller-supplied system/developer messages that were removed.
    """

    prompt: str | list[UserContent]
    history: list[ModelMessage]
    dropped: tuple[DroppedInstruction, ...] = ()


def to_pydantic_ai(messages: list[dict[str, Any]]) -> ChatInput:
    """Split OpenAI chat messages into the new prompt and the prior history.

    The last message must come from the user; everything before it becomes
    Pydantic AI message history (assistant text and tool calls → model
    responses, tool results → tool returns). ``system`` and ``developer``
    messages are removed and returned in ``dropped``: the agent's instructions
    come only from its configuration.

    Raises:
        OpenAIError: For malformed or unsupported messages.
    """
    try:
        return _convert(messages)
    except OpenAIError:
        raise
    except (ValueError, TypeError, AttributeError, KeyError) as exc:
        raise OpenAIError(f"invalid messages: {exc}", param="messages") from exc


def _convert(messages: list[dict[str, Any]]) -> ChatInput:
    *earlier, last = messages
    if last.get("role") != "user":
        raise OpenAIError("the last message must have role 'user'", param="messages")

    history: list[ModelMessage] = []
    dropped: list[DroppedInstruction] = []
    tool_names: dict[str, str] = {}
    unanswered: set[str] = set()

    def require_tool_results() -> None:
        if unanswered:
            raise OpenAIError(
                "assistant tool_calls must be followed by tool messages with their "
                f"results (missing: {', '.join(sorted(unanswered))})",
                param="messages",
            )

    def add_request(part: ModelRequestPart) -> None:
        if history and isinstance(history[-1], ModelRequest):
            history[-1] = ModelRequest(parts=[*history[-1].parts, part])
        else:
            history.append(ModelRequest(parts=[part]))

    def add_response(parts: list[ModelResponsePart]) -> None:
        if not parts:
            return
        if history and isinstance(history[-1], ModelResponse):
            history[-1] = ModelResponse(parts=[*history[-1].parts, *parts])
        else:
            history.append(ModelResponse(parts=parts))

    for index, message in enumerate(earlier):
        role = message.get("role")
        content = message.get("content")
        match role:
            case "system" | "developer":
                dropped.append(DroppedInstruction(index, role, content))
            case "user":
                require_tool_results()
                add_request(UserPromptPart(content=_user_content(content)))
            case "assistant":
                parts: list[ModelResponsePart] = []
                if text := _strip_reasoning(_text_of(content)):
                    parts.append(TextPart(content=text))
                for call in message.get("tool_calls") or []:
                    function = call.get("function") or {}
                    call_id = call.get("id") or f"call_{index}_{len(parts)}"
                    tool_names[call_id] = function.get("name", "tool")
                    unanswered.add(call_id)
                    parts.append(
                        ToolCallPart(
                            tool_name=function.get("name", "tool"),
                            args=function.get("arguments") or "{}",
                            tool_call_id=call_id,
                        )
                    )
                add_response(parts)
            case "tool" | "function":
                call_id = message.get("tool_call_id") or ""
                unanswered.discard(call_id)
                add_request(
                    ToolReturnPart(
                        tool_name=message.get("name")
                        or tool_names.get(call_id, "tool"),
                        content=_text_of(content),
                        tool_call_id=call_id,
                    )
                )
            case _:
                raise OpenAIError(
                    f"unsupported message role '{role}'", param="messages"
                )

    require_tool_results()
    return ChatInput(_user_content(last.get("content")), history, tuple(dropped))


def log_dropped_instructions(
    dropped: tuple[DroppedInstruction, ...],
    *,
    client: str,
    user_agent: str,
    conversation_id: str | None,
) -> None:
    """Log each dropped system/developer message as a prompt-injection attempt.

    One ``SECURITY:`` warning per message, with the attempted instructions in
    full. The content is JSON-encoded so embedded newlines can't forge extra
    log records.
    """
    span = trace.get_current_span()
    for item in dropped:
        _blocked_injections.add(1, {"gen_ai.message.role": item.role})
        span.add_event(
            "agent.security.prompt_injection.blocked",
            {"gen_ai.message.role": item.role, "message.index": item.index},
        )
        log.warning(
            "SECURITY: prompt injection attempt blocked: dropped caller-supplied "
            "'%s' message (messages[%d]) from client=%s user_agent=%s "
            "conversation=%s; attempted instructions: %s",
            item.role,
            item.index,
            client,
            json.dumps(user_agent),
            json.dumps(conversation_id),
            json.dumps(item.content, ensure_ascii=False, default=str),
        )


# --------------------------------------------------------------------------------------
# Responses
# --------------------------------------------------------------------------------------


def _usage(answer: Answer) -> dict[str, Any]:
    usage = answer.usage
    body: dict[str, Any] = {
        "prompt_tokens": usage.input_tokens,
        "completion_tokens": usage.output_tokens,
        "total_tokens": usage.input_tokens + usage.output_tokens,
    }
    if usage.cache_read_tokens:
        body["prompt_tokens_details"] = {"cached_tokens": usage.cache_read_tokens}
    return body


class _Reasoning:
    """Renders activity as reasoning-channel text, attributing delegated thinking."""

    def __init__(self) -> None:
        self._thinking_source: tuple[str, ...] | None = None

    def text(self, item: Activity) -> str:
        if item.kind == "thinking":
            prefix = ""
            if item.source and item.source != self._thinking_source:
                prefix = f"\n[{'/'.join(item.source)}] 💭 "
            elif not item.source and self._thinking_source not in (None, ()):
                prefix = "\n"
            self._thinking_source = item.source
            return prefix + item.text
        self._thinking_source = None
        return f"\n{render(item)}\n"


def _chunk(
    completion_id: str,
    created: int,
    model: str,
    delta: dict[str, Any],
    finish_reason: str | None = None,
) -> str:
    body = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(body, ensure_ascii=False)}\n\n"


async def _events(
    snapshot: Snapshot,
    request: ChatCompletionRequest,
    chat_input: ChatInput,
    deps: AgentDeps | None,
) -> AsyncIterator[Activity | Answer]:
    async with snapshot.agent.run_stream_events(
        chat_input.prompt,
        message_history=chat_input.history or None,
        model_settings=request.model_settings(),
        conversation_id=request.conversation_id,
        deps=deps,
    ) as events:
        async for item in activities(events, snapshot.server.streaming):
            yield item


async def complete(
    snapshot: Snapshot,
    request: ChatCompletionRequest,
    chat_input: ChatInput,
    deps: AgentDeps | None = None,
) -> dict[str, Any]:
    """Run the agent to completion and build a ``chat.completion`` body."""
    reasoning = _Reasoning()
    trace: list[str] = []
    answer: Answer | None = None
    async for item in _events(snapshot, request, chat_input, deps):
        if isinstance(item, Answer):
            answer = item
        elif visible(item, snapshot.server.streaming):
            trace.append(reasoning.text(item))
    if answer is None:
        raise OpenAIError(
            "the agent finished without an answer",
            500,
            "server_error",
            "agent_error",
            headers=_NO_RETRY,
        )
    message: dict[str, Any] = {"role": "assistant", "content": answer.text}
    if reasoning_text := "".join(trace).strip():
        message["reasoning_content"] = reasoning_text
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": snapshot.model_name,
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": _usage(answer),
    }


async def stream(
    snapshot: Snapshot,
    request: ChatCompletionRequest,
    chat_input: ChatInput,
    deps: AgentDeps | None = None,
) -> AsyncIterator[str]:
    """Run the agent and yield the SSE body of a streamed chat completion."""
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    model = snapshot.model_name
    cfg = snapshot.server.streaming
    reasoning = _Reasoning()
    answer: Answer | None = None

    yield _chunk(completion_id, created, model, {"role": "assistant", "content": ""})
    try:
        async for item in with_heartbeat(
            _events(snapshot, request, chat_input, deps), cfg.heartbeat_seconds
        ):
            if item is HEARTBEAT:
                yield ": keep-alive\n\n"
            elif isinstance(item, Answer):
                answer = item
            elif visible(item, cfg):
                yield _chunk(
                    completion_id,
                    created,
                    model,
                    {"reasoning_content": reasoning.text(item)},
                )
    except OpenAIError as exc:
        yield f"data: {json.dumps(exc.body())}\n\n"
        return
    except Exception as exc:
        log.exception("chat completion stream failed")
        error = OpenAIError(
            failure_message(exc),
            500,
            "server_error",
            "agent_error",
        )
        yield f"data: {json.dumps(error.body())}\n\n"
        return

    if answer is None:
        error = OpenAIError(
            "the agent finished without an answer", 500, "server_error", "agent_error"
        )
        yield f"data: {json.dumps(error.body())}\n\n"
        return
    if answer.text:
        yield _chunk(completion_id, created, model, {"content": answer.text})
    yield _chunk(completion_id, created, model, {}, finish_reason="stop")
    if request.stream_options and request.stream_options.include_usage:
        usage = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [],
            "usage": _usage(answer),
        }
        yield f"data: {json.dumps(usage)}\n\n"
    yield "data: [DONE]\n\n"


# --------------------------------------------------------------------------------------
# Router
# --------------------------------------------------------------------------------------


class ClientDisconnected(Exception):
    """The client went away before a non-streaming response was ready."""


async def _unless_disconnected[T](request: Request, work: Awaitable[T]) -> T:
    """Await ``work``, cancelling it if the client disconnects meanwhile.

    Streaming responses are cancelled by the server on disconnect; a plain
    request handler is not, so without this a client that gives up would
    leave the agent (and its tools) running to completion.
    """
    task = asyncio.ensure_future(work)
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=_DISCONNECT_POLL_SECONDS)
            if done:
                return task.result()
            if await request.is_disconnected():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                raise ClientDisconnected()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


#: Headers that identify a chat across requests (the OpenAI API is stateless).
CONVERSATION_HEADERS = ("x-conversation-id", "x-openwebui-chat-id")


def conversation_id_from(request: Request) -> str | None:
    """A client-supplied conversation id, if any (see `CONVERSATION_HEADERS`).

    With one, an orchestrator reuses each delegated agent's A2A context across
    the turns of a chat, so remote agents remember earlier turns and tasks
    waiting for input can be continued.
    """
    for header in CONVERSATION_HEADERS:
        if value := request.headers.get(header, "").strip():
            return value[:256]
    return None


#: Headers naming the person a chat is for, as Open WebUI forwards them. The agent repeats
#: them on its own model calls, so a gateway can attribute the agent's usage to that person
#: rather than to the agent alone. They identify; they do not authenticate.
END_USER_HEADER_PREFIX = "x-openwebui-user-"


def end_user_headers_from(request: Request) -> dict[str, str]:
    """The caller's end-user headers (see `END_USER_HEADER_PREFIX`), if any."""
    return {
        name: value[:256]
        for name, value in request.headers.items()
        if name.startswith(END_USER_HEADER_PREFIX)
    }


def build_openai_router(
    current: Callable[[], Snapshot], deps: AgentDeps | None = None
) -> APIRouter:
    """Build the OpenAI-compatible routes; each request uses the current snapshot.

    Args:
        current: Returns the snapshot to use for a new request.
        deps: Process-lifetime services passed to every agent run.
    """
    router = APIRouter(tags=["OpenAI compatible"])

    @router.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        snapshot = current()
        return {
            "object": "list",
            "data": [
                {
                    "id": snapshot.model_name,
                    "object": "model",
                    "created": int(snapshot.loaded_at),
                    "owned_by": "agentic",
                }
            ],
        }

    @router.get("/v1/models/{model_id:path}", response_model=None)
    async def get_model(model_id: str) -> dict[str, Any] | JSONResponse:
        snapshot = current()
        if model_id != snapshot.model_name:
            return OpenAIError(
                f"The model '{model_id}' does not exist", 404, code="model_not_found"
            ).response()
        return {
            "id": snapshot.model_name,
            "object": "model",
            "created": int(snapshot.loaded_at),
            "owned_by": "agentic",
        }

    @router.post("/v1/chat/completions", response_model=None)
    async def chat_completions(request: Request) -> JSONResponse | StreamingResponse:
        try:
            body = await request.json()
        except ValueError:
            return OpenAIError("the request body is not valid JSON").response()
        try:
            chat = ChatCompletionRequest.model_validate(body)
        except ValidationError as exc:
            first = exc.errors()[0]
            param = ".".join(str(p) for p in first.get("loc", ()))
            return OpenAIError(
                f"invalid '{param}': {first.get('msg')}", param=param
            ).response()
        if chat.n != 1:
            return OpenAIError("only n=1 is supported", param="n").response()
        chat.conversation_id = chat.conversation_id or conversation_id_from(request)
        chat._end_user_headers = end_user_headers_from(request)
        span = trace.get_current_span()
        if chat.conversation_id:
            span.set_attribute("gen_ai.conversation.id", chat.conversation_id)
        if email := chat._end_user_headers.get(f"{END_USER_HEADER_PREFIX}email"):
            span.set_attribute("user.email", email)

        snapshot = current()
        try:  # converted (and validated) before committing to a stream
            chat_input = to_pydantic_ai(chat.messages)
        except OpenAIError as exc:
            return exc.response()
        if chat_input.dropped:
            log_dropped_instructions(
                chat_input.dropped,
                client=request.client.host if request.client else "unknown",
                user_agent=request.headers.get("user-agent", ""),
                conversation_id=chat.conversation_id,
            )

        if chat.stream:
            return StreamingResponse(
                stream(snapshot, chat, chat_input, deps),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        try:
            return JSONResponse(
                await _unless_disconnected(
                    request, complete(snapshot, chat, chat_input, deps)
                )
            )
        except ClientDisconnected:
            return JSONResponse({}, status_code=499)
        except OpenAIError as exc:
            return exc.response()
        except Exception as exc:
            log.exception("chat completion failed")
            return OpenAIError(
                failure_message(exc),
                500,
                "server_error",
                "agent_error",
                headers=_NO_RETRY,
            ).response()

    return router
