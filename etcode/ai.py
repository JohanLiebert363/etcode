"""Talks to the AI providers through LiteLLM."""
from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from types import SimpleNamespace

from . import config

MAX_ATTEMPTS = 4
MAX_WAIT = 90          # never wait longer than this between retries (seconds)
EFFORT_PROVIDERS = {"openai", "gemini"}   # Claude needs thinking blocks passed back with tools; not supported yet
_last_request = [0.0]
_pace_lock = threading.Lock()      # subagents and /ask send requests from several threads
_learned: dict[str, int] = {}   # per-minute limits discovered from errors, per provider


class MissingKeyError(ValueError):
    pass


class OllamaUnavailableError(RuntimeError):
    """Ollama is not reachable. Retrying does not help, so this is raised straight away."""


@dataclass
class Reply:
    """One answer from the AI. usage = {prompt, completion, estimated, cost} (cost may be None)."""
    content: str = ""
    tool_calls: list = field(default_factory=list)
    usage: dict | None = None


def _transient_types() -> tuple:
    import litellm

    names = ("RateLimitError", "ServiceUnavailableError", "Timeout", "APIConnectionError",
             "InternalServerError", "BadGatewayError")
    return tuple(t for t in (getattr(litellm, n, None) for n in names) if isinstance(t, type))


def is_connection_error(error: Exception) -> bool:
    text = str(error).lower()
    return (type(error).__name__ in ("APIConnectionError", "ConnectError", "ConnectionError")
            or "connection refused" in text or "failed to establish a new connection" in text)


def is_rate_limit(error: Exception) -> bool:
    text = str(error).lower()
    return (type(error).__name__ == "RateLimitError" or "429" in text
            or "resource_exhausted" in text or "rate limit" in text)


def suggested_wait(error: Exception) -> float | None:
    """Seconds the provider asked us to wait ("retry in 18.4s"), if it said."""
    text = str(error)
    for pattern in (r"retry in ([\d.]+)\s*s", r'"retryDelay":\s*"([\d.]+)s"', r"retry-after\D*(\d+)"):
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return float(match.group(1))
    return None


def describe_rate_limit(error: Exception) -> str:
    """Which limit was hit, in plain words."""
    text = str(error).lower().replace(" ", "")
    if "perday" in text:
        return "its daily limit"
    if "insufficient_quota" in text or "limit:0" in text:
        return "its quota (the account may need billing turned on)"
    if "perminute" in text or suggested_wait(error) is not None:
        return "its per-minute limit"
    return "its request limit"


def learn_limit(provider: str, error: Exception):
    """If the error states a per-minute limit ("limit: 5"), pace requests below it from now on.
    Returns (limit, pace) when something new was learned. A pace set by the user always wins."""
    text = str(error)
    if "perminute" not in text.lower().replace(" ", "") or config.REQUESTS_PER_MINUTE:
        return None
    match = re.search(r'"quotaValue":\s*"(\d+)"', text) or re.search(r"limit:\s*(\d+)", text)
    if not match:
        return None
    limit = int(match.group(1))
    pace = max(1, limit - 1)
    if limit < 1 or _learned.get(provider) == pace:
        return None
    _learned[provider] = pace
    return limit, pace


def retry_delay(error: Exception, attempt: int) -> float | None:
    """How long to wait before trying again, or None when retrying cannot help."""
    text = str(error).lower()
    if is_rate_limit(error):
        # Daily limits and unpaid accounts will not clear by waiting a few seconds.
        if "perday" in text.replace(" ", "") or "insufficient_quota" in text or "limit: 0" in text:
            return None
        hint = suggested_wait(error)
        return min((hint + 1) if hint is not None else 10 * (attempt + 1), MAX_WAIT)
    if isinstance(error, _transient_types()) or any(m in text for m in ("503", "502", "504", "overloaded")):
        return 2 ** (attempt + 1)
    return None


def _pace(notify, provider: str | None = None) -> None:
    """Optional spacing between requests (ETCODE_REQUESTS_PER_MINUTE) for low-quota plans."""
    per_minute = config.REQUESTS_PER_MINUTE or _learned.get(provider, 0)
    with _pace_lock:     # reserve a slot, then wait for it without blocking the others
        now = time.monotonic()
        start = max(now, _last_request[0] + 60.0 / per_minute) if per_minute > 0 else now
        _last_request[0] = max(_last_request[0], start)
    wait = start - now
    if wait > 1 and notify:
        notify(f"Pacing requests to stay under {per_minute} per minute. Waiting {wait:.0f}s...")
    if wait > 0:
        time.sleep(wait)


def _get(obj, name):
    if obj is None:
        return None
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _merge_tool_call(calls: list, piece) -> None:
    """Add one streamed tool-call fragment to the calls collected so far."""
    index, call_id, function = _get(piece, "index"), _get(piece, "id"), _get(piece, "function")
    name, arguments = _get(function, "name") or "", _get(function, "arguments") or ""
    target = None
    for existing in reversed(calls):
        same_index = index is None or existing["index"] == index
        same_id = not call_id or not existing["id"] or existing["id"] == call_id
        if same_index and same_id and (index is not None or not call_id):
            target = existing
            break
    if target is None:
        target = {"index": index if index is not None else len(calls), "id": "", "name": "", "args": ""}
        calls.append(target)
    if call_id and not target["id"]:
        target["id"] = call_id
    if name and not target["name"]:
        target["name"] = name
    elif name and name != target["name"]:
        target["name"] += name
    target["args"] += arguments


def collect_stream(chunks, on_text) -> Reply:
    """Read a streamed response, calling on_text for each piece of text as it arrives."""
    text, calls, usage = [], [], None
    for chunk in chunks:
        usage = _get(chunk, "usage") or usage
        choices = _get(chunk, "choices") or []
        delta = _get(choices[0], "delta") if choices else None
        if delta is None:
            continue
        piece = _get(delta, "content")
        if piece:
            text.append(piece)
            on_text(piece)
        for tool_piece in _get(delta, "tool_calls") or []:
            _merge_tool_call(calls, tool_piece)
    tool_calls = [SimpleNamespace(id=c["id"] or f"call_{i}", type="function",
                                  function=SimpleNamespace(name=c["name"], arguments=c["args"] or "{}"))
                  for i, c in enumerate(calls) if c["name"]]
    return Reply("".join(text), tool_calls, usage)


def _cost(model: str, prompt: int, completion: int):
    try:
        import litellm

        prompt_cost, completion_cost = litellm.cost_per_token(
            model=model, prompt_tokens=prompt, completion_tokens=completion)
        return float(prompt_cost) + float(completion_cost)
    except Exception:
        return None   # a model litellm has no prices for


def finish_usage(reply: Reply, model: str, messages: list) -> Reply:
    """Turn the provider's usage numbers (or an estimate) into reply.usage."""
    raw = reply.usage
    prompt, completion = _get(raw, "prompt_tokens"), _get(raw, "completion_tokens")
    estimated = False
    if not prompt:
        prompt, estimated = estimate_tokens(messages), True
    if not completion:
        arguments = sum(len(c.function.arguments) for c in reply.tool_calls)
        completion, estimated = int((len(reply.content) + arguments) / 3.5), True
    reply.usage = {"prompt": int(prompt), "completion": int(completion), "estimated": estimated,
                   "cost": _cost(model, int(prompt), int(completion))}
    return reply


_CALL_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|\Z)|```\w*\s*\n(.*?)\n?\s*```", re.DOTALL)


# A value between backticks, as in JavaScript. It ends at a backtick that is followed by the next key or the end.
_BACKTICKS = re.compile(r':\s*`(.*?)`(?=\s*(?:,\s*"\w+"\s*:|\}\s*(?:[},\]]|\Z)))', re.DOTALL)


def _read_calls(text: str, names: set[str]) -> list[tuple[str, str]] | None:
    """[(name, arguments as JSON)] when the text is nothing but calls of known tools, otherwise None."""
    text = _BACKTICKS.sub(lambda match: ": " + json.dumps(match.group(1)), text)
    decoder, found, position = json.JSONDecoder(strict=False), [], 0
    text = re.sub(r"\A\s*(?:\d+[.)]|[-*])\s+(?=[{\[])", "", text).strip()      # "1. {...}": a call as a list item
    while position < len(text):
        try:
            data, position = decoder.raw_decode(text, position)
        except ValueError:
            return None
        for call in data if isinstance(data, list) else [data]:
            if isinstance(call, dict) and isinstance(call.get("function"), dict):
                call = call["function"]
            if not isinstance(call, dict) or not isinstance(call.get("name"), str) or call["name"] not in names:
                return None
            arguments = call.get("arguments", call.get("parameters"))
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments, strict=False)
                except ValueError:
                    return None
            if not isinstance(arguments, dict):
                return None
            found.append((call["name"], json.dumps(arguments)))
        while position < len(text) and text[position] in " \t\r\n,;":
            position += 1
    return found or None


def calls_in_text(text: str, names: set[str]) -> tuple[str, list]:
    """Small local models often write a tool call as text instead of making it. Returns (the rest of the
    text, the calls). Only whole blocks that are valid calls of tools that were offered count."""
    calls = _read_calls(text, names)
    rest = "" if calls else text
    if not calls:
        calls = []

        def take(match):
            found = _read_calls(match.group(1) or match.group(2) or "", names)
            calls.extend(found or [])
            return "" if found else match.group(0)

        rest = _CALL_BLOCK.sub(take, text).strip()
    return rest, [SimpleNamespace(id=f"call_text_{number}", type="function",
                                  function=SimpleNamespace(name=name, arguments=arguments))
                  for number, (name, arguments) in enumerate(calls)]


def chat(provider: str, messages: list, tools: list | None = None, notify=None, on_text=None,
         effort: str | None = None, model: str | None = None, schema: dict | None = None) -> Reply:
    """Send one request and return a Reply. With on_text, the answer is streamed:
    on_text(piece) is called as text arrives. model replaces the provider's usual model.
    With schema, the answer is JSON of that shape."""
    if provider not in config.PROVIDERS:
        raise ValueError(f"Unknown provider: {provider}")

    key = config.get_key(provider) if provider != "ollama" else None

    if provider != "ollama" and not key:
        info = config.PROVIDERS[provider]
        raise MissingKeyError(
            f"No API key for {info['label']}. Run `etcode keys` to add one, "
            f"or set {info['env']}."
        )
    import litellm  # imported late: it is slow to load

    litellm.drop_params = True
    litellm.suppress_debug_info = True

    model = model or config.model_for(provider)
    kwargs = dict(
        model=model,
        messages=messages,
        timeout=config.REQUEST_TIMEOUT,
        num_retries=0,
    )

    if provider == "ollama":
        kwargs["api_base"] = config.OLLAMA_API_BASE
        if config.OLLAMA_CONTEXT > 0:
            kwargs["num_ctx"] = config.OLLAMA_CONTEXT
    else:
        kwargs["api_key"] = key
    if schema:
        kwargs["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}
        kwargs["temperature"] = 0
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    if effort and provider in EFFORT_PROVIDERS:
        kwargs["reasoning_effort"] = effort
    if on_text is not None:
        kwargs["stream"] = True
        kwargs["stream_options"] = {"include_usage": True}

    for attempt in range(MAX_ATTEMPTS):
        _pace(notify, provider)
        shown = [False]

        def emit(piece, shown=shown):
            shown[0] = True
            on_text(piece)

        try:
            response = litellm.completion(**kwargs)
            if on_text is not None:
                reply = collect_stream(response, emit)
            else:
                message = response.choices[0].message
                reply = Reply(message.content or "", list(message.tool_calls or []), getattr(response, "usage", None))
            finish_usage(reply, model, messages)
            if provider == "ollama" and tools and not reply.tool_calls:
                rest, calls = calls_in_text(reply.content, {tool["function"]["name"] for tool in tools})
                if calls:
                    reply.content, reply.tool_calls = rest, calls
            return reply
        except Exception as error:
            if shown[0]:
                raise    # text is already on screen; retrying would print it twice
            if provider == "ollama" and is_connection_error(error):
                raise OllamaUnavailableError(
                    f"Cannot reach Ollama at {config.OLLAMA_API_BASE}. "
                    "Start it with `ollama serve` (or `etcode local`), or switch provider with /provider."
                ) from error
            learned = learn_limit(provider, error) if is_rate_limit(error) else None
            if learned and notify:
                notify(f"This plan allows {learned[0]} requests per minute. "
                       f"Etcode will now pace itself to {learned[1]} per minute.")
            wait = retry_delay(error, attempt)
            if wait is None or attempt == MAX_ATTEMPTS - 1:
                raise
            if notify:
                reason = "Rate limit reached." if is_rate_limit(error) else "The provider is busy."
                notify(f"{reason} Retrying in {wait:.0f}s...")
            time.sleep(wait)


def estimate_tokens(messages: list) -> int:
    """Rough size estimate (about 3.5 characters per token). Good enough for trimming."""
    chars = 0
    for m in messages:
        chars += len(str(m.get("content") or ""))
        chars += len(str(m.get("tool_calls") or ""))
    return int(chars / 3.5)


def trim_history(messages: list, budget_tokens: int) -> tuple[list, int]:
    """Drop the oldest whole turns until the history fits the budget.
    The newest turn is never dropped. Returns (messages, dropped_count)."""
    kept = list(messages)
    dropped = 0
    while estimate_tokens(kept) > budget_tokens:
        next_turn = next((i for i, m in enumerate(kept) if i > 0 and m.get("role") == "user"), None)
        if next_turn is None:
            break
        dropped += next_turn
        kept = kept[next_turn:]
    return kept, dropped


def explain_error(error: BaseException, provider: str) -> str:
    """Turn a long provider error into something a person can act on."""
    text = str(error)
    lowered = text.lower()
    if is_rate_limit(error):
        label = config.PROVIDERS.get(provider, {}).get("label", provider)
        lines = [f"{label} refused the request: rate limit or quota reached."]
        wait = suggested_wait(error)
        if "perday" in lowered.replace(" ", "") or "insufficient_quota" in lowered:
            lines.append("This looks like a daily limit or an unpaid quota, so waiting a few minutes will not help.")
        elif wait:
            lines.append(f"It asked for a wait of about {wait:.0f} seconds.")
        lines.append("Etcode makes one request per step, and free plans allow only a few per minute "
                     "(Gemini's free tier allows 5).")
        lines.append("Options: wait a minute and press the up arrow to resend; set ETCODE_REQUESTS_PER_MINUTE=4 "
                     "so Etcode paces itself; switch AI with /provider; or turn on billing with the provider.")
        return "\n".join(lines)
    if (type(error).__name__ == "AuthenticationError" or "401" in text
            or "invalid api key" in lowered or "api key not valid" in lowered):
        return "The provider rejected your API key. Run `etcode keys` and paste it again."
    if len(text) > 800:
        text = text[:800] + "..."
    return f"{type(error).__name__}: {text}"
