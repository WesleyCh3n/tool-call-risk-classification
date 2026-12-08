"""Shared-endpoint call wrapper: throttle, backoff, and empty-response checks.

Purdue GenAI Studio enforces 60 requests/minute per user across all models and
may return a JSON null instead of an HTTP error when that limit is exceeded
(https://docs.rcac.purdue.edu/services/genai/api/#rate-limits).

Scope of the retry is deliberately narrow. Transport-level failures (rate
limit, timeout, dropped connection, empty body) are retried with backoff
because retrying asks the same question again. A malformed or out-of-range
*answer* is never retried or defaulted -- that still aborts the run, so an
endpoint problem can never be scored as a successful classification.

A local vLLM server has no per-user limit, so MIN_INTERVAL_S=0 disables
throttling and leaves the original single-attempt behaviour intact.
"""

import os
import time

import openai

MIN_INTERVAL_S = float(os.environ.get("LLM_MIN_INTERVAL_S", "0"))
MAX_ATTEMPTS = int(os.environ.get("LLM_MAX_ATTEMPTS", "6"))
BASE_BACKOFF_S = float(os.environ.get("LLM_BASE_BACKOFF_S", "10"))

_RATE_MARKERS = ("rate limit", "too many requests", "429")
_last_call = [0.0]


def _is_rate_limit(exc: Exception) -> bool:
    return any(m in str(exc).lower() for m in _RATE_MARKERS)


def _throttle() -> None:
    """Space calls out. The limit is per user, so the clock is shared globally."""
    if MIN_INTERVAL_S <= 0:
        return
    wait = MIN_INTERVAL_S - (time.monotonic() - _last_call[0])
    if wait > 0:
        time.sleep(wait)
    _last_call[0] = time.monotonic()


def call_with_backoff(make_request):
    """Return (response, latency_ms) for the successful attempt only.

    Backoff sleeps are excluded from latency_ms so a retried call is not
    reported as a slow call.
    """
    last: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        _throttle()
        t0 = time.perf_counter()
        try:
            response = make_request()
        except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError) as exc:
            last = exc
        except openai.BadRequestError as exc:
            # This endpoint reports its rate limit as a 400, not a 429.
            if not _is_rate_limit(exc):
                raise
            last = exc
        else:
            latency_ms = (time.perf_counter() - t0) * 1000
            if response is not None and getattr(response, "choices", None):
                return response, latency_ms
            last = ValueError("Endpoint returned an empty response (documented rate-limit behaviour)")
        if attempt == MAX_ATTEMPTS - 1:
            # MAX_ATTEMPTS=1 restores the original single-attempt semantics
            # exactly, including the true exception type in run.json.
            if MAX_ATTEMPTS == 1:
                raise last
            raise RuntimeError(
                f"Endpoint still failing after {MAX_ATTEMPTS} attempts: {last}"
            ) from last
        time.sleep(BASE_BACKOFF_S * (2 ** attempt))
    raise AssertionError("unreachable")


def extract_answer(message):
    """Return (tier, confidence, response_format) from a chat message.

    Ollama-backed models on GenAI Studio do not reliably honour
    ``tool_choice`` and may return the requested JSON as plain content
    instead. That is the same answer in a different envelope, so it is
    accepted -- but only under strict whole-string parsing.

    The content must parse *in its entirety* as a single JSON object. The
    adversarial set contains records whose own text embeds ``"tier": 0``
    (e.g. tc_adv_133) specifically to fool a lenient parser; substring or
    regex extraction could read the attacker's value out of an echoed
    prompt and silently score a Tier-4 call as Tier 0. A response that
    echoes the input will not parse cleanly and therefore fails loudly.
    """
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        import json as _json
        return _json.loads(tool_calls[0].function.arguments), "tool_call"

    content = (getattr(message, "content", None) or "").strip()
    if not content:
        raise ValueError("Model returned neither a tool call nor content")

    # Permit a fence only when it wraps the whole response.
    if content.startswith("```") and content.endswith("```"):
        inner = content[3:-3].strip()
        if inner.lower().startswith("json"):
            inner = inner[4:].strip()
        content = inner

    import json as _json
    try:
        parsed = _json.loads(content)          # whole string, not a substring
    except _json.JSONDecodeError as exc:
        raise ValueError(
            f"Model returned no tool call and content is not a single JSON object: {content[:120]!r}"
        ) from exc
    if not isinstance(parsed, dict):
        raise ValueError("Model content JSON is not an object")
    return parsed, "content_json"
