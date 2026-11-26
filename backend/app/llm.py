"""LLM provider layer: Groq (primary, free tier) and Ollama (optional local).

Both are called through the OpenAI-compatible Chat Completions API with the official `openai` Python client:
  Groq   -> https://api.groq.com/openai/v1   (Bearer GROQ_API_KEY, free key from console.groq.com/keys)
  Ollama -> http://localhost:11434/v1        (no key)

Includes timeout handling, retry with exponential backoff for rate limits / transient errors (honouring
Retry-After), clear messages for invalid keys, unavailable models and free-tier limits, token-usage and
rate-limit reporting, and error messages that never contain the API key.
"""
import logging
import random
import re
import time

import httpx
from openai import (APIConnectionError, APIStatusError, APITimeoutError, AuthenticationError, BadRequestError,
                    NotFoundError, OpenAI, PermissionDeniedError, RateLimitError)

from .core import get_setting

log = logging.getLogger("agrimind.llm")
MAX_RETRIES = 3
BACKOFF_BASE = 1.5
MAX_WAIT = 30.0          # longest single wait we accept before retrying (Groq TPM windows reset within a minute)
_sleep = time.sleep      # patched in tests

GROQ_LABEL = "Groq"
GROQ_KEYS_URL = "https://console.groq.com/keys"
GROQ_LIMITS_URL = "https://console.groq.com/settings/limits"
RATE_HEADERS = ("x-ratelimit-limit-requests", "x-ratelimit-remaining-requests", "x-ratelimit-reset-requests",
                "x-ratelimit-limit-tokens", "x-ratelimit-remaining-tokens", "x-ratelimit-reset-tokens")


class LLMUnavailable(Exception):
    """Raised when no answer can be produced. `kind` is one of: config, auth, rate_limit, too_large, timeout,
    network, model, bad_request, length, server."""

    def __init__(self, message: str, kind: str = "server", retry_after: float | None = None):
        super().__init__(message)
        self.kind = kind
        self.retry_after = retry_after


def _provider():
    p = (get_setting("llm_provider") or "groq").strip().lower()
    # Older installs stored xai / grok / gemini: they all migrate to Groq.
    return "groq" if p in ("groq", "xai", "grok", "gemini", "") else p


def provider_info():
    p = _provider()
    if p == "groq":
        return {"provider": "groq", "label": GROQ_LABEL, "model": get_setting("groq_model"),
                "base_url": get_setting("groq_base_url"), "configured": bool(get_setting("groq_api_key")),
                "reasoning_effort": get_setting("groq_reasoning_effort") if _is_reasoning(get_setting("groq_model")) else None}
    return {"provider": "ollama", "label": "Ollama (local)", "model": get_setting("ollama_model"),
            "base_url": get_setting("ollama_url"), "configured": True}


def _is_reasoning(model: str) -> bool:
    """Groq reasoning models that accept `reasoning_effort` low|medium|high (gpt-oss family)."""
    return (model or "").startswith("openai/gpt-oss")


def _client(timeout: float):
    p = _provider()
    if p == "groq":
        key = get_setting("groq_api_key")
        if not key:
            raise LLMUnavailable("Groq is not configured: add a free Groq API key (" + GROQ_KEYS_URL + ") in "
                                 "Admin → Model configuration, or set GROQ_API_KEY on the server.", "config")
        base, model = get_setting("groq_base_url").rstrip("/"), get_setting("groq_model")
    elif p == "ollama":
        key, base, model = "ollama", get_setting("ollama_url").rstrip("/") + "/v1", get_setting("ollama_model")
    else:
        raise LLMUnavailable(f"Unknown LLM provider '{p}'.", "config")
    client = OpenAI(api_key=key, base_url=base, max_retries=0,
                    timeout=httpx.Timeout(timeout, connect=min(10.0, timeout)))
    return client, p, model, key


def _clean(msg, key: str | None):
    msg = str(msg)
    if key and key != "ollama":
        msg = msg.replace(key, "***")
    msg = re.sub(r"gsk_[A-Za-z0-9]{8,}", "gsk_***", msg)  # any Groq-style key that slipped into a message
    return msg[:400]


def _err_text(e) -> str:
    """Error message + code from the provider's JSON body ({"error": {"message", "type", "code"}})."""
    body = getattr(e, "body", None)
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict):
            return f"{err.get('message', '')} {err.get('code', '') or ''} {err.get('type', '') or ''}".strip()
    return str(getattr(e, "message", e))


def _retry_after(e) -> float | None:
    """Seconds to wait: the Retry-After header, else Groq's 'Please try again in 7.5s / 2m30s' text."""
    try:
        v = e.response.headers.get("retry-after")
        if v:
            return float(v)
    except Exception:  # noqa: BLE001
        pass
    m = re.search(r"try again in\s+(?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)s)?(?:([\d.]+)ms)?", _err_text(e))
    if m and any(m.groups()):
        h, mi, s, ms = m.groups()
        return int(h or 0) * 3600 + int(mi or 0) * 60 + float(s or 0) + float(ms or 0) / 1000
    return None


def _limit_name(text: str) -> str:
    t = text.lower()
    for code, name in (("(rpm)", "requests per minute"), ("(rpd)", "requests per day"), ("(tpm)", "tokens per minute"),
                       ("(tpd)", "tokens per day"), ("(ash)", "audio seconds per hour")):
        if code in t:
            return name
    return ""


def _rate_info(headers) -> dict | None:
    if headers is None:
        return None
    d = {h.replace("x-ratelimit-", ""): headers.get(h) for h in RATE_HEADERS if headers.get(h) is not None}
    return d or None


def _usage(u):
    if not u:
        return None
    d = {"prompt_tokens": getattr(u, "prompt_tokens", None), "completion_tokens": getattr(u, "completion_tokens", None),
         "total_tokens": getattr(u, "total_tokens", None), "reasoning_tokens": None}
    det = getattr(u, "completion_tokens_details", None)
    if det is not None:
        d["reasoning_tokens"] = getattr(det, "reasoning_tokens", None)
    return d


def _model_problem(text: str) -> bool:
    t = text.lower()
    return ("model_not_found" in t or "model_decommissioned" in t or "does not exist" in t
            or "decommissioned" in t or ("model" in t and "not found" in t) or "do not have access to it" in t)


def generate(system: str, messages: list[dict], temperature: float | None = None, timeout: float | None = None,
             max_tokens: int | None = None) -> dict:
    """messages: [{'role': 'user'|'assistant', 'content': str}].
    Returns {text, latency_ms, provider, model, usage, retries, finish_reason, rate_limits}."""
    t = float(get_setting("temperature")) if temperature is None else temperature
    timeout = float(timeout or get_setting("llm_timeout"))
    client, p, model, key = _client(timeout)
    label = GROQ_LABEL if p == "groq" else "Ollama"
    kwargs = {"model": model, "temperature": t, "messages": [{"role": "system", "content": system}] + messages}
    limit = int(max_tokens or get_setting("llm_max_tokens") or 0)
    if p == "groq":
        if limit:
            kwargs["max_completion_tokens"] = limit
        if _is_reasoning(model):
            effort = (get_setting("groq_reasoning_effort") or "low").lower()
            kwargs["reasoning_effort"] = effort if effort in ("low", "medium", "high") else "low"
            # The reasoning text is not shown to farmers; leaving it out keeps responses small.
            kwargs["extra_body"] = {"include_reasoning": False}
    elif limit:
        kwargs["max_tokens"] = limit
    t0 = time.perf_counter()
    attempt = 0
    while True:
        try:
            raw = client.chat.completions.with_raw_response.create(**kwargs)
            r, headers = raw.parse(), raw.headers
            break
        except AuthenticationError as e:
            raise LLMUnavailable(f"{label} rejected the API key (401 invalid API key). Create a free key at "
                                 f"{GROQ_KEYS_URL} and save it in Admin → Model configuration." if p == "groq" else
                                 f"{label} rejected the API key (401).", "auth") from e
        except PermissionDeniedError as e:
            raise LLMUnavailable(f"{label} denied access (403): {_clean(_err_text(e), key)}", "auth") from e
        except NotFoundError as e:
            raise LLMUnavailable(f"Model '{model}' is not available on {label} (404): {_clean(_err_text(e), key)} "
                                 "Use 'List available models' in Admin to pick one your key can use.", "model") from e
        except BadRequestError as e:
            text = _err_text(e)
            if _model_problem(text):
                raise LLMUnavailable(f"Model '{model}' is not available on {label}: {_clean(text, key)} "
                                     "Use 'List available models' in Admin to pick another.", "model") from e
            raise LLMUnavailable(f"{label} rejected the request (400): {_clean(text, key)}", "bad_request") from e
        except (RateLimitError, APITimeoutError, APIConnectionError, APIStatusError) as e:
            status = getattr(e, "status_code", None)
            if status == 413:
                raise LLMUnavailable(f"The request is too large for {label}'s free-tier token limit (413): "
                                     f"{_clean(_err_text(e), key)} Ask a shorter question or start a new conversation.",
                                     "too_large") from e
            wait = _retry_after(e)
            is_rate = isinstance(e, RateLimitError) or status == 429
            transient = is_rate or isinstance(e, (APITimeoutError, APIConnectionError)) or (status or 0) >= 500 or status == 498
            too_long = is_rate and wait is not None and wait > MAX_WAIT  # e.g. the daily limit: retrying now is pointless
            if not transient or attempt >= MAX_RETRIES or too_long:
                if is_rate:
                    which = _limit_name(_err_text(e))
                    when = f" Try again in about {wait:.0f} s." if wait else " Wait a minute and try again."
                    raise LLMUnavailable(f"{label} free-tier rate limit reached (429{', ' + which if which else ''}) after "
                                         f"{attempt + 1} attempt{'s' if attempt else ''}.{when} Free limits for "
                                         f"{model}: see {GROQ_LIMITS_URL}.", "rate_limit", retry_after=wait) from e
                if isinstance(e, APITimeoutError):
                    raise LLMUnavailable(f"{label} did not respond within {timeout:.0f} s ({attempt + 1} attempts). "
                                         "Try again or raise the timeout in Admin.", "timeout") from e
                if isinstance(e, APIConnectionError):
                    raise LLMUnavailable(f"Could not connect to {label} at {client.base_url} ({attempt + 1} attempts). "
                                         "Check the internet connection" + (" or that `ollama serve` is running." if p == "ollama" else "."), "network") from e
                raise LLMUnavailable(f"{label} error {status}: {_clean(_err_text(e), key)}", "server") from e
            wait = min(MAX_WAIT, wait) if wait is not None else min(MAX_WAIT, BACKOFF_BASE * (2 ** attempt)) + random.uniform(0, 0.5)
            log.warning("%s transient error (%s %s); retry %d/%d in %.1fs", label, type(e).__name__, status or "",
                        attempt + 1, MAX_RETRIES, wait)
            attempt += 1
            _sleep(wait)
    choice = r.choices[0] if r.choices else None
    text = (choice.message.content or "").strip() if choice else ""
    finish = getattr(choice, "finish_reason", None)
    if not text:
        if finish == "length":
            raise LLMUnavailable(f"{label} used the whole output limit before answering (finish_reason=length). "
                                 "Raise 'Max output tokens' or lower the reasoning effort in Admin.", "length")
        raise LLMUnavailable(f"{label} returned an empty answer (finish_reason={finish}).", "server")
    return {"text": text, "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "provider": p,
            "model": getattr(r, "model", None) or model, "usage": _usage(getattr(r, "usage", None)),
            "retries": attempt, "finish_reason": finish, "rate_limits": _rate_info(headers) if p == "groq" else None}


def list_models():
    p = _provider()
    key = None
    try:
        client, _, _, key = _client(20)
        data = client.models.list().data
        models = sorted(m.id for m in data if getattr(m, "active", True) is not False)
        return {"provider": p, "models": models}
    except LLMUnavailable as e:
        return {"provider": p, "models": [], "error": str(e), "kind": e.kind}
    except AuthenticationError:
        return {"provider": p, "models": [], "kind": "auth",
                "error": f"{GROQ_LABEL if p == 'groq' else 'The provider'} rejected the API key (401 invalid API key)."}
    except Exception as e:  # noqa: BLE001
        return {"provider": p, "models": [], "error": _clean(f"{type(e).__name__}: {_err_text(e)}", key)}


def connection_test() -> dict:
    """Checks the real key and model: (1) lists the models the key can use and whether the configured model is
    among them, (2) sends one short agricultural question and reports the answer, latency, tokens and limits."""
    info = provider_info()
    out = {**info, "ok": False, "key_valid": None, "model_available": None}
    if info["provider"] == "groq" and not info["configured"]:
        return {**out, "kind": "config", "key_valid": False,
                "error": "No Groq API key saved. Create a free key at " + GROQ_KEYS_URL + " and paste it above."}
    ml = list_models()
    if ml.get("kind") == "auth":
        return {**out, "kind": "auth", "key_valid": False, "error": ml["error"] + " Create a new free key at " + GROQ_KEYS_URL + "."}
    if ml.get("models"):
        out["key_valid"] = True
        out["model_available"] = info["model"] in ml["models"]
        out["available_models"] = ml["models"]
        if not out["model_available"]:
            return {**out, "kind": "model",
                    "error": f"Your key works, but model '{info['model']}' is not available to it. "
                             f"Pick one of: {', '.join(ml['models'][:12])}."}
    elif ml.get("error"):
        out["models_error"] = ml["error"]
    try:
        r = generate("You are AgriMind, a concise agricultural advisor.",
                     [{"role": "user", "content": "In one sentence: why should farmers test their soil before adding fertiliser?"}],
                     temperature=0, max_tokens=600)
    except LLMUnavailable as e:
        if e.kind == "auth":
            out["key_valid"] = False
        if e.kind == "model":
            out["model_available"] = False
        return {**out, "kind": e.kind, "error": str(e), "retry_after": e.retry_after}
    return {**out, **r, "ok": True, "key_valid": True, "model_available": True if out["model_available"] is None else out["model_available"]}
