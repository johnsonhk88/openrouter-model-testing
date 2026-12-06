#!/usr/bin/env python3
"""Shared helpers for the OpenRouter LLM, image, and video probes."""

from __future__ import annotations

import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parent
BASE_URL = "https://openrouter.ai/api/v1"
TRANSIENT_STATUS = {429, 502, 524}

DEFAULT_CHAT_MODEL = "openai/gpt-4.1-nano"
CHAT_FALLBACK_MODELS = (
    "google/gemma-3-4b-it",
    "meta-llama/llama-3.1-8b-instruct",
)
LLM_PROMPT = "Reply with exactly the word pong and nothing else."


def die(message: str, code: int = 2) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(code)


def load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def resolve_api_key(explicit: str | None) -> str:
    load_dotenv(Path.cwd() / ".env")
    load_dotenv(REPO_ROOT / ".env")
    key = explicit or os.environ.get("OPENROUTER_API_KEY", "")
    key = key.strip()
    if not key:
        die("No API key. Set OPENROUTER_API_KEY, put it in .env, or pass --api-key.")
    if not key.startswith("sk-or-"):
        print(
            "Warning: key does not look like an OpenRouter key (expected prefix sk-or-).",
            file=sys.stderr,
        )
    return key


def new_session(api_key: str, app_title: str) -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "X-Title": app_title,
        }
    )
    return session


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def request_json(
    session: requests.Session,
    method: str,
    url: str,
    *,
    timeout: float,
    payload: dict[str, Any] | None = None,
    allow_redirects: bool = True,
) -> requests.Response:
    return session.request(
        method,
        url,
        json=payload,
        timeout=(30, timeout),
        allow_redirects=allow_redirects,
    )


def error_payload(response: requests.Response) -> tuple[str, dict[str, Any]]:
    try:
        body = response.json()
    except ValueError:
        text = response.text.strip().replace("\n", " ")
        return (text[:500] or f"HTTP {response.status_code}"), {}
    if not isinstance(body, dict):
        return f"HTTP {response.status_code}", {}
    error = body.get("error")
    if not isinstance(error, dict):
        return f"HTTP {response.status_code}", {}
    metadata = error.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    message = error.get("message")
    if not isinstance(message, str) or not message.strip():
        message = f"HTTP {response.status_code}"
    return message.strip(), metadata


def format_error(message: str, metadata: dict[str, Any]) -> str:
    parts = [message]
    limit_source = metadata.get("limit_source")
    reason = metadata.get("reason")
    hint = metadata.get("remedy_hint")
    if isinstance(limit_source, str) and limit_source:
        parts.append(f"limit_source={limit_source}")
    if isinstance(reason, str) and reason:
        parts.append(f"reason={reason}")
    if isinstance(hint, str) and hint:
        parts.append(hint)
    return "; ".join(parts)


def classify_http(status_code: int) -> str:
    if status_code == 402:
        return "credits"
    if status_code == 403:
        return "account_blocked"
    if status_code == 404:
        return "not_available"
    if status_code in {400, 413}:
        return "bad_request"
    if status_code in TRANSIENT_STATUS or status_code in {500, 503, 529}:
        return "inconclusive"
    if status_code == 401:
        return "unauthorized"
    return "failed"


def usage_cost(body: dict[str, Any]) -> float | None:
    usage = body.get("usage")
    if not isinstance(usage, dict):
        return None
    cost = usage.get("cost")
    if isinstance(cost, (int, float)):
        return float(cost)
    return None


def read_capped(response: requests.Response, limit: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    for chunk in response.iter_content(chunk_size=64 * 1024):
        if not chunk:
            continue
        total += len(chunk)
        if total > limit:
            raise RuntimeError(f"download exceeded {limit} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


def safe_filename(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", model_id)


def retry_wait(response: requests.Response, default: float = 5.0) -> float:
    raw = response.headers.get("Retry-After")
    try:
        return min(max(float(raw), 0.0), 30.0)
    except (TypeError, ValueError):
        return default


def fetch_key(session: requests.Session, timeout: float) -> dict[str, Any]:
    response = request_json(session, "GET", f"{BASE_URL}/key", timeout=timeout)
    if response.status_code == 401:
        die("API key was rejected (HTTP 401).")
    if not response.ok:
        message, metadata = error_payload(response)
        die(f"Key check failed (HTTP {response.status_code}): {format_error(message, metadata)}")
    body = response.json()
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, dict):
        die("Key check returned an unexpected payload.")
    return data


def format_money(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "-"
    return f"${value:.4f}"


def print_key_summary(key: dict[str, Any]) -> None:
    budget = key.get("effective_budget") if isinstance(key.get("effective_budget"), dict) else {}
    remaining = key.get("limit_remaining")
    budget_remaining = budget.get("remaining_usd")
    print(f"Key label:          {key.get('label')}")
    print(f"Free tier:          {key.get('is_free_tier')}")
    print(f"Key limit remaining: {format_money(remaining) if remaining is not None else 'unlimited'}")
    if budget:
        print(
            "Effective budget:   "
            f"{format_money(budget_remaining)} remaining "
            f"({budget.get('scope')}, resets {budget.get('resets_at')})"
        )
    usage_daily = key.get("usage_daily")
    if isinstance(usage_daily, (int, float)):
        print(f"Usage today:        {format_money(usage_daily)}")
    regions = key.get("allowed_data_regions")
    if regions:
        print(f"Data regions:       {regions}")


def assistant_text(message: Any) -> str:
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts).strip()
    return ""


def chat_models(model: str, *, use_fallbacks: bool) -> list[str]:
    models = [model]
    if use_fallbacks:
        models.extend(item for item in CHAT_FALLBACK_MODELS if item not in models)
    return models


def verify_llm_key(
    session: requests.Session,
    *,
    model: str = DEFAULT_CHAT_MODEL,
    timeout: float = 60,
    max_tokens: int = 32,
    use_fallbacks: bool = True,
) -> dict[str, Any]:
    models = chat_models(model, use_fallbacks=use_fallbacks)
    payload: dict[str, Any] = {
        "model": models[0],
        "messages": [{"role": "user", "content": LLM_PROMPT}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    if len(models) > 1:
        payload["models"] = models
        payload["route"] = "fallback"

    result: dict[str, Any] = {
        "ok": False,
        "classification": "failed",
        "requested_model": model,
        "models": models,
        "model": None,
        "http_status": None,
        "latency_s": None,
        "cost": None,
        "text": None,
        "error": None,
        "limit_source": None,
        "attempts": 0,
    }

    response: requests.Response | None = None
    started = time.monotonic()
    for attempt in (1, 2):
        result["attempts"] = attempt
        try:
            response = request_json(
                session,
                "POST",
                f"{BASE_URL}/chat/completions",
                timeout=timeout,
                payload=payload,
            )
        except requests.Timeout:
            result["classification"] = "inconclusive"
            result["error"] = f"timed out after {timeout:.0f}s"
            result["latency_s"] = round(time.monotonic() - started, 3)
            return result
        except requests.RequestException as exc:
            result["classification"] = "inconclusive"
            result["error"] = f"network error: {exc}"
            result["latency_s"] = round(time.monotonic() - started, 3)
            return result

        if response.status_code in TRANSIENT_STATUS and attempt == 1:
            print(f"  transient HTTP {response.status_code}, retrying once")
            time.sleep(2)
            continue
        break

    assert response is not None
    result["http_status"] = response.status_code
    result["latency_s"] = round(time.monotonic() - started, 3)
    if not response.ok:
        message, metadata = error_payload(response)
        result["classification"] = classify_http(response.status_code)
        result["error"] = format_error(message, metadata)
        limit_source = metadata.get("limit_source")
        result["limit_source"] = limit_source if isinstance(limit_source, str) else None
        return result

    try:
        body = response.json()
    except ValueError:
        result["error"] = "HTTP 200 but response was not JSON"
        return result
    if not isinstance(body, dict):
        result["error"] = "HTTP 200 but response JSON was not an object"
        return result

    result["model"] = body.get("model") if isinstance(body.get("model"), str) else models[0]
    result["cost"] = usage_cost(body)
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        message, metadata = error_payload(response)
        result["error"] = message if metadata or "error" in body else "no choices in response"
        return result

    text = assistant_text(choices[0].get("message"))
    if not text:
        result["error"] = "model returned an empty reply"
        return result

    result.update({"ok": True, "classification": "ok", "text": text, "error": None})
    return result


def print_llm_result(result: dict[str, Any]) -> None:
    served = result.get("model") or result.get("requested_model")
    requested = result.get("requested_model")
    http = result.get("http_status")
    http_text = "-" if http is None else str(http)
    latency = result.get("latency_s")
    latency_text = "-" if not isinstance(latency, (int, float)) else f"{latency:.1f}s"
    print(
        f"LLM check: {served} HTTP {http_text} {latency_text} "
        f"{format_money(result.get('cost'))}"
    )
    if requested and served and requested != served:
        print(f"Requested {requested}; a fallback model answered.")
    if result.get("ok"):
        text = str(result.get("text") or "").replace("\n", " ")
        print(f"Reply: {text}")
    else:
        print(f"LLM check failed: {result.get('error')}")
