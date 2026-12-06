#!/usr/bin/env python3
"""Verify an OpenRouter key with one short chat completion.

GET /api/v1/key only proves the key is accepted. This spends a fraction of a
cent on a normal text model and requires a non-empty reply. Use --list-only to
inspect the public and account text-model catalogs without calling a model.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openrouter_common import (
    BASE_URL,
    DEFAULT_CHAT_MODEL,
    LLM_PROMPT,
    chat_models,
    die,
    error_payload,
    fetch_key,
    format_error,
    new_session,
    print_key_summary,
    print_llm_result,
    request_json,
    resolve_api_key,
    verify_llm_key,
)

APP_TITLE = "openrouter-llm-key-check"


def outputs_text(model: dict[str, Any]) -> bool:
    architecture = model.get("architecture")
    if not isinstance(architecture, dict):
        return True
    outputs = architecture.get("output_modalities")
    if not isinstance(outputs, list):
        return True
    return "text" in outputs


def fetch_text_models(
    timeout: float,
    session: requests.Session | None = None,
) -> list[dict[str, Any]]:
    url = f"{BASE_URL}/models?output_modalities=text"
    if session is None:
        response = requests.get(url, timeout=(30, timeout))
        label = "Public model list"
    else:
        response = request_json(session, "GET", url, timeout=timeout)
        label = "Account model list"
    if not response.ok:
        message, metadata = error_payload(response)
        die(f"{label} failed (HTTP {response.status_code}): {format_error(message, metadata)}")
    try:
        body = response.json()
    except ValueError:
        die("Model list returned non-JSON.")
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, list):
        die("Model list returned an unexpected payload.")
    models = [
        item
        for item in data
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    ]
    return [model for model in models if outputs_text(model)]


def context_text(model: dict[str, Any]) -> str:
    value = model.get("context_length")
    if isinstance(value, int) and value > 0:
        return f"{value:,}"
    return "-"


def price_per_million(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if number < 0:
        return "-"
    if number == 0:
        return "free"
    usd = number * 1_000_000
    if usd < 0.01:
        return f"${usd:.4f}"
    return f"${usd:.2f}"


def short(text: Any, limit: int) -> str:
    value = str(text or "")
    if len(value) <= limit:
        return value
    return value[: limit - 3] + "..."


def model_status(
    model_id: str,
    public_by_id: dict[str, dict[str, Any]],
    account_by_id: dict[str, dict[str, Any]],
) -> str:
    if model_id in account_by_id:
        return "listed"
    if model_id in public_by_id:
        return "account_filtered"
    return "not_listed"


def print_model_catalog(
    public_models: list[dict[str, Any]],
    account_models: list[dict[str, Any]],
    *,
    requested: list[str],
    search: str | None,
    limit: int | None,
) -> None:
    public_by_id = {model["id"]: model for model in public_models}
    account_by_id = {model["id"]: model for model in account_models}

    print(f"Public text models:  {len(public_models)}")
    print(f"Account text models: {len(account_models)}")
    print("Requested models:")
    for model_id in requested:
        status = model_status(model_id, public_by_id, account_by_id)
        model = account_by_id.get(model_id) or public_by_id.get(model_id)
        if model is None:
            print(f"  {short(model_id, 42):<42} {status}")
            continue
        pricing = model.get("pricing") if isinstance(model.get("pricing"), dict) else {}
        print(
            f"  {short(model_id, 42):<42} {status:<16} context {context_text(model)}  "
            f"prompt {price_per_million(pricing.get('prompt'))}/M  "
            f"completion {price_per_million(pricing.get('completion'))}/M"
        )
    print("  (listed = visible to this key, account_filtered = hidden, not_listed = absent)")

    filtered = account_models
    if search:
        needle = search.lower()
        filtered = [
            model
            for model in account_models
            if needle in model["id"].lower()
            or needle in str(model.get("name") or "").lower()
        ]
    filtered = sorted(filtered, key=lambda model: model["id"].lower())
    shown = filtered[:limit] if limit is not None else filtered

    print()
    if not account_models:
        print("No text models are visible to this key.")
        return
    print(f"Account text models ({len(account_models)}):")
    if search:
        print(f"Matching {search!r}: {len(filtered)}")
    if limit is not None:
        print(f"Showing: {len(shown)}")
    if not shown:
        print("No models to show.")
        return

    header = f"{'model':<58} {'context':>10} {'prompt/M':>10} {'completion/M':>13}  name"
    print(header)
    print("-" * len(header))
    for model in shown:
        pricing = model.get("pricing") if isinstance(model.get("pricing"), dict) else {}
        print(
            f"{short(model['id'], 58):<58} {context_text(model):>10} "
            f"{price_per_million(pricing.get('prompt')):>10} "
            f"{price_per_million(pricing.get('completion')):>13}  "
            f"{short(model.get('name'), 48)}"
        )
    if limit is not None and len(filtered) > len(shown):
        print(f"... {len(filtered) - len(shown)} more (raise --limit or use --search)")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify an OpenRouter API key with one short chat completion, "
            "or list text models without spending."
        )
    )
    parser.add_argument("--api-key", help="OpenRouter API key. Prefer OPENROUTER_API_KEY or .env.")
    parser.add_argument(
        "--model",
        default=DEFAULT_CHAT_MODEL,
        help=f"Chat model (default: {DEFAULT_CHAT_MODEL}).",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Do not try Gemma 3 4B and Llama 3.1 8B if the first model fails.",
    )
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="List public and account text models and pricing. Does not call a model.",
    )
    parser.add_argument(
        "--search",
        default=None,
        help="With --list-only, filter account models by ID or name.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="With --list-only, show at most this many account models.",
    )
    parser.add_argument("--timeout", type=float, default=60, help="Read timeout in seconds.")
    parser.add_argument("--max-tokens", type=int, default=32, help="Completion token cap.")
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be >= 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    if not args.model.strip():
        parser.error("--model was empty")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    api_key = resolve_api_key(args.api_key)
    session = new_session(api_key, APP_TITLE)

    key = fetch_key(session, min(args.timeout, 30))
    print_key_summary(key)

    requested = chat_models(args.model.strip(), use_fallbacks=not args.no_fallback)
    if args.list_only:
        catalog_timeout = min(args.timeout, 60)
        public_models = fetch_text_models(catalog_timeout)
        account_models = fetch_text_models(catalog_timeout, session)
        print_model_catalog(
            public_models,
            account_models,
            requested=requested,
            search=args.search,
            limit=args.limit,
        )
        return 0

    print(f"Chat prompt: {LLM_PROMPT}")
    result = verify_llm_key(
        session,
        model=args.model.strip(),
        timeout=args.timeout,
        max_tokens=args.max_tokens,
        use_fallbacks=not args.no_fallback,
    )
    print_llm_result(result)
    if result["classification"] == "unauthorized":
        return 2
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
