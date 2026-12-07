#!/usr/bin/env python3
"""Verify an OpenRouter key with one short chat completion.

GET /api/v1/key only proves the key is accepted. This spends a fraction of a
cent on a normal text model and requires a non-empty reply. Use --list-only to
inspect the public and account text-model catalogs without calling a model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openrouter_common import (
    BASE_URL,
    DEFAULT_CHAT_MODEL,
    LLM_PROMPT,
    REPO_ROOT,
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
    utc_now,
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
    include_account_table: bool = True,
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
    if not include_account_table:
        return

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


def supported_llm_model(model: dict[str, Any], *, supported_by_key: bool) -> dict[str, Any]:
    pricing = model.get("pricing") if isinstance(model.get("pricing"), dict) else {}
    context = model.get("context_length")
    return {
        "id": model["id"],
        "name": model.get("name"),
        "supported_by_key": supported_by_key,
        "context_length": context if isinstance(context, int) and context > 0 else None,
        "prompt_per_million": price_per_million(pricing.get("prompt")),
        "completion_per_million": price_per_million(pricing.get("completion")),
        "pricing": {
            "prompt": pricing.get("prompt"),
            "completion": pricing.get("completion"),
        },
    }


def _llm_models(
    public_models: list[dict[str, Any]],
    account_models: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    account_ids = {model["id"] for model in account_models}
    public_ids = {model["id"] for model in public_models}
    models = [
        supported_llm_model(model, supported_by_key=model["id"] in account_ids)
        for model in public_models
    ]
    models.extend(
        supported_llm_model(model, supported_by_key=True)
        for model in account_models
        if model["id"] not in public_ids
    )
    models.sort(key=lambda row: row["id"].lower())
    return models


def _filter_supported_llm_models(
    models: list[dict[str, Any]],
    *,
    search: str | None,
    limit: int | None,
) -> list[dict[str, Any]]:
    visible = [row for row in models if row["supported_by_key"]]
    if search:
        needle = search.lower()
        visible = [
            row
            for row in visible
            if needle in row["id"].lower() or needle in str(row.get("name") or "").lower()
        ]
    if limit is not None:
        return visible[:limit]
    return visible


def _supported_llm_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# OpenRouter text models",
        "",
        f"Fetched: {report['fetched_at']}",
        f"Public models: {report['public_count']}",
        f"Supported by this key: {report['account_supported_count']}",
        "",
        "| Supported by key | Model | Name | Context | Prompt / M | Completion / M |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for row in report["models"]:
        context = row["context_length"]
        context_text_value = f"{context:,}" if isinstance(context, int) else "-"
        lines.append(
            f"| {'yes' if row['supported_by_key'] else 'no'} | "
            f"`{row['id']}` | {row.get('name') or ''} | {context_text_value} | "
            f"{row['prompt_per_million']} | {row['completion_per_million']} |"
        )
    lines.append("")
    if report["public_count"] and not report["account_supported_count"]:
        lines.extend(
            [
                "This key cannot call any text model. Check privacy and provider settings.",
                "",
            ]
        )
    return "\n".join(lines)


def _print_supported_llm_models(
    report: dict[str, Any],
    shown: list[dict[str, Any]],
    *,
    search: str | None,
    limit: int | None,
) -> None:
    print(
        f"Supported by this key: {report['account_supported_count']} of {report['public_count']}"
    )
    if search:
        matched = sum(
            1
            for row in report["models"]
            if row["supported_by_key"]
            and (
                search.lower() in row["id"].lower()
                or search.lower() in str(row.get("name") or "").lower()
            )
        )
        print(f"Matching {search!r}: {matched}")
    if not report["account_supported_count"]:
        print("No text models are visible to this key.")
        return
    if not shown:
        print("No models to show.")
        return
    header = f"{'model':<58} {'context':>10} {'prompt/M':>10} {'completion/M':>13}  name"
    print(header)
    print("-" * len(header))
    for row in shown:
        context = row["context_length"]
        context_value = f"{context:,}" if isinstance(context, int) else "-"
        print(
            f"{short(row['id'], 58):<58} {context_value:>10} "
            f"{row['prompt_per_million']:>10} {row['completion_per_million']:>13}  "
            f"{short(row.get('name'), 48)}"
        )
    hidden = report["account_supported_count"] - len(shown)
    if search:
        matched = sum(
            1
            for row in report["models"]
            if row["supported_by_key"]
            and (
                search.lower() in row["id"].lower()
                or search.lower() in str(row.get("name") or "").lower()
            )
        )
        hidden = matched - len(shown)
    if limit is not None and hidden > 0:
        print(f"... {hidden} more (raise --limit or use --search)")


def output_supported_llm_models(
    public_models: list[dict[str, Any]],
    account_models: list[dict[str, Any]],
    output_dir: Path,
    *,
    key: dict[str, Any] | None = None,
    search: str | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Write every text model and whether this key can call it.

    Catalog calls are free. ``supported_by_key`` is true only for models returned
    by the authenticated ``GET /api/v1/models?output_modalities=text`` request.
    ``search`` and ``limit`` filter the console table only.
    """
    models = _llm_models(public_models, account_models)
    report = {
        "fetched_at": utc_now().isoformat(),
        "source": "GET /api/v1/models?output_modalities=text",
        "key_label": None if key is None else key.get("label"),
        "public_count": len(public_models),
        "account_supported_count": sum(1 for row in models if row["supported_by_key"]),
        "models": models,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "llm-models.json"
    markdown_path = output_dir / "llm-models.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(_supported_llm_markdown(report), encoding="utf-8")
    shown = _filter_supported_llm_models(models, search=search, limit=limit)
    _print_supported_llm_models(report, shown, search=search, limit=limit)
    print(f"LLM models JSON: {json_path}")
    print(f"LLM models Markdown: {markdown_path}")
    return report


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
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for llm-models.json and llm-models.md (default: output/llm).",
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
            include_account_table=False,
        )
        run_id = utc_now().strftime("%Y%m%dT%H%M%SZ")
        output_root = (
            Path(args.output_dir).expanduser() if args.output_dir else REPO_ROOT / "output" / "llm"
        )
        output_supported_llm_models(
            public_models,
            account_models,
            output_root / run_id,
            key=key,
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
