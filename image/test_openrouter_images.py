#!/usr/bin/env python3
"""Probe OpenRouter image models available to this API key.

Catalog listing is free. Each successful generation spends credits.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests

from openrouter_common import (
    BASE_URL,
    DEFAULT_CHAT_MODEL,
    REPO_ROOT,
    TRANSIENT_STATUS,
    classify_http,
    die,
    error_payload,
    fetch_key,
    format_error,
    format_money,
    new_session,
    print_key_summary,
    print_llm_result,
    read_capped,
    request_json,
    resolve_api_key,
    retry_wait,
    safe_filename,
    usage_cost,
    utc_now,
    verify_llm_key,
)

DEFAULT_PROMPT = "a red ceramic mug on a wooden table, soft daylight, no text"
APP_TITLE = "openrouter-image-model-test"

# Agreed preset: Nano Banana (Gemini image) and GPT Image 2 / 2.5 / 2.6.
DEFAULT_MODELS = (
    "google/gemini-2.5-flash-image",
    "google/gemini-3.1-flash-image",
    "google/gemini-3.1-flash-lite-image",
    "google/gemini-nano-banana-2.1",
    "google/gemini-3-pro-image",
    "google/gemini-3.1-flash-image-preview",
    "google/gemini-3-pro-image-preview",
    "openai/gpt-image-2",
    "openai/gpt-image-2.5-flare",
    "openai/gpt-image-2.5-sunburst",
    "openai/gpt-image-2.6-flare",
    "openai/gpt-image-2.6-sunburst",
)

RESOLUTION_ORDER = ("512", "768", "1K", "1.5K", "2K", "2.5K", "3.5K", "4K", "8K")
OUTPUT_FORMAT_PREFERENCE = ("png", "jpeg", "webp", "gif", "svg")
ABORT_LIMIT_SOURCES = {
    "openrouter_credits",
    "openrouter_key_limit",
    "openrouter_guardrail_budget",
    "openrouter_workspace_budget",
}
MIN_RASTER_BYTES = 256
MIN_SVG_BYTES = 32
MAX_IMAGE_BYTES = 30 * 1024 * 1024
DOWNLOAD_TIMEOUT = 60


def enum_values(descriptor: Any) -> list[str]:
    if not isinstance(descriptor, dict) or descriptor.get("type") != "enum":
        return []
    values = descriptor.get("values")
    if not isinstance(values, list):
        return []
    return [str(value) for value in values]


def cheapest_resolution(descriptor: Any) -> str | None:
    values = enum_values(descriptor)
    if not values:
        return None
    for tier in RESOLUTION_ORDER:
        if tier in values:
            return tier
    return values[0]


def build_payload(model: dict[str, Any], prompt: str) -> dict[str, Any]:
    params = model.get("supported_parameters") or {}
    if not isinstance(params, dict):
        params = {}

    payload: dict[str, Any] = {
        "model": model["id"],
        "prompt": prompt,
        "n": 1,
        "response_format": "url",
    }

    n_desc = params.get("n")
    if isinstance(n_desc, dict) and n_desc.get("type") == "range":
        minimum = int(n_desc.get("min") or 1)
        maximum = int(n_desc.get("max") or 1)
        payload["n"] = min(max(1, minimum), maximum)

    resolution = cheapest_resolution(params.get("resolution"))
    if resolution:
        payload["resolution"] = resolution

    aspects = enum_values(params.get("aspect_ratio"))
    if "1:1" in aspects:
        payload["aspect_ratio"] = "1:1"

    qualities = enum_values(params.get("quality"))
    if "low" in qualities:
        payload["quality"] = "low"

    formats = enum_values(params.get("output_format"))
    for preferred in OUTPUT_FORMAT_PREFERENCE:
        if preferred in formats:
            payload["output_format"] = preferred
            break

    return payload


def is_edit_only(model: dict[str, Any]) -> bool:
    params = model.get("supported_parameters") or {}
    if not isinstance(params, dict):
        return False
    refs = params.get("input_references")
    if not isinstance(refs, dict) or refs.get("type") != "range":
        return False
    try:
        return int(refs.get("min") or 0) >= 1
    except (TypeError, ValueError):
        return False


def sniff_image(data: bytes) -> str | None:
    if data.startswith(b"\x89PNG"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if len(data) >= 12 and data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "webp"
    if data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
        return "gif"
    head = data[:512].lstrip().lower()
    if head.startswith(b"<svg") or (head.startswith(b"<?xml") and b"<svg" in head):
        return "svg"
    return None


def extension_for(kind: str, media_type: str | None) -> str:
    if kind == "jpeg":
        return "jpg"
    if kind in {"png", "webp", "gif", "svg"}:
        return kind
    if media_type == "image/jpeg":
        return "jpg"
    if media_type == "image/svg+xml":
        return "svg"
    if media_type and media_type.startswith("image/"):
        return media_type.split("/", 1)[1].split("+", 1)[0]
    return "img"


def download_url(url: str) -> bytes:
    # Do not reuse the API session. The signed URL must not receive the bearer token.
    response = requests.get(url, timeout=(30, DOWNLOAD_TIMEOUT), stream=True)
    try:
        if not response.ok:
            raise RuntimeError(f"image download failed (HTTP {response.status_code})")
        return read_capped(response, MAX_IMAGE_BYTES)
    finally:
        response.close()


def image_bytes_from_item(item: dict[str, Any]) -> tuple[bytes, str | None]:
    media_type = item.get("media_type")
    if not isinstance(media_type, str):
        media_type = None
    url = item.get("url")
    if isinstance(url, str) and url:
        return download_url(url), media_type
    encoded = item.get("b64_json")
    if isinstance(encoded, str) and encoded:
        if encoded.startswith("data:") and "," in encoded:
            encoded = encoded.split(",", 1)[1]
        return base64.b64decode(encoded), media_type
    raise RuntimeError("response image had neither url nor b64_json")


def validate_image(data: bytes, media_type: str | None) -> str:
    kind = sniff_image(data)
    if kind is None:
        hinted = media_type or "unknown type"
        raise RuntimeError(f"downloaded bytes are not an image ({hinted}, {len(data)} bytes)")
    minimum = MIN_SVG_BYTES if kind == "svg" else MIN_RASTER_BYTES
    if len(data) < minimum:
        raise RuntimeError(f"{kind} image is too small ({len(data)} bytes)")
    return kind


def should_retry(response: requests.Response, attempt: int) -> bool:
    if attempt != 1:
        return False
    if response.status_code in TRANSIENT_STATUS:
        return True
    if response.status_code != 402:
        return False
    _, metadata = error_payload(response)
    return metadata.get("limit_source") == "openrouter_in_flight_budget"


def probe_model(
    session: requests.Session,
    model: dict[str, Any],
    *,
    prompt: str,
    timeout: float,
    output_dir: Path,
) -> dict[str, Any]:
    payload = build_payload(model, prompt)
    sent = {key: value for key, value in payload.items() if key != "prompt"}
    result: dict[str, Any] = {
        "model": model["id"],
        "name": model.get("name"),
        "ok": False,
        "classification": "failed",
        "http_status": None,
        "latency_s": None,
        "cost": None,
        "attempts": 0,
        "parameters_sent": sent,
        "file": None,
        "media_type": None,
        "bytes": None,
        "error": None,
        "limit_source": None,
    }

    response: requests.Response | None = None
    started = time.monotonic()
    for attempt in (1, 2):
        result["attempts"] = attempt
        try:
            response = request_json(
                session,
                "POST",
                f"{BASE_URL}/images",
                timeout=timeout,
                payload=payload,
            )
        except requests.Timeout:
            result["classification"] = "inconclusive"
            result["error"] = (
                f"timed out after {timeout:.0f}s; not retried because a stored "
                "url response can still be billed"
            )
            result["latency_s"] = round(time.monotonic() - started, 3)
            return result
        except requests.RequestException as exc:
            result["classification"] = "inconclusive"
            result["error"] = f"network error: {exc}"
            result["latency_s"] = round(time.monotonic() - started, 3)
            return result

        if should_retry(response, attempt):
            wait = retry_wait(response)
            print(f"  transient HTTP {response.status_code}, retrying in {wait:.0f}s")
            time.sleep(wait)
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

    result["cost"] = usage_cost(body)
    images = body.get("data")
    if not isinstance(images, list) or not images:
        message, metadata = error_payload(response)
        result["error"] = format_error(message, metadata) if metadata or "error" in body else "no image in response"
        return result

    item = images[0]
    if not isinstance(item, dict):
        result["error"] = "image item was not an object"
        return result

    try:
        data, media_type = image_bytes_from_item(item)
        kind = validate_image(data, media_type)
    except (RuntimeError, ValueError) as exc:
        result["classification"] = "inconclusive"
        result["error"] = str(exc)
        if isinstance(item.get("url"), str):
            result["url"] = item["url"]
        return result

    filename = f"{safe_filename(model['id'])}.{extension_for(kind, media_type)}"
    path = output_dir / filename
    path.write_bytes(data)
    result.update(
        {
            "ok": True,
            "classification": "supported",
            "file": str(path),
            "media_type": media_type or f"image/{kind}",
            "bytes": len(data),
            "error": None,
        }
    )
    return result


def parse_model_list(response: requests.Response, label: str) -> list[dict[str, Any]]:
    if not response.ok:
        message, metadata = error_payload(response)
        die(f"{label} failed (HTTP {response.status_code}): {format_error(message, metadata)}")
    try:
        body = response.json()
    except ValueError:
        die(f"{label} returned non-JSON.")
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, list):
        die(f"{label} returned an unexpected payload.")
    return [item for item in data if isinstance(item, dict) and isinstance(item.get("id"), str)]


def fetch_models(timeout: float, session: requests.Session | None = None) -> list[dict[str, Any]]:
    url = f"{BASE_URL}/images/models"
    if session is None:
        response = requests.get(url, timeout=(30, timeout))
        return parse_model_list(response, "Public model list")
    response = request_json(session, "GET", url, timeout=timeout)
    return parse_model_list(response, "Account model list")


def request_ids(
    account: list[dict[str, Any]],
    *,
    use_all: bool,
    models_arg: str | None,
    skip_preview: bool,
) -> list[str]:
    if use_all:
        chosen = [model["id"] for model in account]
    elif models_arg:
        chosen = [part.strip() for part in models_arg.split(",") if part.strip()]
        if not chosen:
            die("--models was empty.")
    else:
        chosen = list(DEFAULT_MODELS)
    if skip_preview:
        chosen = [model_id for model_id in chosen if "preview" not in model_id]
    if not chosen:
        die("No models left after filters.")
    return chosen


def provider_family(slug: str) -> str:
    slug = slug.strip().lower()
    if slug == "openai" or slug.startswith("openai/"):
        return "openai"
    if slug == "google-ai-studio" or slug.startswith("google-ai-studio/"):
        return "google-ai-studio"
    return slug


def parse_endpoints(body: Any) -> list[dict[str, Any]]:
    if isinstance(body, dict):
        endpoints = body.get("endpoints")
        if isinstance(endpoints, list):
            return [item for item in endpoints if isinstance(item, dict)]
    if isinstance(body, list):
        return [item for item in body if isinstance(item, dict)]
    return []


def fetch_model_endpoints(model: dict[str, Any], timeout: float) -> list[dict[str, Any]]:
    path = model.get("endpoints")
    if isinstance(path, str) and path.startswith("/"):
        url = "https://openrouter.ai" + path
    else:
        url = f"{BASE_URL}/images/models/{model['id']}/endpoints"
    response = requests.get(url, timeout=(30, min(timeout, 30)))
    if not response.ok:
        raise RuntimeError(f"HTTP {response.status_code}")
    return parse_endpoints(response.json())


def filter_reason(endpoints: list[dict[str, Any]]) -> tuple[str, list[str]]:
    families: list[str] = []
    providers: list[str] = []
    for endpoint in endpoints:
        slug = endpoint.get("provider_slug") or endpoint.get("provider_tag") or ""
        family = provider_family(str(slug))
        if family and family not in families:
            families.append(family)
        name = endpoint.get("provider_name") or slug
        if name and str(name) not in providers:
            providers.append(str(name))
    if families == ["openai"]:
        reason = "first-party OpenAI is disabled by this key's routing policy"
    elif families == ["google-ai-studio"]:
        reason = "AI Studio is disabled by this key's routing policy"
    else:
        reason = "no endpoint matches this key's routing policy"
    if providers:
        reason = f"{reason} (providers: {', '.join(providers)})"
    return reason, providers


def catalog_summary(models: list[dict[str, Any]]) -> list[dict[str, str | None]]:
    return [{"id": model["id"], "name": model.get("name")} for model in models]


def print_account_catalog(models: list[dict[str, Any]]) -> None:
    print(f"Account image models ({len(models)}):")
    for model in models:
        name = model.get("name") or ""
        print(f"  {model['id']}  {name}")


def result_detail(row: dict[str, Any]) -> str:
    if row.get("ok") and row.get("file"):
        size = row.get("bytes")
        return f"saved {size} bytes" if isinstance(size, int) else "saved"
    return str(row.get("error") or "")


def print_table(rows: list[dict[str, Any]]) -> None:
    header = f"{'model':<48} {'result':<16} {'http':>4} {'latency':>8} {'cost':>8}  detail"
    print(header)
    print("-" * len(header))
    for row in rows:
        http = row.get("http_status")
        http_text = "-" if http is None else str(http)
        latency = row.get("latency_s")
        latency_text = "-" if not isinstance(latency, (int, float)) else f"{latency:.1f}s"
        detail = result_detail(row).replace("\n", " ")
        if len(detail) > 72:
            detail = detail[:69] + "..."
        print(
            f"{row['model']:<48} {row['classification']:<16} {http_text:>4} "
            f"{latency_text:>8} {format_money(row.get('cost')):>8}  {detail}"
        )


def write_report(path: Path, report: dict[str, Any]) -> None:
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def image_parameter_values(model: dict[str, Any], name: str) -> list[str]:
    params = model.get("supported_parameters")
    if not isinstance(params, dict):
        return []
    return enum_values(params.get(name))


def supported_image_model(model: dict[str, Any], *, supported_by_key: bool) -> dict[str, Any]:
    edit_only = is_edit_only(model)
    payload = build_payload(model, "")
    payload.pop("prompt", None)
    pricing = model.get("pricing_skus")
    if not isinstance(pricing, dict):
        pricing = model.get("pricing") if isinstance(model.get("pricing"), dict) else {}
    return {
        "id": model["id"],
        "name": model.get("name"),
        "supported_by_key": supported_by_key,
        "text_to_image": not edit_only,
        "skip_reason": "edit-only model requires a reference image" if edit_only else None,
        "resolutions": image_parameter_values(model, "resolution"),
        "aspect_ratios": image_parameter_values(model, "aspect_ratio"),
        "cheapest_probe": None if edit_only else payload,
        "pricing": pricing,
    }


def _join_values(values: list[Any], limit: int = 36) -> str:
    if not values:
        return "-"
    text = ", ".join(str(value) for value in values)
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _supported_image_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# OpenRouter image models",
        "",
        f"Fetched: {report['fetched_at']}",
        f"Public models: {report['public_count']}",
        f"Supported by this key: {report['account_supported_count']}",
        f"Text-to-image: {report['text_to_image_count']}",
        f"Text-to-image this key can call: {report['account_text_to_image_count']}",
        "",
        "| Supported by key | Text-to-image | Model | Name | Resolutions | Aspect ratios |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["models"]:
        lines.append(
            f"| {'yes' if row['supported_by_key'] else 'no'} | "
            f"{'yes' if row['text_to_image'] else 'no'} | "
            f"`{row['id']}` | {row.get('name') or ''} | "
            f"{_join_values(row['resolutions'], 40)} | {_join_values(row['aspect_ratios'], 40)} |"
        )
    lines.append("")
    if report["public_count"] and not report["account_supported_count"]:
        lines.extend(
            [
                "This key cannot call any image model. Check privacy and provider settings.",
                "",
            ]
        )
    return "\n".join(lines)


def _print_supported_image_models(report: dict[str, Any]) -> None:
    print(
        f"Supported by this key: {report['account_supported_count']} of {report['public_count']}"
    )
    print(f"Text-to-image this key can call: {report['account_text_to_image_count']}")
    header = f"{'model':<48} {'key':<3} {'t2i':<3} resolutions"
    print(header)
    print("-" * len(header))
    for row in report["models"]:
        print(
            f"{row['id']:<48} "
            f"{'yes' if row['supported_by_key'] else 'no':<3} "
            f"{'yes' if row['text_to_image'] else 'no':<3} "
            f"{_join_values(row['resolutions'], 32)}"
        )


def output_supported_image_models(
    public_models: list[dict[str, Any]],
    account_models: list[dict[str, Any]],
    output_dir: Path,
    *,
    key: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write every image model and whether this key can call it.

    Catalog calls are free. ``supported_by_key`` is true only for models returned
    by the authenticated ``GET /api/v1/images/models`` request.
    """
    account_ids = {model["id"] for model in account_models}
    public_ids = {model["id"] for model in public_models}
    models = [
        supported_image_model(model, supported_by_key=model["id"] in account_ids)
        for model in public_models
    ]
    models.extend(
        supported_image_model(model, supported_by_key=True)
        for model in account_models
        if model["id"] not in public_ids
    )
    report = {
        "fetched_at": utc_now().isoformat(),
        "source": "GET /api/v1/images/models",
        "key_label": None if key is None else key.get("label"),
        "public_count": len(public_models),
        "account_supported_count": sum(1 for row in models if row["supported_by_key"]),
        "text_to_image_count": sum(1 for row in models if row["text_to_image"]),
        "account_text_to_image_count": sum(
            1 for row in models if row["text_to_image"] and row["supported_by_key"]
        ),
        "models": models,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "image-models.json"
    markdown_path = output_dir / "image-models.md"
    write_report(json_path, report)
    markdown_path.write_text(_supported_image_markdown(report), encoding="utf-8")
    _print_supported_image_models(report)
    print(f"Image models JSON: {json_path}")
    print(f"Image models Markdown: {markdown_path}")
    return report


def missing_row(model_id: str) -> dict[str, Any]:
    return {
        "model": model_id,
        "name": None,
        "ok": False,
        "classification": "not_listed",
        "http_status": None,
        "latency_s": None,
        "cost": None,
        "attempts": 0,
        "parameters_sent": None,
        "file": None,
        "error": "not in the public image catalog",
        "limit_source": None,
    }


def skipped_row(model: dict[str, Any], reason: str) -> dict[str, Any]:
    return {
        "model": model["id"],
        "name": model.get("name"),
        "ok": False,
        "classification": "skipped",
        "http_status": None,
        "latency_s": None,
        "cost": None,
        "attempts": 0,
        "parameters_sent": None,
        "file": None,
        "error": reason,
        "limit_source": None,
    }


def should_abort(row: dict[str, Any]) -> bool:
    if row.get("classification") == "unauthorized":
        return True
    return row.get("limit_source") in ABORT_LIMIT_SOURCES


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Probe OpenRouter image models available to this API key."
    )
    parser.add_argument("--api-key", help="OpenRouter API key. Prefer OPENROUTER_API_KEY or .env.")
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="Show this key's image catalog and classify the preset. Does not generate images.",
    )
    parser.add_argument(
        "--skip-preview",
        action="store_true",
        help="Drop model IDs that contain 'preview'.",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--models", help="Comma-separated model IDs. Overrides the default preset.")
    source.add_argument(
        "--all",
        action="store_true",
        help="Probe every text-to-image model this key can see. Edit-only models are skipped.",
    )
    parser.add_argument("--timeout", type=float, default=180, help="Per-request read timeout in seconds.")
    parser.add_argument(
        "--max-cost",
        type=float,
        help="Stop before the next call once reported cost reaches this many USD.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for images and report.json (default: output/image).",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Prompt sent to every model.")
    parser.add_argument(
        "--skip-llm-check",
        action="store_true",
        help="Do not verify the key with a short chat completion before generating images.",
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="Chat model used to verify the key before image generation.",
    )
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.max_cost is not None and args.max_cost < 0:
        parser.error("--max-cost must be >= 0")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    api_key = resolve_api_key(args.api_key)
    session = new_session(api_key, APP_TITLE)

    key = fetch_key(session, min(args.timeout, 30))
    print_key_summary(key)
    catalog_timeout = min(args.timeout, 60)
    public_catalog = fetch_models(catalog_timeout)
    account_catalog = fetch_models(catalog_timeout, session)
    public_by_id = {model["id"]: model for model in public_catalog}
    account_by_id = {model["id"]: model for model in account_catalog}
    chosen = request_ids(
        account_catalog,
        use_all=args.all,
        models_arg=args.models,
        skip_preview=args.skip_preview,
    )
    print(f"Public image models:  {len(public_catalog)}")
    print(f"Account image models: {len(account_catalog)}")
    print_account_catalog(account_catalog)

    run_id = utc_now().strftime("%Y%m%dT%H%M%SZ")
    output_root = Path(args.output_dir).expanduser() if args.output_dir else REPO_ROOT / "output" / "image"
    output_dir = output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "report.json"

    rows: list[dict[str, Any]] = []
    spent = 0.0
    abort_reason: str | None = None
    interrupted = False
    llm_check: dict[str, Any] | None = None

    def persist() -> None:
        report = {
            "started_at": utc_now().isoformat(),
            "list_only": args.list_only,
            "interrupted": interrupted,
            "prompt": args.prompt,
            "key": {
                "label": key.get("label"),
                "is_free_tier": key.get("is_free_tier"),
                "limit": key.get("limit"),
                "limit_remaining": key.get("limit_remaining"),
                "limit_reset": key.get("limit_reset"),
                "usage": key.get("usage"),
                "usage_daily": key.get("usage_daily"),
                "effective_budget": key.get("effective_budget"),
            },
            "reported_cost": round(spent, 6),
            "public_catalog_count": len(public_catalog),
            "account_catalog_count": len(account_catalog),
            "account_models": catalog_summary(account_catalog),
            "llm_check": llm_check,
            "results": rows,
        }
        write_report(report_path, report)

    def comparison_row(model_id: str) -> dict[str, Any]:
        account_model = account_by_id.get(model_id)
        public_model = public_by_id.get(model_id)
        if account_model is not None:
            payload = build_payload(account_model, args.prompt)
            payload.pop("prompt", None)
            return {
                "model": model_id,
                "name": account_model.get("name"),
                "ok": True,
                "classification": "listed",
                "http_status": None,
                "latency_s": None,
                "cost": None,
                "attempts": 0,
                "parameters_sent": payload,
                "file": None,
                "error": "edit-only; would skip" if is_edit_only(account_model) else None,
                "providers": None,
                "limit_source": None,
            }
        if public_model is None:
            row = missing_row(model_id)
            row["providers"] = None
            return row
        try:
            endpoints = fetch_model_endpoints(public_model, args.timeout)
            reason, providers = filter_reason(endpoints)
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            reason = f"hidden from this key; endpoint lookup failed: {exc}"
            providers = []
        return {
            "model": model_id,
            "name": public_model.get("name"),
            "ok": False,
            "classification": "account_filtered",
            "http_status": None,
            "latency_s": None,
            "cost": None,
            "attempts": 0,
            "parameters_sent": None,
            "file": None,
            "error": reason,
            "providers": providers,
            "limit_source": None,
        }

    rows.extend(comparison_row(model_id) for model_id in chosen)
    generatable = [
        account_by_id[row["model"]]
        for row in rows
        if row["classification"] == "listed" and row["model"] in account_by_id and not is_edit_only(account_by_id[row["model"]])
    ]

    try:
        if not args.list_only:
            if not args.skip_llm_check:
                print("Verifying key with a short chat completion...")
                llm_check = verify_llm_key(
                    session,
                    model=args.llm_model or DEFAULT_CHAT_MODEL,
                    timeout=min(args.timeout, 60),
                )
                print_llm_result(llm_check)
                if isinstance(llm_check.get("cost"), float):
                    spent += llm_check["cost"]
                if not llm_check["ok"]:
                    abort_reason = f"LLM key check failed: {llm_check.get('error')}"

            filtered = sum(1 for row in rows if row["classification"] == "account_filtered")
            if filtered:
                print(f"Skipping {filtered} model(s) hidden by this key's routing policy.")
            if abort_reason:
                print(abort_reason)
                print("Skipping image generation.")
            elif not generatable:
                print("No image generation: none of the requested models are visible to this key.")
            else:
                print(
                    f"About to generate {len(generatable)} image(s) sequentially. This spends credits."
                )
                edit_only = sum(1 for row in rows if row["classification"] == "listed" and row.get("error"))
                if edit_only:
                    print(f"Skipping {edit_only} edit-only model(s) that require a reference image.")
                print("Ctrl+C does not cancel a generation already sent to OpenRouter.")

            probe_index = 0
            for row in rows:
                model = account_by_id.get(row["model"])
                if model is None or row["classification"] != "listed":
                    continue
                if is_edit_only(model):
                    row.update(skipped_row(model, "edit-only model requires a reference image"))
                    continue
                if abort_reason:
                    row.update(skipped_row(model, abort_reason))
                    continue
                if args.max_cost is not None and spent >= args.max_cost:
                    abort_reason = (
                        f"stopped: reported cost {spent:.4f} >= max-cost {args.max_cost:.4f}"
                    )
                    row.update(skipped_row(model, abort_reason))
                    continue

                probe_index += 1
                print(f"[{probe_index}/{len(generatable)}] {model['id']}")
                probed = probe_model(
                    session,
                    model,
                    prompt=args.prompt,
                    timeout=args.timeout,
                    output_dir=output_dir,
                )
                row.clear()
                row.update(probed)
                if isinstance(row.get("cost"), float):
                    spent += row["cost"]
                detail = result_detail(row)
                print(f"  {row['classification']} {format_money(row.get('cost'))} {detail}")
                if should_abort(row):
                    abort_reason = f"aborted after {model['id']}: {row.get('error')}"
                    print(f"  {abort_reason}")
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted. An in-flight generation may still be billed.", file=sys.stderr)
    finally:
        persist()

    if args.list_only:
        output_supported_image_models(
            public_catalog,
            account_catalog,
            output_dir,
            key=key,
        )

    print()
    print_table(rows)
    supported = sum(1 for row in rows if row["classification"] == "supported")
    listed = sum(1 for row in rows if row["classification"] == "listed")
    filtered = sum(1 for row in rows if row["classification"] == "account_filtered")
    missing = sum(1 for row in rows if row["classification"] == "not_listed")
    print()
    print(
        f"Supported: {supported}  Listed: {listed}  "
        f"Account-filtered: {filtered}  Not listed: {missing}  "
        f"Reported cost: {format_money(spent)}"
    )
    print(f"Report: {report_path}")

    if interrupted:
        return 130
    if llm_check and llm_check.get("classification") == "unauthorized":
        return 2
    if llm_check and not llm_check.get("ok"):
        return 1
    if args.list_only:
        return 0
    if any(not row_succeeded(row, ignore_edit_only=args.all) for row in rows):
        return 1
    return 0


def row_succeeded(row: dict[str, Any], *, ignore_edit_only: bool) -> bool:
    if row["classification"] in {"supported", "account_filtered"}:
        return True
    if ignore_edit_only and row["classification"] == "skipped" and "edit-only" in str(row.get("error")):
        return True
    return False


if __name__ == "__main__":
    raise SystemExit(main())
