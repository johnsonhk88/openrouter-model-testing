#!/usr/bin/env python3
"""Probe OpenRouter video models available to this API key.

Catalog listing is free. Video generation is asynchronous and each completed
job spends credits, so the default preset is one short, cheap clip.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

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

DEFAULT_PROMPT = (
    "a red ceramic mug on a wooden table, soft daylight, steam rising, "
    "slow camera push-in, no text"
)
DEFAULT_MODELS = ("google/veo-3.1-lite",)
APP_TITLE = "openrouter-video-model-test"

RESOLUTION_ORDER = ("360p", "480p", "720p", "768p", "1080p", "1K", "2K", "4K")
ASPECT_PREFERENCE = ("16:9", "1:1", "4:3", "9:16")
TERMINAL_STATUSES = {"completed", "failed", "cancelled", "expired"}
ABORT_LIMIT_SOURCES = {
    "openrouter_credits",
    "openrouter_key_limit",
    "openrouter_guardrail_budget",
    "openrouter_workspace_budget",
}
MIN_VIDEO_BYTES = 1024
MAX_VIDEO_BYTES = 512 * 1024 * 1024
DOWNLOAD_TIMEOUT = 120
ALLOWED_VIDEO_HOSTS = {"openrouter.ai", "eu.openrouter.ai", "us.openrouter.ai"}
POLL_RETRY_LIMIT = 5


def enum_values(descriptor: Any) -> list[Any]:
    if not isinstance(descriptor, dict) or descriptor.get("type") != "enum":
        return []
    values = descriptor.get("values")
    if not isinstance(values, list):
        return []
    return values


def video_parameters(model: dict[str, Any]) -> dict[str, Any]:
    modalities = model.get("output_modalities")
    if isinstance(modalities, list):
        for item in modalities:
            if isinstance(item, dict) and item.get("type") == "video":
                params = item.get("supported_parameters")
                if isinstance(params, dict):
                    return params
    return {}


def positive_durations(model: dict[str, Any]) -> list[int]:
    raw = model.get("supported_durations")
    values = raw if isinstance(raw, list) else enum_values(video_parameters(model).get("duration"))
    durations: set[int] = set()
    for value in values:
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if number > 0:
            durations.add(number)
    return sorted(durations)


def supported_resolutions(model: dict[str, Any]) -> list[str]:
    raw = model.get("supported_resolutions")
    values = raw if isinstance(raw, list) else enum_values(video_parameters(model).get("resolution"))
    return [str(value) for value in values if isinstance(value, (str, int, float))]


def cheapest_resolution(model: dict[str, Any]) -> str | None:
    values = supported_resolutions(model)
    if not values:
        return None
    for tier in RESOLUTION_ORDER:
        if tier in values:
            return tier
    return values[0]


def supported_aspect_ratios(model: dict[str, Any]) -> list[str]:
    raw = model.get("supported_aspect_ratios")
    values = raw if isinstance(raw, list) else enum_values(video_parameters(model).get("aspect_ratio"))
    return [str(value) for value in values]


def choose_aspect_ratio(model: dict[str, Any]) -> str | None:
    values = supported_aspect_ratios(model)
    for preferred in ASPECT_PREFERENCE:
        if preferred in values:
            return preferred
    return values[0] if values else None


def audio_parameter_supported(model: dict[str, Any]) -> bool:
    descriptor = video_parameters(model).get("generate_audio")
    return isinstance(descriptor, dict) and descriptor.get("type") == "boolean"


def choose_duration(model: dict[str, Any]) -> int | None:
    values = positive_durations(model)
    return values[0] if values else None


def build_payload(model: dict[str, Any], prompt: str) -> dict[str, Any]:
    payload: dict[str, Any] = {"model": model["id"], "prompt": prompt}
    duration = choose_duration(model)
    if duration is not None:
        payload["duration"] = duration
    resolution = cheapest_resolution(model)
    if resolution:
        payload["resolution"] = resolution
    aspect_ratio = choose_aspect_ratio(model)
    if aspect_ratio:
        payload["aspect_ratio"] = aspect_ratio
    if audio_parameter_supported(model):
        payload["generate_audio"] = False
    return payload


def text_to_video_capability(model: dict[str, Any]) -> tuple[bool, str | None]:
    inputs = model.get("input_modalities")
    types = {
        item.get("type")
        for item in inputs
        if isinstance(item, dict) and isinstance(item.get("type"), str)
    } if isinstance(inputs, list) else set()
    if "text" not in types:
        return False, "reference-only model: requires non-text input"
    if model.get("upscale_factor") is not None or model.get("creativity") is not None:
        return False, "reference-only upscaling model requires a source video"
    if not positive_durations(model):
        return False, "reference-only model: no text-to-video duration advertised"
    return True, None


def validate_video_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_VIDEO_HOSTS:
        raise ValueError(f"refusing to send the API key to {url!r}")
    if parsed.port not in (None, 443):
        raise ValueError(f"refusing a non-standard port: {url!r}")
    if not parsed.path.startswith("/api/v1/videos/"):
        raise ValueError(f"not an OpenRouter video URL: {url!r}")
    return url


def sniff_video(data: bytes) -> str | None:
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return "mp4"
    if data.startswith(b"\x1aE\xdf\xa3"):
        return "webm"
    if data.startswith(b"OggS"):
        return "ogv"
    return None


def extension_for_video(kind: str, media_type: str | None) -> str:
    if kind in {"mp4", "webm", "ogv"}:
        return kind
    if media_type == "video/webm":
        return "webm"
    if media_type == "video/ogg":
        return "ogv"
    return "mp4"


def download_video(url: str, api_key: str) -> tuple[bytes, str | None]:
    validate_video_url(url)
    response = requests.get(
        url,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=(30, DOWNLOAD_TIMEOUT),
        stream=True,
        allow_redirects=False,
    )
    try:
        if response.is_redirect:
            raise RuntimeError("video download returned an unexpected redirect")
        if not response.ok:
            raise RuntimeError(f"video download failed (HTTP {response.status_code})")
        media_type = response.headers.get("Content-Type")
        return read_capped(response, MAX_VIDEO_BYTES), media_type
    finally:
        response.close()


def validate_video(data: bytes, media_type: str | None) -> str:
    kind = sniff_video(data)
    if kind is None:
        raise RuntimeError(
            f"downloaded bytes are not a video ({media_type or 'unknown type'}, {len(data)} bytes)"
        )
    if len(data) < MIN_VIDEO_BYTES:
        raise RuntimeError(f"{kind} video is too small ({len(data)} bytes)")
    return kind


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
    url = f"{BASE_URL}/videos/models"
    if session is None:
        response = requests.get(url, timeout=(30, timeout))
        return parse_model_list(response, "Public video model list")
    response = request_json(session, "GET", url, timeout=timeout)
    return parse_model_list(response, "Account video model list")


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
    if not chosen and not use_all:
        die("No models left after filters.")
    return chosen


def catalog_summary(models: list[dict[str, Any]]) -> list[dict[str, str | None]]:
    return [{"id": model["id"], "name": model.get("name")} for model in models]


def print_account_catalog(models: list[dict[str, Any]]) -> None:
    print(f"Account video models ({len(models)}):")
    for model in models:
        name = model.get("name") or ""
        print(f"  {model['id']}  {name}")


def print_listing_details(rows: list[dict[str, Any]], account_by_id: dict[str, dict[str, Any]]) -> None:
    visible = [row for row in rows if row["classification"] == "listed"]
    if not visible:
        return
    print("Visible model capabilities:")
    for row in visible:
        model = account_by_id.get(row["model"])
        if model is None:
            continue
        durations = positive_durations(model)
        resolutions = supported_resolutions(model)
        pricing = model.get("pricing_skus")
        print(
            f"  {row['model']}: durations={durations or '-'} "
            f"resolutions={resolutions or '-'}"
        )
        if isinstance(pricing, dict) and pricing:
            print(f"    pricing={pricing}")


def base_row(model_id: str, name: str | None = None) -> dict[str, Any]:
    return {
        "model": model_id,
        "name": name,
        "ok": False,
        "classification": "failed",
        "http_status": None,
        "latency_s": None,
        "poll_time_s": None,
        "total_s": None,
        "cost": None,
        "attempts": 0,
        "job_id": None,
        "generation_id": None,
        "job_status": None,
        "polling_url": None,
        "status_history": [],
        "parameters_sent": None,
        "file": None,
        "media_type": None,
        "bytes": None,
        "url": None,
        "error": None,
        "limit_source": None,
    }


def skipped_row(model: dict[str, Any], reason: str) -> dict[str, Any]:
    row = base_row(model["id"], model.get("name"))
    row.update({"classification": "skipped", "error": reason})
    return row


def comparison_row(
    model_id: str,
    account_by_id: dict[str, dict[str, Any]],
    public_by_id: dict[str, dict[str, Any]],
    prompt: str,
) -> dict[str, Any]:
    account_model = account_by_id.get(model_id)
    public_model = public_by_id.get(model_id)
    if account_model is not None:
        payload = build_payload(account_model, prompt)
        payload.pop("prompt", None)
        capable, reason = text_to_video_capability(account_model)
        row = base_row(model_id, account_model.get("name"))
        row.update(
            {
                "ok": True,
                "classification": "listed",
                "parameters_sent": payload,
                "error": None if capable else reason,
            }
        )
        return row
    if public_model is None:
        row = base_row(model_id)
        row.update(
            {
                "classification": "not_listed",
                "error": "not in the public video catalog",
            }
        )
        return row
    row = base_row(model_id, public_model.get("name"))
    row.update(
        {
            "classification": "account_filtered",
            "error": "hidden from this key's routing policy (check privacy/ZDR settings)",
        }
    )
    return row


def submit_video(
    session: requests.Session,
    model: dict[str, Any],
    *,
    prompt: str,
    timeout: float,
) -> dict[str, Any]:
    payload = build_payload(model, prompt)
    sent = {key: value for key, value in payload.items() if key != "prompt"}
    result: dict[str, Any] = {
        "ok": False,
        "classification": "failed",
        "http_status": None,
        "latency_s": None,
        "attempts": 0,
        "parameters_sent": sent,
        "job_id": None,
        "job_status": None,
        "polling_url": None,
        "error": None,
        "limit_source": None,
        "cost": None,
    }

    response: requests.Response | None = None
    started = time.monotonic()
    for attempt in (1, 2):
        result["attempts"] = attempt
        try:
            response = request_json(
                session,
                "POST",
                f"{BASE_URL}/videos",
                timeout=timeout,
                payload=payload,
                allow_redirects=False,
            )
        except requests.Timeout:
            result["classification"] = "inconclusive"
            result["error"] = (
                f"timed out after {timeout:.0f}s; not retried because the job may "
                "already be accepted and billed"
            )
            result["latency_s"] = round(time.monotonic() - started, 3)
            return result
        except requests.RequestException as exc:
            result["classification"] = "inconclusive"
            result["error"] = f"network error: {exc}"
            result["latency_s"] = round(time.monotonic() - started, 3)
            return result

        if response.is_redirect:
            result["classification"] = "inconclusive"
            result["error"] = "submission returned an unexpected redirect"
            result["latency_s"] = round(time.monotonic() - started, 3)
            return result

        in_flight = (
            response.status_code == 402
            and error_payload(response)[1].get("limit_source") == "openrouter_in_flight_budget"
        )
        if attempt == 1 and (in_flight or response.status_code == 429):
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
        result["error"] = f"HTTP {response.status_code} but response was not JSON"
        return result
    if not isinstance(body, dict):
        result["error"] = f"HTTP {response.status_code} but response JSON was not an object"
        return result

    error = body.get("error")
    if error:
        if isinstance(error, dict):
            message = error.get("message") or "submission failed"
        else:
            message = str(error)
        result["error"] = str(message)
        return result

    job_id = body.get("id")
    polling_url = body.get("polling_url")
    if not isinstance(job_id, str) or not job_id:
        result["error"] = "submission response had no job id"
        return result
    if not isinstance(polling_url, str) or not polling_url:
        result["error"] = "submission response had no polling_url"
        return result
    if not urlparse(polling_url).scheme:
        if polling_url.startswith(tuple(ALLOWED_VIDEO_HOSTS)):
            polling_url = "https://" + polling_url
        else:
            polling_url = urljoin(BASE_URL + "/", polling_url)
    try:
        validate_video_url(polling_url)
    except ValueError as exc:
        result["error"] = str(exc)
        return result

    result.update(
        {
            "ok": True,
            "classification": "submitted",
            "job_id": job_id,
            "job_status": body.get("status"),
            "polling_url": polling_url,
            "error": None,
        }
    )
    return result


def probe_video(
    session: requests.Session,
    api_key: str,
    model: dict[str, Any],
    *,
    prompt: str,
    timeout: float,
    poll_interval: float,
    max_wait: float,
    output_dir: Path,
) -> dict[str, Any]:
    started = time.monotonic()
    submitted = submit_video(session, model, prompt=prompt, timeout=timeout)
    row = base_row(model["id"], model.get("name"))
    row.update(submitted)
    if not submitted["ok"]:
        row["ok"] = False
        row["total_s"] = round(time.monotonic() - started, 3)
        return row

    job_id = str(submitted["job_id"])
    polling_url = str(submitted["polling_url"])
    history: list[str] = []
    poll_started = time.monotonic()
    transient_failures = 0

    while time.monotonic() - poll_started < max_wait:
        try:
            response = request_json(
                session,
                "GET",
                polling_url,
                timeout=min(timeout, 60),
                allow_redirects=False,
            )
        except requests.Timeout:
            transient_failures += 1
            if transient_failures > POLL_RETRY_LIMIT:
                row["classification"] = "inconclusive"
                row["error"] = f"polling timed out {transient_failures} times"
                break
            time.sleep(min(poll_interval, 10))
            continue
        except requests.RequestException as exc:
            transient_failures += 1
            if transient_failures > POLL_RETRY_LIMIT:
                row["classification"] = "inconclusive"
                row["error"] = f"polling network error: {exc}"
                break
            time.sleep(min(poll_interval, 10))
            continue

        if response.is_redirect:
            row["classification"] = "inconclusive"
            row["error"] = "polling returned an unexpected redirect"
            break
        if response.status_code in TRANSIENT_STATUS or response.status_code >= 500:
            transient_failures += 1
            if transient_failures > POLL_RETRY_LIMIT:
                row["classification"] = "inconclusive"
                row["error"] = f"polling kept returning HTTP {response.status_code}"
                break
            wait = retry_wait(response)
            print(f"  poll HTTP {response.status_code}, retrying in {wait:.0f}s")
            time.sleep(wait)
            continue
        if response.status_code == 401:
            row["classification"] = "unauthorized"
            row["error"] = "polling was rejected (HTTP 401)"
            break
        if not response.ok:
            message, metadata = error_payload(response)
            row["classification"] = classify_http(response.status_code)
            row["error"] = format_error(message, metadata)
            limit_source = metadata.get("limit_source")
            row["limit_source"] = limit_source if isinstance(limit_source, str) else None
            break

        try:
            body = response.json()
        except ValueError:
            row["classification"] = "inconclusive"
            row["error"] = "poll response was not JSON"
            break
        if not isinstance(body, dict):
            row["classification"] = "inconclusive"
            row["error"] = "poll response JSON was not an object"
            break

        status = body.get("status")
        status_text = status if isinstance(status, str) else "unknown"
        if not history or history[-1] != status_text:
            history.append(status_text)
            print(f"  job {job_id}: {status_text}")
        row["job_status"] = status_text
        generation_id = body.get("generation_id")
        if isinstance(generation_id, str):
            row["generation_id"] = generation_id
        cost = usage_cost(body)
        if cost is not None:
            row["cost"] = cost

        if status_text == "completed":
            urls = body.get("unsigned_urls")
            if not isinstance(urls, list) or not urls or not isinstance(urls[0], str):
                row["classification"] = "inconclusive"
                row["error"] = "job completed without an unsigned download URL"
                break
            try:
                data, media_type = download_video(urls[0], api_key)
                kind = validate_video(data, media_type)
            except (RuntimeError, ValueError, requests.RequestException) as exc:
                row["classification"] = "inconclusive"
                row["error"] = str(exc)
                row["url"] = urls[0]
                break
            filename = f"{safe_filename(model['id'])}.{extension_for_video(kind, media_type)}"
            path = output_dir / filename
            path.write_bytes(data)
            row.update(
                {
                    "ok": True,
                    "classification": "supported",
                    "file": str(path),
                    "media_type": media_type or f"video/{kind}",
                    "bytes": len(data),
                    "error": None,
                }
            )
            break

        if status_text in TERMINAL_STATUSES and status_text != "completed":
            error = body.get("error")
            if isinstance(error, dict):
                message = error.get("message")
                metadata = error.get("metadata") if isinstance(error.get("metadata"), dict) else {}
                row["error"] = format_error(str(message or f"job {status_text}"), metadata)
                limit_source = metadata.get("limit_source")
                row["limit_source"] = limit_source if isinstance(limit_source, str) else None
            elif isinstance(error, str) and error.strip():
                row["error"] = error.strip()
            else:
                row["error"] = f"job {status_text} without an error message"
            row["classification"] = "failed" if status_text == "failed" else "inconclusive"
            break

        time.sleep(poll_interval)
    else:
        row["classification"] = "inconclusive"
        row["error"] = (
            f"job still {row.get('job_status') or 'pending'} after {max_wait:.0f}s; "
            "poll the job later instead of resubmitting"
        )

    row["ok"] = row["classification"] == "supported"
    row["status_history"] = history
    row["poll_time_s"] = round(time.monotonic() - poll_started, 3)
    row["total_s"] = round(time.monotonic() - started, 3)
    return row


def result_detail(row: dict[str, Any]) -> str:
    if row.get("ok") and row.get("file"):
        size = row.get("bytes")
        return f"saved {size} bytes" if isinstance(size, int) else "saved"
    return str(row.get("error") or "")


def print_table(rows: list[dict[str, Any]]) -> None:
    header = f"{'model':<44} {'result':<16} {'http':>4} {'poll':>8} {'cost':>8}  detail"
    print(header)
    print("-" * len(header))
    for row in rows:
        http = row.get("http_status")
        http_text = "-" if http is None else str(http)
        poll = row.get("poll_time_s")
        poll_text = "-" if not isinstance(poll, (int, float)) else f"{poll:.1f}s"
        detail = result_detail(row).replace("\n", " ")
        if len(detail) > 72:
            detail = detail[:69] + "..."
        print(
            f"{row['model']:<44} {row['classification']:<16} {http_text:>4} "
            f"{poll_text:>8} {format_money(row.get('cost')):>8}  {detail}"
        )


def write_report(path: Path, report: dict[str, Any]) -> None:
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def input_modalities(model: dict[str, Any]) -> list[str]:
    inputs = model.get("input_modalities")
    if not isinstance(inputs, list):
        return []
    return [
        item["type"]
        for item in inputs
        if isinstance(item, dict) and isinstance(item.get("type"), str)
    ]


def supported_video_model(model: dict[str, Any], *, supported_by_key: bool) -> dict[str, Any]:
    capable, reason = text_to_video_capability(model)
    pricing = model.get("pricing_skus")
    probe = None
    if capable:
        probe = {
            "duration": choose_duration(model),
            "resolution": cheapest_resolution(model),
            "aspect_ratio": choose_aspect_ratio(model),
            "generate_audio": False if audio_parameter_supported(model) else None,
        }
    return {
        "id": model["id"],
        "name": model.get("name"),
        "supported_by_key": supported_by_key,
        "text_to_video": capable,
        "skip_reason": None if capable else reason,
        "inputs": input_modalities(model),
        "durations": positive_durations(model),
        "resolutions": supported_resolutions(model),
        "aspect_ratios": supported_aspect_ratios(model),
        "generate_audio": model.get("generate_audio"),
        "cheapest_probe": probe,
        "pricing_skus": pricing if isinstance(pricing, dict) else {},
    }


def _join_values(values: list[Any], limit: int = 36) -> str:
    if not values:
        return "-"
    text = ", ".join(str(value) for value in values)
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _supported_video_markdown(report: dict[str, Any]) -> str:
    models = report["models"]
    lines = [
        "# OpenRouter video models",
        "",
        f"Fetched: {report['fetched_at']}",
        f"Public models: {report['public_count']}",
        f"Supported by this key: {report['account_supported_count']}",
        f"Text-to-video: {report['text_to_video_count']}",
        f"Text-to-video this key can call: {report['account_text_to_video_count']}",
        "",
        "| Supported by key | Text-to-video | Model | Name | Durations | Resolutions |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in models:
        lines.append(
            f"| {'yes' if row['supported_by_key'] else 'no'} | "
            f"{'yes' if row['text_to_video'] else 'no'} | "
            f"`{row['id']}` | {row.get('name') or ''} | "
            f"{_join_values(row['durations'], 80)} | {_join_values(row['resolutions'], 40)} |"
        )
    lines.append("")
    if report["public_count"] and not report["account_supported_count"]:
        lines.extend(
            [
                "This key cannot call any video model. Video generation does not support Zero Data Retention.",
                "Check https://openrouter.ai/settings/privacy.",
                "",
            ]
        )
    return "\n".join(lines)


def _print_supported_video_models(report: dict[str, Any]) -> None:
    print(
        f"Supported by this key: {report['account_supported_count']} of {report['public_count']}"
    )
    print(f"Text-to-video this key can call: {report['account_text_to_video_count']}")
    header = f"{'model':<44} {'key':<3} {'t2v':<3} {'durations':<20} resolutions"
    print(header)
    print("-" * len(header))
    for row in report["models"]:
        print(
            f"{row['id']:<44} "
            f"{'yes' if row['supported_by_key'] else 'no':<3} "
            f"{'yes' if row['text_to_video'] else 'no':<3} "
            f"{_join_values(row['durations'], 20):<20} "
            f"{_join_values(row['resolutions'], 24)}"
        )


def output_supported_video_models(
    public_models: list[dict[str, Any]],
    account_models: list[dict[str, Any]],
    output_dir: Path,
    *,
    key: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write every video model and whether this key can call it.

    Catalog calls are free. ``supported_by_key`` is true only for models returned
    by the authenticated ``GET /api/v1/videos/models`` request.
    """
    account_ids = {model["id"] for model in account_models}
    public_ids = {model["id"] for model in public_models}
    models = [
        supported_video_model(model, supported_by_key=model["id"] in account_ids)
        for model in public_models
    ]
    models.extend(
        supported_video_model(model, supported_by_key=True)
        for model in account_models
        if model["id"] not in public_ids
    )
    report = {
        "fetched_at": utc_now().isoformat(),
        "source": "GET /api/v1/videos/models",
        "key_label": None if key is None else key.get("label"),
        "public_count": len(public_models),
        "account_supported_count": sum(1 for row in models if row["supported_by_key"]),
        "text_to_video_count": sum(1 for row in models if row["text_to_video"]),
        "account_text_to_video_count": sum(
            1 for row in models if row["text_to_video"] and row["supported_by_key"]
        ),
        "models": models,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "video-models.json"
    markdown_path = output_dir / "video-models.md"
    write_report(json_path, report)
    markdown_path.write_text(_supported_video_markdown(report), encoding="utf-8")
    _print_supported_video_models(report)
    print(f"Video models JSON: {json_path}")
    print(f"Video models Markdown: {markdown_path}")
    return report


def should_abort(row: dict[str, Any]) -> bool:
    if row.get("classification") == "unauthorized":
        return True
    return row.get("limit_source") in ABORT_LIMIT_SOURCES


def row_succeeded(row: dict[str, Any], *, ignore_reference_only: bool) -> bool:
    if row["classification"] in {"supported", "account_filtered"}:
        return True
    if (
        ignore_reference_only
        and row["classification"] == "skipped"
        and "reference" in str(row.get("error")).lower()
    ):
        return True
    return False


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Probe OpenRouter video models available to this API key."
    )
    parser.add_argument("--api-key", help="OpenRouter API key. Prefer OPENROUTER_API_KEY or .env.")
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="Show this key's video catalog and classify the preset. Does not generate videos.",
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
        help="Probe every text-to-video model this key can see. Reference-only models are skipped.",
    )
    parser.add_argument("--timeout", type=float, default=120, help="Per-request read timeout in seconds.")
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=10,
        help="Seconds between job status polls (default: 10).",
    )
    parser.add_argument(
        "--max-wait",
        type=float,
        default=900,
        help="Maximum seconds to wait for one job (default: 900).",
    )
    parser.add_argument(
        "--max-cost",
        type=float,
        help="Stop before submitting the next job once reported cost reaches this many USD.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for videos and report.json (default: output/video).",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Prompt sent to every model.")
    parser.add_argument(
        "--skip-llm-check",
        action="store_true",
        help="Do not verify the key with a short chat completion before generating videos.",
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="Chat model used to verify the key before video generation.",
    )
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.poll_interval <= 0:
        parser.error("--poll-interval must be positive")
    if args.max_wait <= 0:
        parser.error("--max-wait must be positive")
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
    print(f"Public video models:  {len(public_catalog)}")
    print(f"Account video models: {len(account_catalog)}")
    if account_catalog:
        print_account_catalog(account_catalog)
    elif public_catalog:
        print("No video models are visible to this key.")
        print("Video generation does not support Zero Data Retention (ZDR). If ZDR is enforced,")
        print("all video endpoints are filtered out. Check https://openrouter.ai/settings/privacy.")
    if args.all and args.max_cost is None:
        print("Warning: --all can spend significant credits; consider --max-cost.")

    run_id = utc_now().strftime("%Y%m%dT%H%M%SZ")
    output_root = Path(args.output_dir).expanduser() if args.output_dir else REPO_ROOT / "output" / "video"
    output_dir = output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "report.json"

    rows = [comparison_row(model_id, account_by_id, public_by_id, args.prompt) for model_id in chosen]
    if not args.list_only:
        for row in rows:
            model = account_by_id.get(row["model"])
            if row["classification"] == "listed" and model is not None:
                capable, reason = text_to_video_capability(model)
                if not capable:
                    row.update(skipped_row(model, reason or "not a text-to-video model"))
    generatable = [
        account_by_id[row["model"]]
        for row in rows
        if row["classification"] == "listed" and row["model"] in account_by_id
    ]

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

    try:
        if not args.list_only:
            filtered = sum(1 for row in rows if row["classification"] == "account_filtered")
            if filtered:
                print(f"Skipping {filtered} model(s) hidden by this key's routing policy.")
            if not generatable:
                visible_models = [row for row in rows if row["model"] in account_by_id]
                if visible_models:
                    print("No video generation: the requested models do not advertise text-to-video support.")
                else:
                    print("No video generation: none of the requested models are visible to this key.")
            else:
                print(
                    f"About to generate {len(generatable)} video(s) sequentially. This spends credits."
                )
                print("Video jobs are asynchronous; polling starts immediately.")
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

                if abort_reason:
                    print(abort_reason)
                    print("Skipping video generation.")
                else:
                    print("Ctrl+C does not cancel a job already accepted by OpenRouter.")

                probe_index = 0
                for row in rows:
                    model = account_by_id.get(row["model"])
                    if model is None or row["classification"] != "listed":
                        continue
                    capable, reason = text_to_video_capability(model)
                    if not capable:
                        row.update(skipped_row(model, reason or "not a text-to-video model"))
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
                    probed = probe_video(
                        session,
                        api_key,
                        model,
                        prompt=args.prompt,
                        timeout=args.timeout,
                        poll_interval=args.poll_interval,
                        max_wait=args.max_wait,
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
        else:
            print_listing_details(rows, account_by_id)
            output_supported_video_models(
                public_catalog,
                account_catalog,
                output_dir,
                key=key,
            )
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted. An in-flight video job may still be billed.", file=sys.stderr)
    finally:
        persist()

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
    if any(not row_succeeded(row, ignore_reference_only=args.all) for row in rows):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
