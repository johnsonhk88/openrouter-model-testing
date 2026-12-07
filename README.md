# OpenRouter model probes

Three small probe suites for the OpenRouter API:

| Folder | What it tests | Default spend |
| --- | --- | --- |
| `llm/` | API key + one short chat completion, or a free model catalog | Free with `--list-only` |
| `image/` | Image model visibility + one image per model | Varies by model |
| `video/` | Video model visibility + one short clip | ~$0.12 for the default clip |

Catalog calls are free. Generation calls spend credits.

## Layout

```text
llm/test_openrouter_llm.py       key check + text-model catalog
image/test_openrouter_images.py  image catalog + generation probe
video/test_openrouter_videos.py  video catalog + async generation probe
openrouter_common.py             shared HTTP, key, error, and chat-check helpers
```

Run every command from the repository root.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# put your key in .env — do not commit it
```

The key is read from `--api-key`, then `OPENROUTER_API_KEY`, then `.env`. The
scripts also find the root `.env` when launched from a subfolder.

If the project folder was renamed or moved after the venv was created, `pip`
may report `externally-managed-environment` and `which python` may point at the
system Python. Virtual environments contain absolute paths and are not
relocatable; recreate it in the current folder:

```bash
deactivate 2>/dev/null || true
rm -rf venv
python3.12 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

## LLM probe

`GET /api/v1/key` only proves the key is accepted. The default mode makes one
normal chat completion and requires a non-empty reply.

```bash
python llm/test_openrouter_llm.py
python llm/test_openrouter_llm.py --model openai/gpt-4.1-nano --no-fallback
```

Default model is `openai/gpt-4.1-nano`, with fallbacks
`google/gemma-3-4b-it` and `meta-llama/llama-3.1-8b-instruct`. The prompt is
`Reply with exactly the word pong and nothing else.` and `max_tokens` is 32, so
the call costs a fraction of a cent. The chat check is console-only. Catalog
mode writes a report.

Catalog mode spends nothing:

```bash
# public and key-visible text models, with context length and $/M token prices
python llm/test_openrouter_llm.py --list-only

# search the account catalog
python llm/test_openrouter_llm.py --list-only --search gemma --limit 20
```

The public catalog is fetched anonymously. The account catalog is fetched with
the key and filtered by its routing policy, so it is usually smaller. The
requested model and fallbacks are printed first with a status of `listed`,
`account_filtered`, or `not_listed`. `--search` filters the console table by ID
or name; `--limit` caps that table. The files always contain every public text
model. `supported_by_key` is true only when this key's catalog includes that
model.

The image and video probes run the same chat check before generating unless you
pass `--skip-llm-check`.

## Image probe

```bash
# catalog match only, no spend; also writes image-models.json and image-models.md
python image/test_openrouter_images.py --list-only

# generate; a short chat call verifies the key first
python image/test_openrouter_images.py

# skip the chat call
python image/test_openrouter_images.py --skip-llm-check

# one or two models
python image/test_openrouter_images.py --models openai/gpt-image-2,google/gemini-nano-banana-2.1

# every text-to-image model this key can see; edit-only models are skipped
python image/test_openrouter_images.py --all --max-cost 2
```

The default preset is Nano Banana plus GPT Image 2 / 2.5 / 2.6 (12 model IDs).
Images are requested sequentially at the cheapest advertised settings (`n=1`,
lowest resolution tier, `quality=low` only when listed, `1:1` only when listed).
Unsupported parameters are not sent.

A timeout default of 180 seconds applies. A client timeout can still be billed
if OpenRouter stored a `url` response you never received, so do not retry a
timed-out call by hand unless you mean to pay again.

## Video probe

Video generation is asynchronous: submit a job, poll it, then download the
finished clip. The default preset is one short, cheap clip:

```bash
# catalog + capabilities only, no spend
python video/test_openrouter_videos.py --list-only

# default: google/veo-3.1-lite, 4s, 720p, 16:9, audio off (~$0.12)
python video/test_openrouter_videos.py

# a specific model
python video/test_openrouter_videos.py --models bytedance/seedance-2.0-mini

# every text-to-video model this key can see
python video/test_openrouter_videos.py --all --max-cost 2
```

Useful options:

- `--poll-interval` — seconds between polls (default 10)
- `--max-wait` — maximum seconds to wait for one job (default 900)
- `--max-cost` — stop before submitting the next job once reported cost reaches this many USD
- `--list-only` — print durations, resolutions, and pricing SKUs; no job is submitted. Also writes every public video model to `video-models.json` and `video-models.md`. `supported_by_key` is true only when this key's catalog includes that model.
- `--skip-llm-check` — skip the pre-flight chat call
- `--output-dir` — defaults to `output/video`

The probe only sends parameters the model advertises: the shortest positive
duration, the cheapest resolution tier, a preferred 16:9 / 1:1 aspect ratio, and
`generate_audio: false` when the model supports that switch. Reference-only,
edit, upscale, and avatar models that do not advertise a text-to-video duration
are skipped.

A submit timeout is **not** retried: the job may already be accepted and
billed. Polling and in-flight-budget 402s are retried. `Ctrl+C` does not cancel
a job already accepted by OpenRouter.

### Video models are currently hidden from this key

The public video catalog currently returns 30 models, while the authenticated
catalog for this key returns 0. Video generation does **not** support Zero Data
Retention (ZDR), so an account with ZDR enforced sees no video endpoints. To
unlock them, disable ZDR or enable the video providers at
https://openrouter.ai/settings/privacy. Until then, the video probe reports
every requested model as `account_filtered` and spends nothing.

## Output

LLM catalog runs:

```text
output/llm/<timestamp>/llm-models.json
output/llm/<timestamp>/llm-models.md
```

Image runs:

```text
output/image/<timestamp>/<model-id>.<ext>
output/image/<timestamp>/report.json
output/image/<timestamp>/image-models.json   # --list-only
output/image/<timestamp>/image-models.md     # --list-only
```

Video runs:

```text
output/video/<timestamp>/<model-id>.<ext>
output/video/<timestamp>/report.json
output/video/<timestamp>/video-models.json   # --list-only
output/video/<timestamp>/video-models.md     # --list-only
```

`--output-dir` overrides the base directory. Existing runs are never deleted.

## Results

| Result | Meaning |
| --- | --- |
| `supported` | A real image/video file was saved |
| `credits` | 402. Balance or in-flight budget, not "model missing" |
| `account_blocked` | 403. Key limit, region, privacy, or guardrail |
| `not_available` | 404. Model is not on this route |
| `bad_request` | 400/413. Parameter problem, not an account block |
| `unauthorized` | 401. The key was rejected |
| `inconclusive` | 429/502/524 after retry, a timeout, or an incomplete job |
| `listed` | In this key's catalog. No generation was requested |
| `account_filtered` | In the public catalog, but hidden from this key |
| `not_listed` | Not in the public catalog either |
| `skipped` | Reference-only, edit-only, cost cap, or run aborted |

Video job statuses are `pending`, `in_progress`, `completed`, `failed`,
`cancelled`, and `expired`. Only `completed` produces a file.

A budget-style 402/403 stops the rest of the run so you do not keep burning
calls that will fail the same way. Model-specific 403s do not.

Exit codes:

- `0` — success; filtered models, and reference-only models under `--all`, are not failures
- `1` — a visible model failed or a requested ID is not in the public catalog
- `2` — the key or arguments were unusable
- `130` — interrupted
