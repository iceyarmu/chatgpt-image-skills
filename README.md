# ChatGPT Image Skills

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)

Skill and standalone Python script for generating or editing images through the OpenAI ChatGPT Image API using direct `httpx` HTTP requests (without the OpenAI SDK). Designed for use with Codex and Hermes.

## Repository Structure

- [`SKILL.md`](SKILL.md) — Skill instructions and usage guidelines for Codex and Hermes
- [`scripts/generate_image.py`](scripts/generate_image.py) — CLI script for text-to-image generation and image editing
- [`tests/test_generate_image.py`](tests/test_generate_image.py) — Unit tests for `generate_image.py`
- [`LICENSE`](LICENSE) — MIT + NO CLAUDE License (MITNC-1.0)

## Requirements

- Python 3
- [`httpx`](https://www.python-httpx.org/) (`pip install httpx`; also install `socksio` if using SOCKS proxies)

## Configuration

Set one matching pair of API credentials and endpoint URL:

- Primary: `CHATGPT_IMAGE_API_KEY` and `CHATGPT_IMAGE_API_BASE`
- Fallback (when neither primary variable is set): `OPENAI_API_KEY` and `OPENAI_BASE_URL`

The base URL may include a trailing `/v1`.

Model selection priority: `CHATGPT_IMAGE_MODEL` -> `OPENAI_IMAGE_MODEL` -> `gpt-image-2`.

Requests use non-streaming JSON responses (`stream=false`) with `quality=high` (and `complexity=medium` for models starting with `gpt-image-2.6`), retrying transport errors, HTTP 429/5xx, invalid JSON, or missing image payloads up to 5 times with exponential backoff (20s, 40s, 80s, 160s, 320s).

## Usage

Generate an image:

```bash
python3 scripts/generate_image.py \
  --prompt "A serene mountain lake at sunrise" \
  --filename "output.png"
```

Edit one or more input images:

```bash
python3 scripts/generate_image.py \
  --prompt "Change the sky to sunset" \
  --filename "edited.png" \
  --input-image img1.png \
  --resolution 4K \
  --aspect-ratio 16:9
```

### Parameters

| Parameter | Required | Default | Description |
|-----------|----------|---------|-------------|
| `--prompt`, `-p` | Yes | - | Image description or edit instruction, a UTF-8 file path, or `-` to read from stdin |
| `--filename`, `-f` | Yes | - | Output image file path (e.g., `.png`) |
| `--input-image`, `-i` | No | - | One or more input image paths for editing (can be repeated) |
| `--resolution`, `-r` | No | `4K` | `1K`, `2K`, or `4K` |
| `--aspect-ratio`, `-a` | No | `16:9` | `1:1`, `16:9`, `9:16`, `4:3`, or `3:4` |

See [`SKILL.md`](SKILL.md) for Codex (PowerShell) and Hermes (Bash) invocation details and prompt guidelines.

## Running Tests

```bash
pytest
```

## License

This project is licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).
