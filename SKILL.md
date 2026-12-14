---
name: chatgpt-image-skills
description: Generate or edit images through the OpenAI ChatGPT Image API using HTTP requests. Use when Codex or Hermes needs text-to-image generation or image editing with optional one or more input images, aspect-ratio control, resolution control, and file output.
---

# ChatGPT Image Skills

Generate or edit images through the OpenAI Image API. The bundled script uses `httpx` HTTP requests directly and does not use the OpenAI SDK.

## Command

### Codex on Windows (PowerShell)

```powershell
$codexHome = if ($env:CODEX_HOME) { $env:CODEX_HOME } else { "$HOME/.codex" }
python "$codexHome/skills/chatgpt-image-skills/scripts/generate_image.py" --prompt "description" --filename "output.png"
```

### Hermes (Bash)

```bash
python3 ~/.hermes/skills/chatgpt-image-skills/scripts/generate_image.py \
  --prompt "description" --filename "output.png" \
  [--input-image img1.png ...] \
  [--resolution 1K|2K|4K] [--aspect-ratio 1:1|16:9|9:16|4:3|3:4]
```

Always run from the user's working directory. Do not `cd` to the skill directory.

When invoking the script through the Hermes terminal tool, run it with
`background=true` and `notify_on_complete=true`. A generation plus retries can
exceed the terminal's 600-second foreground limit.

## Shared configuration

Run from the user's working directory on both platforms. Use one matching pair of
credentials and endpoint settings. The script uses `CHATGPT_IMAGE_API_KEY` and
`CHATGPT_IMAGE_API_BASE` first. If both are absent, it uses `OPENAI_API_KEY`
and `OPENAI_BASE_URL`. The base URL may include a trailing `/v1`.
Model priority is `CHATGPT_IMAGE_MODEL`, then `OPENAI_IMAGE_MODEL`, then `gpt-image-2`.

The script always uses non-streaming requests (`stream=false`) and reads the JSON
response. It retries incomplete or invalid JSON responses, transport errors,
HTTP 429, and transient HTTP 5xx responses up to five times (six total attempts),
with exponential delays of 20, 40, 80, 160, and 320 seconds.
For both generation and editing, even a successful HTTP status counts as a failed
attempt if the response does not contain an image payload.

For model names starting with `gpt-image-2.6`, both generation and editing requests
include `complexity=medium`. Other models omit this parameter.

## Parameters

| Parameter | Required | Default | Description |
|-----------|----------|---------|-------------|
| `--prompt` / `-p` | Yes | - | Image description or edit instruction; pass a UTF-8 file path to read a prompt from a file, or `-` to read from stdin |
| `--filename` / `-f` | Yes | - | Output file path (`.png`) |
| `--input-image` / `-i` | No | - | Input image path(s) for editing; pass one or more |
| `--resolution` / `-r` | No | `4K` | `1K`, `2K`, or `4K` |
| `--aspect-ratio` / `-a` | No | `16:9` | `1:1`, `16:9`, `9:16`, `4:3`, or `3:4` |

When the user does not specify these options, omit them and use the script defaults: `--resolution 4K`, `--aspect-ratio 16:9`.

## Filename

Pattern: `yyyy-mm-dd-hh-mm-ss-descriptive-name.png`

Extract a short description from the prompt (1-5 words, lowercase, hyphenated). If unsure, use a random ID such as `x9k2`.

## Prompt Rules

- Always write the prompt in English.
- Text inside the image can be Chinese; wrap it in single quotes, for example: `with text saying '浣犲ソ'`.
- For generation: pass the user's description directly, polishing only when it is clearly underspecified.
- For editing: pass the edit instruction.

Precise edit template:

> "Change ONLY: <change>. Keep identical: subject, composition, pose, lighting, color palette, background, text, and style."

## Editing

Use `--input-image` with one or more image paths. The script calls the Image API edits endpoint and uploads files as multipart `image[]` fields.

## Preflight

- Check Python and httpx, plus socksio for SOCKS proxies. Verify the key and base URL without printing credentials.
- For editing: verify all `--input-image` paths exist.

## Output

- Save the generated image to the requested output path.
- Do not re-open or inspect the image unless the user explicitly asks.
