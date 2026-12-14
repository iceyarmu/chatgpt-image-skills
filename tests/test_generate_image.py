import base64
import errno
import io
import importlib.util
import json
from pathlib import Path

import httpx
import pytest


SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "generate_image.py"
SPEC = importlib.util.spec_from_file_location("generate_image", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
generate_image = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(generate_image)


def image_payload():
    return {"data": [{"b64_json": base64.b64encode(b"final-image").decode()}]}


class FakeResponse(httpx.Response):
    def __init__(self, *, status_code=200, content=b""):
        super().__init__(
            status_code,
            request=httpx.Request("POST", "https://example.test/v1/images"),
            content=content,
        )


def success_response():
    return FakeResponse(content=json.dumps(image_payload()).encode())


def install_fake_client(monkeypatch, outcomes, calls, opened_files=None):
    class FakeClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def post(self, url, **kwargs):
            calls.append({"method": "POST", "url": url, **kwargs})
            if opened_files is not None:
                for _, file_data in kwargs.get("files", []):
                    opened_files.append(file_data[1])
            outcome = outcomes.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

    monkeypatch.setattr(httpx, "Client", FakeClient)


def test_read_prompt_from_file(tmp_path):
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text("a detailed prompt\n", encoding="utf-8")

    assert generate_image.read_prompt(str(prompt_path)) == "a detailed prompt\n"


def test_read_prompt_from_stdin(monkeypatch):
    monkeypatch.setattr(generate_image.sys, "stdin", io.StringIO("prompt from stdin"))

    assert generate_image.read_prompt("-") == "prompt from stdin"


def test_read_prompt_keeps_literal_text_when_file_does_not_exist():
    assert generate_image.read_prompt("literal prompt") == "literal prompt"


@pytest.mark.parametrize("prompt", ["a dancing bear " * 1000, "小熊在跳舞" * 1000])
def test_read_prompt_keeps_long_literal_text(prompt):
    assert generate_image.read_prompt(prompt) == prompt


@pytest.mark.parametrize("prompt", ["first line\nsecond line", "first\rsecond", "bear\0dance"])
def test_read_prompt_skips_path_check_for_obvious_text(monkeypatch, prompt):
    def unexpected_path_check(self):
        pytest.fail("Text should not be checked as a path")

    monkeypatch.setattr(Path, "is_file", unexpected_path_check)

    assert generate_image.read_prompt(prompt) == prompt


@pytest.mark.parametrize(
    "error",
    [
        OSError(errno.ENAMETOOLONG, "File name too long"),
        PermissionError(errno.EACCES, "Permission denied"),
        OSError(errno.EIO, "Input/output error"),
        ValueError("Invalid path"),
    ],
)
def test_read_prompt_keeps_text_when_path_check_fails(monkeypatch, error):
    def failed_path_check(self):
        raise error

    monkeypatch.setattr(Path, "is_file", failed_path_check)

    assert generate_image.read_prompt("prompt.txt") == "prompt.txt"


def test_read_prompt_from_file_with_spaces_and_no_extension(tmp_path):
    prompt_path = tmp_path / "my prompt"
    prompt_path.write_text("小熊在跳舞\n", encoding="utf-8")

    assert generate_image.read_prompt(str(prompt_path)) == "小熊在跳舞\n"


def test_final_json_response_can_be_saved(tmp_path):
    payload = generate_image.read_image_response(success_response())
    output_path = tmp_path / "result.png"
    generate_image.write_image_value(generate_image.extract_image_value(payload), output_path)
    assert output_path.read_bytes() == b"final-image"


@pytest.mark.parametrize(
    "incomplete",
    [b"", b"not-json", b"null", b"[]", b"{}", b'{"data": []}', b'{"data": [{"b64_json": ""}]}'],
)
def test_generation_retries_incomplete_response(monkeypatch, incomplete):
    outcomes = [FakeResponse(content=incomplete), success_response()]
    calls = []
    sleeps = []
    install_fake_client(monkeypatch, outcomes, calls)
    monkeypatch.setattr(generate_image.time, "sleep", sleeps.append)

    result = generate_image.create_generation(
        "prompt", "1024x1024", "test-key", "https://example.test",
    )

    assert generate_image.extract_image_value(result)
    assert len(calls) == 2
    assert sleeps == [20]
    assert all(call["json"]["stream"] is False for call in calls)


@pytest.mark.parametrize(
    "first_outcome",
    [
        FakeResponse(status_code=502),
        httpx.ReadTimeout(
            "read timed out",
            request=httpx.Request("POST", "https://example.test/v1/images"),
        ),
    ],
)
def test_generation_retries_transient_failures(monkeypatch, first_outcome):
    outcomes = [first_outcome, success_response()]
    calls = []
    sleeps = []
    install_fake_client(monkeypatch, outcomes, calls)
    monkeypatch.setattr(generate_image.time, "sleep", sleeps.append)

    result = generate_image.create_generation(
        "prompt",
        "1024x1024",
        "test-key",
        "https://example.test",
    )

    assert generate_image.extract_image_value(result)
    assert len(calls) == 2
    assert sleeps == [20]


def test_generation_does_not_retry_permanent_http_error(monkeypatch):
    outcomes = [FakeResponse(status_code=400)]
    calls = []
    sleeps = []
    install_fake_client(monkeypatch, outcomes, calls)
    monkeypatch.setattr(generate_image.time, "sleep", sleeps.append)

    with pytest.raises(generate_image.ImageRequestError, match="HTTP 400"):
        generate_image.create_generation(
            "prompt",
            "1024x1024",
            "test-key",
            "https://example.test",
        )

    assert len(calls) == 1
    assert sleeps == []


@pytest.mark.parametrize(
    "incomplete", [b"", b"{}"]
)
def test_generation_stops_after_five_retries(monkeypatch, incomplete):
    outcomes = [FakeResponse(content=incomplete) for _ in range(6)]
    calls = []
    sleeps = []
    install_fake_client(monkeypatch, outcomes, calls)
    monkeypatch.setattr(generate_image.time, "sleep", sleeps.append)

    with pytest.raises(generate_image.ImageRequestError, match="after 5 retries"):
        generate_image.create_generation(
            "prompt",
            "1024x1024",
            "test-key",
            "https://example.test",
        )

    assert len(calls) == 6
    assert sleeps == [20, 40, 80, 160, 320]


@pytest.mark.parametrize(
    "incomplete",
    [
        b"",
        b"not-json",
        b'{"data": []}',
        b'{"data": [{"b64_json": ""}]}',
    ],
)
def test_edit_reopens_and_closes_input_file_for_retry(monkeypatch, tmp_path, incomplete):
    input_path = tmp_path / "input.png"
    input_path.write_bytes(b"input-image")
    outcomes = [
        FakeResponse(content=incomplete),
        success_response(),
    ]
    calls = []
    sleeps = []
    opened_files = []
    install_fake_client(monkeypatch, outcomes, calls, opened_files)
    monkeypatch.setattr(generate_image.time, "sleep", sleeps.append)

    result = generate_image.create_edit(
        "edit prompt",
        [input_path],
        "1024x1024",
        "test-key",
        "https://example.test",
    )

    assert generate_image.extract_image_value(result)
    assert len(opened_files) == 2
    assert opened_files[0] is not opened_files[1]
    assert all(file_obj.closed for file_obj in opened_files)
    assert sleeps == [20]
    assert all(call["data"]["stream"] == "false" for call in calls)
    assert all("partial_images" not in call["data"] for call in calls)


@pytest.mark.parametrize("model", ["gpt-image-2.6", "gpt-image-2.6-sunburst", "gpt-image-2", "gpt-image-2.5-sunburst"])
@pytest.mark.parametrize("editing", [False, True])
def test_request_model_parameters(monkeypatch, tmp_path, model, editing):
    calls = []
    install_fake_client(monkeypatch, [success_response()], calls)
    monkeypatch.setattr(generate_image, "MODEL", model)
    if editing:
        input_path = tmp_path / "input.png"
        input_path.write_bytes(b"input-image")
        generate_image.create_edit("prompt", [input_path], "1024x1024", "test-key", "https://example.test")
        payload = calls[0]["data"]
        assert payload["stream"] == "false"
        assert calls[0]["url"].endswith("/images/edits")
        assert calls[0]["files"][0][0] == "image[]"
    else:
        generate_image.create_generation("prompt", "1024x1024", "test-key", "https://example.test")
        payload = calls[0]["json"]
        assert payload["stream"] is False
        assert calls[0]["url"].endswith("/images/generations")
    assert payload["model"] == model
    if model in ("gpt-image-2.6", "gpt-image-2.6-sunburst"):
        assert payload["complexity"] == "medium"
    else:
        assert "complexity" not in payload


@pytest.mark.parametrize("resolution, expected_size", [(None, "3840x2160"), ("2K", "2048x1152")])
def test_cli_resolution_default_and_override(monkeypatch, tmp_path, resolution, expected_size):
    calls = []
    install_fake_client(monkeypatch, [success_response()], calls)
    monkeypatch.setenv(generate_image.API_KEY_ENV, "test-key")
    monkeypatch.setenv(generate_image.BASE_URL_ENV, "https://example.test")
    output = tmp_path / "result.png"
    argv = ["generate_image.py", "--prompt", "dancing toy", "--filename", str(output)]
    if resolution is not None:
        argv.extend(["--resolution", resolution])
    monkeypatch.setattr(generate_image.sys, "argv", argv)

    generate_image.main()

    assert calls[0]["json"]["size"] == expected_size
    assert output.read_bytes() == b"final-image"


def test_api_settings(monkeypatch, capsys):
    monkeypatch.delenv("CHATGPT_IMAGE_API_KEY", raising=False)
    monkeypatch.delenv("CHATGPT_IMAGE_API_BASE", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fallback")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.test/api/v1/")
    key, base = generate_image.api_settings()
    assert key == "fallback"
    assert generate_image.build_url(base, "/images/edits") == "https://example.test/api/v1/images/edits"
    monkeypatch.setenv("CHATGPT_IMAGE_API_BASE", "https://other.test")
    with pytest.raises(SystemExit):
        generate_image.api_settings()
    assert "fallback" not in capsys.readouterr().err
    monkeypatch.setenv("CHATGPT_IMAGE_API_KEY", "primary")
    assert generate_image.api_settings() == ("primary", "https://other.test")
