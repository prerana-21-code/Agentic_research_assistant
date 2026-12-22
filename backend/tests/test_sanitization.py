"""Offline tests for shared error/text sanitization, including NVIDIA key protection."""

from pathlib import Path
from urllib.parse import quote, quote_plus

import pytest

from app.core.config import Settings
from app.core.sanitization import sanitize_workflow_error

_SECRET_ENV_VARS = (
    "NVIDIA_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENALEX_API_KEY",
    "OPENALEX_EMAIL",
    "SEMANTIC_SCHOLAR_API_KEY",
)


def _make_settings(
    tmp_path: Path,
    *,
    nvidia_api_key: str | None = None,
    openrouter_api_key: str | None = None,
    openalex_api_key: str | None = None,
    semantic_scholar_api_key: str | None = None,
    openalex_email: str | None = None,
) -> Settings:
    """Create isolated offline Settings without reading local backend/.env."""
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        nvidia_api_key=nvidia_api_key,  # type: ignore[arg-type]
        openrouter_api_key=openrouter_api_key,  # type: ignore[arg-type]
        openalex_api_key=openalex_api_key,
        semantic_scholar_api_key=semantic_scholar_api_key,
        openalex_email=openalex_email,
    )


@pytest.fixture(autouse=True)
def _clear_secret_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _SECRET_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_nvidia_key_is_redacted_raw_and_encoded(tmp_path: Path) -> None:
    """The raw NVIDIA key and its encoded variants never survive the sanitizer."""
    # A synthetic key with characters that quote() encodes differently.
    key = "nvapi+test/key=abc123"
    settings = _make_settings(tmp_path, nvidia_api_key=key)

    message = (
        f"Upstream error with key {key} and again {key}. "
        f"Encoded forms: {quote(key, safe='')} and {quote_plus(key)}"
    )
    cleaned = sanitize_workflow_error(message, settings)

    assert key not in cleaned
    assert quote(key, safe="") not in cleaned
    assert quote_plus(key) not in cleaned
    assert cleaned.count("[REDACTED]") >= 4
    assert "Upstream error with key" in cleaned


def test_bearer_tokens_still_redacted_without_any_key(tmp_path: Path) -> None:
    """Bearer-token sanitization does not depend on any configured provider key."""
    settings = _make_settings(tmp_path)
    cleaned = sanitize_workflow_error(
        "Request failed with Bearer sk-live-abc.123_XYZ and header Bearer nvapi-other-key",
        settings,
    )

    assert "Bearer [REDACTED]" in cleaned
    assert "sk-live-abc.123_XYZ" not in cleaned
    assert "nvapi-other-key" not in cleaned


def test_existing_provider_secrets_remain_protected(tmp_path: Path) -> None:
    """OpenRouter, OpenAlex and Semantic Scholar secrets are still redacted."""
    openrouter_key = "sk-or-v1-openrouter-secret-0001"
    openalex_key = "openalex-secret-key-0002"
    s2_key = "s2-secret-key-0003"
    openalex_email = "researcher@example.org"
    settings = _make_settings(
        tmp_path,
        nvidia_api_key="nvapi-nvidia-secret-0004",
        openrouter_api_key=openrouter_key,
        openalex_api_key=openalex_key,
        semantic_scholar_api_key=s2_key,
        openalex_email=openalex_email,
    )

    cleaned = sanitize_workflow_error(
        f"all: {openrouter_key} | {openalex_key} | {s2_key} | {openalex_email} | "
        "nvapi-nvidia-secret-0004",
        settings,
    )

    for secret in (openrouter_key, openalex_key, s2_key, openalex_email, "nvapi-nvidia-secret-0004"):
        assert secret not in cleaned
    assert cleaned.count("[REDACTED]") == 5


def test_missing_or_blank_nvidia_key_is_safe(tmp_path: Path) -> None:
    """No NVIDIA key, or a blank one, never raises and never injects redaction."""
    for key in (None, "", "   "):
        settings = _make_settings(tmp_path, nvidia_api_key=key)
        cleaned = sanitize_workflow_error("Provider failed with HTTP 502.", settings)
        assert cleaned == "Provider failed with HTTP 502."
        assert "[REDACTED]" not in cleaned
        assert "None" not in cleaned

    # Empty input still returns the existing fallback message.
    assert sanitize_workflow_error(None, _make_settings(tmp_path)) == "Unexpected workflow error"
    assert sanitize_workflow_error("", _make_settings(tmp_path)) == "Unexpected workflow error"


def test_file_paths_are_still_sanitized(tmp_path: Path) -> None:
    """Data-directory and absolute host paths keep their existing placeholders."""
    settings = _make_settings(tmp_path, nvidia_api_key="nvapi-path-test-key-0005")
    cleaned = sanitize_workflow_error(
        f"Failed at {tmp_path / 'data' / 'db' / 'x.sqlite'} and C:\\Users\\tester\\secret.txt",
        settings,
    )

    assert "<data>" in cleaned
    assert "<path>" in cleaned
    assert "secret.txt" not in cleaned


def test_nvidia_key_absent_from_diagnostics_like_payload(tmp_path: Path) -> None:
    """A serialized diagnostics-style string is fully scrubbed of the NVIDIA key."""
    key = "nvapi-diagnostics-secret-0006"
    settings = _make_settings(tmp_path, nvidia_api_key=key)
    payload = (
        '{"error_detail": "HTTP 401 with Bearer %s", '
        '"attempts": [{"error_detail": "%s"}], "model": "nvidia/nemotron-3.5"}'
    ) % (key, key)

    cleaned = sanitize_workflow_error(payload, settings)

    assert key not in cleaned
    assert cleaned.count("[REDACTED]") == 2
    assert "nvidia/nemotron-3.5" in cleaned
