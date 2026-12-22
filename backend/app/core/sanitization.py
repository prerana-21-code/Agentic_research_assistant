"""Shared error/text sanitization stripping secrets and host filesystem paths."""

import re
from urllib.parse import quote, quote_plus

from app.core.config import PROJECT_ROOT, Settings

_ABS_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s'\"]+")
_ABS_UNIX_PATH_RE = re.compile(r"/(?:home|Users|var|tmp|etc|opt|srv)/[^\s'\"]+")
_BEARER_TOKEN_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)


def sanitize_workflow_error(message: str | None, settings: Settings) -> str:
    """Strip configured secrets, bearer tokens, and host filesystem paths from messages."""
    if not message:
        return "Unexpected workflow error"
    cleaned = _BEARER_TOKEN_RE.sub(r"\1[REDACTED]", str(message))
    for prefix in (
        str(settings.data_dir.resolve()),
        str(settings.data_dir),
        str(PROJECT_ROOT.resolve()),
        str(PROJECT_ROOT),
    ):
        if prefix:
            cleaned = cleaned.replace(prefix, "<data>")

    cleaned = _ABS_WIN_PATH_RE.sub("<path>", cleaned)
    cleaned = _ABS_UNIX_PATH_RE.sub("<path>", cleaned)

    openrouter_key = (
        settings.openrouter_api_key.get_secret_value()
        if settings.openrouter_api_key is not None
        else None
    )
    nvidia_key = (
        settings.nvidia_api_key.get_secret_value()
        if settings.nvidia_api_key is not None
        else None
    )
    for secret in (
        settings.openalex_api_key,
        settings.semantic_scholar_api_key,
        settings.openalex_email,
        openrouter_key,
        nvidia_key,
    ):
        if secret:
            for variant in {secret, quote(secret, safe=""), quote_plus(secret)}:
                if variant:
                    cleaned = cleaned.replace(variant, "[REDACTED]")
    return cleaned
