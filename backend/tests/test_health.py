"""Tests for Module 1: health endpoint, response structure, and configuration defaults."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.main import create_app


def test_health_endpoint_returns_ok() -> None:
    """GET /health should return HTTP 200 and expected status fields."""
    app = create_app()
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"


def test_health_response_structure() -> None:
    """GET /health payload must contain exact expected keys and non-empty string values."""
    app = create_app()
    with TestClient(app) as client:
        response = client.get("/health")

    payload = response.json()
    assert set(payload.keys()) == {"status", "app_name", "version", "environment"}
    assert isinstance(payload["app_name"], str) and payload["app_name"]
    assert payload["version"] == "0.1.0"
    assert payload["environment"] == "development"


def test_settings_defaults() -> None:
    """Settings should provide safe, beginner-friendly defaults without external API keys."""
    settings = Settings()

    assert settings.app_name == "Hybrid ML-NLP and Agentic RAG Research Assistant"
    assert settings.app_version == "0.1.0"
    assert settings.environment == "development"
    assert settings.debug is True
    assert settings.log_level == "INFO"
    assert "http://localhost:5173" in settings.cors_origins
    assert isinstance(settings.data_dir, Path)
    assert settings.data_dir.name == "data"


def test_settings_env_override(monkeypatch) -> None:
    """Environment variables should override default configuration cleanly."""
    get_settings.cache_clear()
    monkeypatch.setenv("ENVIRONMENT", "testing")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    try:
        settings = get_settings()
        assert settings.environment == "testing"
        assert settings.log_level == "DEBUG"
    finally:
        get_settings.cache_clear()
