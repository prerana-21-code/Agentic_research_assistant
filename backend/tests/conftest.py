"""Shared pytest fixtures providing isolated SQLite databases for Module 2 tests."""

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.database.session import get_db, init_db
from app.main import create_app


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    """Create Settings pointing data_dir to a temporary directory per test."""
    return Settings(data_dir=tmp_path / "data")


@pytest.fixture()
def db_session(test_settings: Settings) -> Generator[Session, None, None]:
    """Provide an isolated SQLAlchemy session backed by a fresh tmp SQLite file."""
    init_db(database_url=test_settings.database_url)
    yield from get_db()


@pytest.fixture()
def client(test_settings: Settings) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient wired to an isolated temporary SQLite database."""
    app = create_app(settings_override=test_settings)
    app.dependency_overrides[get_settings] = lambda: test_settings

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
