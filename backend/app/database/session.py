"""SQLAlchemy Base class, session lifecycle, and database initialization."""

from collections.abc import Generator

from sqlalchemy import Engine, select
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings
from app.core.logging import get_logger
from app.database.config import create_sqlite_engine

logger = get_logger(__name__)


class Base(DeclarativeBase):
    """Shared declarative base for all SQLAlchemy ORM models."""


_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None


def configure_database(database_url: str | None = None, echo: bool = False) -> Engine:
    """Initialize the module-level SQLAlchemy engine and session factory."""
    global _engine, _SessionLocal

    resolved_url = database_url or get_settings().database_url
    _engine = create_sqlite_engine(resolved_url, echo=echo)
    _SessionLocal = sessionmaker(
        bind=_engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    return _engine


def get_engine() -> Engine:
    """Return the configured Engine, initializing with default settings if needed."""
    if _engine is None:
        return configure_database()
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    """Return the configured sessionmaker, initializing if needed."""
    if _SessionLocal is None:
        configure_database()
    assert _SessionLocal is not None
    return _SessionLocal


def backfill_paper_sources(session_factory: sessionmaker[Session]) -> int:
    """Idempotently backfill PaperSource records from existing Paper rows.

    Preserves all existing Paper records and safely handles repeated executions.
    """
    from app.database.models import Paper, PaperSource

    created_count = 0
    with session_factory() as db:
        try:
            papers = list(
                db.scalars(
                    select(Paper).where(Paper.source_paper_id.is_not(None))
                ).all()
            )
            if not papers:
                return 0

            existing_pairs = set(
                db.execute(
                    select(PaperSource.source, PaperSource.source_paper_id)
                ).all()
            )

            for paper in papers:
                if not paper.source_paper_id:
                    continue
                pair = (paper.source.strip().lower(), paper.source_paper_id.strip())
                if pair in existing_pairs:
                    continue
                db.add(
                    PaperSource(
                        paper_id=paper.id,
                        source=pair[0],
                        source_paper_id=pair[1],
                        source_url=paper.url,
                        source_pdf_url=paper.pdf_url,
                        citation_count=paper.citation_count,
                    )
                )
                existing_pairs.add(pair)
                created_count += 1

            if created_count > 0:
                db.commit()
                logger.info("Backfilled %d PaperSource records from existing papers", created_count)
            return created_count
        except Exception:
            db.rollback()
            raise


def init_db(database_url: str | None = None, echo: bool = False) -> Engine:
    """Create all database tables defined on Base.metadata and run idempotent backfills."""
    # Import models here so Base.metadata registers every table before create_all().
    from app.database import models  # noqa: F401

    engine = configure_database(database_url=database_url, echo=echo)
    Base.metadata.create_all(bind=engine)
    backfill_paper_sources(get_session_factory())
    logger.info("Initialized SQLite database at %s", engine.url)
    return engine


def get_db() -> Generator[Session, None, None]:
    """Yield a short-lived SQLAlchemy Session with automatic rollback on errors."""
    session_factory = get_session_factory()
    db = session_factory()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
