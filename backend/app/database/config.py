"""SQLite engine factory and connection-level pragma configuration."""

from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import Connection


def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record) -> None:
    """Ensure SQLite enforces foreign key constraints and ON DELETE cascades."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def create_sqlite_engine(database_url: str, echo: bool = False) -> Engine:
    """Create a SQLAlchemy Engine for SQLite with foreign key enforcement.

    Args:
        database_url: SQLAlchemy connection string (e.g., sqlite:///.../research_assistant.db).
        echo: Whether to log generated SQL statements.
    """
    if database_url.startswith("sqlite:///"):
        db_file = Path(database_url.removeprefix("sqlite:///"))
        if str(db_file) != ":memory:":
            db_file.parent.mkdir(parents=True, exist_ok=True)

    engine = create_engine(
        database_url,
        echo=echo,
        connect_args={"check_same_thread": False},
        future=True,
    )
    event.listen(engine, "connect", _enable_sqlite_foreign_keys)
    return engine


def verify_foreign_keys_enabled(connection: Connection) -> bool:
    """Return True if SQLite foreign_keys pragma is enabled on the connection."""
    result = connection.exec_driver_sql("PRAGMA foreign_keys").scalar()
    return bool(result == 1)
