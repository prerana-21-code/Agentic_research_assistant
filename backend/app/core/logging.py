"""Centralized logging configuration for the backend service."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(log_level: str = "INFO", *, log_dir: Path | None = None) -> None:
    """Configure root logging with consistent console formatting and optional rotating file output.

    Args:
        log_level: Logging threshold name (e.g., 'DEBUG', 'INFO', 'WARNING').
        log_dir: Optional directory where ``backend.log`` rotating log files are persisted.
    """
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)

    handlers: list[logging.Handler] = []
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    handlers.append(console_handler)

    if log_dir is not None:
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                log_dir / "backend.log",
                maxBytes=2_000_000,
                backupCount=3,
                encoding="utf-8",
            )
            file_handler.setFormatter(formatter)
            handlers.append(file_handler)
        except OSError:
            # Keep console logging active even if filesystem log directory is unwritable.
            pass

    logging.basicConfig(
        level=numeric_level,
        handlers=handlers,
        force=True,
    )
    # Prevent third-party HTTP clients from logging raw URLs containing query-param API keys.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger instance."""
    return logging.getLogger(name)
