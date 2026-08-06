"""
autotab.utils.logging_setup
============================
Centralised logging configuration for the entire AutoTab project.

Architecture
------------
All modules call ``get_logger(__name__)`` to obtain a child logger.
This module configures the ``autotab`` root logger **once** — every
child logger inherits its handlers and level automatically.

Handler stack
-------------
1. ``RichHandler`` — colourised, human-readable console output.
2. ``FileHandler`` (optional) — plain-text log file for archiving.

The split between Rich (console) and plain-text (file) is intentional:
ANSI colour codes in log files break ``grep`` and log-aggregation tools.

Design choices
--------------
- We do NOT call ``logging.basicConfig()`` — it is a process-global
  one-shot call that cannot be safely undone.
- The function is **idempotent**: calling ``configure_logging()`` twice
  is a no-op.  This is safe in test suites that import multiple modules.
- Log level defaults to ``INFO`` and can be overridden via the
  ``AUTOTAB_LOG_LEVEL`` environment variable (see ``constants.py``).

Usage
-----
>>> # At the program entry-point (scripts/, pipelines):
>>> from autotab.utils.logging_setup import configure_logging
>>> configure_logging(log_file=Path("artifacts/logs/run.log"))

>>> # In every other module:
>>> from autotab.utils.logging_setup import get_logger
>>> log = get_logger(__name__)
>>> log.info("Module ready.")
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from rich.logging import RichHandler

from autotab.constants import ENV_LOG_LEVEL

# ── Module-level sentinel — configure_logging() is idempotent ─────────
_configured: bool = False

# ── Formatting ────────────────────────────────────────────────────────
_FILE_FORMAT: str = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"


def configure_logging(
    log_file: Optional[Path] = None,
    level: Optional[int] = None,
) -> None:
    """Configure the root ``autotab`` logger.

    Parameters
    ----------
    log_file:
        Optional path for a plain-text file handler.
        The directory is created automatically if absent.
    level:
        Logging level integer (e.g. ``logging.DEBUG``).
        Falls back to the ``AUTOTAB_LOG_LEVEL`` env variable, then ``INFO``.

    Notes
    -----
    This function is **idempotent**: subsequent calls are silent no-ops.
    """
    global _configured
    if _configured:
        return

    resolved_level = level or _level_from_env()

    # ── Root logger for the autotab namespace ──────────────────────────
    root = logging.getLogger("autotab")
    root.setLevel(resolved_level)

    # ── Console handler (Rich — pretty, colourised) ────────────────────
    console = RichHandler(
        rich_tracebacks=True,
        show_path=False,
        markup=True,
        log_time_format="[%H:%M:%S]",
    )
    console.setLevel(resolved_level)
    root.addHandler(console)

    # ── Optional file handler (plain text) ────────────────────────────
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(resolved_level)
        fh.setFormatter(logging.Formatter(fmt=_FILE_FORMAT, datefmt=_DATE_FORMAT))
        root.addHandler(fh)
        root.info("File logging enabled → %s", log_file)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a logger scoped to *name* (typically ``__name__``).

    The returned logger inherits all handlers from the ``autotab`` root
    logger configured by ``configure_logging()``.

    Parameters
    ----------
    name:
        Logger name — always pass ``__name__`` from the calling module.

    Returns
    -------
    logging.Logger

    Example
    -------
    >>> log = get_logger(__name__)
    >>> log.info("Starting extraction…")
    """
    return logging.getLogger(name)


def reset_logging() -> None:
    """Reset the logging configuration (useful in tests only).

    Warning
    -------
    This removes all handlers from the ``autotab`` root logger and clears
    the idempotency sentinel.  Do not call in production code.
    """
    global _configured
    root = logging.getLogger("autotab")
    for handler in root.handlers[:]:
        root.removeHandler(handler)
    _configured = False


# ── Internal helpers ───────────────────────────────────────────────────

def _level_from_env() -> int:
    """Read log level from the ``AUTOTAB_LOG_LEVEL`` environment variable."""
    raw = os.environ.get(ENV_LOG_LEVEL, "INFO").upper()
    level = getattr(logging, raw, None)
    return level if isinstance(level, int) else logging.INFO
