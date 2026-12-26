"""Logging configuration and timing utilities."""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager

logger = logging.getLogger(__name__)


def setup_logging(level: int = logging.INFO) -> None:
    """Configure structured logging to stderr with ISO timestamps.

    Call once at application entry point before any pipeline operations.
    Replaces existing root handlers to avoid duplicate output.
    """
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)-8s %(name)s: %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
    )
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)


@contextmanager
def timer(label: str) -> Generator[None, None, None]:
    """Context manager that logs elapsed wall-clock time for a block."""
    start = time.perf_counter()
    try:
        yield
    finally:
        # Log in finally so failed operations are timed too (previously
        # an exception inside the block produced no timing record at all).
        elapsed = time.perf_counter() - start
        logger.info("%s: %.2fs", label, elapsed)
