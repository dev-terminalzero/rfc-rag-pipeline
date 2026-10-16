"""Tests for observability utilities."""

import logging
import time

import pytest

from src.observability import setup_logging, timer


def test_timer_logs_elapsed(caplog: pytest.LogCaptureFixture) -> None:
    """Timer emits a log record with the label and elapsed time."""
    with caplog.at_level(logging.INFO, logger="src.observability"), timer("test-block"):
        time.sleep(0.05)
    messages = [r.message for r in caplog.records]
    assert any("test-block" in m for m in messages)


def test_setup_logging_configures_root() -> None:
    """setup_logging replaces root handlers and sets level."""
    setup_logging(logging.DEBUG)
    root = logging.getLogger()
    assert root.level == logging.DEBUG
    assert len(root.handlers) == 1
    setup_logging(logging.INFO)
