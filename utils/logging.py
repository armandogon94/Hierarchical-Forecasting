"""structlog JSON logging, configured exactly ONCE at an entrypoint.

Library modules call ``get_logger(__name__)`` and never configure anything, and
never ``print()``.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog

_CONFIGURED = False


def configure_logging(level: str = "INFO", *, json_output: bool = False) -> None:
    """Configure structlog process-wide. Idempotent; safe to call from any entrypoint."""
    global _CONFIGURED  # noqa: PLW0603 -- process-wide config guard, by design
    if _CONFIGURED:
        return

    logging.basicConfig(format="%(message)s", stream=sys.stdout, level=getattr(logging, level))

    renderer: Any = (
        structlog.processors.JSONRenderer()
        if json_output
        else structlog.dev.ConsoleRenderer(colors=sys.stdout.isatty())
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(getattr(logging, level)),
        cache_logger_on_first_use=True,
    )
    _CONFIGURED = True


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a bound logger. Does NOT configure -- that is the entrypoint's job."""
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name)
    return logger
