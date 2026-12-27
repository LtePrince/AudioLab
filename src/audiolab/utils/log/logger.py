"""Application logging confined to the audiolab namespace."""

import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum
from threading import Lock
from typing import TextIO

_NAMESPACE = "audiolab"
_LOCK = Lock()


class LogLevel(StrEnum):
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


def get_logger(name: str = _NAMESPACE) -> logging.Logger:
    """Return a standard logger without configuring the application or its host."""
    if name == _NAMESPACE or name.startswith(f"{_NAMESPACE}."):
        return logging.getLogger(name)
    return logging.getLogger(_NAMESPACE).getChild(name)


class _ConsoleHandler(logging.StreamHandler):
    """Identify the handler we own without replacing handlers installed by the host."""

    def __init__(self, stream: TextIO):
        super().__init__(stream)
        self.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d) %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )


def _console(logger: logging.Logger) -> _ConsoleHandler | None:
    return next((h for h in logger.handlers if isinstance(h, _ConsoleHandler)), None)


def configure_logging(level: str = LogLevel.INFO, *, stream: TextIO | None = None) -> None:
    """Set the minimum AudioLab level and direct its console logs to stderr by default."""
    minimum = LogLevel(str(level).lower())
    target = sys.stderr if stream is None else stream
    logger = get_logger()
    with _LOCK:
        handler = _console(logger)
        if handler is not None and handler.stream is not target:
            logger.removeHandler(handler)
            handler.close()
            handler = None
        if handler is None:
            handler = _ConsoleHandler(target)
            logger.addHandler(handler)

        logger.propagate = False
        logger.setLevel(minimum.name)
        handler.setLevel(minimum.name)


@contextmanager
def logging_scope(level: str = LogLevel.INFO, *, stream: TextIO | None = None) -> Iterator[None]:
    """Temporarily configure a command, restoring its caller's logging on exit."""
    logger = get_logger()
    previous_level, propagate = logger.level, logger.propagate
    previous = _console(logger)
    if previous is not None:
        logger.removeHandler(previous)
    try:
        configure_logging(level, stream=stream)
        yield
    finally:
        current = _console(logger)
        if current is not None:
            logger.removeHandler(current)
            current.close()
        logger.setLevel(previous_level)
        logger.propagate = propagate
        if previous is not None:
            logger.addHandler(previous)
