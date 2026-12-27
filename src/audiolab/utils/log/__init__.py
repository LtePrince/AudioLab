"""Configure logging at the entry point, then use get_logger(__name__) in modules."""

from .logger import LogLevel, configure_logging, get_logger, logging_scope

# Direct aliases preserve standard lazy formatting, exc_info and caller location.
_log = get_logger()
debug = _log.debug
info = _log.info
warning = _log.warning
error = _log.error

__all__ = [
    "LogLevel",
    "configure_logging",
    "debug",
    "error",
    "get_logger",
    "info",
    "logging_scope",
    "warning",
]
