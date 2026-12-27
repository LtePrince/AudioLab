"""AudioLab owns its console output, leaving host logging and stdout untouched."""

import json
import logging
from io import StringIO

import pytest

from audiolab.cli.main import main
from audiolab.utils import log
from audiolab.utils.log import LogLevel, configure_logging, get_logger


@pytest.fixture(autouse=True)
def isolated_logging():
    logger = get_logger()
    level, propagate, handlers = logger.level, logger.propagate, list(logger.handlers)
    for handler in handlers:
        logger.removeHandler(handler)
    try:
        yield
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()
        for handler in handlers:
            logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = propagate


@pytest.mark.parametrize(
    ("level", "visible"),
    [
        ("DEBUG", ["DEBUG", "INFO", "WARNING", "ERROR"]),
        (LogLevel.INFO, ["INFO", "WARNING", "ERROR"]),
        ("warning", ["WARNING", "ERROR"]),
        ("error", ["ERROR"]),
    ],
)
def test_minimum_level_and_call_site(level, visible, capsys):
    logger = get_logger("training.engine")
    configure_logging(level)
    logger.debug("batch=%d", 7)
    logger.info("epoch=%d", 2)
    logger.warning("retry")
    logger.error("failed")

    captured = capsys.readouterr()
    assert not captured.out
    lines = captured.err.splitlines()
    assert [line.split()[2] for line in lines] == [f"[{name}]" for name in visible]
    assert all("audiolab.training.engine (test_log.py:" in line for line in lines)


def test_default_filter_shortcuts_and_reconfiguration(capsys):
    configure_logging()
    log.debug("hidden")
    log.info("first")
    configure_logging("debug")
    configure_logging("debug")
    log.debug("batch=%d", 7)
    log.warning("warning")
    log.error("failure")

    lines = capsys.readouterr().err.splitlines()
    assert [line.split()[-1] for line in lines] == ["first", "batch=7", "warning", "failure"]
    assert all("audiolab (test_log.py:" in line for line in lines)


def test_no_host_reconfiguration_or_duplicate_propagation(monkeypatch):
    root = logging.getLogger()
    captured = StringIO()
    monkeypatch.setattr(root, "handlers", [*root.handlers, logging.StreamHandler(captured)])
    before = root.level, list(root.handlers)
    host = logging.StreamHandler(StringIO())
    get_logger().addHandler(host)
    first, second = StringIO(), StringIO()
    configure_logging("debug", stream=first)
    log.info("old")
    configure_logging("error", stream=second)
    with pytest.raises(ValueError):
        configure_logging("critical", stream=first)
    log.warning("hidden")
    try:
        raise ValueError("example")
    except ValueError:
        get_logger("runtime.jobs").exception("job failed")

    assert (root.level, root.handlers) == before
    assert host in get_logger().handlers
    assert not captured.getvalue()
    assert first.getvalue().count("[INFO]") == 1 and "failed" not in first.getvalue()
    assert "hidden" not in second.getvalue()
    assert second.getvalue().count("[ERROR]") == 1
    assert "Traceback" in second.getvalue() and "ValueError: example" in second.getvalue()


def test_cli_debug_preserves_json_and_exit_status(tmp_path, capsys):
    caller = StringIO()
    configure_logging("warning", stream=caller)
    args = ["--home", str(tmp_path), "--log-level", "DEBUG"]
    assert main([*args, "models"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == []
    assert "[DEBUG] audiolab.cli.main" in captured.err

    missing = str(tmp_path / "missing.json")
    compare = ["compare", missing, missing]
    assert main(compare) == 1
    captured = capsys.readouterr()
    assert not captured.out and "[ERROR]" in captured.err and "Traceback" not in captured.err
    assert main([*args, *compare]) == 1
    captured = capsys.readouterr()
    assert captured.err.count("[ERROR]") == 1 and "Traceback" in captured.err

    log.info("hidden")
    log.warning("caller restored")
    assert "hidden" not in caller.getvalue()
    assert caller.getvalue().count("caller restored") == 1
    assert "Running" not in caller.getvalue()


def test_logging_scope_restores_host_after_exception():
    logger = get_logger()
    logger.setLevel(logging.WARNING)
    logger.propagate = True
    before = list(logger.handlers)
    with pytest.raises(RuntimeError), log.logging_scope("debug"):
        assert logger.isEnabledFor(logging.DEBUG)
        raise RuntimeError("interrupted")
    assert logger.level == logging.WARNING and logger.propagate
    assert logger.handlers == before
