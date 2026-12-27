"""Readable, lossless JSON reports."""

from pathlib import Path

from audiolab.types.evaluation import BenchmarkReport
from audiolab.utils.files import write_json


def write_report(path: Path, report: BenchmarkReport) -> None:
    write_json(path, report, indent=2)
