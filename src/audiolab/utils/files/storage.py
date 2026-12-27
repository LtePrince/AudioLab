"""Validate local paths, stream checksums and commit files atomically."""

import hashlib
import os
import shutil
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from audiolab.utils.constants import DISK_RESERVE_GIB, RAW_CHARTS


def local_file(folder: Path, name: str) -> Path:
    """Resolve a nonempty file inside a track directory."""
    relative = Path(name)

    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"file must be inside {folder}: {name}")

    path = (folder / relative).resolve(strict=True)

    if not path.is_relative_to(folder.resolve()) or not path.is_file():
        raise ValueError(f"invalid file in {folder}: {name}")

    if path.stat().st_size == 0:
        raise ValueError(f"empty file: {path}")

    return path


def file_hash(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ensure_space(path: Path, extra: int = 0):
    directory = Path(path).resolve()
    while not directory.exists() and directory != directory.parent:
        directory = directory.parent
    free = shutil.disk_usage(directory).free
    if free < max(0, extra) + DISK_RESERVE_GIB * 1024**3:
        raise OSError(
            f"Insufficient disk space at {directory} ({free} bytes free, "
            f"preserving {DISK_RESERVE_GIB} GiB)"
        )


@contextmanager
def atomic_file(path: Path, *, exclusive: bool = False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".partial-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            if exclusive:
                os.link(temporary, path)
            else:
                os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def publication_target(output: Path, sources: Iterable[Path]) -> Path:
    """Keep generated datasets outside raw collections and all input directories."""
    output = Path(output)
    if output.is_symlink():
        raise FileExistsError(output)

    target = output.resolve()

    # A raw collection can itself be a link to a separate storage volume.
    for path in {output.absolute(), target}:
        for directory in (path, *path.parents):
            if directory.parent.name == "datasets" and directory.name == RAW_CHARTS:
                raise ValueError(f"cannot publish inside a raw collection: {directory}")

    for source in sources:
        path = Path(source).resolve(strict=True)
        root = path if path.is_dir() else path.parent

        if target.is_relative_to(root) or root.is_relative_to(target):
            raise ValueError(f"output must be outside the source directory: {root}")

    return target


def _replace_directory(staging: Path, output: Path) -> None:
    """Keep the previous directory available for rollback until the new one is in place."""
    previous = staging.with_name(staging.name + "-previous")
    output.rename(previous)
    try:
        staging.rename(output)
    except BaseException:
        previous.rename(output)
        raise

    shutil.rmtree(previous)


@contextmanager
def publish(
    output: Path,
    *,
    sources: Iterable[Path] = (),
    replace: bool = False,
) -> Iterator[Path]:
    """Stage all writes next to the destination and commit only a complete dataset."""
    output = publication_target(output, sources)
    previous = None
    if output.exists():
        if not replace or not output.is_dir():
            raise FileExistsError(output)
        previous = output.stat()

    ensure_space(output.parent)
    output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=output.parent, prefix=".partial-") as temporary:
        staging = Path(temporary)
        yield staging

        # Another build may have finished while this one was writing its files.
        if previous is not None:
            if output.is_symlink() or not os.path.samestat(previous, output.stat()):
                raise FileExistsError(f"directory changed during build: {output}")
            _replace_directory(staging, output)
            return

        if output.exists() or output.is_symlink():
            raise FileExistsError(output)

        staging.rename(output)
