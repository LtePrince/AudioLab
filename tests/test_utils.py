import logging
from hashlib import sha256
from pathlib import Path

import pytest

from audiolab.utils.constants import ACTION_KINDS, NOTE_KINDS, PGR_TYPES
from audiolab.utils.files import (
    atomic_file,
    digest,
    encode,
    file_hash,
    local_file,
    publish,
    write_json,
)


def test_training_label_order_and_pgr_type_numbers():
    # Existing weights use flick before hold. PGR numbers hold before flick.
    assert NOTE_KINDS == ("tap", "drag", "flick", "hold")
    assert ACTION_KINDS == ("tap", "drag", "flick", "hold_begin", "hold_end")
    assert [PGR_TYPES[kind] for kind in NOTE_KINDS] == [1, 2, 4, 3]


def test_compact_json_matches_content_digest(tmp_path):
    path = tmp_path / "chart.json"
    data = {"title": "星", "bpm": 120}
    expected = '{"bpm":120,"title":"星"}'.encode()

    write_json(path, data)

    assert encode(data) == path.read_bytes() == expected
    assert digest(data) == file_hash(path) == sha256(expected).hexdigest()


def test_readable_json_preserves_order_and_existing_file(tmp_path):
    path = tmp_path / "manifest.json"
    data = {"title": "星", "bpm": 120}
    expected = '{\n  "title": "星",\n  "bpm": 120\n}\n'.encode()

    write_json(path, data, indent=2, exclusive=True)
    assert path.read_bytes() == expected

    with pytest.raises(FileExistsError):
        write_json(path, {}, exclusive=True)
    assert path.read_bytes() == expected


def test_failed_atomic_write_keeps_original_and_removes_temporary_file(tmp_path):
    path = tmp_path / "result.json"
    path.write_bytes(b"{}")

    with pytest.raises(RuntimeError, match="interrupted"):
        with atomic_file(path) as stream:
            stream.write(b'{"partial":')
            raise RuntimeError("interrupted")

    assert path.read_bytes() == b"{}"
    assert list(tmp_path.iterdir()) == [path]


def test_publish_exposes_complete_directory_only_after_success(tmp_path):
    output = tmp_path / "datasets" / "four"

    with publish(output) as root:
        assert root.parent == output.parent
        write_json(root / "charts" / "first.json", {})
        write_json(root / "manifest.json", {"tracks": []})
        assert not output.exists()

    assert (output / "charts" / "first.json").read_bytes() == b"{}"
    assert (output / "manifest.json").read_bytes() == b'{"tracks":[]}'
    assert list(output.parent.iterdir()) == [output]


def test_failed_publication_cleans_up_staged_files(tmp_path):
    with pytest.raises(ValueError, match="invalid chart"):
        with publish(tmp_path / "four") as root:
            write_json(root / "charts" / "first.json", {})
            raise ValueError("invalid chart")

    assert not list(tmp_path.iterdir())


def test_replace_restores_the_previous_directory_if_install_fails(tmp_path, monkeypatch):
    folder = tmp_path / "dataset"
    folder.mkdir()
    (folder / "manifest.json").write_bytes(b"previous")
    rename = Path.rename

    def fail_install(source, target):
        if source == staging:
            raise OSError("install failed")
        return rename(source, target)

    with pytest.raises(OSError, match="install failed"):
        with publish(folder, replace=True) as staging:
            write_json(staging / "manifest.json", {})
            monkeypatch.setattr(Path, "rename", fail_install)

    assert (folder / "manifest.json").read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [folder]


def test_publish_protects_existing_and_late_destinations(tmp_path):
    directory = tmp_path / "existing"
    directory.mkdir()
    file = tmp_path / "file"
    file.write_bytes(b"original")
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "missing")

    for path in (directory, file, link):
        with pytest.raises(FileExistsError), publish(path):
            pytest.fail("already occupied")

    late = tmp_path / "late"
    with pytest.raises(FileExistsError), publish(late) as root:
        write_json(root / "manifest.json", {})
        late.mkdir()

    assert not list(late.iterdir())
    assert file.read_bytes() == b"original"
    assert link.is_symlink()
    assert set(tmp_path.iterdir()) == {directory, file, link, late}


def test_publish_rejects_nested_output_for_manifests_and_source_directories(tmp_path):
    library = tmp_path / "songs"
    manifest = library / "manifest.json"
    write_json(manifest, {})
    alias = tmp_path / "alias"
    alias.symlink_to(library, target_is_directory=True)

    for source in (library, manifest):
        with pytest.raises(ValueError, match="source directory"):
            with publish(alias / "generated" / "four", sources=[source]):
                pytest.fail("output inside source")

    assert list(library.iterdir()) == [manifest]


@pytest.mark.parametrize("collection", ["rawchart", "rawchart/phigros", "rawchart/outsources"])
def test_publish_protects_raw_collections_without_explicit_sources(tmp_path, collection):
    output = tmp_path / "datasets" / collection / "generated"

    with pytest.raises(ValueError, match="raw collection"), publish(output):
        pytest.fail("output inside a raw collection")

    assert not output.parent.exists()


def test_publish_protects_raw_collections_on_linked_storage(tmp_path):
    storage = tmp_path / "volume"
    storage.mkdir()
    library = tmp_path / "datasets" / "rawchart" / "phigros"
    library.parent.mkdir(parents=True)
    library.symlink_to(storage, target_is_directory=True)

    with pytest.raises(ValueError, match="raw collection"), publish(library / "generated"):
        pytest.fail("output inside linked raw collection")

    assert not list(storage.iterdir())


def test_publish_protects_raw_collections_accessed_through_alias(tmp_path):
    library = tmp_path / "datasets" / "rawchart" / "phigros"
    library.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(library, target_is_directory=True)

    with pytest.raises(ValueError, match="raw collection"), publish(alias / "generated"):
        pytest.fail("output through alias inside raw collection")

    assert not list(library.iterdir())


def test_local_file_requires_nonempty_file_inside_folder(tmp_path):
    folder = tmp_path / "song"
    folder.mkdir()
    chart = folder / "chart.json"
    chart.write_bytes(b"{}")
    (folder / "empty.json").touch()
    outside = tmp_path / "other.json"
    outside.write_bytes(b"{}")
    (folder / "link.json").symlink_to(outside)

    assert local_file(folder, "chart.json") == chart.resolve()
    for name in (str(chart), "../other.json", "link.json", "empty.json", "."):
        with pytest.raises(ValueError):
            local_file(folder, name)


def test_get_logger_preserves_name_and_root_configuration():
    root = logging.getLogger()
    handlers = list(root.handlers)
    level = root.level

    from audiolab.utils.log import get_logger

    logger = get_logger("audiolab.test")

    assert logger.name == "audiolab.test"
    assert get_logger("test") is logger
    assert root.handlers == handlers
    assert root.level == level
