import json

import pytest

from audiolab.preprocessing import ProjectionSettings, project_one
from audiolab.preprocessing.projection import FourKeyProjector
from audiolab.types.charts import Event, FourKeyChart, Note, SourceChart, SourceNote
from audiolab.utils.charts import parse_four_key_pgr, write_four_key_pgr
from audiolab.utils.datasets import write_manifest
from audiolab.utils.files import file_hash

project = FourKeyProjector().project
project_single = FourKeyProjector(ProjectionSettings(max_actions_per_lane=1)).project


def _source(*notes):
    return SourceChart(
        5.0,
        tuple(
            SourceNote(t, kind, end, x, 0, "notesAbove", index, 0.0)
            for index, (t, kind, end, x) in enumerate(notes)
        ),
    )


@pytest.mark.parametrize("limit", [0, 3, True, 1.0, "2"])
def test_lane_limit_requires_integer_one_or_two(limit):
    with pytest.raises(ValueError, match="max_actions_per_lane"):
        ProjectionSettings(max_actions_per_lane=limit)


@pytest.mark.parametrize("count_releases", [False, 1, "true"])
def test_releases_must_count(count_releases):
    with pytest.raises(ValueError, match="count_releases"):
        ProjectionSettings(count_releases=count_releases)


def test_simultaneous_repeated_same_lane_not_across_lanes():
    c, decisions, conflicts = project(
        _source(
            (0.1, "tap", None, 0.1),
            (0.1, "tap", None, 0.1),
            (0.1, "drag", None, 0.1),
            (0.1, "flick", None, 0.8),
        )
    )
    assert isinstance(c, FourKeyChart)
    assert c.notes == (
        Note(0.1, 0, "tap"),
        Note(0.1, 0, "tap"),
        Note(0.1, 3, "flick"),
    )
    assert len(conflicts) == 1 and conflicts[0]["removed"] == [2]
    assert decisions[2]["reason"] == "action_limit"


def test_single_action_respects_source_order_per_lane():
    chart, decisions, _ = project_single(
        _source(
            (0.1, "drag", None, 0.1),
            (0.1, "tap", None, 0.1),
            (0.1, "tap", None, 0.8),
        )
    )
    assert chart.notes == (Note(0.1, 0, "drag"), Note(0.1, 3, "tap"))
    assert decisions[1]["reason"] == "action_limit"


def test_single_action_reserves_only_accepted_hold_endpoints():
    source = _source(
        (1.0, "tap", None, 0.1),
        (1.0, "hold", 2.0, 0.1),
        (1.5, "tap", None, 0.1),
        (2.0, "hold", 4.0, 0.1),
        (3.0, "hold", 3.5, 0.1),
        (4.0, "tap", None, 0.1),
    )
    chart, decisions, groups = project_single(source)
    assert chart.notes == (
        Note(1.0, 0, "hold", 2.0),
        Note(1.5, 0, "tap"),
        Note(3.0, 0, "hold", 3.5),
        Note(4.0, 0, "tap"),
    )
    assert decisions[3]["reason"] == "action_limit" and decisions[3]["blocked_by"] == 1
    (contact,) = [g for g in groups if g["time"] == 2.0]
    assert contact["rules"] == ["action_limit"]
    assert contact["kept"] == [1] and contact["removed"] == [3]
    assert [g["removed"] for g in groups if g["removed"]] == [[0], [3]]


def test_overlapping_holds_keep_whole_earlier_interval_without_rerouting():
    source = _source(
        (1.5, "hold", 3.0, 0.1),
        (1.0, "hold", 2.0, 0.1),
        (2.0, "hold", 2.5, 0.1),
        (2.0, "tap", None, 0.1),
        (2.0, "tap", None, 0.75),
    )
    c, ds, groups = project(source)
    assert [(n.time, n.end) for n in c.notes if n.kind == "hold"] == [(1.0, 2.0), (2.0, 2.5)]
    assert ds[0]["blocked_by"] == 1 and ds[0]["reason"] == "overlapping_hold"
    assert ds[3]["reason"] == "action_limit" and ds[4]["keep"]
    assert len(groups) == 2


def test_same_instant_duplicate_hold_and_drag_logs_both_rules():
    c, ds, groups = project(
        _source((1.0, "hold", 1.5, 0.2), (1.0, "hold", 2.0, 0.2), (1.0, "drag", None, 0.2))
    )
    assert len(groups) == 1 and groups[0]["rules"] == ["overlapping_hold", "action_limit"]
    assert groups[0]["kept"] == [0, 2] and groups[0]["removed"] == [1]
    assert c.notes == (Note(1.0, 0, "drag"), Note(1.0, 0, "hold", 1.5))
    timeline = c.to_event_chart()
    assert [a.kind for a in timeline.events[0].actions] == ["drag", "hold_begin"]
    assert timeline.events[-1].time == 1.5
    assert [d["lane"] for d in ds] == [0, 0, 0]


def test_invalid_source_range_rejected():
    with pytest.raises(ValueError):
        _source((3.0, "hold", 6.0, 0.5))


def test_filtered_hold_release_is_not_counted_as_a_second_removal():
    source = _source(
        (1.0, "hold", 3.0, 0.1),
        (1.0, "hold", 2.0, 0.1),
        (2.0, "tap", None, 0.1),
        (2.0, "tap", None, 0.1),
    )
    chart, _, groups = project(source)
    assert len(chart.notes) == 3
    assert [g["removed"] for g in groups] == [[1], []]
    assert groups[1]["previously_removed"] == [1]


def test_project_one_pgr_track_without_events(tmp_path, monkeypatch):
    source = {
        "formatVersion": 3,
        "offset": 0.25,
        "judgeLineList": [
            {
                "bpm": 150,
                "notesAbove": [
                    {"type": 3, "time": 40, "holdTime": 40, "positionX": -4},
                    {"type": 1, "time": 40, "positionX": -2},
                ],
            },
            {
                "bpm": 60,
                "notesBelow": [{"type": 4, "time": 16, "positionX": 3.9}],
            },
        ],
    }
    path = tmp_path / "in.json"
    path.write_text(json.dumps(source))

    row = {"id": "track", "chart": path.name, "duration": 2.0, "source_hash": file_hash(path)}
    manifest = tmp_path / "manifest.json"
    write_manifest(manifest, [row])

    def reject_events(*args, **kwargs):
        pytest.fail("single-chart projection constructed model events")

    monkeypatch.setattr(Event, "__post_init__", reject_events)

    chart = project_one(manifest, "track")
    assert chart.bpm == 150
    assert chart.notes == (
        Note(0.75, 0, "hold", 1.25),
        Note(0.75, 1, "tap"),
        Note(0.75, 3, "flick"),
    )

    output = tmp_path / "out.json"
    write_four_key_pgr(output, chart)
    data = json.loads(output.read_bytes())

    assert data["formatVersion"] == 3 and data["offset"] == 0.0
    assert "events" not in data
    (line,) = data["judgeLineList"]
    assert line["bpm"] == 150
    assert [n["positionX"] for n in line["notesAbove"]] == [-3.75, -1.25, 3.75]
    assert line["notesAbove"][0]["holdTime"] == 40
    assert parse_four_key_pgr(data, 2.0) == chart

    with pytest.raises(FileExistsError):
        write_four_key_pgr(output, chart)
    with pytest.raises(ValueError, match="one judge line"):
        parse_four_key_pgr(source, 2.0)
    line["notesAbove"][0]["positionX"] = 0.2
    with pytest.raises(ValueError, match="positionX"):
        parse_four_key_pgr(data, 2.0)

    path.write_text("{}")
    with pytest.raises(ValueError, match="changed chart"):
        project_one(manifest, "track")
