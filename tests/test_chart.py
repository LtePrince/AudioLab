import pytest

from audiolab.corpus import VocabularySettings, select_vocabulary, theory_code
from audiolab.model.tokenizer import BaseTokenizer, EventTokenizer
from audiolab.types.charts import (
    Action,
    Chart,
    Event,
    FourKeyChart,
    Note,
    PhigrosChart,
    advance_holds,
    from_notes,
    onset_times,
    to_notes,
)
from audiolab.types.datasets import EventVocabulary
from audiolab.utils.charts import (
    chart_from_dict,
    chart_to_dict,
    decode_pgr_v3,
    encode_pgr_v3,
    parse_pgr,
)
from audiolab.utils.datasets import vocabulary_from_dict, vocabulary_to_dict


def test_contacts_releases_repeat_and_retrigger_roundtrip():
    notes = (
        Note(0, 0, "hold", 0.5),
        Note(0, 0, "drag"),
        Note(0.2, 1, "tap"),
        Note(0.2, 1, "tap"),
        Note(0.5, 0, "hold", 1.0),
    )
    c = from_notes(notes, 1.0)
    assert chart_from_dict(chart_to_dict(c)) == c
    assert from_notes(to_notes(c), 1.0) == c
    assert c.events[2].actions == (Action(0, "hold_end"), Action(0, "hold_begin"))
    assert onset_times(c) == (0, 0.2, 0.5)
    for bpm in (120.0, 193.0, 155.125):
        assert decode_pgr_v3(encode_pgr_v3(c, bpm), 1.0) == c
    assert decode_pgr_v3(encode_pgr_v3(Chart(2.0, ())), 2.0) == Chart(2.0, ())


def test_event_chart_requires_its_format():
    data = chart_to_dict(Chart(1.0, ()))
    del data["format"]
    with pytest.raises(ValueError, match="audiolab.4k/1"):
        chart_from_dict(data)


def test_bad_clock_and_illegal_hold():
    with pytest.raises(ValueError):
        Chart(1.0, (Event(0.0, (Action(0, "hold_begin"),)),))
    with pytest.raises(ValueError):
        advance_holds(frozenset(), (Action(2, "hold_end"),))
    with pytest.raises(ValueError):
        from_notes([Note(0.1, 1, "hold", 0.3), Note(0.2, 1, "hold", 0.5)], 1.0)
    with pytest.raises(ValueError):
        Note(0, 0, "hold", 0)
    with pytest.raises(ValueError):
        Action(True, "tap")
    with pytest.raises(ValueError):
        Event(float("nan"), (Action(1, "tap"),))


def test_four_key_chart_preserves_holds_and_repeated_notes():
    notes = (
        Note(0.0, 0, "hold", 0.5),
        Note(0.2, 1, "tap"),
        Note(0.2, 1, "tap"),
        Note(0.5, 0, "hold", 1.0),
    )
    chart = FourKeyChart(1.0, notes)
    assert chart.to_event_chart() == from_notes(notes, 1.0)
    assert decode_pgr_v3(encode_pgr_v3(chart), 1.0) == chart.to_event_chart()

    with pytest.raises(ValueError, match="overlapping"):
        FourKeyChart(1.0, (notes[0], Note(0.3, 0, "hold", 0.7)))
    with pytest.raises(ValueError, match="past the end"):
        FourKeyChart(0.4, (notes[0],))


def test_tokenizer_independent_time_mapping():
    tap = Action(0, "tap")
    pair = Event(1.0, (tap, tap))
    vocab = EventVocabulary(((tap,), pair.actions))
    tokenizer = EventTokenizer(vocab)
    assert isinstance(tokenizer, BaseTokenizer)
    assert tokenizer.encode([pair, Event(2.0, pair.actions), Event(3.0, (Action(0, "drag"),))]) == (
        1,
        1,
        tokenizer.unknown,
    )
    assert tokenizer.decode([1, 0]) == (pair.actions, (tap,))
    assert vocabulary_from_dict(vocabulary_to_dict(vocab)) == vocab
    assert EventVocabulary(tuple(reversed(vocab.entries))).fingerprint != vocab.fingerprint
    assert len(tokenizer) == len(vocab) == 2
    assert (tokenizer.eos, tokenizer.bos, tokenizer.unknown) == (2, 3, 4)
    assert tokenizer.encode(()) == ()
    for invalid in (-1, tokenizer.eos, tokenizer.bos, tokenizer.unknown):
        with pytest.raises(ValueError):
            tokenizer.decode([invalid])


def test_vocabulary_reserves_eos_outside_the_chart_actions():
    vocab = EventVocabulary(((Action(0, "tap"),),))
    data = vocabulary_to_dict(vocab)
    assert data["format"] == "audiolab.vocabulary/2"
    assert data["special"] == {"eos": 1, "bos": 2, "unknown": 3}
    assert len(data["entries"]) == 1
    assert vocabulary_from_dict(data) == vocab
    for invalid in (
        {"eos": 2, "bos": 1, "unknown": 3},
        {"bos": 2, "unknown": 3},
        {"eos": True, "bos": 2, "unknown": 3},
    ):
        with pytest.raises(ValueError, match="special IDs"):
            vocabulary_from_dict(dict(data, special=invalid))
    with pytest.raises(ValueError, match="vocabulary format"):
        vocabulary_from_dict(dict(data, format="audiolab.vocabulary/1"))


def test_word_ranks_have_distinct_theory_codes():
    a, b = Action(0, "tap"), Action(1, "drag")
    double = Event(0.2, (a, a))
    simple = Event(0.5, (b,))
    c = Chart(1.0, (double, simple))
    v = select_vocabulary(
        [("song1", "a", c), ("song1", "a", c), ("song2", "b", Chart(1.0, (simple,)))],
        VocabularySettings(),
    )
    assert v.entries == (simple.actions, double.actions)
    assert v.counts == (3, 2) and v.song_counts == (2, 1)
    assert v.theory_codes == (2 * 6, 6**4)
    assert theory_code((a, a, b)) != theory_code((a, a))
    with pytest.raises(ValueError):
        theory_code((a, a, b, a))
    with pytest.raises(ValueError):
        select_vocabulary([("s", "a", c)], VocabularySettings(style="b"))


def test_judge_lines_motion_and_rotation_clocks():
    chart = {
        "formatVersion": 3,
        "offset": 0.1,
        "judgeLineList": [
            {
                "bpm": 120,
                "notesAbove": [{"time": 32, "type": 1, "positionX": 2}],
                "judgeLineMoveEvents": [{"startTime": 0, "endTime": 64, "start": 0.1, "end": 0.5}],
                "judgeLineRotateEvents": [{"startTime": 0, "endTime": 64, "start": 0, "end": 180}],
            },
            {"bpm": 60, "notesBelow": [{"time": 16, "type": 3, "holdTime": 16, "positionX": -1}]},
        ],
    }
    parsed = parse_pgr(chart, 2.0)
    assert isinstance(parsed, PhigrosChart)
    assert parsed.format_version == 3
    assert parsed.offset == 0.1
    assert parsed.line_bpms == (120, 60)

    a, b = parsed.notes
    assert a.hit_x == pytest.approx(0.3)
    assert a.time == b.time == 0.6 and b.end == 1.1
    assert b.hit_x == pytest.approx(0.5 - 9 / 160)
    chart["formatVersion"] = 1
    chart["judgeLineList"][0]["judgeLineMoveEvents"][0].update(start=440260, end=440260)
    assert parse_pgr(chart, 2.0).notes[0].hit_x == pytest.approx(0.5)
