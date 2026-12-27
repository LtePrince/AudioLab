"""Event chart format for predictions, evaluation and comparison."""

from dataclasses import asdict

from audiolab.types.charts import Action, Chart, Event

EVENT_FORMAT = "audiolab.4k/1"


def chart_to_dict(chart: Chart) -> dict:
    return {
        "format": EVENT_FORMAT,
        "duration": chart.duration,
        "events": [
            {"time": e.time, "actions": [asdict(a) for a in e.actions]} for e in chart.events
        ],
    }


def chart_from_dict(data: dict) -> Chart:
    try:
        if data.get("format") != EVENT_FORMAT:
            raise ValueError(f"expected a {EVENT_FORMAT} event chart")
        return Chart(
            data["duration"],
            tuple(
                Event(e["time"], tuple(Action(**a) for a in e["actions"])) for e in data["events"]
            ),
        )
    except (TypeError, KeyError, AttributeError) as exc:
        raise ValueError("malformed standard 4K chart") from exc
