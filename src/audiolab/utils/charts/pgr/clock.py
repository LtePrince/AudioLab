"""PGR numeric validation and tick-to-second conversion."""

import math


def finite_number(value) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected finite PGR number")
    return float(value)


def seconds_at(tick: float, step: float, offset: float, duration: float) -> float:
    # Canonicalize only floating arithmetic noise, never round events to Mel frames.
    t = round(offset + tick * step, 12)
    return duration if abs(t - duration) <= 1e-12 else t
