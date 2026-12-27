from dataclasses import fields
from math import isfinite


def check(obj, *, positive=(), nonnegative=(), probability=()):
    for field in fields(obj):
        name = field.name
        value = getattr(obj, name)
        if field.type is float:
            ok = type(value) in (int, float) and isfinite(value)
        else:
            ok = type(value) is field.type
        if not ok:
            raise ValueError(f"Invalid {name}: {value!r}")
        if (
            (name in positive and value <= 0)
            or (name in nonnegative and value < 0)
            or (name in probability and not 0 <= value <= 1)
        ):
            raise ValueError(f"{name} out of range: {value}")
