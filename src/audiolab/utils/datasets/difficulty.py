"""Validate the target rating at the training and generation boundaries."""

# The model receives float32. Reject overflow before a job enters the queue.
_FLOAT32_MAX = float.fromhex("0x1.fffffep+127")


def validate_difficulty(value: float | None, *, required: bool) -> float | None:
    if not required:
        if value is not None:
            raise ValueError("This model does not support a target difficulty")
        return None
    if type(value) not in (int, float) or not 0 <= value <= _FLOAT32_MAX:
        raise ValueError("This model requires a finite, nonnegative float32 difficulty")
    return float(value)
