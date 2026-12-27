"""Filter chart metadata before assigning recording groups."""

from .config import FilterSettings


def accepts(row: dict, settings: FilterSettings) -> bool:
    if settings.levels and row.get("level") not in settings.levels:
        return False
    return not settings.styles or row["style"] in settings.styles
