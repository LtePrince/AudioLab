"""Chart labels and Phigros coordinates shared by projection, preview and export."""

# The order defines training label indices and the event vocabulary's theoretical codes.
NOTE_KINDS = ("tap", "drag", "flick", "hold")
ACTION_KINDS = ("tap", "drag", "flick", "hold_begin", "hold_end")

# PGR type numbers follow a different order from the training labels.
PGR_NOTE_KINDS = {1: "tap", 2: "drag", 3: "hold", 4: "flick"}
PGR_TYPES = {kind: number for number, kind in PGR_NOTE_KINDS.items()}
TICKS_PER_BEAT = 32

LANE_POSITIONS = (-3.75, -1.25, 1.25, 3.75)
X_SCALE = 9 / 160
LANE_CENTERS = tuple(0.5 + x * X_SCALE for x in LANE_POSITIONS)


def nearest_lane(x: float) -> int:
    """Resolve exact ties to the leftmost lane, both in projections and previews."""
    return min(range(len(LANE_CENTERS)), key=lambda lane: abs(x - LANE_CENTERS[lane]))
