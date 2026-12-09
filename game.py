from math import isfinite
from time import monotonic
from typing import FrozenSet, Optional, Tuple

from coin_app.data import DifferenceBox


GAME_TIME_LIMIT_SECONDS = 90
ClickResult = Tuple[str, Optional[int], FrozenSet[int]]


def map_display_click(
    x: float,
    y: float,
    display_size: Tuple[int, int],
    image_size: Tuple[int, int],
) -> Tuple[int, int]:
    display_width, display_height = display_size
    image_width, image_height = image_size
    if min(display_width, display_height, image_width, image_height) <= 0:
        raise ValueError("Display and image dimensions must be positive.")
    if not isfinite(x) or not isfinite(y):
        raise ValueError("Click coordinates must be finite numbers.")

    image_x = round(x * image_width / display_width)
    image_y = round(y * image_height / display_height)
    return (
        min(image_width - 1, max(0, image_x)),
        min(image_height - 1, max(0, image_y)),
    )


def judge_click(
    boxes: Tuple[DifferenceBox, ...],
    found_indices: FrozenSet[int],
    x: int,
    y: int,
) -> ClickResult:
    box_index = next(
        (
            index
            for index, box in enumerate(boxes)
            if box.x <= x < box.x + box.w and box.y <= y < box.y + box.h
        ),
        None,
    )
    if box_index is None:
        return "wrong", None, found_indices
    if box_index in found_indices:
        return "duplicate", box_index, found_indices

    updated = found_indices | frozenset((box_index,))
    if len(updated) == len(boxes):
        return "complete", box_index, updated
    return "correct", box_index, updated


def seconds_remaining(started_at: float, now: Optional[float] = None) -> int:
    current_time = monotonic() if now is None else now
    if not isfinite(started_at) or not isfinite(current_time):
        raise ValueError("Game timestamps must be finite numbers.")
    elapsed = max(0, int(current_time - started_at))
    return max(0, GAME_TIME_LIMIT_SECONDS - elapsed)
