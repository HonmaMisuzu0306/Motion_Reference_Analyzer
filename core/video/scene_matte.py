"""Identify opening horizontal mattes that retain the picture underneath."""

import cv2
import numpy as np


def _aperture(image: np.ndarray) -> tuple[int, int] | None:
    # Ignore logos in the outer columns while locating the matte.
    height, width = image.shape[:2]
    middle = image[:, width // 8 : width - width // 16]
    illuminated = np.mean(middle.max(axis=2) > 18, axis=1)
    rows = np.flatnonzero(illuminated > .26)
    if not len(rows):
        return None
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    if not (2 <= top < height // 3 and height * 2 // 3 < bottom <= height - 2):
        return None
    if np.any(illuminated[:top - 1] > .09) or np.any(illuminated[bottom + 1:] > .09):
        return None
    return top, bottom


def same_matte_picture(
    before: np.ndarray, current: np.ndarray, aperture: tuple[int, int] | None = None,
) -> bool:
    distance = cv2.absdiff(before, current).max(axis=2).astype(np.float32)
    if aperture is not None:
        # The matte may open again. Check the entire earlier aperture and any
        # lit content outside it, including detail close to the aperture edge.
        hidden = before.max(axis=2) <= 18
        hidden[slice(*aperture)] = False
        distance[hidden] = 0
    return bool(distance.mean() <= .6 and cv2.boxFilter(distance, -1, (17, 17)).max() <= 9)


def opening_letterbox(before: np.ndarray, current: np.ndarray) -> tuple[int, int] | None:
    first, second = _aperture(before), _aperture(current)
    if first is None or second is None:
        return None
    top_step, bottom_step = first[0] - second[0], second[1] - first[1]
    if min(top_step, bottom_step) < 4 or abs(top_step - bottom_step) > 4:
        return None
    # The original narrow matte has mixed boundary pixels; compare its shared
    # interior here, then verify the entire newly visible band in later frames.
    interior = slice(first[0] + 2, first[1] - 2)
    return second if same_matte_picture(before[interior], current[interior]) else None
