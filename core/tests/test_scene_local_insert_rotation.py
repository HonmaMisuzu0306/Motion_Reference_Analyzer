"""Rotating one picture inside an otherwise stable composition is continuous."""

import cv2
import numpy as np
import pytest

from selection.media import detect_range_scenes
from tests.test_scene_motion import FPS, write_frames
from video.scene_detect import detect_scene_index


@pytest.mark.parametrize(('angle', 'replace_corners'), [
    (15, False), (30, False), (45, False), (60, False), (90, False), (180, False),
    (90, True),
])
def test_same_picture_rotation_and_changed_art(tmp_path, angle, replace_corners):
    tiles = np.random.default_rng(0).integers(20, 236, (7, 7, 3), dtype=np.uint8)
    art = cv2.resize(tiles, (64, 64), interpolation=cv2.INTER_NEAREST)
    rotation = cv2.getRotationMatrix2D((31.5, 31.5), angle, 1)
    rotated = cv2.warpAffine(art, rotation, (64, 64), borderMode=cv2.BORDER_REFLECT_101)
    if replace_corners:
        for y in (0, 52):
            for x in (0, 52):
                rotated[y:y + 12, x:x + 12] = (214, 205, 18)
    base = np.full((240, 320, 3), (25, 34, 45), np.uint8)
    box = np.s_[88:152, 128:192]
    base[box] = art
    changed = base.copy()
    changed[box] = rotated
    frames = [base, base, changed, base, base, base]
    path = write_frames(tmp_path / 'rotating-art.mp4', frames)

    expected = [2 / FPS, 3 / FPS] if replace_corners else []
    whole = detect_scene_index(path)
    selection = detect_range_scenes(path, 1 / FPS, (len(frames) - 1) / FPS, transition_events=[])
    assert [shot['start'] for shot in whole[1:]] == expected
    assert [shot.start for shot in selection[1:]] == expected
