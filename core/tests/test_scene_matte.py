import numpy as np
import pytest

from selection.media import detect_range_scenes
from tests.test_scene_motion import FPS, write_frames
from video.scene_detect import detect_scene_index

from video.scene_features import SceneBoundaryDetector


def _frame(picture, margin):
    image = picture.copy()
    image[:margin] = 0
    image[-margin:] = 0
    return image


def _cuts(frames):
    detector = SceneBoundaryDetector()
    cuts = []
    for index, frame in enumerate(frames):
        cuts.extend(detector.push(index / 30, frame))
    cuts.extend(detector.finish())
    return cuts


def _opening():
    # The same illustration reveals a wide strip of bright texture.
    tiles = np.random.default_rng(93).integers(96, 255, (16, 16, 3), dtype=np.uint8)
    picture = tiles.repeat(16, axis=0).repeat(16, axis=1)
    narrow = _frame(picture, 76)
    wide = _frame(picture, 20)
    return narrow, wide


def test_opening_letterbox_needs_two_wider_observations():
    narrow, wide = _opening()
    assert _cuts([narrow, narrow, wide, wide, wide]) == []
    assert _cuts([narrow, narrow, wide, wide]) == [2 / 30]


def test_opening_letterbox_retains_short_replacements_inside_newly_visible_strip():
    narrow, wide = _opening()
    patched = wide.copy()
    patched[20:74, 2:254] = (255, 15, 15)
    for count in (1, 2):
        cuts = _cuts([narrow, narrow] + [patched] * count + [wide, wide, wide])
        assert cuts == [2 / 30, (2 + count) / 30]


def test_opening_letterbox_retains_edit_to_a_different_picture():
    narrow, wide = _opening()
    next_picture = wide[:, ::-1].copy()
    assert _cuts([narrow, narrow, next_picture, next_picture, next_picture]) == [2 / 30]



@pytest.mark.parametrize('insert_length', [1, 2])
def test_opening_letterbox_retains_short_insert_at_aperture_edge(tmp_path, insert_length):
    narrow, wide = _opening()
    patched = wide.copy()
    patched[20:22] = (250, 10, 30)
    frames = [narrow] * 4 + [patched] * insert_length + [wide] * 5
    path = write_frames(tmp_path / 'matte-edge.mp4', frames)
    whole = detect_scene_index(path)
    selected = detect_range_scenes(path, 0, len(frames) / FPS, transition_events=[])
    assert [round(shot['start'] * FPS) for shot in whole[1:]] == [4]
    assert [round(shot.start * FPS) for shot in selected[1:]] == [4]
