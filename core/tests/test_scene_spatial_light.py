import cv2
import numpy as np
import pytest

from selection.media import detect_range_scenes
from tests.test_scene_motion import FPS, texture, write_frames
from video.scene_detect import detect_scene_index


@pytest.mark.parametrize('insert_length', [0, 1, 2])
def test_spatial_light_keeps_same_artwork_and_preserves_short_inserts(tmp_path, insert_length):
    original = (texture(41).astype(np.float32) * .6).astype(np.uint8)
    y, x = np.mgrid[:original.shape[0], :original.shape[1]]
    strength = np.exp(-((x - 145) / 95) ** 2 - ((y - 63) / 80) ** 2)
    field = np.float32(strength[..., None] * [.70, .78, .97])

    def lit(image):
        return (image + (255 - image.astype(np.float32)) * field).astype(np.uint8)

    insert = original.copy()
    cv2.rectangle(insert, (77, 45), (111, 84), (20, 20, 20), -1)
    cv2.line(insert, (78, 45), (110, 83), (144, 120, 90), 3)
    if insert_length:
        frames = [original] * 10 + [lit(insert)] * insert_length + [original] * 10
        expected = [10, 10 + insert_length]
    else:
        frames = [original] * 10 + [lit(original)] * 3
        expected = []
    path = write_frames(tmp_path / 'spatial-light.mp4', frames)
    whole = detect_scene_index(path)
    selected = detect_range_scenes(path, 0, len(frames) / FPS, transition_events=[])
    assert [round(shot['start'] * FPS) for shot in whole[1:]] == expected
    assert [round(shot.start * FPS) for shot in selected[1:]] == expected


@pytest.mark.parametrize('insert_length', [1, 2])
def test_spatial_light_keeps_insert_at_edge_of_letterbox(tmp_path, insert_length):
    original = (texture(41).astype(np.float32) * .6).astype(np.uint8)
    original[:16] = original[-16:] = 0
    y, x = np.mgrid[:original.shape[0], :original.shape[1]]
    strength = np.exp(-((x - 145) / 95) ** 2 - ((y - 63) / 80) ** 2)
    field = np.float32(strength[..., None] * [.70, .78, .97])
    inserted = (original + (255 - original.astype(np.float32)) * field).astype(np.uint8)
    inserted[:16] = inserted[-16:] = 0
    inserted[16:20, 80:144] = (250, 30, 20)
    frames = [original] * 10 + [inserted] * insert_length + [original] * 10
    path = write_frames(tmp_path / 'letterbox-light.mp4', frames)
    expected = [10, 10 + insert_length]
    whole = detect_scene_index(path)
    selected = detect_range_scenes(path, 0, len(frames) / FPS, transition_events=[])
    assert [round(shot['start'] * FPS) for shot in whole[1:]] == expected
    assert [round(shot.start * FPS) for shot in selected[1:]] == expected
