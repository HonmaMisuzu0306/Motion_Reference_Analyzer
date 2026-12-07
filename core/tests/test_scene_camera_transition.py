"""Zoom between two pictures should not fragment into a string of hard cuts."""
import cv2
import numpy as np
import pytest

from tests.test_scene_motion import FPS, texture, write_frames
from video.scene_detect import detect_scenes


def zoom(image, scale):
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), 0, scale)
    return cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REFLECT_101)


@pytest.mark.parametrize('incoming', [(1.76, 1.53, 1.30, 1.13), (.84, .90, .96)])
def test_encoded_zoom_transition_keeps_one_cut(tmp_path, incoming):
    a, b = texture(), texture(76)
    outgoing = (1.13, 1.30, 1.53, 1.76)
    path = write_frames(tmp_path / 'zoom-transition.mp4', [
        *[a] * 12, *(zoom(a, scale) for scale in outgoing),
        *(zoom(b, scale) for scale in incoming), *[b] * 12,
    ])
    events = []
    shots = detect_scenes(path, transition_events=events)
    event, = events
    assert event == {'kind': 'transition', 'start': 12 / FPS, 'end': (16 + len(incoming)) / FPS,
                     'cut': (16 if len(incoming) == 4 else 15) / FPS}
    assert [shot['start'] for shot in shots] == [0, event['cut']]


def test_combined_camera_rotation_translation_and_perspective(tmp_path):
    a, b = texture(), texture(76)

    def move(image, strength):
        h, w = image.shape[:2]
        corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        direction = np.float32([[13, -6], [6, 12], [-5, 8], [0, -12]])
        matrix = cv2.getPerspectiveTransform(corners, corners + strength * direction)
        return cv2.warpPerspective(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    path = write_frames(tmp_path / 'directional-transition.mp4', [
        *[a] * 12, *(move(a, amount) for amount in (.4, .8, 1.2, 1.6)),
        *(move(b, amount) for amount in (-1.6, -1.2, -.8, -.4)), *[b] * 12,
    ])
    events = []
    shots = detect_scenes(path, transition_events=events)
    assert [shot['start'] for shot in shots] == pytest.approx([0, 16 / FPS])
    event, = events
    assert event == {'kind': 'transition', 'start': 12 / FPS, 'end': 20 / FPS, 'cut': 16 / FPS}


def test_camera_motion_requires_two_distinct_endpoint_pictures(tmp_path):
    a = texture()
    b = zoom(a, 1.65)
    path = write_frames(tmp_path / 'one-zoom.mp4', [
        *[a] * 12, *(zoom(a, scale) for scale in (1.11, 1.23, 1.38, 1.52)), *[b] * 12,
    ])
    events = []
    detect_scenes(path, transition_events=events)
    assert events == []


@pytest.mark.parametrize('insert_length', [1, 2])
def test_isolated_crop_insert_keeps_both_hard_cut_boundaries(tmp_path, insert_length):
    a, b = texture(), texture(76)
    frames = [
        *[a] * 12, zoom(a, 1.04), zoom(a, 1.08), *[zoom(a, 1.45)] * insert_length,
        *(zoom(b, scale) for scale in (1.45, 1.25, 1.10)), *[b] * 12,
    ]
    path = write_frames(tmp_path / 'crop-insert.mp4', frames)
    events = []
    shots = detect_scenes(path, transition_events=events)
    assert events == []
    assert [shot['start'] for shot in shots[1:3]] == [14 / FPS, (14 + insert_length) / FPS]


def test_two_independent_steady_pans_keep_their_hard_cut(tmp_path):
    a, b = texture(), texture(76)
    frames = [
        *[a] * 12, *(np.roll(a, offset, axis=1) for offset in (3, 6, 9, 12)),
        *(np.roll(b, offset, axis=1) for offset in (24, 21, 18, 15, 12, 9, 6, 3)), *[b] * 12,
    ]
    path = write_frames(tmp_path / 'unrelated-pans.mp4', frames)
    events = []
    shots = detect_scenes(path, transition_events=events)
    assert events == []
    assert [shot['start'] for shot in shots] == [0, 16 / FPS]


def test_accelerating_diagonal_sweep_confirms_a_transition(tmp_path):
    a, b = texture(), texture(76)
    path = write_frames(tmp_path / 'diagonal-sweep.mp4', [
        *[a] * 12, *(np.roll(a, (-step // 2, step), axis=(0, 1)) for step in (3, 7, 13, 23)),
        *(np.roll(b, (-step // 2, step), axis=(0, 1)) for step in (-23, -13, -7, -3)), *[b] * 12,
    ])
    events = []
    shots = detect_scenes(path, transition_events=events)
    assert events == [{'kind': 'transition', 'start': 12 / FPS, 'end': 20 / FPS, 'cut': 16 / FPS}]
    assert [shot['start'] for shot in shots] == [0, 16 / FPS]
