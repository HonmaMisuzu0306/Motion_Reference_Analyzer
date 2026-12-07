"""Short picture substitutions confined to a small part of a held composition."""
import cv2
import numpy as np
import pytest

from selection.media import detect_range_scenes
from tests.test_scene_motion import FPS, texture, write_frames
from video.scene_detect import detect_scene_index


@pytest.mark.parametrize(('change', 'length'), [
    ('new-art', 1), ('new-art', 2), ('flat-card', 1), ('stripes', 1),
    ('tint', 1), ('flat-pulse', 1), ('slide', 2), ('text', 1),
])
def test_local_picture_changes_and_same_shot_controls(tmp_path, change, length):
    original = texture(511, width=384, height=240)
    box = np.s_[45:103, 213:291]
    patch = texture(29, width=78, height=58)
    altered = texture(73, width=78, height=58)
    if change == 'flat-card':
        altered[:] = (53, 144, 158)
    elif change == 'stripes':
        y, x = np.indices(patch.shape[:2])
        colors = np.uint8([(51, 91, 123), (213, 174, 71)])
        patch, altered = colors[x // 2 % 2], colors[y // 2 % 2]
    elif change == 'tint':
        altered = cv2.addWeighted(patch, .28, np.full_like(patch, (75, 130, 210)), .72, 0)
    elif change == 'flat-pulse':
        patch[:] = (74, 86, 93)
        altered[:] = (153, 165, 172)
    elif change == 'slide':
        altered = np.roll(patch, 18, axis=1)
    elif change == 'text':
        altered = patch.copy()
        cv2.putText(altered, 'A', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (235, 249, 255), 2)
    original[box] = patch
    insert = original.copy()
    insert[box] = altered
    frames = [original] * 8 + [insert] * length + [original] * 8
    path = write_frames(tmp_path / 'panel.mp4', frames)
    expected = [8, 8 + length] if change in ('new-art', 'flat-card', 'stripes') else []
    whole = detect_scene_index(path)
    selected = detect_range_scenes(path, 2 / FPS, (len(frames) - 2) / FPS, transition_events=[])
    assert [round(shot['start'] * FPS) for shot in whole[1:]] == expected
    assert [round(shot.start * FPS) for shot in selected[1:]] == expected


@pytest.mark.parametrize(('event', 'length'), [
    ('ellipse', 1), ('tilted', 2), ('overlay', 2), ('occluder', 1), ('flat-pulse', 2),
])
def test_sparse_shaped_panel_and_same_shot_graphics(tmp_path, event, length):
    width, height = 384, 256
    mask = np.zeros((height, width), np.uint8)
    if event == 'tilted':
        # Its bounding box occupies more than 16% of the frame. The visible
        # window is smaller, with a quiet background around its sloping sides.
        points = [(70, 117), (188, 65), (225, 93), (217, 136), (101, 183), (62, 159)]
        cv2.fillPoly(mask, [np.array(points)], 255)
    else:
        cv2.ellipse(mask, (155, 122), (64, 46), -16, 0, 360, 255, -1)
    scene = np.full((height, width, 3), (78, 87, 98), np.uint8)
    rim = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    scene[rim != 0] = (17, 22, 28)
    before = np.full_like(scene, (63, 88, 115))
    cv2.line(before, (86, 150), (213, 104), (143, 161, 174), 4)
    cv2.circle(before, (137, 105), 9, (34, 46, 56), -1)
    other = np.full_like(scene, (149, 163, 187))
    cv2.ellipse(other, (156, 130), (32, 10), 21, 0, 360, (52, 65, 92), -1)
    cv2.rectangle(other, (166, 89), (177, 103), (182, 203, 220), -1)
    if event == 'overlay':
        veil = np.full_like(scene, (151, 165, 184))
        cv2.putText(veil, 'FX', (122, 136), cv2.FONT_HERSHEY_SIMPLEX, .8, (32, 52, 72), 3)
        other = cv2.addWeighted(before, .60, veil, .40, 0)
    if event == 'occluder':
        # A transient foreground decal has no previously visible enclosing rim.
        scene[:] = (78, 87, 98)
        before = scene.copy()
    if event == 'flat-pulse':
        before[:] = (63, 88, 115)
        other[:] = (149, 163, 187)
    a, b = (np.where(mask[:, :, None] != 0, art, scene) for art in (before, other))
    frames = [a] * 8 + [b] * length + [a] * 8
    path = write_frames(tmp_path / 'shaped-picture.mp4', frames)
    whole = detect_scene_index(path)
    selected = detect_range_scenes(path, 2 / FPS, (len(frames) - 2) / FPS, transition_events=[])
    expected = [8, 8 + length] if event in ('ellipse', 'tilted') else []
    assert [round(shot['start'] * FPS) for shot in whole[1:]] == expected
    assert [round(shot.start * FPS) for shot in selected[1:]] == expected


@pytest.mark.parametrize('length', [1, 2])
def test_sparse_art_changes_inside_the_same_visible_panel(tmp_path, length):
    y, x = np.indices((66, 86), dtype=np.float32)
    original = 8 + .39 * x + .41 * y + 4 * np.sin(.19 * x + .12 * y)
    replacement = original.copy()
    cv2.circle(original, (28, 19), 9, 120, -1)
    cv2.line(original, (27, 28), (42, 57), 110, 4)
    cv2.ellipse(replacement, (42, 39), (31, 16), -25, 0, 360, 74, -1)
    cv2.circle(replacement, (64, 22), 12, 91, -1)
    cv2.circle(replacement, (62, 22), 7, 17, -1)
    cv2.line(replacement, (12, 56), (41, 34), 97, 5)

    def draw(art):
        # Match the color distribution so swapping the print changes the
        # drawing inside the panel without a conspicuous exposure change.
        levels = np.empty(art.size, np.uint8)
        levels[np.argsort(art.ravel(), kind='stable')] = np.rint(np.linspace(39, 203, art.size))
        canvas = np.full((288, 480, 3), (137, 122, 112), np.uint8)
        cv2.rectangle(canvas, (28, 30), (450, 250), (150, 162, 178), 2)
        cv2.rectangle(canvas, (256, 99), (347, 170), (24, 30, 38), -1)
        canvas[102:168, 259:345] = levels.reshape(66, 86, 1) + np.uint8([0, 8, 21])
        return canvas

    before, insert = draw(original), draw(replacement)
    frames = [before] * 8 + [insert] * length + [before] * 8
    if length == 1:
        # Move the entire panel and its surroundings together on both edges.
        frames = [
            cv2.warpAffine(frame, np.float32([[1, 0, .3 * i + 1.05], [0, 1, .65]]), (480, 288))
            for i, frame in enumerate(frames)
        ]
    path = write_frames(tmp_path / 'sparse-panel.mp4', frames)
    whole = detect_scene_index(path)
    selected = detect_range_scenes(path, 2 / FPS, (len(frames) - 2) / FPS, transition_events=[])
    expected = [8, 8 + length]
    assert [round(shot['start'] * FPS) for shot in whole[1:]] == expected
    assert [round(shot.start * FPS) for shot in selected[1:]] == expected
