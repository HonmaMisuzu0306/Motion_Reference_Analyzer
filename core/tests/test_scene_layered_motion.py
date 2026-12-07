"""Independent moving layers need temporal evidence beyond a global affine fit."""
from math import cos, radians, sin

import cv2
import numpy as np
import pytest

from selection.media import detect_range_scenes
from tests.test_scene_motion import FPS, cuts, texture, write_frames
from video.scene_continuity import match_features
from video.scene_detect import detect_scene_index


def layered_frames(replace_at=None, jump=False):
    frames = []
    background = texture(81, width=320, height=240)
    for index in range(36):
        image = background.copy()
        phase = (18 if index >= 18 else 0) if jump else index
        card = texture(98 if replace_at is not None and index >= replace_at else 41,
                       width=200, height=160)
        card = (card > 128).astype(np.uint8) * 255
        canvas = np.zeros_like(image)
        canvas[40:200, 60:260] = card
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[40:200, 60:260] = 255
        matrix = cv2.getRotationMatrix2D((160, 120), phase * 6, 1)
        moved = cv2.warpAffine(canvas, matrix, (320, 240))
        covered = cv2.warpAffine(mask, matrix, (320, 240)) > 240
        image[covered] = moved[covered]
        frames.append(image)
    return frames


def test_independent_rotating_card_over_static_background_is_one_shot(tmp_path):
    frames = layered_frames()
    path = write_frames(tmp_path / 'layered.mp4', frames)
    for result in cuts(path, len(frames) / FPS):
        assert result == []
    assert len(detect_range_scenes(path, .25, 1.25)) == 1


def test_mutual_tracks_keep_frame_feature_ids_among_unmatched_points():
    before = texture(width=256, height=256)
    after = np.roll(before, 5, axis=1)
    grid = np.linspace(28, 228, 5, dtype=np.float32)
    source = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    rng = np.random.default_rng(41)
    descriptors = rng.normal(size=(25, 128)).astype(np.float32)
    # Unmatched features interleave with the true matches in the second frame.
    target = np.zeros((50, 2), np.float32)
    target[1::2] = source + [5, 0]
    other = np.zeros((50, 128), np.float32)
    other[1::2] = descriptors
    found = match_features((source, descriptors), (target, other), 1 / FPS, (before, after))
    assert found is not None
    np.testing.assert_array_equal(found.target_ids, 2 * found.source_ids + 1)


def test_card_content_replacement_over_same_background_remains_cut(tmp_path):
    frames = layered_frames(replace_at=18)
    path = write_frames(tmp_path / 'replaced.mp4', frames)
    for result in cuts(path, len(frames) / FPS):
        assert any(abs(t - .75) < .001 for t in result)


def test_isolated_layered_jump_remains_cut(tmp_path):
    frames = layered_frames(jump=True)
    path = write_frames(tmp_path / 'layer-jump.mp4', frames)
    for result in cuts(path, len(frames) / FPS):
        assert result == pytest.approx([.75], abs=.001)


@pytest.mark.parametrize('textured', [False, True])
def test_retained_moving_background_does_not_hide_subject_replacement(tmp_path, textured):
    frames = []
    background = texture(90, width=320, height=240)
    for index in range(36):
        image = np.roll(background, index * 4, axis=1)
        subject = (texture(41 if index < 18 else 76, width=220, height=160) if textured
                   else np.full((160, 220, 3), 20 if index < 18 else 230, np.uint8))
        image[40:200, 50:270] = subject
        frames.append(image)
    path = write_frames(tmp_path / 'moving-background-cut.mp4', frames)
    for result in cuts(path, len(frames) / FPS):
        assert any(abs(t - .75) < .001 for t in result)


def test_color_cut_preserves_boundary_even_when_grayscale_tracks_survive(tmp_path):
    rng = np.random.default_rng(81)
    gray = cv2.resize(rng.integers(60, 181, (24, 32), dtype=np.uint8),
                      (320, 240), interpolation=cv2.INTER_NEAREST)
    background = np.repeat(gray[:, :, None], 3, axis=2).astype(np.int16)
    frames = [np.clip(np.roll(background, i * 3, axis=1)
                      + (np.array([70, -20, 13]) if i >= 6 else 0), 0, 255).astype(np.uint8)
              for i in range(12)]
    path = write_frames(tmp_path / 'color-jump.mp4', frames)
    for result in cuts(path, .5):
        assert any(abs(t - .25) < .001 for t in result)


@pytest.mark.parametrize('blocks,shift', [((32, 40), 3), ((24, 32), 4), ((24, 32), 8)])
def test_background_features_in_same_coarse_cell_cannot_explain_a_changed_subject(tmp_path, blocks, shift):
    rng = np.random.default_rng(81)
    background = cv2.resize(rng.integers(0, 256, (*blocks, 3), dtype=np.uint8),
                            (320, 240), interpolation=cv2.INTER_NEAREST)
    frames = []
    for i in range(12):
        image = np.roll(background, i * shift, axis=1)
        image[80:160, 80:240] = 20 if i < 6 else 230
        frames.append(image)
    path = write_frames(tmp_path / 'coarse-cell-cut.mp4', frames)
    for result in cuts(path, .5):
        assert any(abs(t - .25) < .001 for t in result)


def test_distributed_subject_replacements_keep_the_cut(tmp_path):
    rng = np.random.default_rng(81)
    background = cv2.resize(rng.integers(0, 256, (24, 32, 3), dtype=np.uint8),
                            (320, 240), interpolation=cv2.INTER_NEAREST)
    frames = []
    for i in range(12):
        image = np.roll(background, i * 4, axis=1)
        for x in (30, 130, 230):
            image[70:120, x:x + 60] = 20 if i < 6 else 230
        frames.append(image)
    path = write_frames(tmp_path / 'multiple-subjects-cut.mp4', frames)
    for result in cuts(path, .5):
        assert any(abs(t - .25) < .001 for t in result)


def _perspective_card_frames():
    size, card_size = (384, 240), (184, 132)
    tiles = np.random.default_rng(907).integers(42, 110, (15, 24, 3), dtype=np.uint8)
    background = cv2.resize(tiles, size, interpolation=cv2.INTER_NEAREST)
    for x in range(24, size[0], 48):
        cv2.line(background, (x, 0), (x, size[1]), (117, 107, 115), 1)
    palette = np.uint8([(21, 24, 36), (231, 222, 177), (160, 61, 232), (194, 127, 46)])
    cards = []
    for seed in (25, 46, 79):
        cells = palette[np.random.default_rng(seed).integers(0, len(palette), (8, 11))]
        card = cv2.resize(cells, card_size, interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(card, (0, 0), (183, 131), (246, 244, 232), 3)
        cards.append(card)
    source = np.float32([(0, 0), (183, 0), (183, 131), (0, 131)])
    mask = np.ones(card_size[::-1], np.uint8)
    # The three planes turn at different speeds and uncover each other.
    layers = (
        (103, 106, 232, 160, 12, 2, 7, 3.5),
        (278, 125, 228, 170, -15, 4, -6, -3.5),
        (190, 119, 264, 188, 17, -5, 4, 1.2),
    )
    frames = []
    for phase in range(5, 13):
        image = background.copy()
        for card, (x, y, w, h, yaw_speed, pitch_speed, roll_speed, drift) in zip(cards, layers):
            yaw, pitch, roll = (radians(phase * speed) for speed in (yaw_speed, pitch_speed, roll_speed))
            rx = np.array([[1, 0, 0], [0, cos(pitch), -sin(pitch)], [0, sin(pitch), cos(pitch)]])
            ry = np.array([[cos(yaw), 0, sin(yaw)], [0, 1, 0], [-sin(yaw), 0, cos(yaw)]])
            rz = np.array([[cos(roll), -sin(roll), 0], [sin(roll), cos(roll), 0], [0, 0, 1]])
            corners = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]])
            rotated = corners @ (rz @ rx @ ry).T
            projected = rotated[:, :2] * 320 / (320 + rotated[:, 2, None]) + [x + phase * drift, y + 20 * sin(phase / 7)]
            matrix = cv2.getPerspectiveTransform(source, projected.astype(np.float32))
            pixels = cv2.warpPerspective(card, matrix, size)
            visible = cv2.warpPerspective(mask, matrix, size, flags=cv2.INTER_NEAREST) > 0
            image[visible] = pixels[visible]
        frames.append(image)
    return frames


@pytest.mark.parametrize('length', [1, 2])
def test_small_insert_on_a_rotating_card_keeps_both_boundaries(tmp_path, length):
    frames = _perspective_card_frames()
    # Only the front card changes inside this patch. The other layers keep moving.
    start = 3
    for frame in frames[start:start + length]:
        frame[100:140, 159:225] = (53, 144, 158)
    path = write_frames(tmp_path / 'small-card-insert.mp4', frames)
    full = detect_scene_index(path)
    selected = detect_range_scenes(path, 0, len(frames) / FPS, transition_events=[])
    for boundaries in ([shot['start'] for shot in full[1:]], [shot.start for shot in selected[1:]]):
        assert {start, start + length} <= {round(time * FPS) for time in boundaries}
