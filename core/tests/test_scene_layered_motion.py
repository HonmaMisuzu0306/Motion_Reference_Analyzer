"""Independent moving layers need temporal evidence beyond a global affine fit."""
import cv2
import numpy as np
import pytest

from selection.media import detect_range_scenes
from tests.test_scene_motion import FPS, cuts, texture, write_frames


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
