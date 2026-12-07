"""Encoded light overlays need two visible endpoint textures and an obscured edit."""
import av
import cv2
import numpy as np
import pytest

from tests.test_scene_motion import texture, write_frames
from video.scene_light_transition import light_transition


def light_field(image, *, local=False):
    h, w = image.shape[:2]
    y, x = np.mgrid[:h, :w]
    spot = np.exp(-.5 * (((x / w - .5) / .32) ** 2 + ((y / h - .5) / .34) ** 2))
    field = spot if local else .6 + .4 * spot
    return field[..., None] * np.array([1., .90, .84], np.float32)


def overlay(image, field, amount, mode):
    if mode == 'screen':
        output = image + (255 - image.astype(np.float32)) * field * amount
    else:
        output = image + 255 * field * amount
    return np.clip(output, 0, 255).astype(np.uint8)


def encoded_images(tmp_path, frames, *, first=11, count=None):
    path = write_frames(tmp_path / 'light.mp4', frames)
    with av.open(str(path)) as container:
        images = [cv2.resize(frame.to_ndarray(format='bgr24'), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
                  for frame in container.decode(video=0)]
    return images[first:first + count] if count is not None else images[first:]


@pytest.mark.parametrize('mode', ['screen', 'additive'])
@pytest.mark.parametrize('local', [False, True])
def test_encoded_colored_spatial_light_obscures_content_replacement(tmp_path, mode, local):
    a, b = texture(), texture(76)
    if local:
        b[:32] = a[:32]
        b[96:] = a[96:]
        b[:, :48] = a[:, :48]
        b[:, 144:] = a[:, 144:]
    field = light_field(a, local=local)
    levels = [.2, .45, .75, 1, .75, .45, .2]
    transition = [overlay(a if i <= 3 else b, field, value, mode) for i, value in enumerate(levels)]
    images = encoded_images(tmp_path, [a] * 12 + transition + [b] * 12, count=9)
    assert light_transition(images) is True


@pytest.mark.parametrize('kind', ['hard_cut', 'single_insert', 'white_card', 'white_card_ramp',
                                  'same_content_flash', 'exposure_only', 'moving_artwork',
                                  'unobscured_replacement', 'rise_only'])
def test_unrelated_cards_and_incomplete_light_do_not_confirm_overlay_transition(tmp_path, kind):
    a, b = texture(), texture(76)
    field = light_field(a)
    if kind == 'hard_cut':
        frames = [a] * 12 + [b] * 12
    elif kind == 'single_insert':
        frames = [a] * 12 + [b] + [a] * 12
    elif kind == 'white_card':
        frames = [a] * 12 + [np.full_like(a, 255)] * 2 + [b] * 12
    elif kind == 'white_card_ramp':
        frames = [a] * 12 + [np.full_like(a, value) for value in (130, 190, 255, 190, 130)] + [b] * 12
    elif kind == 'same_content_flash':
        frames = [a] * 12 + [overlay(a, field, value, 'screen') for value in (.2, .45, .75, 1, .75, .45, .2)] + [a] * 12
    elif kind == 'exposure_only':
        b = cv2.addWeighted(a, .85, np.full_like(a, 255), .15, 0)
        frames = [a] * 12 + [overlay(a if i <= 3 else b, field, value, 'screen')
                            for i, value in enumerate((.2, .45, .75, 1, .75, .45, .2))] + [b] * 12
    elif kind == 'moving_artwork':
        frames = [a] * 12 + [overlay(np.roll(a if i <= 3 else b, (i + 1) * 6, axis=1), field, value, 'screen')
                            for i, value in enumerate((.2, .45, .75, 1, .75, .45, .2))] + [b] * 12
    elif kind == 'unobscured_replacement':
        frames = [a] * 12 + [overlay(a if i <= 3 else b, field, value, 'screen')
                            for i, value in enumerate((.1, .2, .3, .4, .3, .2, .1))] + [b] * 12
    else:
        frames = [a] * 12 + [overlay(a, field, value, 'screen') for value in (.2, .45, .75, 1)]
    assert light_transition(encoded_images(tmp_path, frames)) is False


def test_confirmation_requires_multiple_rise_and_fall_observations(tmp_path):
    a, b = texture(), texture(76)
    field = light_field(a)
    frames = [a] * 12 + [overlay(a, field, 1, 'screen')] + [b] * 12
    assert light_transition(encoded_images(tmp_path, frames)) is False
