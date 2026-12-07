"""Generic transition confirmation needs image evidence, not merely changing colors."""
import av
import cv2
import numpy as np
import pytest

from tests.test_scene_motion import texture, write_frames
from video.scene_transition_profile import has_blended_transition as profile


def plates():
    return [cv2.resize(texture(seed), (32, 32), interpolation=cv2.INTER_AREA)
            for seed in (41, 76, 97)]


def linear_blend(a, b, alpha):
    def linear(image):
        values = image.astype(np.float32) / 255
        return np.where(values <= .04045, values / 12.92, ((values + .055) / 1.055) ** 2.4)
    values = (1 - alpha) * linear(a) + alpha * linear(b)
    encoded = np.where(values <= .0031308, 12.92 * values,
                       1.055 * np.maximum(0, values) ** (1 / 2.4) - .055)
    return np.rint(encoded * 255).clip(0, 255).astype(np.uint8)


def encoded(tmp_path, name, images):
    frames = [cv2.resize(image, (256, 256), interpolation=cv2.INTER_NEAREST) for image in images]
    path = write_frames(tmp_path / f'{name}.mp4', frames)
    with av.open(str(path)) as container:
        return [cv2.resize(frame.to_ndarray(format='bgr24'), (32, 32), interpolation=cv2.INTER_AREA)
                .astype(np.float32) for frame in container.decode(video=0)]


@pytest.mark.parametrize('kind', ['blurred_rgb', 'linear_light'])
def test_encoded_global_transition_is_confirmed(tmp_path, kind):
    a, b, _ = plates()
    levels = [0, .1, .25, .45, .65, .85, 1]
    images = []
    for alpha in levels:
        if kind == 'linear_light':
            image = linear_blend(a, b, alpha)
        else:
            image = cv2.addWeighted(a, 1 - alpha, b, alpha, 0)
            if 0 < alpha < 1:
                image = cv2.GaussianBlur(image, (0, 0), .8)
        images.append(image)
    assert profile(encoded(tmp_path, kind, images)) is True


@pytest.mark.parametrize('length', [1, 2])
def test_encoded_short_insert_never_becomes_generic_transition(tmp_path, length):
    a, b, c = plates()
    images = [a] * 4 + [c] * length + [b] * 4
    assert profile(encoded(tmp_path, f'insert-{length}', images)) is False


@pytest.mark.parametrize('kind', ['unrelated', 'endpoint_blends'])
def test_encoded_two_frame_montage_retains_its_jumps(tmp_path, kind):
    a, b, c = plates()
    middle = [c, np.roll(c, 4, axis=1)] if kind == 'unrelated' else [
        linear_blend(a, b, .2), linear_blend(a, b, .8)]
    assert profile(encoded(tmp_path, kind, [a] * 4 + middle + [b] * 4)) is False


def test_encoded_blur_then_hard_cut_then_unblur_is_not_a_transition(tmp_path):
    a, b, _ = plates()
    images = [a, cv2.GaussianBlur(a, (0, 0), .4), cv2.GaussianBlur(a, (0, 0), .8),
              cv2.GaussianBlur(b, (0, 0), .8), cv2.GaussianBlur(b, (0, 0), .4), b]
    assert profile(encoded(tmp_path, 'blur-hard-cut', images)) is False


@pytest.mark.parametrize('kind', ['pan', 'rotation'])
def test_global_motion_does_not_prove_two_picture_transition(tmp_path, kind):
    a, _, _ = plates()
    if kind == 'pan':
        images = [np.roll(a, i * 2, axis=1) for i in range(8)]
    else:
        images = [cv2.warpAffine(a, cv2.getRotationMatrix2D((16, 16), i * 4, 1),
                                (32, 32), borderMode=cv2.BORDER_REFLECT_101) for i in range(8)]
    assert profile(encoded(tmp_path, kind, images)) is False


def test_reversing_blend_and_same_artwork_exposure_are_rejected():
    a, b, _ = plates()
    reverse = [cv2.addWeighted(a, 1 - v, b, v, 0).astype(np.float32)
               for v in (0, .2, .4, .7, .5, .8, 1)]
    assert profile(reverse) is False
    exposure = [np.clip(a.astype(np.float32) * (1 - .6 * v), 0, 255)
                for v in (0, .2, .4, .6, .8, 1)]
    assert profile(exposure) is False


def test_distributed_subject_replacement_inside_retained_scene_is_not_hidden():
    a, b, _ = plates()
    images = []
    for i, alpha in enumerate((0, .2, .4, .6, .8, 1)):
        image = cv2.addWeighted(a, 1 - alpha, b, alpha, 0).astype(np.float32)
        if i == 3:
            for x in (2, 13, 24):
                image[9:22, x:x + 6] = (255, 20, 10)
        images.append(image)
    assert profile(images) is False


def test_one_retained_border_cannot_explain_replaced_interior():
    a, b, c = plates()
    images = [a.astype(np.float32)]
    for alpha in (.2, .4, .6, .8):
        image = cv2.addWeighted(a, 1 - alpha, b, alpha, 0).astype(np.float32)
        image[4:28, 4:28] = c[4:28, 4:28]
        images.append(image)
    assert profile(images + [b.astype(np.float32)]) is False
