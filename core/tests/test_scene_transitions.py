"""Encoded gradual edits need endpoint evidence, without swallowing short shots."""
import av
import cv2
import numpy as np
import pytest

from tests.test_scene_motion import FPS, texture, write_frames
from video.scene_transitions import TransitionReview


def review_encoded(tmp_path, frames):
    path = write_frames(tmp_path / 'transition.mp4', frames)
    review = TransitionReview()
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            review.push(float(frame.pts * frame.time_base), frame.to_ndarray(format='bgr24'))
    return review.finish()


def blend(a, b, alpha):
    return cv2.addWeighted(a, 1 - alpha, b, alpha, 0)


def assert_event(events, length, *, cut=True):
    assert len(events) == 1
    event = events[0]
    assert event['kind'] == ('transition' if cut else 'flash')
    assert event['start'] == pytest.approx(12 / FPS)
    assert event['end'] == pytest.approx((12 + length) / FPS)
    if cut:
        expected = min(range(12, 12 + length), key=lambda i: (abs(i - (12 + length / 2)), i)) / FPS
        assert event['cut'] == pytest.approx(expected)
        assert event['start'] <= event['cut'] < event['end']
    else:
        assert event['cut'] is None


@pytest.mark.parametrize('length', [4, 12, 24])
def test_encoded_dissolve_has_one_midpoint_and_first_stable_endpoint(tmp_path, length):
    a, b = texture(), texture(76)
    transition = [blend(a, b, i / (length + 1)) for i in range(1, length + 1)]
    assert_event(review_encoded(tmp_path, [a] * 12 + transition + [b] * 12), length)


@pytest.mark.parametrize('length', [4, 12])
def test_encoded_one_way_wipe_is_one_transition(tmp_path, length):
    a, b = texture(), texture(76)
    transition = []
    for i in range(1, length + 1):
        image = a.copy()
        edge = round(a.shape[1] * i / (length + 1))
        image[:, :edge] = b[:, :edge]
        transition.append(image)
    assert_event(review_encoded(tmp_path, [a] * 12 + transition + [b] * 12), length)


@pytest.mark.parametrize('half', [6, 12])
@pytest.mark.parametrize('level', [0, 255])
def test_encoded_fade_through_uniform_extreme_separates_different_endpoints(tmp_path, half, level):
    a, b = texture(), texture(76)
    extreme = np.full_like(a, level)
    transition = [blend(a, extreme, i / half) for i in range(1, half + 1)]
    transition += [blend(extreme, b, i / half) for i in range(1, half)]
    assert_event(review_encoded(tmp_path, [a] * 12 + transition + [b] * 12), len(transition))


@pytest.mark.parametrize('levels', [(.2, .8, 1, .8, .2), (.1, .3, .9, 1, .9, .3, .1),
                                   (.25, .5, .75, 1, 1, 1, .75, .5, .25)])
def test_encoded_nonlinear_flash_returns_to_same_content(tmp_path, levels):
    a = texture()
    white = np.full_like(a, 255)
    transition = [blend(a, white, value) for value in levels]
    assert_event(review_encoded(tmp_path, [a] * 12 + transition + [a] * 12), len(levels), cut=False)


@pytest.mark.parametrize('kind', ['hard_cut', 'content_insert', 'two_frame_white', 'montage',
                                  'pan', 'exposure', 'light_sweep'])
def test_short_shots_motion_and_lighting_are_not_gradual_edits(tmp_path, kind):
    a, b = texture(), texture(76)
    if kind == 'hard_cut':
        frames = [a] * 12 + [b] * 12
    elif kind == 'content_insert':
        frames = [a] * 12 + [b] + [a] * 12
    elif kind == 'two_frame_white':
        frames = [a] * 12 + [np.full_like(a, 255)] * 2 + [a] * 12
    elif kind == 'montage':
        frames = [a] * 12 + [texture(seed) for seed in range(91, 96)] + [b] * 12
    elif kind == 'pan':
        moving = [np.roll(a, i * 3, axis=1) for i in range(1, 13)]
        frames = [a] * 12 + moving + [moving[-1]] * 12
    elif kind == 'exposure':
        white = np.full_like(a, 255)
        moving = [blend(a, white, .6 * i / 12) for i in range(1, 13)]
        frames = [a] * 12 + moving + [moving[-1]] * 12
    else:
        y, x = np.mgrid[:a.shape[0], :a.shape[1]]
        moving = [np.clip(a * .52 + (135 * np.exp(-.5 * ((x / a.shape[1] + .11 * y / a.shape[0]
                    - (-.45 + .12 * i)) / .17) ** 2))[..., None], 0, 255).astype(np.uint8)
                  for i in range(18)]
        frames = [moving[0]] * 12 + moving[1:] + [moving[-1]] * 12
    assert review_encoded(tmp_path, frames) == []


@pytest.mark.parametrize('missing', ['start', 'end', 'flash_return'])
def test_incomplete_half_open_observations_do_not_confirm_transition(tmp_path, missing):
    a, b = texture(), texture(76)
    transition = [blend(a, b, i / 13) for i in range(1, 13)]
    frames = transition + [b] * 12 if missing == 'start' else [a] * 12 + transition
    if missing == 'flash_return':
        white = np.full_like(a, 255)
        frames = [a] * 12 + [blend(a, white, i / 5) for i in range(1, 6)]
    assert review_encoded(tmp_path, frames) == []


def test_actual_pts_are_used_and_finish_is_idempotent():
    a, b = texture(), texture(76)
    observations = [(3, a), (3.1, a), (3.2, blend(a, b, .2)), (3.25, blend(a, b, .4)),
                    (3.41, blend(a, b, .7)), (3.5, b), (3.6, b)]
    review = TransitionReview()
    for timestamp, image in observations:
        review.push(timestamp, image)
    expected = [{'kind': 'transition', 'start': 3.2, 'end': 3.5, 'cut': 3.41}]
    assert review.finish() == expected
    assert review.finish() == expected
    with pytest.raises(ValueError):
        review.push(3.7, b)


def test_invalid_or_nonincreasing_timestamps_are_rejected():
    review = TransitionReview()
    review.push(1, texture())
    for timestamp in (1, .5, float('nan'), float('inf')):
        with pytest.raises(ValueError):
            review.push(timestamp, texture())


def test_held_intermediate_poses_do_not_finish_a_dissolve_early(tmp_path):
    a, b = texture(), texture(76)
    transition = [blend(a, b, value) for value in (.2, .2, .4, .4, .6, .6, .8, .8)]
    assert_event(review_encoded(tmp_path, [a] * 12 + transition + [b] * 12), 8)


def test_consecutive_transitions_keep_separate_intervals(tmp_path):
    a, b, c = texture(), texture(76), texture(97)
    def transition(x, y):
        return [blend(x, y, value) for value in (.2, .4, .6, .8)]
    frames = [a] * 12 + transition(a, b) + [b] * 12 + transition(b, c) + [c] * 12
    events = review_encoded(tmp_path, frames)
    assert [event['kind'] for event in events] == ['transition', 'transition']
    assert [(event['start'], event['end']) for event in events] == [(12 / FPS, 16 / FPS), (28 / FPS, 32 / FPS)]


def test_unfinished_long_episode_has_bounded_signature_storage():
    review = TransitionReview()
    a = texture()
    for i in range(12):
        review.push(i / FPS, a)
    largest = 0
    for i in range(12, 612):
        review.push(i / 240 + .5, blend(a, texture(76), .2 + .6 * (i % 11) / 10))
        largest = max(largest, len(review._episode))
        assert len(review._episode) <= 96
        assert all(sample.image.shape == (32, 32, 3) for sample in review._episode)
    assert largest > 40
    assert review.finish() == []


def test_slowly_drifting_mixture_does_not_confirm_a_stable_endpoint():
    a, b = texture(), texture(76)
    levels = [0] * 12 + [.2, .4, .6, .7, .71, .72, .73, .74, .75, .76, .77, .78]
    review = TransitionReview()
    for i, value in enumerate(levels):
        review.push(i / FPS, blend(a, b, value))
    assert review.finish() == []
