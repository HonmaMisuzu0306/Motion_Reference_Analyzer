import cv2
import numpy as np
import pytest

from video.scene_features import SceneBoundaryDetector


@pytest.fixture(scope="module")
def refocus_sequence():
    rng = np.random.default_rng(42)
    image = np.full((256, 256, 3), 70, np.uint8)
    for _ in range(300):
        x, y = rng.integers(0, 256, 2)
        color = rng.integers(0, 255, 3).tolist()
        cv2.circle(image, (x, y), int(rng.integers(1, 17)), color, -1)
    image[:24] = image[-24:] = 70
    image[:, :24] = image[:, -24:] = 70

    def shifted(dx, dy, blur=False):
        move = np.float32([[1, 0, dx], [0, 1, dy]])
        frame = cv2.warpAffine(image, move, (256, 256), borderMode=cv2.BORDER_REPLICATE)
        return cv2.GaussianBlur(frame, (0, 0), 2) if blur else frame

    blur = shifted(3, 5, True)
    return [shifted(4, 6)] * 3 + [shifted(-4, 4), blur, blur, shifted(-3, -5, True)] + [image] * 8


def boundaries(frames):
    detector = SceneBoundaryDetector()
    cuts = []
    for i, frame in enumerate(frames):
        cuts.extend(detector.push(i / 30, frame))
    cuts.extend(detector.finish())
    return {round(t * 30) for t in cuts}


def test_return_to_observed_sharp_art_drops_deferred_cut(refocus_sequence):
    assert 7 not in boundaries(refocus_sequence)


@pytest.mark.parametrize(("start", "duration"), [(7, 1), (7, 2), (6, 1), (5, 2), (7, 8)])
def test_refocus_keeps_boundary_with_a_local_replacement(refocus_sequence, start, duration):
    frames = refocus_sequence.copy()
    for i in range(start, start + duration):
        frame = frames[i].copy()
        region = frame[90:134, 40:76]
        region[:] = 255 - region
        frames[i] = frame
    assert 7 in boundaries(frames)


def test_refocus_keeps_boundary_when_selection_ends_before_second_observation(refocus_sequence):
    assert 7 in boundaries(refocus_sequence[:9])


@pytest.mark.parametrize(("start", "duration"), [(6, 1), (7, 2), (1, 6)])
def test_refocus_keeps_a_thin_graphic_at_the_boundary(refocus_sequence, start, duration):
    frames = refocus_sequence.copy()
    for i in range(start, start + duration):
        frame = frames[i].copy()
        frame[55:154, 102:104] = (200, 10, 235)
        frames[i] = frame
    assert 7 in boundaries(frames)
