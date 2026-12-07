import cv2
import numpy as np
import pytest

from video.scene_features import SceneBoundaryDetector


def _pictures():
    tiles = np.random.default_rng(713).integers(40, 220, (14, 16, 3), np.uint8)
    drawing = cv2.resize(tiles, (256, 256), interpolation=cv2.INTER_CUBIC)
    other = drawing[:, ::-1]
    def exposed(image, gain):
        return np.clip(np.rint(image * gain), 0, 255).astype(np.uint8)
    return ([exposed(other, .50)] * 3 + [exposed(drawing, .68), exposed(drawing, .91)]
            + [exposed(other, 1.12)] * 4)


def _cuts(pictures):
    detector = SceneBoundaryDetector()
    times = []
    for i, image in enumerate(pictures):
        times.extend(detector.push(i / 30, image))
    return [round(t * 30) for t in times + detector.finish()]


def test_same_drawing_inside_exposure_ramp():
    assert _cuts(_pictures()) == [3, 5]


@pytest.mark.parametrize('first,length', [(3, 1), (2, 2), (4, 1), (4, 2)])
@pytest.mark.parametrize('shape', [(24, 24), (2, 56), (70, 2)])
def test_short_artwork_on_either_side_of_exposure_step(first, length, shape):
    pictures = _pictures()
    h, w = shape
    for i in range(first, first + length):
        pictures[i] = pictures[i].copy()
        pictures[i][20:20+h, 37:37+w] = (14, 198, 41)
    assert 4 in _cuts(pictures)


def test_unobserved_ramp_end_keeps_candidate():
    assert 4 in _cuts(_pictures()[:5])


@pytest.mark.parametrize('first,length', [(4, 1), (2, 2)])
def test_faint_stroke_on_flat_paper_keeps_its_boundary(first, length):
    frames = [frame.copy() for frame in _pictures()]
    for frame, value in zip(frames, [50] * 3 + [68, 91] + [112] * 4):
        frame[100:170, 90:195] = value
    assert 4 not in _cuts(frames)
    for i in range(first, first + length):
        stroke = frames[i][107:150, 101:179]
        level = int(stroke[0, 0, 0]) + 15
        cv2.line(stroke, (0, 30), (70, 3), (level,) * 3, 1)
    assert 4 in _cuts(frames)
