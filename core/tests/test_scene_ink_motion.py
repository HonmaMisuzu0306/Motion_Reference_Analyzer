"""An independently changed illustration remains a cut under the same sweeping ink."""
import cv2
import numpy as np
import pytest

from selection.media import detect_range_scenes
from tests.test_scene_motion import FPS, write_frames
from video.scene_detect import detect_scene_index


@pytest.mark.parametrize('replace', [False, True])
def test_sweeping_ink_and_a_one_frame_edit(tmp_path, replace):
    rng = np.random.default_rng(14)
    size = (384, 216)

    def illustration():
        blocks = rng.integers(50, 241, (12, 18, 3), dtype=np.uint8)
        art = cv2.resize(blocks, size, interpolation=cv2.INTER_CUBIC)
        for _ in range(38):
            ends = rng.integers((0, 0), size, (2, 2))
            color = tuple(int(value) for value in rng.integers(66, 220, 3))
            cv2.line(art, *ends, color, int(rng.integers(1, 5)), cv2.LINE_AA)
        return art

    original, insert = illustration(), illustration()
    poses = []
    for step in range(5):
        paper = insert if replace and step == 2 else original
        camera = np.float32([[1, 0, 4 * step], [0, 1, 1.8 * step]])
        image = cv2.warpAffine(paper, camera, size, borderMode=cv2.BORDER_REFLECT)
        for _ in range(6):
            height, tilt = int(rng.integers(-40, 270)), int(rng.integers(-110, 110))
            cv2.line(image, (-10, height), (394, height + tilt), (9, 10, 11), int(rng.integers(16, 40)), cv2.LINE_AA)
        poses.append(image)
    frames = [poses[0]] * 4 + poses + [poses[-1]] * 4
    path = write_frames(tmp_path / 'ink.mp4', frames)
    whole = [round(s['start'] * FPS) for s in detect_scene_index(path)[1:]]
    selected = [round(s.start * FPS) for s in detect_range_scenes(path, 0, len(frames) / FPS, transition_events=[])[1:]]
    assert whole == selected
    assert set(whole) & {6, 7} == ({6, 7} if replace else set())
