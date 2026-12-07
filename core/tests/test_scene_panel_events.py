"""Stable wall-frame replacements are independent of the cut timeline."""
import cv2
import numpy as np
import pytest

from tests.test_scene_motion import FPS, write_frames
from video import scene_panel_events
from video.scene_detect import detect_scene_index
from video.scene_panel_events import PanelReplacementDetector


def _wall(index, control, *, pan=True):
    y, x = np.indices((180, 320))
    tone = np.uint8(95 + 13 * np.sin(.07 * x + .12 * y) + 18 * np.cos(.21 * x - .03 * y))
    wall = cv2.merge((tone, tone + 13, tone + 35))
    for k, (left, t, r, b) in enumerate(((41, 42, 116, 128), (168, 29, 264, 107))):
        cv2.rectangle(wall, (left - 5, t - 5), (r + 5, b + 5), (42, 32, 29), -1)
        cv2.rectangle(wall, (left - 3, t - 3), (r + 3, b + 3), (155, 166, 199), 2)
        patch = wall[t:b, left:r]
        source = np.full_like(patch, (63, 77, 109))
        cv2.circle(source, (34, 32), 15, (191, 217, 165), -1)
        target = np.full_like(patch, (157, 108, 122))
        cv2.line(target, (10, 60), (67, 30), (18, 33, 68), 6)
        start = 9 + 2 * k
        if control == 'flash':
            target = source
        if control == 'direct':
            patch[:] = source if index < start else target
        elif control == 'short-insert':
            patch[:] = target if start <= index < start + 2 else source
        elif index < start:
            patch[:] = source
        elif index < start + 4:
            patch[:] = (29 + 29 * (index - start), 134, 187)
        else:
            patch[:] = target
    if not pan:
        return wall
    return cv2.warpAffine(wall, np.float32([[1, 0, -index], [0, 1, 0]]),
                          (320, 180), borderMode=cv2.BORDER_REFLECT)


@pytest.mark.parametrize('control', ['replacement', 'flash', 'short-insert', 'direct'])
def test_multiple_wall_pictures_and_returning_effects(control):
    detector = PanelReplacementDetector()
    times = [i / 30 + (.003 if i % 2 else 0) for i in range(26)]
    events = []
    for i, pts in enumerate(times):
        events.extend(detector.feed(pts, _wall(i, control)))
    cut = 1.3
    events.extend(detector.feed(cut, np.full((180, 320, 3), 233, np.uint8)))
    events.extend(detector.finish())
    windows = [(event['start'], event['end']) for event in events]
    if control in ('replacement', 'direct'):
        duration = 4 if control == 'replacement' else 1
        assert sorted(windows) == [(times[i], times[i + duration]) for i in (9, 11)]
        assert all(event['type'] == 'panel_replacement' for event in events)
        assert all(0 <= v <= 1 for event in events for v in event['region'])
        assert events[0]['region'][0] + events[0]['region'][2] < events[1]['region'][0]
        assert {times[9], times[11]} <= detector.continuous_boundaries
    else:
        assert windows == []
        assert detector.continuous_boundaries == set()
    assert cut not in detector.continuous_boundaries


def test_nested_frame_detections_report_one_picture(monkeypatch):
    # A rounded molding and the enclosed artwork can be tracked as two
    # rectangles, even though their changed pixels describe the same event.
    outer = (36, 37, 121, 133)
    inner = (43, 48, 109, 106)
    monkeypatch.setattr(scene_panel_events, '_frames', lambda *_: [inner, outer])
    detector = PanelReplacementDetector()
    events = []
    for i in range(25):
        events.extend(detector.feed(i / FPS, _wall(i, 'direct', pan=False)))
    events.extend(detector.finish())
    assert len(events) == 1
    assert events[0]['region'] == [36 / 320, 37 / 180, 85 / 320, 96 / 180]


def test_wall_texture_left_of_panel_survives_registration_crop():
    y, x = np.indices((180, 320))
    before = np.full((180, 320, 3), 124, np.uint8)
    before[:, :90] = np.where((x[:, :90] // 12 + y[:, :90] // 12) % 2, 51, 182)[..., None]
    shift = 8
    after = np.roll(before, shift, axis=1)
    after[:, 98:290] = 221
    old = scene_panel_events._Image(0, before, cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), 0, 0)
    new = scene_panel_events._Image(1 / FPS, after, cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), shift, 0)
    assert scene_panel_events._wall_survives(old, new, (90, 0, 282, 180))


def test_new_wall_during_two_replacements_keeps_the_real_cut(tmp_path):
    # The two pictures and their moldings survive the edit. Their surroundings
    # cut to a different, visibly textured room during the overlapping effects.
    frames = []
    detector = PanelReplacementDetector()
    events = []
    for i in range(30):
        old = _wall(i, 'replacement')
        if i >= 12:
            y, x = np.indices(old.shape[:2])
            alt = np.uint8([(202, 192, 44), (204, 53, 88), (40, 30, 110)])[(x // 18 + y // 15) % 3]
            for left, t, r, b in ((36, 37, 122, 134), (163, 24, 270, 113)):
                alt[t:b, left - i:r - i] = old[t:b, left - i:r - i]
            old = alt
        frames.append(old)
        events.extend(detector.feed(i / FPS, old))
    events.extend(detector.finish())
    assert 12 / FPS not in detector.continuous_boundaries
    assert all(not event['start'] < 12 / FPS <= event['end'] for event in events)
    path = write_frames(tmp_path / 'new-room.mp4', frames)
    assert 12 in [round(shot['start'] * FPS) for shot in detect_scene_index(path)]
