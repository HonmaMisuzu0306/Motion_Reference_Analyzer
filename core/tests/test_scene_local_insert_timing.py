"""Streaming behavior at the handoff from local evidence to scene boundaries."""

import numpy as np
import pytest

from selection.media import detect_range_scenes
from tests.test_scene_motion import FPS, write_frames
from video import scene_features as scene
from video.scene_detect import detect_scene_index, detect_scenes


def _evidence(monkeypatch, regions, episodes):
    box = (24, 24, 48, 48)
    region_calls, confirmation_calls = [], []

    def region(before, current, threshold):
        pair = (before.time, current.time)
        region_calls.append(pair)
        return box if pair in regions else None

    def confirms(before, first, last, after, candidate_box):
        assert candidate_box == box
        episode = (before.time, first.time, last.time, after.time)
        confirmation_calls.append(episode)
        return episode in episodes

    monkeypatch.setattr(scene, 'local_insert_region', region, raising=False)
    monkeypatch.setattr(scene, 'confirms_local_insert', confirms, raising=False)
    return region_calls, confirmation_calls


def _frame(color=40):
    return np.full((64, 80, 3), color, dtype=np.uint8)


@pytest.mark.parametrize('strong_exit', [False, True])
def test_one_frame_local_insert_merges_with_existing_boundary(monkeypatch, strong_exit):
    before, inserted, after = 0, .04, .08
    regions = [(before, inserted), (inserted, after)]
    region_calls, confirmation_calls = _evidence(
        monkeypatch, regions, [(before, inserted, inserted, after)])
    detector = scene.SceneBoundaryDetector()
    assert detector.push(before, _frame()) == []
    assert detector.push(inserted, _frame()) == []

    output = detector.push(after, _frame(220) if strong_exit else _frame())
    assert inserted in output
    assert output + detector.finish() == [inserted, after]
    assert detector.finish() == []
    assert confirmation_calls == [(before, inserted, inserted, after)]
    assert region_calls.count((inserted, after)) == (0 if strong_exit else 1)


@pytest.mark.parametrize('last_time, counted', [(10.14, True), (10.141, False)])
def test_two_frame_insert_uses_presentation_duration(monkeypatch, last_time, counted):
    before, first, last, after = 10, 10.04, 10.081, last_time
    _, confirmation_calls = _evidence(
        monkeypatch, [(before, first), (last, after)], [(before, first, last, after)])
    detector = scene.SceneBoundaryDetector()
    assert detector.push(before, _frame()) == []
    assert detector.push(first, _frame()) == []
    assert detector.push(last, _frame()) == []
    cuts = detector.push(after, _frame()) + detector.finish()
    assert cuts == ([first, after] if counted else [])
    assert ((before, first, last, after) in confirmation_calls) is counted


@pytest.mark.parametrize('missing', ['before', 'after'])
def test_detector_requires_observed_neighbors_inside_its_range(monkeypatch, missing):
    before, first, last, after = 1, 1.03, 1.07, 1.1
    _, confirmation_calls = _evidence(
        monkeypatch, [(before, first), (last, after)], [(before, first, last, after)])
    detector = scene.SceneBoundaryDetector()
    times = [first, last, after] if missing == 'before' else [before, first, last]
    assert [cut for time in times for cut in detector.push(time, _frame())] == []
    assert detector.finish() == []
    assert (before, first, last, after) not in confirmation_calls


def test_one_unpaired_local_change_does_not_invent_a_short_insert(monkeypatch):
    before, middle, after = 0, .035, .07
    _evidence(monkeypatch, [(middle, after)], [(before, middle, middle, after)])
    detector = scene.SceneBoundaryDetector()
    cuts = [cut for time in (before, middle, after) for cut in detector.push(time, _frame())]
    assert cuts + detector.finish() == []


def test_partial_return_of_a_moving_shape_does_not_publish_half_an_insert(monkeypatch):
    left, right = (24, 24, 48, 48), (28, 24, 52, 48)
    assert scene.same_insert_location(left, right)
    monkeypatch.setattr(scene, 'local_insert_region', lambda a, b, threshold: left if a.time == 0 else right)
    monkeypatch.setattr(scene, 'confirms_local_insert', lambda a, b, c, d, box: box == left)
    detector = scene.SceneBoundaryDetector()
    cuts = [cut for time in (0, .04, .08) for cut in detector.push(time, _frame())]
    assert cuts + detector.finish() == []


def test_overlapping_local_evidence_does_not_repeat_a_boundary(monkeypatch):
    before, first, last, after = 0, .03, .06, .09
    _evidence(monkeypatch, [(before, first), (first, last), (last, after)],
              [(before, first, first, last), (before, first, last, after)])
    detector = scene.SceneBoundaryDetector()
    cuts = [cut for time in (before, first, last, after) for cut in detector.push(time, _frame())]
    assert cuts + detector.finish() == [first, last, after]


def test_earlier_held_pose_cut_precedes_new_local_cuts(monkeypatch):
    before, hard, inserted, after = 0, .03, .06, .09
    _evidence(monkeypatch, [(hard, inserted), (inserted, after)],
              [(hard, inserted, inserted, after)])
    # Keep the older hard-cut candidate pending across the identical pictures.
    monkeypatch.setattr(scene._Pair, 'light', property(
        lambda pair: object() if pair.current.time == hard else None))
    detector = scene.SceneBoundaryDetector()
    cuts = detector.push(before, _frame())
    for time in (hard, inserted, after, .12):
        cuts.extend(detector.push(time, _frame(210)))
    assert cuts + detector.finish() == [hard, inserted, after]


def test_local_entry_precedes_middle_normal_cut(monkeypatch):
    before, first, middle, after = 0, .03, .06, .09
    _evidence(monkeypatch, [(before, first), (middle, after)],
              [(before, first, middle, after)])
    detector = scene.SceneBoundaryDetector()
    cuts = [
        cut
        for time, color in [(before, 40), (first, 40), (middle, 210), (after, 210)]
        for cut in detector.push(time, _frame(color))
    ]
    assert cuts + detector.finish() == [first, middle, after]


def test_product_entry_points_observe_local_insert_and_half_open_limit(tmp_path, monkeypatch):
    before, inserted, after = 0, 1 / FPS, 2 / FPS
    _evidence(monkeypatch, [(before, inserted), (inserted, after)],
              [(before, inserted, inserted, after)])
    path = write_frames(tmp_path / 'local-insert.mp4', [_frame()] * 18)

    assert [shot['start'] for shot in detect_scene_index(path)[1:]] == [inserted, after]
    full_context = detect_range_scenes(path, 0, 3 / FPS, transition_events=[])
    assert [shot.start for shot in full_context[1:]] == [inserted, after]
    assert len(detect_range_scenes(path, 0, after, transition_events=[])) == 1
    assert [shot['start'] for shot in detect_scenes(path, min_shot_duration=.07)[1:]] == [after]

    checks = 0

    def cancel():
        nonlocal checks
        checks += 1
        if checks == 2:
            raise RuntimeError('cancelled')

    with pytest.raises(RuntimeError, match='cancelled'):
        detect_scene_index(path, check_current=cancel)
