"""Product scene browsing keeps a logical cut and the complete transition range."""
import json
from collections import OrderedDict

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import scene_api
from app.main import app
from app.runtime_paths import get_runtime_paths
from selection.media import detect_range_scenes
from selection.models import SelectionRequest
from selection.pipeline import run_selection
from tests.test_scene_browsing import import_video, index
from tests.test_scene_light_transition import light_field, overlay
from tests.test_scene_motion import FPS, texture, write_frames
from tests.test_scene_transition_profile import linear_blend
from tests.test_selection_pipeline import snapshot
from video.scene_detect import detect_scenes


def wipe_video(path):
    a, b = texture(), texture(76)
    frames = [a] * 12
    for alpha in (.2, .4, .6, .8):
        image = a.copy()
        image[:, :round(image.shape[1] * alpha)] = b[:, :round(image.shape[1] * alpha)]
        frames.append(image)
    return write_frames(path, frames + [b] * 12)


def test_transition_aware_entry_points_fold_a_fast_wipe_once(tmp_path):
    path = wipe_video(tmp_path / 'wipe.mp4')
    full_events, range_events = [], []
    full = detect_scenes(path, transition_events=full_events)
    selected = detect_range_scenes(path, 0, 28 / FPS, transition_events=range_events)
    assert [shot['start'] for shot in full[1:]] == pytest.approx([14 / FPS])
    assert [shot.start for shot in selected[1:]] == pytest.approx([14 / FPS])
    assert full_events == range_events
    assert len(full_events) == 1
    event = full_events[0]
    assert event.keys() == {'kind', 'start', 'end', 'cut'}
    assert event['kind'] == 'transition'
    assert [event['start'], event['end'], event['cut']] == pytest.approx([12 / FPS, 16 / FPS, 14 / FPS])
    assert full[1]['transition_in'] == event


def test_same_content_nonlinear_exposure_flash_does_not_create_shots(tmp_path):
    a = texture()
    flash = [cv2.addWeighted(a, 1 - alpha, np.full_like(a, 255), alpha, 0)
             for alpha in (.2, .8, 1, .8, .2)]
    path = write_frames(tmp_path / 'flash.mp4', [a] * 12 + flash + [a] * 12)
    events = []
    assert len(detect_scenes(path, transition_events=events)) == 1
    assert len(events) == 1 and events[0]['kind'] == 'flash' and events[0]['cut'] is None


@pytest.mark.parametrize('example', ['light', 'mixed'])
def test_scene_index_returns_the_same_interval_shape_for_varied_effects(tmp_path, example):
    a, b = texture(), texture(76)
    if example == 'mixed':
        frames = [linear_blend(a, b, alpha) for alpha in (.15, .25, .40, .55, .70, .82, .92)]
    else:
        field = light_field(a)
        levels = (.2, .45, .75, 1, .75, .45, .2)
        frames = [overlay(a if i <= 3 else b, field, value, 'screen') for i, value in enumerate(levels)]
    path = write_frames(tmp_path / 'example.mp4', [a] * 12 + frames + [b] * 12)
    events = []
    scenes = detect_scenes(path, transition_events=events)
    assert len(scenes) == 2
    assert scenes[1]['transition_in'] == events[0] == {
        'kind': 'transition', 'start': 12 / FPS, 'end': 19 / FPS, 'cut': 15 / FPS,
    }


def test_transition_metadata_survives_a_cold_scene_index(tmp_path, monkeypatch):
    monkeypatch.setattr(scene_api, '_recent', OrderedDict())
    client = TestClient(app)
    identity = import_video(client, wipe_video(tmp_path / 'wipe.mp4'))
    first = index(client, identity)
    first.raise_for_status()
    scenes = first.json()['scenes']
    assert len(scenes) == 2
    assert scenes[1]['transition_in']['kind'] == 'transition'
    monkeypatch.setattr(scene_api, '_recent', OrderedDict())
    monkeypatch.setattr(scene_api, 'detect_scenes', lambda *a, **k: pytest.fail('persistent index lost'))
    assert index(client, identity).json() == first.json()


def test_scene_index_repairs_invalid_cached_transition_boundary(tmp_path, monkeypatch):
    monkeypatch.setattr(scene_api, '_recent', OrderedDict())
    client = TestClient(app)
    identity = import_video(client, wipe_video(tmp_path / 'wipe.mp4'))
    response = index(client, identity)
    response.raise_for_status()
    (path,) = (get_runtime_paths().cache / 'scene-index').rglob('*.json')
    saved = json.loads(path.read_bytes())
    saved['transitions'][0]['start'] = -1
    path.write_text(json.dumps(saved), encoding='utf-8')
    scene_api._recent.clear()
    restored = index(client, identity)
    restored.raise_for_status()
    assert restored.json() == response.json()


def test_basic_analysis_saves_the_same_transition_boundary_as_browsing(tmp_path, monkeypatch):
    monkeypatch.setattr(scene_api, '_recent', OrderedDict())
    client = TestClient(app)
    identity = import_video(client, wipe_video(tmp_path / 'wipe.mp4'))
    browsing = index(client, identity)
    browsing.raise_for_status()
    event = browsing.json()['scenes'][1]['transition_in']
    assert event['kind'] == 'transition'
    analyzed = client.post('/api/v1/video/analyze', json={'mode': 'basic'})
    analyzed.raise_for_status()
    assert analyzed.json()['shots'][1]['provider_versions']['scene_transition_in'] == event
    saved = client.post('/api/v1/project/save')
    saved.raise_for_status()
    restored = client.post(f"/api/v1/library/projects/{saved.json()['project_id']}/load")
    restored.raise_for_status()
    assert client.get('/api/v1/shots').json()['shots'][1]['provider_versions']['scene_transition_in'] == event


def test_clip_analysis_preserves_only_the_transition_boundary(tmp_path):
    path = wipe_video(tmp_path / 'wipe.mp4')
    job = snapshot(tmp_path, path, SelectionRequest(kind='clip', start=0, end=28 / FPS))
    result = run_selection(job, lambda *args: None)
    assert len(result['shots']) == 2
    event, = result['scene_transitions']
    assert event.keys() == {'kind', 'start', 'end', 'cut'}
    assert event['kind'] == 'transition'
    assert event['cut'] == result['shots'][1]['time']['start']


def test_incomplete_transition_uses_only_the_selected_half_open_range(tmp_path):
    path = wipe_video(tmp_path / 'wipe.mp4')
    events = []
    ranges = detect_range_scenes(path, 0, 16 / FPS, transition_events=events)
    original = detect_range_scenes(path, 0, 16 / FPS)
    assert events == []
    assert ranges == original
