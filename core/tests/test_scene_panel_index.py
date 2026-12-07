"""The same overlapping local picture intervals survive browsing, analysis and reopening."""
import json
from collections import OrderedDict

from fastapi.testclient import TestClient

from app import scene_api
from app.main import app
from app.runtime_paths import get_runtime_paths
from selection.models import SelectionRequest
from selection.pipeline import run_selection
from tests.test_scene_browsing import import_video, index
from tests.test_scene_motion import FPS, write_frames
from tests.test_scene_panel_events import _wall
from tests.test_selection_pipeline import snapshot


def test_overlapping_picture_events_survive_all_product_paths(tmp_path, monkeypatch):
    path = write_frames(tmp_path / 'framed.mp4', [_wall(i, 'replacement') for i in range(26)])
    monkeypatch.setattr(scene_api, '_recent', OrderedDict())
    client = TestClient(app)
    identity = import_video(client, path)
    browsing = index(client, identity)
    browsing.raise_for_status()
    scene, = browsing.json()['scenes']
    panels = scene['panel_events']
    assert [(round(e['start'] * FPS), round(e['end'] * FPS)) for e in panels] == [(9, 13), (11, 15)]

    cache, = (get_runtime_paths().cache / 'scene-index').rglob('*.json')
    cold = json.loads(cache.read_bytes())
    assert cold['panel_events'] == panels
    scene_api._recent.clear()
    with monkeypatch.context() as patch:
        def unexpected(*args, **kwargs):
            raise AssertionError('The complete index should survive a cold read')
        patch.setattr(scene_api, 'detect_scenes', unexpected)
        assert index(client, identity).json() == browsing.json()
    cold['panel_events'][0]['region'] = [0.9, 0.9, 2, -3]
    cache.write_text(json.dumps(cold), encoding='utf-8')
    scene_api._recent.clear()
    assert index(client, identity).json() == browsing.json()

    local = run_selection(snapshot(tmp_path, path, SelectionRequest(kind='clip', start=0, end=26 / FPS)),
                          lambda *args: None)
    assert local['panel_events'] == panels
    assert len(local['shots']) == 1
    analyzed = client.post('/api/v1/video/analyze', json={'mode': 'basic'})
    analyzed.raise_for_status()
    assert analyzed.json()['shots'][0]['provider_versions']['panel_events'] == panels
    saved = client.post('/api/v1/project/save')
    saved.raise_for_status()
    client.post(f"/api/v1/library/projects/{saved.json()['project_id']}/load").raise_for_status()
    assert client.get('/api/v1/shots').json()['shots'][0]['provider_versions']['panel_events'] == panels
