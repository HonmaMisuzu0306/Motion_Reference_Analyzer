import json

from fastapi.testclient import TestClient

from app import api
from app.main import app
from schemas import Shot, TimeRange
from selection.static import StaticObservation, StaticVisionAnalysis
from tests.test_scene_motion import FPS, texture, write_frames
from vision.analyzer import ShotAnalyzer
from vision.cache import VisionCache
from vision.mock import MockVisionProvider


def result(label):
    return StaticVisionAnalysis(observations=StaticObservation(composition=label))


class RecordingProvider(MockVisionProvider):
    def __init__(self):
        super().__init__()
        self.batches = []
        self.singles = []
        self.missing = set()
        self.fail = set()

    def analyze_static_batch(self, items):
        ids = [shot_id for shot_id, _ in items]
        self.batches.append(ids)
        return {key: result('batch ' + key) for key in reversed(ids) if key not in self.missing}

    def analyze_static_frame(self, image, context):
        key = context['shot_id']
        self.singles.append(key)
        if key in self.fail:
            raise ValueError('cannot read this frame')
        return result('single ' + key)


def test_full_video_batches_only_consecutive_static_shots_and_reuses_each_result(tmp_path, monkeypatch):
    monkeypatch.setenv('VISION_PROVIDER', 'mock')
    monkeypatch.setenv('OCR_PROVIDER', 'mock')
    monkeypatch.setenv('VISION_STATIC_BATCH_SIZE', '4')
    provider = RecordingProvider()
    provider.missing = {'shot_002'}
    monkeypatch.setattr(api, 'create_vision_provider', lambda cfg: provider)
    boundaries = [0, 1, 2, 3, 4, 9, 10, 11, 12]
    path = write_frames(tmp_path / 'fast-edits.mp4', [texture(33 + i) for i in range(12)])
    monkeypatch.setattr(api, 'detect_scenes', lambda source: [
        dict(shot_id=f'shot_{i:03d}', start=a / FPS, end=b / FPS, duration=(b - a) / FPS)
        for i, (a, b) in enumerate(zip(boundaries, boundaries[1:]), 1)])
    with TestClient(app) as client:
        assert client.post('/api/v1/video/import', json={'path': str(path)}).status_code == 200
        for _ in range(2):
            response = client.post('/api/v1/video/analyze', json={'mode': 'full'})
            assert response.status_code == 200, response.text
            shots = response.json()['shots']
            assert len(shots) == 8
            assert shots[4]['motion']['type'] == 'push_in'
            for shot in shots[:4] + shots[5:]:
                key = shot['shot_id']
                mode = 'single' if key == 'shot_002' else 'batch'
                assert shot['observations']['composition'] == f'{mode} {key}'
                assert ('batch' in shot['provider_versions']['vision']['prompt_version']) == (mode == 'batch')
                assert shot['motion'] == {}
                assert shot['ae_recipe']['camera']['status'] == 'not_applicable'
    assert provider.batches == [['shot_001', 'shot_002', 'shot_003', 'shot_004'],
                                ['shot_006', 'shot_007', 'shot_008']]
    assert provider.singles == ['shot_002']


def test_partial_batch_retry_and_peer_cache_identity(tmp_path):
    provider = RecordingProvider()
    provider.missing = provider.fail = {'b'}
    shots = []
    for i, key in enumerate('abc'):
        image = tmp_path / 'shots' / key / 'one.jpg'
        image.parent.mkdir(parents=True)
        image.write_bytes(key.encode())
        shots.append(Shot(shot_id=key, time=TimeRange(start=i, end=i+1, duration=1),
                          frames=[image.name], frame_timestamps=[i]))
    cache = VisionCache(tmp_path / 'cache')
    info = provider.get_model_info()
    old_inputs = [(s.shot_id, s.frame_timestamps[0], tmp_path / 'shots' / s.shot_id / s.frames[0])
                  for s in shots]
    stale = cache.static_paths(old_inputs, 'source', info, 'static-batch-zh-v1')
    cache.write_static(stale['a'], result('unverified old batch'))

    def run(source='source', size=4):
        analyzer = ShotAnalyzer(provider, cache)
        return {shot.shot_id: analysis for shot, analysis, _ in analyzer.analyze_project(
            shots, tmp_path, '', source, info, size)}

    first = run()
    assert first['a'].observations.composition == 'batch a'
    assert first['b'].analysis_error
    provider.fail = set()
    assert run()['b'].observations.composition == 'single b'
    assert provider.batches == [['a', 'b', 'c']]
    assert provider.singles == ['b', 'b']
    assert not run()['a'].analysis_error
    assert provider.singles == ['b', 'b']
    # A changed peer invalidates a contextual batch answer; verified single b is still reusable.
    (tmp_path / 'shots' / 'c' / 'one.jpg').write_bytes(b'new pixels')
    assert run()['a'].observations.composition == 'batch a'
    assert provider.batches[-1] == ['a', 'c']
    count = len(provider.batches)
    actual_peers = [shots[0], shots[2]]
    entries = list(ShotAnalyzer(provider, cache).analyze_project(actual_peers, tmp_path, '', 'source', info, 4))
    assert len(provider.batches) == count
    assert all(entry[2]['batch_shot_ids'] == ['a', 'c'] for entry in entries)
    assert run()['a'].observations.composition == 'batch a'
    assert len(provider.batches) == count
    # Individual mode must never inherit a multi-image interpretation.
    assert run(size=1)['a'].observations.composition == 'single a'
    assert run(source='different source', size=1)['b'].observations.composition == 'single b'
    assert provider.singles[-3:] == ['a', 'b', 'c']


def test_static_cache_rejects_incomplete_records_and_replaced_model(tmp_path):
    image = tmp_path / 'shots' / 'a' / 'one.jpg'
    image.parent.mkdir(parents=True)
    image.write_bytes(b'picture')
    shot = Shot(shot_id='a', time=TimeRange(start=0, end=1, duration=1),
                frames=[image.name], frame_timestamps=[0])
    provider = RecordingProvider()
    cache = VisionCache(tmp_path / 'cache')
    analyzer = ShotAnalyzer(provider, cache)

    def run(digest):
        info = {**provider.get_model_info(), 'digest': digest}
        return next(analyzer.analyze_project([shot], tmp_path, '', 'source', info, 1))[1]

    assert run('first').observations.composition == 'single a'
    path, = cache.cache_dir.glob('static-*.json')
    stored = json.loads(path.read_text(encoding='utf-8'))
    stored['observations'] = {}
    path.write_text(json.dumps(stored), encoding='utf-8')
    assert run('first').observations.composition == 'single a'
    assert run('second').observations.composition == 'single a'
    assert run('second').observations.composition == 'single a'
    assert provider.singles == ['a'] * 3


def test_empty_static_answer_never_enters_cache(tmp_path):
    image = tmp_path / 'shots' / 'a' / 'one.jpg'
    image.parent.mkdir(parents=True)
    image.write_bytes(b'image')
    shot = Shot(shot_id='a', time=TimeRange(start=0, end=1, duration=1),
                frames=[image.name], frame_timestamps=[0])
    provider = RecordingProvider()
    cache = VisionCache(tmp_path / 'cache')
    provider.analyze_static_frame = lambda image, context: {}
    _, analysis, _ = next(ShotAnalyzer(provider, cache).analyze_project(
        [shot], tmp_path, '', 'source', provider.get_model_info(), 1))
    assert analysis.analysis_error
    assert not list(cache.cache_dir.glob('static-*.json'))
