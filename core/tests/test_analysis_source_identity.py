import pytest
from fastapi.testclient import TestClient

from app import api
from app.config import reset_config
from schemas.audio import AudioAnalysis


@pytest.fixture
def client(monkeypatch, tmp_path, sample_video):
    monkeypatch.setenv('AUTO_SAVE_TO_LIBRARY', 'false')
    reset_config()
    from app.main import app
    source = tmp_path / 'source.mp4'
    source.write_bytes(sample_video.read_bytes())
    value = TestClient(app)
    assert value.post('/api/v1/video/import', json={'path': str(source)}).status_code == 200
    return value, source


def test_replaced_import_cannot_be_analyzed_with_stale_metadata(client):
    value, source = client
    source.write_bytes(b'replaced')
    response = value.post('/api/v1/video/analyze', json={'mode': 'basic'})
    assert response.status_code == 409
    assert '重新导入' in response.json()['detail']


def test_changed_source_does_not_publish_analysis_or_library(client, monkeypatch):
    value, source = client

    def changed(video_path, force=False, *, project=None):
        source.write_bytes(b'changed after decoding')
        result = AudioAnalysis(status='no_audio', message='视频无音轨')
        if project is not None:
            project.audio = result
        return result

    monkeypatch.setattr(api, '_analyze_project_audio', changed)
    response = value.post('/api/v1/video/analyze', json={'mode': 'basic'})
    assert response.status_code == 409
    assert '未发布' in response.json()['detail']
    assert api._get_library().list_projects() == []
    assert api._project_state.analysis_status == 'error'
    assert api._project_state.progress.stage == 'saving'


def test_multiple_shots_share_one_verified_content_identity(client, monkeypatch):
    value, _ = client
    calls = []
    real_hash = api.video_hash

    def count(path):
        calls.append(path)
        return real_hash(path)

    monkeypatch.setattr(api, 'video_hash', count)
    monkeypatch.setattr(api, 'detect_scenes', lambda path: [
        {'shot_id': f'shot_{i + 1:03d}', 'start': i, 'end': i + 1, 'duration': 1} for i in range(4)])
    response = value.post('/api/v1/video/analyze', json={'mode': 'basic'})
    assert response.status_code == 200, response.text
    assert len(calls) == 2  # once before analysis, once before publishing
