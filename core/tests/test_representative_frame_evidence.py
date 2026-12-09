"""Representative PTS survive persistence and stay strictly inside each shot interval."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import api
from app.config import reset_config
from app.main import app
from schemas import Shot, TimeRange
from tests.test_metadata import _create_test_video
from video.frame_sampler import sample_frames


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv('AUTO_SAVE_TO_LIBRARY', 'false')
    reset_config()
    with TestClient(app) as value:
        yield value


def analyze(client, path):
    assert client.post('/api/v1/video/import', json={'path': str(path)}).status_code == 200
    response = client.post('/api/v1/video/analyze', json={'mode': 'basic'})
    assert response.status_code == 200, response.text
    return response.json()['shots'][0]


def test_real_one_frame_shot_records_single_representative_timestamp(client, tmp_path):
    path = _create_test_video(tmp_path / 'one-frame.mp4', duration=1 / 24)
    shot = analyze(client, path)
    assert len(shot['frames']) == 1 and shot['frame_timestamps'] == [0]
    assert shot['ae_recipe'] == {}


def test_real_multiframe_shot_roundtrips_actual_times(client, tmp_path):
    path = _create_test_video(tmp_path / 'several-frames.mp4', duration=1)
    expected = [frame['timestamp'] for frame in sample_frames(path, 0, 1, 3)]
    shot = analyze(client, path)
    assert len(shot['frames']) == len(expected) > 1
    assert shot['frame_timestamps'] == expected
    assert len(set(expected)) == len(expected)
    assert all(shot['time']['start'] <= time < shot['time']['end'] for time in expected)
    metadata = shot['provider_versions']['representative_frames']
    assert metadata['timestamps'] == expected
    assert metadata['strategy'] == 'nearest-actual-pts-half-open-unique-v1'
    assert metadata['time_origin'] == 'source_video_seconds'
    saved = client.post('/api/v1/library/save')
    assert saved.status_code == 200, saved.text
    pid = saved.json()['project_id']
    library = api._get_library()
    archived = library.list_shots(pid)[0]
    assert archived.provider_versions['representative_frames']['timestamps'] == expected
    detail = client.get(f'/api/v1/library/shots/{archived.id}').json()
    assert detail['frame_timestamps'] == expected
    assert len(detail['frame_paths']) == len(detail['frame_timestamps'])
    assert 'frame_timestamps' not in {row[1] for row in library._conn.execute('PRAGMA table_info(shots)')}
    api.reset_project_state()
    assert client.post(f'/api/v1/library/projects/{pid}/load').status_code == 200
    loaded = client.get(f"/api/v1/shots/{shot['shot_id']}").json()
    assert loaded['frame_timestamps'] == expected
    exported = client.post('/api/v1/export/json').json()
    assert exported['data']['shots'][0]['frame_timestamps'] == expected
    assert json.loads(Path(exported['path']).read_text(encoding='utf-8'))['shots'][0]['frame_timestamps'] == expected


@pytest.mark.parametrize('timestamps', [[.1, .2], [.1, .1, .2], [0, .5, 1], [0, .5, float('nan')]])
def test_representative_timestamps_must_match_unique_in_range_frames(timestamps):
    with pytest.raises(ValidationError):
        Shot(
            shot_id='bad',
            time=TimeRange(start=0, end=1, duration=1),
            frames=['a.jpg', 'b.jpg', 'c.jpg'],
            frame_timestamps=timestamps,
        )


def test_old_shots_with_no_timestamp_metadata_remain_readable():
    old = Shot(shot_id='old', time=TimeRange(start=0, end=1, duration=1), frames=['legacy.jpg'])
    assert old.frame_timestamps == []
