"""Every test gets a temporary Library; regression runs never write the user's archive."""
import pytest

from app import api
from app.config import reset_config
from db.connection import get_db_path, set_db_path


@pytest.fixture(scope='session')
def sample_video(tmp_path_factory):
    """Generate real media for API tests without relying on an untracked sample file."""
    from tests.test_metadata import _create_test_video

    return _create_test_video(tmp_path_factory.mktemp('media') / 'sample.mp4', duration=5)


@pytest.fixture(autouse=True)
def isolated_library(tmp_path, monkeypatch):
    previous = get_db_path()
    api.reset_library()
    api.reset_project_state()
    reset_config()
    monkeypatch.setenv('MRA_DATA_DIR', str(tmp_path / 'output'))
    monkeypatch.setenv('AUDIO_CACHE_DIR', str(tmp_path / 'audio_cache'))
    monkeypatch.setattr(api, 'OUTPUT_DIR', tmp_path / 'output')
    set_db_path(tmp_path / 'isolated_library.db')
    yield
    api.reset_library()
    api.reset_project_state()
    reset_config()
    set_db_path(previous)


@pytest.fixture(autouse=True)
def scene_engine_without_local_model(monkeypatch):
    """Synthetic backend tests must give the same results on machines without the model."""
    monkeypatch.setenv('MRA_SCENE_ENGINE', 'fallback')
