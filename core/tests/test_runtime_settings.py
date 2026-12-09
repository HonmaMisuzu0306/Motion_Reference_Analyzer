import json

import pytest

from app.runtime_paths import RuntimePaths
from app.settings import SettingsStore
from schemas.settings import UserSettings


def test_settings_roundtrip_in_chinese_path(tmp_path):
    paths = RuntimePaths(data_root=tmp_path / "中文项目", legacy_root=tmp_path / "legacy")
    store = SettingsStore(paths)
    settings = UserSettings(
        dino_model_path=str(tmp_path / "中文模型" / "dinov2.onnx"),
    )
    assert store.save(settings) == settings
    assert store.load() == settings
    old_settings = {
        **settings.model_dump(mode="json"),
        "enable_motion_measurement": True,
        "beat_sync_tolerance_ms": "legacy",
        "qwen_model_id": "qwen3-vl:4b",
        "ollama_url": "http://127.0.0.1:11434",
    }
    paths.settings.write_text(json.dumps(old_settings), encoding="utf-8")
    loaded = store.load()
    assert loaded == settings
    assert "enable_motion_measurement" not in loaded.model_dump()
    assert "beat_sync_tolerance_ms" not in loaded.model_dump()
    assert "ollama_url" not in loaded.model_dump()
    original = paths.settings.read_bytes()
    with pytest.raises(ValueError):
        UserSettings(schema_version=99)
    assert paths.settings.read_bytes() == original


def test_corrupt_settings_does_not_silently_overwrite(tmp_path):
    paths = RuntimePaths(tmp_path, tmp_path / "legacy")
    paths.settings.write_text("{broken")
    with pytest.raises(ValueError, match="设置"):
        SettingsStore(paths).load()
    assert paths.settings.read_text() == "{broken"


def test_owned_instance_loads_persisted_settings_and_isolated_caches(tmp_path, monkeypatch):
    from app.config import get_config, reset_config

    data_root = tmp_path / "owned-data"
    monkeypatch.setenv("MRA_DATA_DIR", str(data_root))
    monkeypatch.setenv("MRA_INSTANCE_ID", "owned-test")
    monkeypatch.delenv("AUDIO_CACHE_DIR", raising=False)

    paths = RuntimePaths(data_root=data_root, legacy_root=tmp_path / "legacy")
    SettingsStore(paths).save(
        UserSettings(
            dino_model_path=str(tmp_path / "dinov2.onnx"),
        )
    )
    reset_config()
    config = get_config()
    assert config.dino_model_path == str(tmp_path / "dinov2.onnx")
    assert config.audio_cache_dir == paths.cache / "audio"
