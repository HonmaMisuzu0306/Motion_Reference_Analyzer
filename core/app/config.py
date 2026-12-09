import os
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.runtime_paths import get_runtime_paths


class AppConfig(BaseSettings):
    """应用配置，支持通过环境变量覆盖。"""

    model_config = SettingsConfigDict(
        env_file=None if __import__("os").environ.get("MRA_INSTANCE_ID") else ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    auto_save_to_library: bool = True
    dino_model_path: str = ""

    audio_cache_dir: Path = Path(__file__).parent.parent.parent / "output" / "audio_cache"
    audio_sample_rate: int = Field(default=22050, ge=8000, le=48000)
    audio_hop_length: int = Field(default=256, ge=64, le=2048)
    audio_max_duration: float = Field(default=1800, gt=0, le=7200)


_config: AppConfig | None = None


def get_config() -> AppConfig:
    """获取全局应用配置（单例）。"""
    global _config
    if _config is None:
        _config = AppConfig()
        paths = get_runtime_paths()
        if paths.settings.is_file() or os.environ.get("MRA_INSTANCE_ID"):
            from app.settings import SettingsStore

            settings = SettingsStore(paths).load()
            _config.dino_model_path = settings.dino_model_path
        if paths.data_root != Path(__file__).resolve().parents[2] / "output":
            if "AUDIO_CACHE_DIR" not in os.environ:
                _config.audio_cache_dir = paths.cache / "audio"
    return _config


def reset_config() -> None:
    """重置配置单例，主要用于测试。"""
    global _config
    _config = None
