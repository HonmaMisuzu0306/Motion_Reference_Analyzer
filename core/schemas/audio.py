"""Waveform and estimated beat positions on the source video clock."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

WHOLE_AUDIO_METHOD = 'librosa-beat-v3-video-clock'
INSUFFICIENT_BEATS_MESSAGE = '未检测到足够节拍'


def normalize_audio_payload(value):
    """Clean the audio overview read from historical analysis records."""
    if not isinstance(value, dict) or not value:
        return value
    value = {**value, 'onset_times': []}
    if value.get('status') == 'ok':
        value['message'] = ''
    elif value.get('status') == 'insufficient':
        value['message'] = INSUFFICIENT_BEATS_MESSAGE
    return value


def without_cut_timing(recipe: dict) -> dict:
    timing = recipe.get('timing') if isinstance(recipe, dict) else None
    if isinstance(timing, dict) and (
        timing.get('notes') == 'Measured cut alignment against estimated beats; not a claim about author intent.'
        or {'nearest_beat', 'nearest_onset', 'beat_sync'}.intersection(timing)
    ):
        return {key: value for key, value in recipe.items() if key != 'timing'}
    return recipe


class AudioPoint(BaseModel):
    time: float = Field(ge=0, allow_inf_nan=False)
    rms: float = Field(ge=0, allow_inf_nan=False)


class AudioAnalysis(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    status: Literal['pending', 'ok', 'no_audio', 'silent', 'insufficient', 'error'] = 'pending'
    message: str = ''
    method: str = WHOLE_AUDIO_METHOD
    library_version: str = ''
    sample_rate: int = 22050
    hop_length: int = 256
    duration: float = Field(default=0, ge=0)
    audio_start: float = 0
    video_origin: float = 0
    stream_index: int | None = None
    tempo_bpm: float | None = Field(default=None, gt=0)
    beat_times: list[float] = Field(default_factory=list)
    onset_times: list[float] = Field(default_factory=list, description='Retained as an empty compatibility field')
    beat_regularity: float = Field(default=0, ge=0, le=1,
                                 description='Inter-beat regularity heuristic, not probability')
    waveform: list[AudioPoint] = Field(default_factory=list)
    cache_hit: bool = False

    @model_validator(mode='before')
    @classmethod
    def normalize_audio(cls, value):
        return normalize_audio_payload(value)
