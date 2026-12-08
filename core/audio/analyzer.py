"""Whole-video waveform and beat detection using real decoded audio."""
import logging
from importlib.metadata import version
from pathlib import Path

import numpy as np

from audio.cache import AudioCache, source_digest
from audio.decoder import decode_audio
from schemas.audio import INSUFFICIENT_BEATS_MESSAGE, WHOLE_AUDIO_METHOD, AudioAnalysis, AudioPoint

METHOD = WHOLE_AUDIO_METHOD


def _source_identity(path: Path) -> str:
    try:
        return source_digest(path)
    except OSError as exc:
        raise ValueError(f'无法读取音频源文件内容，未发布结果或写入缓存: {exc}') from exc


def _verify_source(path: Path, expected: str) -> None:
    if _source_identity(path) != expected:
        raise ValueError('音频分析期间源文件内容已改变，未发布结果或写入缓存，请重新分析')


def analyze_audio(path: Path, *, sample_rate: int = 22050, hop_length: int = 256,
                  max_duration: float = 1800, cache: AudioCache | None = None,
                  force: bool = False) -> AudioAnalysis:
    result = AudioAnalysis(sample_rate=sample_rate, hop_length=hop_length)
    try:
        path = Path(path)
        source_hash = _source_identity(path)
        result.library_version = version('librosa')
        key = None
        if cache:
            key = cache.key(path, source_hash=source_hash, method=WHOLE_AUDIO_METHOD, library=result.library_version,
                            sample_rate=sample_rate, hop_length=hop_length, max_duration=max_duration)
            if not force and (cached := cache.get(key)):
                _verify_source(path, source_hash)
                return cached
        decoded = decode_audio(path, sample_rate, max_duration)
        result.audio_start = decoded.audio_start
        result.video_origin = decoded.video_origin
        result.stream_index = decoded.stream_index
        result.duration = len(decoded.samples) / sample_rate
        if decoded.stream_index is None:
            result.status, result.message = 'no_audio', '视频无音轨'
        else:
            y = decoded.samples
            # Limit the number of waveform points sent to the timeline.
            step = max(1, int(np.ceil(len(y) / 800)))
            result.waveform = [AudioPoint(time=i / sample_rate,
                                         rms=float(np.sqrt(np.mean(y[i:i + step] ** 2))))
                               for i in range(0, len(y), step)]
            if len(y) < 2048:
                result.status, result.message = 'insufficient', INSUFFICIENT_BEATS_MESSAGE
            elif float(np.max(np.abs(y))) < 1e-5:
                result.status, result.message = 'silent', '音轨为静音，未检测到节拍'
            else:
                import librosa

                envelope = librosa.onset.onset_strength(y=y, sr=sample_rate, hop_length=hop_length)
                tempo, beats = librosa.beat.beat_track(onset_envelope=envelope, sr=sample_rate,
                                                      hop_length=hop_length, units='time')
                result.beat_times = sorted(set(round(float(t), 6) for t in beats if 0 <= t < result.duration))
                bpm = float(np.asarray(tempo).reshape(-1)[0])
                if len(result.beat_times) >= 3 and bpm > 0:
                    result.tempo_bpm = round(bpm, 3)
                    intervals = np.diff(result.beat_times)
                    result.beat_regularity = round(float(np.clip(1 - np.std(intervals) / np.mean(intervals), 0, 1)), 3)
                    result.status = 'ok'
                else:
                    result.beat_times = []
                    result.status, result.message = 'insufficient', INSUFFICIENT_BEATS_MESSAGE
        # Whole-media checks are once per audio request, never once per shot.
        # The same guard is required when caching is disabled or forced.
        _verify_source(path, source_hash)
        if cache and key:
            try:
                cache.set(key, result)
            except OSError as exc:
                logging.getLogger(__name__).warning('Audio cache write failed: %s', exc)
    except Exception as exc:
        result = AudioAnalysis(status='error', message=f'音频分析失败: {exc}',
                               sample_rate=sample_rate, hop_length=hop_length)
    return result
