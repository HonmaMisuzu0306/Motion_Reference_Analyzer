"""Audio/cuts/representative/CV frames must share a video-relative clock."""
import pytest

from audio.analyzer import analyze_audio
from selection.frames import iter_range_frames
from tests.test_audio import write_av_video
from video.decoder import extract_frame
from video.frame_sampler import sample_frames
from video.metadata import read_video_metadata
from video.scene_detect import detect_scenes


def test_nonzero_media_origin_keeps_cuts_frames_and_beats_aligned(tmp_path):
    source = write_av_video(tmp_path / 'shifted.mp4', origin=10)
    metadata = read_video_metadata(source)
    assert metadata['duration'] == pytest.approx(8, abs=.05)
    scenes = detect_scenes(source)
    assert [(s['start'], s['end']) for s in scenes] == [(0, 2), (2, 4), (4, 6), (6, 8)]
    audio = analyze_audio(source)
    assert all(0 <= time < 8 for time in audio.beat_times)
    assert min(abs(time - 2.5) for time in audio.beat_times) < .08
    # Relative second shot is bright. Seeking raw2s instead of raw12s picks dark first frame.
    representative = sample_frames(source, 2, 4)
    ranged = list(iter_range_frames(source, 2, 3.9))
    assert representative and ranged
    assert all(frame['image'].mean() > 200 for frame in representative)
    assert all(frame.image.mean() > 200 for frame in ranged)
    assert all(2 <= frame['timestamp'] <= 4 for frame in representative)
    assert all(2 <= frame.identity.actual_time <= 4 for frame in ranged)
    assert extract_frame(source, 2.5).mean() > 200


def test_playback_copy_normalizes_pts_without_changing_original_or_audio_offset(tmp_path):
    import av

    from video.playback import playback_source

    source = write_av_video(tmp_path / 'shifted.mp4', origin=10, offset=1.25)
    original = source.read_bytes()
    preview = playback_source(source, tmp_path / 'playback')
    assert preview != source and preview.exists()
    assert source.read_bytes() == original
    with av.open(str(preview)) as container:
        video = container.streams.video[0]
        assert float(video.start_time * video.time_base) == pytest.approx(0, abs=.001)
        assert float(video.duration * video.time_base) == pytest.approx(8, abs=.05)
    audio = analyze_audio(preview)
    assert next(p.time for p in audio.waveform if p.rms > .01) == pytest.approx(1.75, abs=.08)
    assert sample_frames(preview, 2, 4)[0]['image'].mean() > 200
    assert playback_source(source, tmp_path / 'playback') == preview
    normal = write_av_video(tmp_path / 'normal.mp4')
    assert playback_source(normal, tmp_path / 'playback') == normal
