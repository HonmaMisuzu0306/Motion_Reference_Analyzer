from pathlib import Path

from app.config import AppConfig
from selection.frames import locate_frame
from selection.models import JobSnapshot, SelectionRequest
from selection.pipeline import run_selection
from tests.test_audio import write_av_video
from tests.test_selection_frames import write_vfr


def snapshot(tmp_path, path, request):
    config = AppConfig(
        audio_cache_dir=tmp_path / 'audio_cache',
    )
    return JobSnapshot(
        1,
        path,
        locate_frame(path, 0).identity.source_hash,
        request,
        config,
        'record',
        tmp_path / 'assets',
    )


def test_static_frame_saves_exact_frame_without_temporal_fields(tmp_path):
    path = write_av_video(tmp_path / 'source.mp4', duration=1)
    identity = locate_frame(path, .1).identity
    request = SelectionRequest(kind='frame', frame=identity, preview_token='bound')
    result = run_selection(snapshot(tmp_path, path, request), lambda *args: None)
    assert result['kind'] == 'frame' and result['time']['pts'] == identity.pts
    assert result['time']['actual_time'] == 2 / 24
    assert result['frame']['image'] == 'frame.png'
    assert (tmp_path / 'assets/frame.png').exists()
    assert 'audio' not in result and 'shots' not in result


def test_clip_splits_scenes_and_omits_removed_motion_and_recipe(tmp_path):
    path = write_av_video(tmp_path / 'source.mp4', duration=2, cuts=(1,))
    request = SelectionRequest(kind='clip', start=.2, end=1.8)
    result = run_selection(snapshot(tmp_path, path, request), lambda *args: None)
    assert 'cv' not in result['versions']
    assert 'recipe' not in result['versions']
    assert [(s['time']['start'], s['time']['end']) for s in result['shots']] == [(.2, 1), (1, 1.8)]
    for shot in result['shots']:
        assert shot['measured_motion']['trajectory_status'] == 'not_measured'
        assert shot['measured_motion']['sample_count'] == 0
        assert shot['ae_recipe'] == {}


def test_clip_retains_source_coordinates_and_audio_waveform(tmp_path):
    path = write_av_video(tmp_path / 'source.mp4', duration=4, cuts=(1, 2, 3))
    request = SelectionRequest(kind='clip', start=.9, end=3.1)
    result = run_selection(
        snapshot(tmp_path, path, request),
        lambda *args: None,
    )
    assert [(s['time']['start'], s['time']['end']) for s in result['shots']] == [(.9, 1), (1, 2), (2, 3), (3, 3.1)]
    assert 'rhythm_summary' not in result
    assert result['audio']['waveform'] and result['audio']['onset_times'] == []
    assert result['audio']['tempo_bpm'] is None and result['audio']['beat_times'] == []
    for shot in result['shots']:
        assert 'rhythm' not in shot and 'timing' not in shot['ae_recipe']
        assert all(shot['time']['start'] <= f['actual_time'] < shot['time']['end'] for f in shot['frame_identities'])
        assert all(Path(tmp_path / 'assets/shots' / shot['shot_id'] / f).exists() for f in shot['frames'])


def test_one_real_frame_in_clip_saves_single_identity(tmp_path):
    path = write_av_video(tmp_path / 'short.mp4', duration=1)
    result = run_selection(
        snapshot(
            tmp_path,
            path,
            SelectionRequest(kind='clip', start=.01, end=.06),
        ),
        lambda *args: None,
    )
    shot = result['shots'][0]
    assert len(shot['frame_identities']) == 1
    assert shot['ae_recipe'] == {}


def test_two_actual_vfr_frames_in_selected_shot_keep_exact_times(tmp_path):
    path = write_vfr(tmp_path / 'sparse.mp4', levels=(20, 22, 220))
    # Both PTS 0 and .04 lie inside the range; the .11 picture is outside.
    request = SelectionRequest(kind='clip', start=0, end=.11)
    result = run_selection(
        snapshot(tmp_path, path, request),
        lambda *args: None,
    )
    shot, = result['shots']
    assert [frame['actual_time'] for frame in shot['frame_identities']] == [0, .04]
