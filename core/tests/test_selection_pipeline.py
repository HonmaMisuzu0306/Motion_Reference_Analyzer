from dataclasses import replace
from pathlib import Path

import pytest

from app.config import AppConfig
from selection import pipeline
from selection.frames import locate_frame
from selection.models import JobSnapshot, SelectionRequest
from selection.pipeline import run_selection
from selection.static import STATIC_PROMPT_VERSION, StaticObservation, StaticVisionAnalysis
from tests.test_audio import write_av_video
from tests.test_scene_motion import FPS, texture, write_frames
from tests.test_selection_frames import write_vfr
from vision.analyzer import ShotAnalyzer
from vision.mock import MockVisionProvider


def snapshot(tmp_path, path, request):
    config = AppConfig(vision_provider='mock', ocr_provider='mock',
                       vision_cache_dir=tmp_path / 'cache', ocr_cache_dir=tmp_path / 'ocr',
                       typography_cache_dir=tmp_path / 'typography')
    return JobSnapshot(1, path, locate_frame(path, 0).identity.source_hash, request, config, 'record', tmp_path / 'assets')


def test_whole_video_batch_size_does_not_invalidate_an_independent_selection(tmp_path, monkeypatch):
    path = write_av_video(tmp_path / 'source.mp4', duration=1)
    request = SelectionRequest(kind='frame', frame=locate_frame(path, .1).identity, preview_token='bound')
    job = snapshot(tmp_path, path, request)
    before = run_selection(job, lambda *args: None)
    job.config.vision_static_batch_size = 4

    def unexpected(*args):
        raise AssertionError('the previously verified selection should still be cached')

    monkeypatch.setattr(MockVisionProvider, 'analyze_static_frame', unexpected)
    assert run_selection(job, lambda *args: None)['frame'] == before['frame']


def test_static_frame_has_exact_evidence_and_no_temporal_conclusions(tmp_path, monkeypatch):
    path = write_av_video(tmp_path / 'source.mp4', duration=1)
    identity = locate_frame(path, .1).identity
    request = SelectionRequest(kind='frame', frame=identity, preview_token='bound')

    def temporal_called(*args, **kwargs):
        raise AssertionError('static analysis called temporal shot pipeline')

    monkeypatch.setattr(ShotAnalyzer, 'analyze', temporal_called)
    result = run_selection(snapshot(tmp_path, path, request), lambda *args: None)
    assert result['kind'] == 'frame' and result['time']['pts'] == identity.pts
    assert result['time']['actual_time'] == 2 / 24
    assert result['frame']['image'] == 'frame.png'
    assert (tmp_path / 'assets/frame.png').exists()
    assert 'motion' not in result['frame'] and 'audio' not in result
    assert result['frame']['ae_recipe']['animation']['status'] == 'not_applicable'
    assert 'animation_plan' not in result['frame']['ae_recipe']
    assert result['frame']['text_regions'] == [] and 'typography_tracks' not in result['frame']
    forged = StaticVisionAnalysis.model_validate({'motion': {'type': 'push_in'}, 'transition': 'wipe'})
    assert 'motion' not in forged.model_dump() and 'transition' not in forged.model_dump()


def test_clip_separates_cross_cut_motion_and_retains_source_coordinates(tmp_path):
    path = write_av_video(tmp_path / 'source.mp4', duration=4, cuts=(1, 2, 3))
    request = SelectionRequest(kind='clip', start=.9, end=3.1)
    result = run_selection(snapshot(tmp_path, path, request), lambda *args: None)
    assert [(s['time']['start'], s['time']['end']) for s in result['shots']] == [(.9, 1), (1, 2), (2, 3), (3, 3.1)]
    assert 'rhythm_summary' not in result
    assert result['audio']['waveform'] and result['audio']['onset_times'] == []
    assert result['audio']['tempo_bpm'] is None and result['audio']['beat_times'] == []
    for shot in result['shots']:
        assert 'rhythm' not in shot and 'timing' not in shot['ae_recipe']
        assert all(shot['time']['start'] <= f['actual_time'] < shot['time']['end'] for f in shot['frame_identities'])
        assert all(Path(tmp_path / 'assets/shots' / shot['shot_id'] / f).exists() for f in shot['frames'])
        assert all(shot['time']['start'] <= r['frame_timestamp'] < shot['time']['end'] for r in shot['text_regions'])
        if len(shot['frame_identities']) > 1:
            plan = shot['ae_recipe']['animation_plan']
            assert plan['source_start'] == shot['time']['start']
            assert plan['source_end'] == shot['time']['end']


def test_one_real_frame_in_clip_does_not_generate_motion_or_animation(tmp_path):
    path = write_av_video(tmp_path / 'short.mp4', duration=1)
    result = run_selection(snapshot(tmp_path, path, SelectionRequest(kind='clip', start=.01, end=.06)), lambda *args: None)
    shot = result['shots'][0]
    assert len(shot['frame_identities']) == 1
    measured = shot['measured_motion']
    assert measured['status'] == 'failed'
    assert measured['sample_count'] == 1 and measured['total_pair_count'] == 0
    assert measured['trajectory_status'] == 'not_measured' and measured['trajectory'] == []
    assert shot['motion'].get('type', 'unknown') == 'unknown'
    assert shot['motion_summary'].get('fused_confidence', 0) == 0
    assert shot['ae_recipe']['animation']['status'] == 'not_applicable'
    assert 'transform' not in shot['ae_recipe']
    assert 'animation_plan' not in shot['ae_recipe']
    assert result['partial_failures']


def test_two_actual_vfr_frames_in_selected_shot_use_temporal_analysis(tmp_path):
    path = write_vfr(tmp_path / 'sparse.mp4', levels=(20, 22, 220))
    # Both PTS 0 and .04 lie inside the range; the .11 picture is outside.
    # The three interior sampling targets are all closest to .04.
    request = SelectionRequest(kind='clip', start=0, end=.11)
    result = run_selection(snapshot(tmp_path, path, request), lambda *args: None)
    shot, = result['shots']
    assert [frame['actual_time'] for frame in shot['frame_identities']] == [0, .04]
    assert shot['measured_motion']['total_pair_count'] == 1
    assert 'animation_plan' in shot['ae_recipe']


def test_selected_fast_cuts_reuse_only_verified_static_inputs(tmp_path, monkeypatch):
    a, b = texture(76), texture(77)
    path = write_frames(tmp_path / 'montage.mp4', [texture()] * 12 + [a, b] + [texture(95)] * 12)
    request = SelectionRequest(kind='clip', start=12 / FPS, end=14 / FPS)
    job = snapshot(tmp_path, path, request)
    calls = []

    def recognize(self, image, context):
        calls.append(context)
        return StaticVisionAnalysis(observations=StaticObservation(composition=f'reading {len(calls)}'))

    def readings(result):
        return [s['observations']['composition'] for s in result['shots']]

    monkeypatch.setattr(MockVisionProvider, 'analyze_static_frame', recognize)
    first = run_selection(job, lambda *args: None)
    assert readings(first) == ['reading 1', 'reading 2']
    assert calls == [locate_frame(path, index / FPS).identity.model_dump() for index in (12, 13)]
    assert calls == [shot['frame_identities'][0] for shot in first['shots']]
    next_job = replace(job, record_id='second', assets_dir=tmp_path / 'second')
    assert readings(run_selection(next_job, lambda *args: None)) == readings(first)
    assert all((next_job.assets_dir / 'shots' / s['shot_id'] / s['frames'][0]).is_file() for s in first['shots'])
    assert len(calls) == 2
    assert all(s['provider_versions']['prompt'] == STATIC_PROMPT_VERSION for s in first['shots'])

    sample = pipeline.sample_range_frames

    def changed_pixels(source, start, end, count):
        frames = sample(source, start, end, count)
        return [replace(f, image=255 - f.image) for f in frames] if start == request.start else frames

    monkeypatch.setattr(pipeline, 'sample_range_frames', changed_pixels)
    assert readings(run_selection(job, lambda *args: None)) == ['reading 3', 'reading 2']
    changed_model = replace(job, model_identity='replacement-model')
    assert readings(run_selection(changed_model, lambda *args: None)) == ['reading 4', 'reading 5']
    monkeypatch.setattr(pipeline, 'STATIC_PROMPT_VERSION', 'new-static-prompt')
    assert readings(run_selection(changed_model, lambda *args: None)) == ['reading 6', 'reading 7']


@pytest.mark.parametrize('kind', ['frame', 'clip'])
@pytest.mark.parametrize('bad_answer', [
    StaticVisionAnalysis.model_validate(StaticVisionAnalysis().model_dump()),
    StaticVisionAnalysis(analysis_error='模型不可用'),
    {'observations': {'composition': 'truncated'}},
], ids=['empty', 'error', 'incomplete'])
def test_unusable_static_selection_is_reported_and_retried(tmp_path, monkeypatch, kind, bad_answer):
    path = write_av_video(tmp_path / 'source.mp4', duration=1, audio=False)
    request = (SelectionRequest(kind='frame', frame=locate_frame(path, .05).identity, preview_token='bound')
               if kind == 'frame' else SelectionRequest(kind='clip', start=.01, end=.06))
    job = snapshot(tmp_path, path, request)
    good = StaticVisionAnalysis(observations=StaticObservation(composition='verified reading'))
    answers = iter([bad_answer, good])
    monkeypatch.setattr(MockVisionProvider, 'analyze_static_frame', lambda *args: next(answers))

    def selected(result):
        return result['frame'] if kind == 'frame' else result['shots'][0]

    failed = run_selection(job, lambda *args: None)
    message = selected(failed)['analysis_error'].strip()
    assert message and message in failed['partial_failures']
    for _ in range(2):
        record = selected(run_selection(job, lambda *args: None))
        assert record['observations']['composition'] == 'verified reading'
        assert not record['analysis_error']
