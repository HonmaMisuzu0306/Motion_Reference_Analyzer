"""Local manifest scoring uses the product timeline and decoded frame identity."""
import hashlib
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from shutil import copyfile

import av
import pytest

from tests.test_scene_motion import texture
from tests.test_scene_temporal_index import wipe_video

SCRIPT = Path(__file__).resolve().parents[2] / 'scripts' / 'benchmark_scenes.py'


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _invoke(manifest, report):
    return subprocess.run(
        [sys.executable, str(SCRIPT), '--manifest', str(manifest), '--output-dir', str(report.parent)],
        capture_output=True, text=True, encoding='utf-8', check=False,
    )


def _benchmark(tmp_path, cases):
    manifest = tmp_path / 'annotations.json'
    manifest.write_text(json.dumps(cases), encoding='utf-8')
    report = tmp_path / 'evaluation' / 'report.json'
    return _invoke(manifest, report), report


def test_manifest_scores_product_midpoint_and_actual_vfr_offset(tmp_path):
    wipe = wipe_video(tmp_path / 'wipe.mp4')
    vfr = tmp_path / 'vfr.mp4'
    before, after = texture(), texture(76)
    with av.open(str(vfr), 'w') as output:
        stream = output.add_stream('libx264', rate=30)
        stream.width, stream.height, stream.pix_fmt = 192, 128, 'yuv420p'
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        for index in range(24):
            image = before if index < 12 else after
            frame = av.VideoFrame.from_ndarray(image, format='bgr24')
            frame.pts = 10_000 + 33 * index + (17 if index >= 13 else 0)
            frame.time_base = Fraction(1, 1000)
            output.mux(stream.encode(frame))
        output.mux(stream.encode())

    result, report_path = _benchmark(tmp_path, [
        {'id': 'wipe', 'video': wipe.name, 'sha256': _hash(wipe),
         'windows': [{'name': 'transition', 'start': 10, 'stop': 20, 'cuts': [14]}]},
        {'id': 'vfr', 'video': str(vfr), 'sha256': _hash(vfr), 'split': 'holdout',
         'windows': [{'name': 'before', 'start': 0, 'stop': 12, 'cuts': []},
                     {'name': 'cut', 'start': 12, 'stop': 14, 'cuts': [13]}]},
    ])
    assert result.returncode == 0, result.stderr
    saved = report_path.read_text(encoding='utf-8')
    assert str(tmp_path) not in saved
    report = json.loads(saved)
    assert report['summary']['development']['exact']['true_positives'] == 1
    assert report['summary']['holdout']['exact']['false_negatives'] == 1
    assert report['summary']['holdout']['within_one_frame']['true_positives'] == 1
    wipe_result, vfr_result = report['cases']
    assert wipe_result['windows'][0]['mra']['frames'] == [14]
    assert vfr_result['windows'][0]['mra']['frames'] == []
    match, = vfr_result['windows'][1]['mra']['within_one_frame']['matches']
    assert (match['expected_frame'], match['detected_frame'], match['error_frames']) == (13, 12, -1)
    assert match['error_ms'] == pytest.approx(-50)


@pytest.mark.parametrize('problem', ['digest', 'cross_split', 'overlap'])
def test_manifest_rejects_invalid_eval_inputs_before_writing_a_report(tmp_path, problem):
    path = wipe_video(tmp_path / 'source.mp4')
    case = {'id': 'source', 'video': path.name, 'sha256': _hash(path),
            'windows': [{'name': 'window', 'start': 8, 'stop': 20, 'cuts': [14]}]}
    cases = [case]
    if problem == 'digest':
        case['sha256'] = '0' * 64
        expected = 'SHA-256'
    elif problem == 'cross_split':
        second_path = tmp_path / 'copy.mp4'
        copyfile(path, second_path)
        cases.append({**case, 'id': 'copy', 'video': second_path.name, 'split': 'holdout'})
        expected = 'Duplicate video'
    else:
        case['windows'].append({'name': 'overlap', 'start': 12, 'stop': 22, 'cuts': [14]})
        expected = 'overlap'
    result, report = _benchmark(tmp_path, cases)
    assert result.returncode == 2 and expected in result.stderr, result.stderr
    assert not report.exists()


@pytest.mark.parametrize('alias', ['hardlink-video', 'hardlink-manifest', 'symlink-video', 'direct-video'])
def test_report_cannot_replace_an_input(tmp_path, alias):
    report = tmp_path / 'evaluation' / 'report.json'
    report.parent.mkdir()
    video = report if alias == 'direct-video' else tmp_path / 'source.mp4'
    if alias == 'direct-video':
        # The report filename is fixed, but the input is a real MP4 regardless of its name.
        wipe_video(tmp_path / 'source.mp4').rename(video)
    else:
        wipe_video(video)
    video_digest = _hash(video)
    manifest = tmp_path / 'annotations.json'
    labels = json.dumps([{'id': 'clip', 'video': str(video), 'sha256': video_digest,
                          'windows': [{'name': 'window', 'start': 8, 'stop': 20, 'cuts': [14]}]}])
    manifest.write_text(labels, encoding='utf-8')
    if alias.startswith('hardlink'):
        report.hardlink_to(manifest if alias == 'hardlink-manifest' else video)
    elif alias == 'symlink-video':
        try:
            report.symlink_to(video)
        except OSError as exc:
            if getattr(exc, 'winerror', None) == 1314:
                pytest.skip('Windows symlink privilege unavailable')
            raise

    result = _invoke(manifest, report)
    assert _hash(video) == video_digest
    assert manifest.read_text(encoding='utf-8') == labels
    assert result.returncode == 2 and 'report.json' in result.stderr, result.stderr
