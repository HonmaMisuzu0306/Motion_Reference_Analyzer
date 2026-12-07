"""Benchmark metrics must not inflate success or require hand-supplied sample files."""
import importlib.util
import json
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from selection.media import detect_range_scenes
from tests.test_scene_motion import FPS, cuts, texture, write_frames
from video.scene_features import SceneBoundaryDetector

SPEC = importlib.util.spec_from_file_location(
    'benchmark_scenes', Path(__file__).resolve().parents[2] / 'scripts/benchmark_scenes.py')
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


def test_one_prediction_never_matches_multiple_cuts():
    result = benchmark.match_cuts([1, 1.08], [1.04], .05)
    assert (result['true_positives'], result['false_negatives']) == (1, 1)
    assert result['precision'] == 1 and result['recall'] == .5


def test_duplicate_predictions_remain_false_positives():
    result = benchmark.match_cuts([1], [1, 1], 0)
    assert result['true_positives'] == 1 and result['false_positives'] == 1
    assert result['precision'] == .5


def test_matching_maximizes_count_before_minimizing_error():
    # Nearest-first would consume 1.01 for 1.0 and miss the second ground-truth event.
    result = benchmark.match_cuts([1, 1.1], [.91, 1.01], .1)
    assert result['true_positives'] == 2 and result['f1'] == 1
    nearest = benchmark.match_cuts([1, 1.1], [1.08], .1)
    assert nearest['matches'][0]['expected_time'] == 1.1


def test_tolerance_boundary_is_inclusive_and_inputs_are_sorted():
    result = benchmark.match_cuts([2, 1], [2.05, .95], .05)
    assert result['true_positives'] == 2
    assert benchmark.match_cuts([1], [1.0501], .05)['true_positives'] == 0


@pytest.mark.parametrize('expected,detected,p,r,f1', [
    ([], [], 1, 1, 1), ([], [1], 0, 1, 0), ([1], [], 0, 0, 0),
])
def test_empty_metrics_are_explicit(expected, detected, p, r, f1):
    result = benchmark.match_cuts(expected, detected, .05)
    assert (result['precision'], result['recall'], result['f1']) == (p, r, f1)
    assert result['mean_absolute_error_seconds'] is None


@pytest.mark.parametrize('expected,detected,tolerance', [
    ([float('nan')], [], .05), ([], [float('inf')], .05), ([-1], [], .05),
    ([], [], -.1), ([], [], float('nan')),
])
def test_invalid_metrics_input_is_rejected(expected, detected, tolerance):
    with pytest.raises(ValueError):
        benchmark.match_cuts(expected, detected, tolerance)


def test_encoded_hard_cut_and_static_negative_case(tmp_path):
    report = benchmark.run_benchmark(tmp_path, cases=['same_color_layout_cut', 'static_noise'])
    loaded = json.loads((tmp_path / 'report.json').read_text(encoding='utf-8'))
    assert loaded == report
    assert report['cases'][0]['expected_cuts'] == [1.5]
    for case in report['cases']:
        assert (tmp_path / case['video']).is_file()
        for mode in ('full_video', 'selected_range'):
            assert case[mode]['f1'] == 1
            assert case[mode]['elapsed_seconds'] >= 0


def test_generator_pixels_are_reproducible_for_same_seed(tmp_path):
    videos = [benchmark.generate_case(tmp_path / label, 'static_noise', duration=.5)['video']
              for label in ('first', 'second')]
    decoded = []
    for label, name in zip(('first', 'second'), videos):
        with av.open(str(tmp_path / label / name)) as container:
            decoded.append([frame.to_ndarray(format='bgr24') for frame in container.decode(video=0)])
    assert len(decoded[0]) == len(decoded[1]) == 12
    assert all(np.array_equal(a, b) for a, b in zip(*decoded))


def test_invalid_case_does_not_write_output(tmp_path):
    target = tmp_path / 'not-created'
    with pytest.raises(ValueError):
        benchmark.run_benchmark(target, cases=['not-a-case'])
    assert not target.exists()


def test_encoded_short_insert_and_flash_at_real_cut(tmp_path):
    report = benchmark.run_benchmark(tmp_path, cases=['cross_content_cut', 'two_frame_insert', 'flash_at_cut'])
    assert [case['expected_cuts'] for case in report['cases']] == [[1.5], [1.5, 38 / 24], [1.5]]
    for case in report['cases']:
        for mode in ('full_video', 'selected_range'):
            assert case[mode]['f1'] == 1


@pytest.mark.parametrize('case', ['puppet_mesh', 'puppet_arm_on_twos', 'light_sweep'])
def test_encoded_puppet_and_lighting_keep_one_shot_in_both_entry_points(tmp_path, case):
    data = benchmark.generate_case(tmp_path, case, width=256, height=160, duration=1)
    path = tmp_path / data['video']
    assert cuts(path, 1) == ([], [])
    # A short, half-open selection in the middle starts without a cached pose.
    assert len(detect_range_scenes(path, 6 / FPS, 12 / FPS)) == 1


@pytest.mark.parametrize('effect', ['puppet', 'sweep'])
def test_one_frame_illustration_during_animation_keeps_both_cuts(tmp_path, effect):
    art = texture(width=256, height=160)
    replacement = texture(97, width=256, height=160)
    frames = []
    for i in range(18):
        drawing = replacement if i == 8 else art
        frames.append(benchmark._puppet_pose(drawing, i // 2) if effect == 'puppet'
                      else benchmark._sweep(drawing, i))
    path = write_frames(tmp_path / 'insert.mp4', frames)
    for result in cuts(path, len(frames) / FPS):
        assert result == pytest.approx([8 / FPS, 9 / FPS], abs=.001)


def test_subject_replacement_keeps_its_boundary_during_a_light_sweep(tmp_path):
    art = texture(width=256, height=160)
    frames = []
    for i in range(18):
        drawing = art.copy()
        drawing[26:134, 46:212] = 18 if i < 8 else 235
        frames.append(benchmark._sweep(drawing, i))
    path = write_frames(tmp_path / 'replacement.mp4', frames)
    for result in cuts(path, len(frames) / FPS):
        assert result == pytest.approx([8 / FPS], abs=.001)


@pytest.mark.parametrize('insert', [False, True])
def test_sweep_cannot_hide_a_change_inside_a_flat_subject(tmp_path, insert):
    # Both fills stay darker than the same textured background. The silhouette
    # and its contrast polarity survive the edit, including in a one-frame insert.
    paper = 170 + texture(21, width=256, height=160) // 3
    frames = []
    for i in range(18):
        drawing = paper.copy()
        changed = i == 8 if insert else i >= 8
        drawing[26:134, 46:212] = 125 if changed else 10
        frames.append(benchmark._sweep(drawing, i))
    path = write_frames(tmp_path / 'flat-subject.mp4', frames)
    expected = [8 / FPS, 9 / FPS] if insert else [8 / FPS]
    for result in cuts(path, len(frames) / FPS):
        assert result == pytest.approx(expected, abs=.001)


def test_held_pose_cut_needs_another_observed_pose_to_confirm_motion(tmp_path):
    art = (texture(width=256, height=160) > 128).astype(np.uint8) * 255
    a, b, c = (benchmark._puppet_pose(art, i) for i in (3, 4, 5))
    path = write_frames(tmp_path / 'held.mp4', [a, a, b, b, c, c])
    assert len(detect_range_scenes(path, 0, 4 / FPS)) == 2
    assert len(detect_range_scenes(path, 0, 6 / FPS)) == 1


@pytest.mark.parametrize('effect', ['puppet', 'sweep'])
@pytest.mark.parametrize('changes,last,expected', [
    ((24, 26), 27, [24, 26]),  # The first drawing is held before the two jumps.
    ((2, 24), 25, [2, 24]),    # A plateau separates the two jumps.
    ((2, 4), 27, []),          # The animation settles after three nearby poses.
])
def test_long_hold_keeps_the_same_cuts_with_or_without_duplicate_frames(tmp_path, effect, changes, last, expected):
    art = texture(width=256, height=160)
    if effect == 'puppet':
        art = (art > 128).astype(np.uint8) * 255
        poses = [benchmark._puppet_pose(art, i) for i in (3, 4, 5)]
    else:
        poses = [benchmark._sweep(art, i) for i in (5, 6, 7)]
    middle, final = changes
    sparse = sorted({0, 1, middle, middle + 1, final, final + 1, last})
    for name, timestamps in [('cfr', range(last + 1)), ('vfr', sparse),
                             ('poses', [0, middle, final, last])]:
        path = tmp_path / f'{name}.nut'
        with av.open(str(path), 'w') as output:
            stream = output.add_stream('ffv1', rate=FPS)
            stream.width, stream.height, stream.pix_fmt = 256, 160, 'bgr0'
            for i in timestamps:
                image = poses[0] if i < middle else poses[1] if i < final else poses[2]
                frame = av.VideoFrame.from_ndarray(image, format='bgr24')
                frame.pts, frame.time_base = i, Fraction(1, FPS)
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
        for result in cuts(path, (last + 1) / FPS):
            assert result == pytest.approx([i / FPS for i in expected], abs=.001), name


def test_pose_window_includes_exactly_160_ms_at_different_source_offsets():
    art = (texture(width=256, height=160) > 128).astype(np.uint8) * 255
    a, b, c = (benchmark._puppet_pose(art, i) for i in (3, 4, 5))
    for origin in (0, 1):
        detector = SceneBoundaryDetector()
        found = []
        for i, image in enumerate((a, a, b, b, c, c)):
            found.extend(detector.push(float(origin + Fraction(i * 2, 25)), image))
        assert found + detector.finish() == []


def _write_timed_frames(path, frames, timestamps):
    height, width = frames[0].shape[:2]
    with av.open(str(path), 'w') as output:
        stream = output.add_stream('ffv1', rate=FPS)
        stream.width, stream.height, stream.pix_fmt = width, height, 'bgr0'
        for image, timestamp in zip(frames, timestamps):
            frame = av.VideoFrame.from_ndarray(image, format='bgr24')
            frame.pts, frame.time_base = timestamp, Fraction(1, FPS)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    return path


def test_long_vfr_picture_cannot_be_discarded_as_a_textured_flash(tmp_path):
    art = (texture() * .55).astype(np.uint8)
    field = np.array([.76, .66, .60], np.float32)
    bright = (art + (255 - art) * field).astype(np.uint8)
    for image in (art, bright):
        image[:12] = image[-12:] = 0
    frames = [art] * 12 + [bright] + [art] * 12
    path = _write_timed_frames(tmp_path / 'held-bright-picture.nut', frames,
                               [*range(13), *range(60, 72)])
    for result in cuts(path, 3):
        assert result == pytest.approx([.5, 2.5])


@pytest.mark.parametrize('effect', ['puppet', 'sweep'])
@pytest.mark.parametrize('hold', [4, 6])
@pytest.mark.parametrize('seed', [41, 76])
@pytest.mark.parametrize('sparse', [False, True], ids=['cfr', 'vfr'])
def test_slow_effect_poses_keep_one_shot_in_cfr_and_sparse_vfr(tmp_path, effect, hold, seed, sparse):
    art = texture(seed, width=256, height=160)
    if effect == 'puppet':
        art = (art > 128).astype(np.uint8) * 255
        poses = [benchmark._puppet_pose(art, i) for i in (3, 4, 5)]
    else:
        poses = [benchmark._sweep(art, i) for i in (5, 6, 7)]
    timestamps = [0, hold, 2 * hold, 3 * hold - 1] if sparse else range(3 * hold)
    frames = [poses[min(i // hold, 2)] for i in timestamps]
    path = _write_timed_frames(tmp_path / 'effect.nut', frames, timestamps)
    assert cuts(path, 3 * hold / FPS) == ([], [])


@pytest.mark.parametrize('hold', [4, 6])
def test_repeated_global_crop_jumps_are_not_slow_deformation(tmp_path, hold):
    art = (texture(width=256, height=160) > 128).astype(np.uint8) * 255
    frames = [np.roll(art, offset, axis=1) for offset in (0, 8, 16) for _ in range(hold)]
    path = _write_timed_frames(tmp_path / 'crop-jumps.nut', frames, range(len(frames)))
    for result in cuts(path, len(frames) / FPS):
        assert result == pytest.approx([hold / FPS, 2 * hold / FPS], abs=.001)
