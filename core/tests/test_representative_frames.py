"""Actual presentation times and strict shot ownership for visual evidence."""
from contextlib import contextmanager
from fractions import Fraction
from math import nextafter
from types import SimpleNamespace
from unittest.mock import Mock

import av
import numpy as np
import pytest
from PIL import Image

from cv.frame_sampler import sample_frames_for_cv
from ocr.semantic import TypographySemanticAnalyzer
from schemas.typography import TextRegion, TextTrack, TypographyAnalysis
from selection.frames import iter_range_frames, locate_frame
from selection.media import detect_range_scenes, sample_range_frames
from tests.test_scene_motion import write_frames
from tests.test_selection_frames import write_vfr
from video import frame_sampler
from video.frame_sampler import create_contact_sheet, iter_shot_frames, sample_frames
from video.scene_detect import detect_scenes
from video.timing import relative_frame_time


def decoded_times(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        origin = stream.start_time * stream.time_base if stream.start_time is not None else 0
        return [float(frame.pts * frame.time_base - origin) for frame in container.decode(stream)]


@pytest.mark.parametrize('origin', [0, 10])
def test_real_24fps_cut_is_owned_by_only_the_following_shot(tmp_path, origin):
    dark = np.full((64, 96, 3), 10, np.uint8)
    light = np.full_like(dark, 240)
    path = write_frames(tmp_path / 'cut.mp4', [dark] * 10 + [light] * 14, origin=origin)
    times = decoded_times(path)
    scenes = detect_scenes(path)
    assert len(scenes) == 2
    assert scenes[0]['end'] == scenes[1]['start'] == times[10]
    assert scenes[0]['end'] != round(times[10], 3)
    first = sample_frames(path, scenes[0]['start'], scenes[0]['end'], count=30)
    second = sample_frames(path, scenes[1]['start'], scenes[1]['end'], count=40)
    assert [frame['timestamp'] for frame in first] == times[:10]
    assert [frame['timestamp'] for frame in second] == times[10:]
    assert all(frame['image'].mean() < 20 for frame in first)
    assert all(frame['image'].mean() > 230 for frame in second)
    selected = detect_range_scenes(path, 0, 1)
    assert selected[0].end == selected[1].start == times[10]


@pytest.mark.parametrize('origin', [0, 10])
def test_literal_fractional_start_is_exact_even_with_nonzero_source_origin(tmp_path, origin):
    path = write_frames(tmp_path / 'literal-start.mp4',
                        [np.full((64, 96, 3), i * 10, np.uint8) for i in range(24)], origin=origin)
    start, end = 10 / 24, 11 / 24
    assert [frame['timestamp'] for frame in sample_frames(path, start, end)] == [start]
    assert [frame['timestamp'] for frame in sample_frames_for_cv(path, start, end, target_fps=24)] == [start]
    assert [frame.identity.actual_time for frame in iter_range_frames(path, start, end)] == [start]
    assert locate_frame(path, nextafter(start, -float('inf'))).identity.actual_time == 9 / 24
    assert locate_frame(path, start).identity.actual_time == start
    assert [frame.identity.actual_time for frame in iter_range_frames(path, start, nextafter(start, float('inf')))] == [start]
    assert list(iter_range_frames(path, nextafter(start, float('inf')), end)) == []


def test_relative_clock_keeps_rationals_until_origin_is_removed():
    stream = SimpleNamespace(start_time=240000, time_base=Fraction(1, 24000))
    assert relative_frame_time(stream, 250000) == 10 / 24
    assert relative_frame_time(stream, 12500, Fraction(1, 1200)) == 10 / 24
    stream.start_time = None
    assert relative_frame_time(stream, 10000) == 10 / 24
    with pytest.raises(ValueError, match='实际时间戳'):
        relative_frame_time(stream, None)


@pytest.mark.parametrize('origin', [0, 10])
def test_one_float_wide_range_keeps_its_exact_start_and_deduplicates(tmp_path, origin):
    path = write_frames(tmp_path / 'tiny.mp4', [np.full((64, 96, 3), i * 10, np.uint8) for i in range(24)], origin=origin)
    timestamp = decoded_times(path)[10]
    frames = sample_frames(path, timestamp, nextafter(timestamp, float('inf')), count=5)
    assert [frame['timestamp'] for frame in frames] == [timestamp]
    assert frames[0]['image'].mean() == pytest.approx(100, abs=4)


def test_vfr_returns_actual_unique_times_and_never_borrows_outside_range(tmp_path):
    path = write_vfr(tmp_path / 'vfr.mp4')
    frames = sample_frames(path, .04, .11, count=5)
    assert [frame['timestamp'] for frame in frames] == [.04]
    assert frames[0]['image'].mean() == pytest.approx(100, abs=4)
    for start, end in [(.05, .10), (nextafter(.04, float('inf')), .11), (.12, .13)]:
        with pytest.raises(RuntimeError, match='范围.*没有可解码帧'):
            sample_frames(path, start, end)


def test_ordered_shots_use_one_decode_with_exact_vfr_pixels_and_ties(tmp_path, monkeypatch):
    path = tmp_path / 'oriented-vfr.mp4'
    with av.open(str(path), 'w') as output:
        stream = output.add_stream('libx264', rate=8)
        stream.width, stream.height, stream.pix_fmt = 48, 32, 'yuv420p'
        stream.time_base = stream.codec_context.time_base = Fraction(1, 8)
        stream.codec_context.sample_aspect_ratio = Fraction(4, 3)
        stream.set_display_rotation(90, hflip=True)
        y, x = np.indices((32, 48))
        for pts in [0, 2, 4, 5, 7, 8, 10, 16, 24, 32, 40, 48, 56, 60]:
            pixels = np.stack([x * 5, y * 7, x + y + pts * 2], axis=-1).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format='bgr24')
            frame.pts, frame.time_base = 80 + pts, Fraction(1, 8)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)

    ranges = [(0., .5), (.5, nextafter(.5, float('inf'))), (.625, 6.625), (7., 8.)]
    shots = [dict(start=s, end=e, duration=e - s) for s, e in ranges]
    expected = [sample_frames(path, s, e, 5 if e - s > 5 else 3) for s, e in ranges]
    opens = []
    decoded = []
    open_video = av.open

    @contextmanager
    def tracked_open(path):
        with open_video(path) as video:
            def track_decode(stream):
                for frame in video.decode(stream):
                    decoded.append(relative_frame_time(stream, frame.pts, frame.time_base))
                    yield frame

            source = SimpleNamespace(streams=video.streams, seek=Mock(wraps=video.seek),
                                     decode=Mock(wraps=track_decode))
            opens.append(source)
            yield source

    monkeypatch.setattr(av, 'open', tracked_open)
    convert = Mock(wraps=frame_sampler.display_bgr)
    monkeypatch.setattr(frame_sampler, 'display_bgr', convert)
    sampled = iter_shot_frames(path, shots)
    first = next(sampled)
    assert convert.call_count == len(first[2]) == 2
    assert max(decoded) <= shots[0]['end']
    results = [first, *sampled]
    assert len(opens) == opens[0].decode.call_count == 1
    assert opens[0].seek.call_count <= 1
    assert [shot for shot, _, _ in results] == shots
    assert [count for _, count, _ in results] == [3, 3, 5, 3]
    assert [[f['timestamp'] for f in frames] for _, _, frames in results] == [
        [0., .25], [.5], [1.25, 3., 4., 5., 6.], [7., 7.5]]
    assert convert.call_count == sum(len(frames) for frames in expected)
    for (_, _, actual), reference in zip(results, expected, strict=True):
        for frame, baseline in zip(actual, reference, strict=True):
            assert frame['timestamp'] == baseline['timestamp']
            assert frame['image'].shape == (64, 32, 3)
            np.testing.assert_array_equal(frame['image'], baseline['image'])


@pytest.mark.parametrize('start,end', [(.05, .10), (.12, .13)])
def test_ordered_shots_report_empty_interval_including_after_eof(tmp_path, start, end):
    path = write_vfr(tmp_path / 'empty-range.mp4')
    sampled = iter_shot_frames(path, [dict(start=0., end=.04, duration=.04),
                                      dict(start=start, end=end, duration=end - start)])
    assert [f['timestamp'] for f in next(sampled)[2]] == [0.]
    with pytest.raises(RuntimeError, match='范围.*没有可解码帧'):
        next(sampled)


@pytest.mark.parametrize('fps,origin', [(24, 0), (1, 10)])
def test_open_gop_ranges_keep_leading_b_frames_at_a_nonzero_seek(tmp_path, fps, origin):
    path = tmp_path / 'open-gop.mp4'
    with av.open(str(path), 'w') as output:
        stream = output.add_stream('libx264', rate=fps)
        stream.width, stream.height, stream.pix_fmt = 128, 72, 'yuv420p'
        stream.options = {'x264-params': 'open-gop=1:keyint=12:min-keyint=12:scenecut=0:bframes=3:b-adapt=0'}
        random = np.random.default_rng(24)
        for index in range(36):
            image = random.integers(0, 256, (72, 128, 3), np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format='bgr24')
            frame.pts, frame.time_base = origin * fps + index, Fraction(1, fps)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)

    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        reference = {relative_frame_time(stream, f.pts, f.time_base): f.to_ndarray(format='bgr24')
                     for f in video.decode(stream)}
    for begin, finish, selected in [(10, 13, [11, 12]), (21, 25, [22, 23, 24])]:
        start, end = begin / fps, finish / fps
        shot = dict(start=start, end=end, duration=end - start)
        expected = [i / fps for i in selected]
        individual = sample_frames(path, start, end)
        (_, _, batch), = iter_shot_frames(path, [shot])
        for frames in (individual, batch):
            assert [f['timestamp'] for f in frames] == expected
            for f in frames:
                np.testing.assert_array_equal(f['image'], reference[f['timestamp']])


@pytest.mark.parametrize('start,end,count', [(0, 0, 1), (-1, 1, 1), (1, 0, 1),
                                            (float('nan'), 1, 1), (0, float('inf'), 1), (0, 1, 0)])
def test_invalid_representative_ranges_fail_before_opening_video(start, end, count):
    with pytest.raises(ValueError):
        sample_frames('unused.mp4', start, end, count)


@pytest.mark.parametrize('origin', [0, 10])
def test_selection_float_neighbors_do_not_widen_or_shrink_half_open_bounds(tmp_path, origin):
    path = write_frames(tmp_path / 'neighbors.mp4', [np.full((64, 96, 3), i * 10, np.uint8) for i in range(24)], origin=origin)
    times = decoded_times(path)
    point = times[10]
    before, after = nextafter(point, -float('inf')), nextafter(point, float('inf'))
    assert [frame.identity.actual_time for frame in iter_range_frames(path, point, after)] == [point]
    assert list(iter_range_frames(path, after, times[11])) == []
    assert locate_frame(path, before).identity.actual_time == times[9]
    assert locate_frame(path, point).identity.actual_time == point
    assert [frame.identity.actual_time for frame in sample_range_frames(path, point, after, 3)] == [point]
    left = list(iter_range_frames(path, times[9], point))
    right = list(iter_range_frames(path, point, times[11]))
    assert [frame.identity.actual_time for frame in left + right] == times[9:11]


def test_fractional_frame_rate_preserves_actual_unrounded_timestamps(tmp_path):
    path = tmp_path / 'fractional.mp4'
    rate = Fraction(24000, 1001)
    with av.open(str(path), 'w') as output:
        stream = output.add_stream('libx264', rate=rate)
        stream.width, stream.height, stream.pix_fmt = 96, 64, 'yuv420p'
        for i in range(24):
            frame = av.VideoFrame.from_ndarray(np.full((64, 96, 3), i * 10, np.uint8), format='bgr24')
            frame.pts, frame.time_base = i, 1 / rate
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    times = decoded_times(path)
    frames = sample_frames(path, times[9], times[11], count=8)
    assert [frame['timestamp'] for frame in frames] == times[9:11]
    assert frames[1]['timestamp'] != round(frames[1]['timestamp'], 3)


def test_contact_sheet_converts_bgr_red_and_blue_to_correct_rgb(tmp_path):
    red_bgr = np.full((16, 16, 3), (0, 0, 255), np.uint8)
    blue_bgr = np.full((16, 16, 3), (255, 0, 0), np.uint8)
    path = create_contact_sheet([red_bgr, blue_bgr], tmp_path / 'colors.png')
    with Image.open(path) as image:
        assert image.getpixel((8, 8)) == (255, 0, 0)
        assert image.getpixel((24, 8)) == (0, 0, 255)


def test_typography_revisit_uses_exact_pts_names_and_actual_observation_time(tmp_path):
    path = tmp_path / 'close_pts.mp4'
    with av.open(str(path), 'w') as output:
        stream = output.add_stream('libx264', rate=25)
        stream.width, stream.height, stream.pix_fmt = 96, 64, 'yuv420p'
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1_000_000)
        stream.codec_context.max_b_frames = 0
        for pts, color in [(0, (0, 0, 0)), (40100, (0, 0, 255)), (40200, (255, 0, 0)), (110000, (0, 0, 0))]:
            frame = av.VideoFrame.from_ndarray(np.full((64, 96, 3), color, np.uint8), format='bgr24')
            frame.pts, frame.time_base = pts, Fraction(1, 1_000_000)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    times = decoded_times(path)
    calls = []

    class Provider:
        def get_model_info(self):
            return {'model': 'test'}

        def analyze_text_region(self, image_path, bbox, text, context):
            with Image.open(image_path) as image:
                calls.append((image_path, image.getpixel((48, 32)), context))
            return TypographyAnalysis(confidence=.9)

    tracks = [TextTrack(track_id=str(i), average_confidence=.9, start_time=0,
                        regions=[TextRegion(frame_timestamp=timestamp, confidence=.9, text='test')])
              for i, timestamp in enumerate(times[1:3])]
    TypographySemanticAnalyzer(Provider()).analyze_tracks(tracks, tmp_path / 'representative.jpg', 'shot', path)
    assert len(calls) == 2 and calls[0][0] != calls[1][0]
    assert calls[0][1][0] > 220 and calls[0][1][2] < 30
    assert calls[1][1][2] > 220 and calls[1][1][0] < 30
    assert [call[2]['timestamp'] for call in calls] == times[1:3]
