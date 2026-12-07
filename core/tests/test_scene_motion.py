"""Encoded adversarial cuts distinguish continuous motion, flashes and short edits."""
from fractions import Fraction

import av
import cv2
import numpy as np
import pytest

from selection.media import detect_range_scenes
from video.scene_detect import detect_scene_index, detect_scenes
from video.scene_features import SceneBoundaryDetector, frame_signature

FPS = 24


def texture(seed=41, width=192, height=128):
    rng = np.random.default_rng(seed)
    blocks = rng.integers(20, 236, (8, 12, 3), dtype=np.uint8)
    return cv2.resize(blocks, (width, height), interpolation=cv2.INTER_NEAREST)


def test_hd_signature_uses_original_pixels():
    pixels = np.random.default_rng(41).integers(74, 76, (721, 1281, 3), dtype=np.uint8)
    native = cv2.resize(pixels, (16, 16), interpolation=cv2.INTER_AREA)
    np.testing.assert_array_equal(frame_signature(pixels), native)


def write_frames(path, frames, origin=0):
    h, w = frames[0].shape[:2]
    with av.open(str(path), 'w') as output:
        stream = output.add_stream('libx264', rate=FPS)
        stream.width, stream.height, stream.pix_fmt = w, h, 'yuv420p'
        stream.options = {'crf': '18'}
        for i, pixels in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(pixels, format='bgr24')
            frame.pts, frame.time_base = i + origin * FPS, Fraction(1, FPS)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    return path


def cuts(path, duration):
    return ([shot['start'] for shot in detect_scenes(path)[1:]],
            [shot.start for shot in detect_range_scenes(path, 0, duration)[1:]])


@pytest.mark.parametrize('size', [(192, 128), (16, 16)])
def test_cross_content_cut_at_multiple_sizes(tmp_path, size):
    a, b = [texture(seed, *size) for seed in (41, 76)]
    path = write_frames(tmp_path / 'content.mp4', [a] * 24 + [b] * 24)
    for result in cuts(path, 2):
        assert result == pytest.approx([1], abs=.001)


@pytest.mark.parametrize('color', [(255, 255, 255), (0, 0, 0), (0, 0, 255)])
def test_single_white_black_or_colored_flash_does_not_split_scene(tmp_path, color):
    a = texture()
    flash = np.full_like(a, color)
    path = write_frames(tmp_path / 'flash.mp4', [a] * 24 + [flash] + [a] * 23)
    for result in cuts(path, 2):
        assert result == []


@pytest.mark.parametrize('origin', [0, 10])
def test_two_frame_bright_insert_remains_two_real_cuts(tmp_path, origin):
    a = texture()
    b = np.full_like(a, 255)
    path = write_frames(tmp_path / 'short-shot.mp4', [a] * 20 + [b] * 2 + [a] * 26, origin=origin)
    for result in cuts(path, 2):
        assert result == pytest.approx([20 / FPS, 22 / FPS], abs=.001)
    filtered = detect_scenes(path, min_shot_duration=.5)
    assert [shot['start'] for shot in filtered[1:]] == pytest.approx([20 / FPS], abs=.001)


@pytest.mark.parametrize('level', [0, 255], ids=['black', 'white'])
@pytest.mark.parametrize(('hold_ms', 'new_scene', 'expected'), [
    (40, False, []),
    (40, True, [.2]),
    (400, False, [.2, .6]),
    (400, True, [.2, .6]),
])
def test_uniform_vfr_picture_uses_presentation_duration_for_flash(tmp_path, level, hold_ms, new_scene, expected):
    before, after = texture(), texture(76) if new_scene else texture()
    frames = [before] * 5 + [np.full_like(before, level)] + [after] * 5
    # The insert is always one decoded picture. Only its presentation span varies.
    timestamps = [0, 40, 80, 120, 160, 200] + [200 + hold_ms + 40 * i for i in range(5)]
    time_base = Fraction(1, 1000)
    path = tmp_path / 'uniform-vfr.mp4'
    with av.open(str(path), 'w') as output:
        stream = output.add_stream('libx264', rate=25)
        stream.width, stream.height, stream.pix_fmt = 192, 128, 'yuv420p'
        stream.time_base = stream.codec_context.time_base = time_base
        for timestamp, image in zip(timestamps, frames):
            frame = av.VideoFrame.from_ndarray(image, format='bgr24')
            frame.pts, frame.time_base = timestamp, time_base
            output.mux(stream.encode(frame))
        output.mux(stream.encode())

    assert [shot['start'] for shot in detect_scene_index(path)[1:]] == pytest.approx(expected)
    selected = detect_range_scenes(path, 0, (timestamps[-1] + 40) / 1000, transition_events=[])
    assert [shot.start for shot in selected[1:]] == pytest.approx(expected)


@pytest.mark.parametrize('origin', [0, 10])
def test_flash_between_different_scenes_marks_first_observable_change(tmp_path, origin):
    a, b = texture(), texture(76)
    path = write_frames(tmp_path / 'flash-cut.mp4', [a] * 24 + [np.full_like(a, 255)] + [b] * 23, origin=origin)
    for result in cuts(path, 2):
        # Frame 24 is the flash; frame 25 is B. The cut cannot be timed inside an opaque flash.
        assert result == pytest.approx([1], abs=.001)
    selected = detect_range_scenes(path, .75, 1.25)
    assert [(shot.start, shot.end) for shot in selected] == [(.75, 1), (1, 1.25)]


def test_isolated_crop_jump_counts_as_cut(tmp_path):
    a = texture()
    b = np.roll(a, 8, axis=1)
    path = write_frames(tmp_path / 'crop-cut.mp4', [a] * 24 + [b] * 24)
    for result in cuts(path, 2):
        assert result == pytest.approx([1], abs=.001)


def test_half_open_range_does_not_borrow_flash_confirmation_from_outside(tmp_path):
    a = texture()
    path = write_frames(tmp_path / 'edge-flash.mp4', [a] * 24 + [np.full_like(a, 255)] + [a] * 23)
    # The return to A is excluded, so the flash cannot yet be identified as transient.
    end = 1 + 1 / FPS
    assert [shot.start for shot in detect_range_scenes(path, .75, end)[1:]] == [1]
    assert [shot.start for shot in detect_range_scenes(path, .75, end + 1 / FPS)[1:]] == []
    # Starting on the flash also removes the earlier A evidence.
    assert [shot.start for shot in detect_range_scenes(path, 1, 1.25)[1:]] == pytest.approx([end])


@pytest.mark.parametrize('size', [8, 16, 64])
def test_sustained_color_change_is_not_a_flash_even_for_tiny_video(tmp_path, size):
    red = np.full((size, size, 3), (0, 0, 255), np.uint8)
    green = np.full((size, size, 3), (0, 255, 0), np.uint8)
    path = write_frames(tmp_path / 'color-cut.mp4', [red] * 24 + [green] * 24)
    for result in cuts(path, 2):
        assert result == pytest.approx([1], abs=.001)


def test_single_frame_range_does_not_invent_an_internal_cut(tmp_path):
    path = write_frames(tmp_path / 'one-frame.mp4', [texture()] * 4)
    selected = detect_range_scenes(path, 0, 1 / FPS)
    assert [(shot.start, shot.end) for shot in selected] == [(0, 1 / FPS)]


def test_fast_dissolve_has_one_reviewed_cut_in_both_entry_points(tmp_path):
    y, x = np.indices((128, 192))
    a = np.stack((x // 2, x // 4, 230 - x // 2), axis=2).astype(np.uint8)
    b = np.stack((230 - y // 2, y // 3, y // 2), axis=2).astype(np.uint8)
    frames = [a] * 12
    frames += [cv2.addWeighted(a, 1 - alpha, b, alpha, 0)
               for alpha in [.2, .4, .6, .8]]
    frames += [b] * 12
    path = write_frames(tmp_path / 'fast-dissolve.mp4', frames)
    full = detect_scene_index(path)
    events = []
    selected = detect_range_scenes(path, 0, len(frames) / FPS, transition_events=events)
    assert [shot['start'] for shot in full] == [0, 14 / FPS]
    assert [shot.start for shot in selected] == [0, 14 / FPS]
    assert events == [full[1]['transition_in']]


def test_repeated_two_frame_edits_keep_both_boundaries(tmp_path):
    a, b = texture(), texture(76)
    frames = [a] * 12 + [b, b, a, a, b, b, a, a] + [a] * 12
    path = write_frames(tmp_path / 'fast-montage.mp4', frames)
    for result in cuts(path, len(frames) / FPS):
        assert result == pytest.approx([i / FPS for i in [12, 14, 16, 18]], abs=.001)


def test_one_frame_content_insert_keeps_entry_and_exit(tmp_path):
    a, b = texture(), texture(76)
    path = write_frames(tmp_path / 'content-insert.mp4', [a] * 24 + [b] + [a] * 23)
    for result in cuts(path, 2):
        assert result == pytest.approx([1, 25 / FPS], abs=.001)


@pytest.mark.parametrize('insert_count', [1, 5])
def test_one_frame_montage_of_different_scenes_keeps_every_cut(tmp_path, insert_count):
    frames = [texture()] * 12
    frames += [texture(76 + i) for i in range(insert_count)]
    frames += [texture(95)] * 12
    path = write_frames(tmp_path / 'different-scenes.mp4', frames)
    for result in cuts(path, len(frames) / FPS):
        assert result == pytest.approx([i / FPS for i in range(12, 13 + insert_count)], abs=.001)


def test_low_contrast_grayscale_layout_cut(tmp_path):
    a = np.full((128, 192, 3), 60, np.uint8)
    b = a.copy()
    a[:, :96] = 100
    b[:96] = 100
    path = write_frames(tmp_path / 'gray-layout.mp4', [a] * 12 + [b] * 12)
    for result in cuts(path, 1):
        assert result == pytest.approx([.5], abs=.001)


def test_detector_rejects_non_monotonic_time_and_finishes_once():
    detector = SceneBoundaryDetector()
    detector.push(0, texture())
    with pytest.raises(ValueError, match='递增'):
        detector.push(0, texture())
    detector.push(1, texture(76))
    assert detector.finish() == [1]
    assert detector.finish() == []
    with pytest.raises(ValueError, match='结束'):
        detector.push(2, texture())
