from collections.abc import Iterable, Iterator
from itertools import chain
from math import isfinite
from pathlib import Path
from typing import Any

import av
import numpy as np
from PIL import Image

from video.orientation import display_bgr
from video.timing import relative_frame_time


def sample_frames(
    video_path: str | Path,
    start: float,
    end: float,
    count: int = 3,
) -> list[dict[str, Any]]:
    """Return unique representative frames with actual PTS in [start, end)."""
    targets = _representative_targets(start, end, count)
    frames = {}
    with av.open(str(video_path)) as container:
        video_stream = next(s for s in container.streams if s.type == "video")
        for frame in _decode_nearest_records(container, video_stream, targets, start=start, end=end):
            frames.setdefault(frame['pts'], {'timestamp': frame['timestamp'], 'image': frame['image']})

    return sorted(frames.values(), key=lambda frame: frame['timestamp'])


def _representative_targets(start: float, end: float, count: int) -> list[float]:
    if count <= 0:
        raise ValueError("count 必须大于 0")
    if not all(isfinite(value) for value in (start, end)) or not 0 <= start < end:
        raise ValueError('代表帧时间范围必须满足 0 <= start < end，且为有限数值')
    return [start + (end - start) * i / (count + 1) for i in range(1, count + 1)]


def _ordered_shot_targets(shots):
    previous_end = 0.0
    for shot in shots:
        start, end = shot['start'], shot['end']
        targets = _representative_targets(start, end, 5 if shot['duration'] > 5.0 else 3)
        if start < previous_end:
            raise ValueError('代表帧镜头必须按时间顺序排列且不能重叠')
        previous_end = end
        yield shot, targets


def iter_shot_frames(
    video_path: str | Path, shots: Iterable[dict[str, Any]],
) -> Iterator[tuple[dict[str, Any], int, list[dict[str, Any]]]]:
    """Yield (shot, requested count, frames) from one presentation-order decode."""
    requests = _ordered_shot_targets(shots)
    first = next(requests, None)
    if first is None:
        return

    with av.open(str(video_path)) as container:
        stream = next(s for s in container.streams if s.type == 'video')
        frames = _decode_from_seek(container, stream, first[0]['start'] or None)
        decoded = ((relative_frame_time(stream, f.pts, f.time_base), f) for f in frames)
        current = next(decoded, None)
        for shot, targets in chain((first,), requests):
            start, end = shot['start'], shot['end']
            while current is not None and current[0] < start:
                current = next(decoded, None)
            if current is None or current[0] >= end:
                raise RuntimeError(f'指定范围 [{start}, {end}) 内没有可解码帧')

            nearest = [current] * len(targets)
            while current[0] < targets[-1]:
                current = next(decoded, None)
                if current is None or current[0] >= end:
                    break  # Keep the boundary frame for the following shot.
                timestamp = current[0]
                for index, target in enumerate(targets):
                    if abs(timestamp - target) < abs(nearest[index][0] - target):
                        nearest[index] = current

            # Hold at most one decoded candidate per target. Only final winners need BGR.
            selected = {}
            for timestamp, frame in nearest:
                if frame.pts not in selected:
                    selected[frame.pts] = {'timestamp': timestamp, 'image': display_bgr(frame, stream)}
            yield shot, len(targets), sorted(selected.values(), key=lambda frame: frame['timestamp'])


def _decode_from_seek(container, stream, start: float | None) -> Iterator[av.VideoFrame]:
    """Start at or before the requested presentation time. None reads a fresh stream."""
    stream.codec_context.skip_frame = 'NONE'
    if start is None:
        return container.decode(stream)

    origin_pts = stream.start_time or 0
    seek_pts = origin_pts + int(start / stream.time_base)
    backoff_pts = max(1, int(1 / stream.time_base))
    while True:
        container.seek(seek_pts, stream=stream, backward=True)
        decoded = container.decode(stream)
        first = next(decoded, None)
        if first is not None:
            timestamp = relative_frame_time(stream, first.pts, first.time_base)
            if timestamp <= start or seek_pts == origin_pts:
                return chain((first,), decoded)
        if seek_pts == origin_pts:
            return iter(())
        # An open GOP can seek by decode time to a keyframe presented after
        # start, dropping its leading B-frames. Retry only an overshoot or EOF.
        decoded.close()
        seek_pts = max(origin_pts, seek_pts - backoff_pts)
        backoff_pts *= 2


def _decode_nearest_frame(
    container: av.container.InputContainer,
    video_stream: av.VideoStream,
    target_timestamp: float,
) -> np.ndarray:
    """Compatibility helper for single-time extraction, returning BGR pixels."""
    return _decode_nearest_records(container, video_stream, [target_timestamp])[0]['image']


def midpoint_frame(container, stream, start: float, end: float) -> np.ndarray:
    """Nearest actual picture to the middle, constrained to the half-open range."""
    targets = _representative_targets(start, end, 1)
    return _decode_nearest_records(container, stream, targets, start=start, end=end)[0]['image']


def _decode_nearest_records(
    container: av.container.InputContainer,
    video_stream: av.VideoStream,
    targets: list[float],
    *,
    start: float | None = None,
    end: float | None = None,
) -> list[dict[str, Any]]:
    """Decode nearest actual frame, with optional strict half-open evidence bounds."""
    if not targets or any(not isfinite(target) or target < 0 for target in targets):
        raise ValueError('目标帧时间必须为非负有限数值')
    best_frames = [None] * len(targets)
    best_diffs = [float('inf')] * len(targets)
    # No earlier frame can improve on one already at or before the first target.
    # Seeking there keeps a thumbnail from decoding half of a long uncut scene.
    for frame in _decode_from_seek(container, video_stream, targets[0]):
        actual_time = relative_frame_time(video_stream, frame.pts, frame.time_base)
        if start is not None and actual_time < start:
            continue
        if end is not None and actual_time >= end:
            break
        distances = [abs(actual_time - target) for target in targets]
        improved = [index for index, distance in enumerate(distances) if distance < best_diffs[index]]
        if improved:
            for index in improved:
                best_frames[index], best_diffs[index] = (frame, actual_time), distances[index]
        if actual_time >= targets[-1]:
            break

    if any(frame is None for frame in best_frames):
        if start is not None and end is not None:
            raise RuntimeError(f'指定范围 [{start}, {end}) 内没有可解码帧')
        raise RuntimeError(f'无法在目标时间 {targets}s 附近解码帧')

    records = {}
    for frame, timestamp in best_frames:
        if frame.pts not in records:
            records[frame.pts] = {'pts': frame.pts, 'timestamp': timestamp,
                                  'image': display_bgr(frame, video_stream)}
    return [records[frame.pts] for frame, _ in best_frames]


def create_contact_sheet(
    frames: list[np.ndarray],
    output_path: str | Path,
    max_width: int = 1920,
) -> Path:
    """将 BGR 帧转换为 RGB 后横向拼接成 Contact Sheet。"""
    if not frames:
        raise ValueError('联系表至少需要一帧画面')
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    images = [Image.fromarray(frame[:, :, ::-1]) for frame in frames]
    if max_width:
        total_width = sum(img.width for img in images)
        if total_width > max_width:
            scale = max_width / total_width
            images = [img.resize((int(img.width * scale), int(img.height * scale))) for img in images]

    widths, heights = zip(*(img.size for img in images))
    total_width = sum(widths)
    max_height = max(heights)

    contact = Image.new("RGB", (total_width, max_height))
    x_offset = 0
    for img in images:
        contact.paste(img, (x_offset, 0))
        x_offset += img.width

    contact.save(output_path, quality=90)
    return output_path
