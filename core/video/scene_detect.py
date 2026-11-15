from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO

import av

from video.orientation import display_bgr
from video.scene_features import SCENE_CUT_THRESHOLD, SceneBoundaryDetector
from video.timing import picture_end, relative_frame_time


def detect_scenes(
    video_path: str | Path | BinaryIO,
    threshold: float = SCENE_CUT_THRESHOLD,
    min_shot_duration: float = 0.0,
    *,
    check_current: Callable[[], None] | None = None,
) -> list[dict[str, Any]]:
    """结合空间变化、连续平移与闪光证据检测硬切，默认保留快速剪辑。"""
    if isinstance(video_path, (str, Path)):
        if not Path(video_path).exists():
            raise FileNotFoundError(f"视频文件不存在: {video_path}")
        video_path = str(video_path)

    cuts = [0.0]
    detector = SceneBoundaryDetector(threshold)

    def publish(times):
        for timestamp in times:
            if timestamp > cuts[-1] and timestamp - cuts[-1] >= min_shot_duration:
                cuts.append(timestamp)

    with av.open(video_path) as container:
        if not container.streams.video:
            raise ValueError('未找到视频画面')
        video_stream = container.streams.video[0]
        time_base = video_stream.time_base
        duration = float(video_stream.duration * time_base) if video_stream.duration is not None else 0.0

        for index, frame in enumerate(container.decode(video_stream)):
            if check_current is not None and index % 16 == 0:
                check_current()
            current_time = relative_frame_time(video_stream, frame.pts, frame.time_base)
            if video_stream.duration is None:
                duration = max(duration, picture_end(video_stream, frame))
            img = display_bgr(frame, video_stream)
            publish(detector.push(current_time, img))

        publish(detector.finish())

    if cuts[-1] < duration:
        cuts.append(duration)

    return scene_ranges(cuts[1:] or [duration])


def scene_ranges(ends: list[float]) -> list[dict[str, Any]]:
    shots = []
    start = 0.0
    for index, end in enumerate(ends, start=1):
        shots.append({
            "shot_id": f"shot_{index:03d}",
            "start": start,
            "end": end,
            "duration": end - start,
        })
        start = end
    return shots
