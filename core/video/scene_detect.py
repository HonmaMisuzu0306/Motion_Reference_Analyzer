from bisect import bisect_right
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO

import av

from video.orientation import display_bgr
from video.scene_dino import DinoSceneDetector, dino_session
from video.scene_features import SCENE_CUT_THRESHOLD, SceneBoundaryDetector
from video.scene_panel_events import PanelReplacementDetector
from video.scene_transitions import TransitionReview
from video.timing import picture_end, relative_frame_time


def create_scene_detector(threshold: float = SCENE_CUT_THRESHOLD) -> DinoSceneDetector | SceneBoundaryDetector:
    # The public RGB threshold belongs to the lightweight detector.
    session = dino_session() if threshold == SCENE_CUT_THRESHOLD else None
    return DinoSceneDetector(session) if session is not None else SceneBoundaryDetector(threshold)


class SceneEventReview:
    """Share event and boundary reconciliation between full and half-open scans."""

    def __init__(self):
        self.transitions = TransitionReview()
        self.panels = PanelReplacementDetector()
        self.panel_events = []

    def push(self, time, image):
        self.transitions.push(time, image)
        self.panel_events.extend(self.panels.feed(time, image))

    def finish(self, cuts, end, min_shot_duration=0.0):
        self.panel_events.extend(self.panels.finish())
        continuous = self.panels.continuous_boundaries
        transitions = [event for event in self.transitions.finish() if event['cut'] not in continuous]
        cuts = reviewed_cuts([t for t in cuts if t == cuts[0] or t not in continuous],
                             transitions, min_shot_duration=min_shot_duration)
        # A real cut invalidates a local track that would cross between shots.
        limits = [*cuts, end]
        panels = [event for event in self.panel_events if cuts[0] <= event['start'] < event['end'] <= end
                  and event['end'] <= limits[bisect_right(cuts, event['start'])]]
        panels.sort(key=lambda event: (event['start'], event['region'][0], event['region'][1]))
        return cuts, transitions, panels


def detect_scenes(
    video_path: str | Path | BinaryIO,
    threshold: float = SCENE_CUT_THRESHOLD,
    min_shot_duration: float = 0.0,
    *,
    check_current: Callable[[], None] | None = None,
    transition_events: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """检测硬切，并按需复核转场区间和局部换画。"""
    if isinstance(video_path, (str, Path)):
        if not Path(video_path).exists():
            raise FileNotFoundError(f"视频文件不存在: {video_path}")
        video_path = str(video_path)

    cuts = [0.0]
    review = SceneEventReview() if transition_events is not None else None

    def publish(times):
        for timestamp in times:
            if timestamp > cuts[-1] and timestamp - cuts[-1] >= min_shot_duration:
                cuts.append(timestamp)

    with av.open(video_path) as container:
        if not container.streams.video:
            raise ValueError('未找到视频画面')
        if check_current is not None:
            check_current()
        detector = create_scene_detector(threshold)
        if check_current is not None:
            check_current()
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
            if review is not None:
                review.push(current_time, img)

        publish(detector.finish())

    events, panels = [], []
    if review is not None:
        cuts, events, panels = review.finish(cuts, duration, min_shot_duration)
        transition_events.extend(events)
    if cuts[-1] < duration:
        cuts.append(duration)

    return scene_ranges(cuts[1:] or [duration], events, panels)


def detect_scene_index(video_path, *, check_current=None) -> list[dict[str, Any]]:
    """Product segmentation: logical midpoint cuts plus independent transition spans."""
    return detect_scenes(video_path, check_current=check_current, transition_events=[])


def reviewed_cuts(cuts, events, *, min_shot_duration=0.0):
    """Replace only confirmed event interiors; unrelated hard cuts remain untouched."""
    if not events:
        return cuts
    remaining = [time for time in cuts if time == cuts[0] or not any(
        event['start'] <= time <= event['end'] for event in events)]
    remaining.extend(event['cut'] for event in events if event['cut'] is not None)
    result = []
    for time in sorted(set(remaining)):
        if not result or time - result[-1] >= min_shot_duration:
            result.append(time)
    return result


def scene_ranges(ends: list[float], transitions=(), panel_events=()) -> list[dict[str, Any]]:
    shots = []
    incoming = {event['cut']: event for event in transitions if event['cut'] is not None}
    start = 0.0
    for index, end in enumerate(ends, start=1):
        shots.append({
            "shot_id": f"shot_{index:03d}",
            "start": start,
            "end": end,
            "duration": end - start,
        })
        if start in incoming:
            shots[-1]['transition_in'] = incoming[start]
        start = end
    for event in panel_events:
        owner = bisect_right(ends, event['start'])
        shots[owner].setdefault('panel_events', []).append(event)
    return shots
