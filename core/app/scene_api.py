"""Read-only browsing of the working source, independent of full analysis and its assets."""
import json
import os
from bisect import bisect_right
from collections import OrderedDict
from concurrent.futures import Future
from contextlib import contextmanager
from io import BytesIO
from itertools import pairwise
from math import isfinite
from threading import Lock
from weakref import ref

import av
from fastapi import APIRouter, HTTPException, Query, Response
from PIL import Image

from app import api
from app.runtime_paths import get_runtime_paths
from app.settings import atomic_json
from db.paths import resolve_path
from video.frame_sampler import midpoint_frame
from video.metadata import picture_duration
from video.playback_file import (
    PlaybackSourceChanged,
    check_key,
    file_key,
    open_media,
    verified_digest,
)
from video.scene_detect import detect_scene_index as detect_scenes
from video.scene_detect import scene_ranges
from video.scene_dino import dino_session
from video.scene_features import SCENE_DETECT_VERSION

router = APIRouter()
_lock = Lock()
_pending = {}
_recent = OrderedDict()
_legacy_source = None


def _shared(key, build, *, remember=True):
    """Concurrent readers share one calculation. Only successful values can be reused."""
    with _lock:
        if key in _recent:
            _recent.move_to_end(key)
            return _recent[key]
        pending = _pending.get(key)
        if pending is None:
            _pending[key] = pending = Future()
            owner = True
        else:
            owner = False
    if not owner:
        return pending.result()
    try:
        value = build()
        if remember:
            with _lock:
                _recent[key] = value
                if len(_recent) > 128:
                    _recent.popitem(last=False)
        pending.set_result(value)
        return value
    except BaseException as exc:
        pending.set_exception(exc)
        raise
    finally:
        with _lock:
            del _pending[key]


@contextmanager
def _source(identity):
    global _legacy_source
    project = api._project_state
    original_path = project.video_path
    if not original_path:
        raise HTTPException(400, '请先导入视频')

    def check_project():
        current = api._project_state
        if api._video_source_id(current) != identity or current.video_path != original_path:
            raise HTTPException(409, '镜头请求属于另一份素材，请重新打开当前视频')

    check_project()
    path = resolve_path(original_path)
    try:
        with open_media(path) as file:
            key = file_key(file)

            def check_source():
                check_project()
                check_key(file, key)
                if not os.path.samestat(os.fstat(file.fileno()), path.stat()):
                    raise PlaybackSourceChanged('源视频已更换，请重新导入')

            # Playback already caches verified digests by file identity and change time.
            digest = _shared(('digest', path, key), lambda: verified_digest(file, key), remember=False)
            check_source()
            expected = project.source_hash
            if not expected or expected.startswith('legacy:'):
                # A legacy status may identify its source by path alone. Bind that open
                # project to the first verified content, without changing a project row.
                with _lock:
                    if _legacy_source is None or _legacy_source[0]() is not project:
                        _legacy_source = (ref(project), digest)
                    expected = _legacy_source[1]
            if digest != expected:
                raise PlaybackSourceChanged('源视频内容已改变，请重新导入')
            yield file, digest, check_source
            check_source()
    except PlaybackSourceChanged as exc:
        raise HTTPException(409, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, '源视频缺失，请重新关联同一视频') from exc
    except PermissionError as exc:
        raise HTTPException(403, '无法读取视频或镜头缓存，请检查文件权限') from exc
    except (OSError, ValueError, RuntimeError, av.FFmpegError) as exc:
        raise HTTPException(503, f'读取镜头失败，请重试：{exc}') from exc


def _valid_ends(ends):
    return (isinstance(ends, list) and bool(ends)
            and all(type(t) in (int, float) and isfinite(t) for t in ends)
            and ends[0] > 0 and all(start < end for start, end in pairwise(ends)))


def _valid_transitions(events, ends):
    if not isinstance(events, list):
        return False
    boundaries = set(ends[:-1])
    previous_end = 0.0
    for event in events:
        if not isinstance(event, dict) or set(event) != {'kind', 'start', 'end', 'cut'} or event['kind'] != 'transition':
            return False
        values = [event.get(name) for name in ('start', 'end', 'cut')]
        if not all(type(value) in (int, float) and isfinite(value) for value in values):
            return False
        start, end, cut = values
        if not previous_end <= start <= cut < end <= ends[-1] or cut not in boundaries:
            return False
        previous_end = end
    return True


def _valid_panel_events(events, ends):
    if not isinstance(events, list):
        return False
    for event in events:
        if not isinstance(event, dict) or event.get('type') != 'panel_replacement':
            return False
        region = event.get('region')
        if not isinstance(region, list) or len(region) != 4:
            return False
        start, end = event.get('start'), event.get('end')
        if not all(type(value) in (int, float) and isfinite(value) for value in (start, end, *region)):
            return False
        x, y, width, height = region
        if not (0 <= start < end <= ends[-1] and end <= ends[bisect_right(ends, start)]
                and 0 <= x < 1 and 0 <= y < 1 and width > 0 and height > 0
                and x + width <= 1 + 1e-8 and y + height <= 1 + 1e-8):
            return False
    return True


def _index(path, file, digest, check_source):
    try:
        saved = json.loads(path.read_bytes())
        if (isinstance(saved, dict) and saved.get('source_hash') == digest
                and saved.get('version') == SCENE_DETECT_VERSION and _valid_ends(saved.get('ends'))
                and _valid_transitions(saved.get('transitions'), saved['ends'])
                and _valid_panel_events(saved.get('panel_events'), saved['ends'])):
            return scene_ranges(saved['ends'], saved['transitions'], saved['panel_events'])
    except (FileNotFoundError, ValueError):
        pass
    scenes = detect_scenes(file, check_current=check_source)
    ends = [scene['end'] for scene in scenes]
    if not _valid_ends(ends):
        raise ValueError('没有检测到有效的镜头时间范围')
    check_source()
    transitions = [scene['transition_in'] for scene in scenes if 'transition_in' in scene]
    panels = [event for scene in scenes for event in scene.get('panel_events', ())]
    atomic_json(path, {'source_hash': digest, 'version': SCENE_DETECT_VERSION, 'ends': ends,
                       'transitions': transitions, 'panel_events': panels})
    return scenes


@router.get('/video/scene-index')
def scene_index(identity: str):
    with _source(identity) as (file, digest, check_source):
        version = SCENE_DETECT_VERSION if dino_session() is not None else f'{SCENE_DETECT_VERSION}-fallback'
        path = get_runtime_paths().cache / 'scene-index' / version / f'{digest}.json'
        scenes = _shared(('index', path), lambda: _index(path, file, digest, check_source))
        # Even a Matroska file without stream duration now has a known picture end.
        _shared(('duration', digest), lambda: scenes[-1]['end'])
        return {'video_source_id': identity, 'scenes': scenes}


def _thumbnail(file, digest, start, end, check_source):
    with av.open(file) as container:
        if not container.streams.video:
            raise ValueError('未找到视频画面')
        stream = container.streams.video[0]

        def read_duration():
            value = picture_duration(container, stream)
            check_source()
            return value

        duration = _shared(('duration', digest), read_duration)
        # Older releases persisted millisecond-rounded ends, including at EOF.
        if end > duration and end == round(duration, 3):
            end = duration
        if not 0 <= start < end <= duration:
            raise HTTPException(400, '镜头须满足 0 ≤ 开始 < 结束 ≤ 视频时长')
        try:
            pixels = midpoint_frame(container, stream, start, end)
        except RuntimeError as exc:
            raise HTTPException(400, str(exc)) from exc
    image = Image.fromarray(pixels[:, :, ::-1])
    image.thumbnail((256, 256), Image.Resampling.LANCZOS)
    output = BytesIO()
    image.save(output, format='JPEG', quality=78)
    check_source()
    return output.getvalue()


@router.get('/video/scene-thumbnail', response_class=Response)
def scene_thumbnail(identity: str, start: float = Query(ge=0, allow_inf_nan=False),
                    end: float = Query(gt=0, allow_inf_nan=False)):
    with _source(identity) as (file, digest, check_source):
        jpeg = _shared(('thumbnail', digest, start, end),
                       lambda: _thumbnail(file, digest, start, end, check_source))
        return Response(jpeg, media_type='image/jpeg', headers={'Cache-Control': 'no-store'})
