import os
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from shutil import copyfile
from threading import Event
from unittest.mock import Mock

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import api, scene_api
from app.main import app
from app.runtime_paths import get_runtime_paths
from schemas import Project, VideoInfo
from tests.test_metadata import _create_test_video
from tests.test_scene_detect import write_layout_video
from tests.test_selection_frames import write_vfr
from video import frame_sampler, playback_file
from video.metadata import read_video_metadata
from video.scene_features import SceneBoundaryDetector


@pytest.fixture(autouse=True)
def cold_browsing_cache(monkeypatch):
    monkeypatch.setattr(scene_api, '_recent', OrderedDict())


def import_video(client, path):
    response = client.post('/api/v1/video/import', json={'path': str(path)})
    response.raise_for_status()
    return response.json()['video_source_id']


def index(client, identity):
    return client.get('/api/v1/video/scene-index', params={'identity': identity})


def thumbnail(client, identity, start, end):
    return client.get('/api/v1/video/scene-thumbnail',
                      params={'identity': identity, 'start': start, 'end': end})


def test_unanalysed_video_is_browsable_during_another_operation(tmp_path):
    client = TestClient(app)
    identity = import_video(client, write_layout_video(tmp_path / 'layout.mp4', size=320, origin=10))
    before = api._project_state.model_dump()
    with api._project_operation_lock:
        scenes = index(client, identity)
        scenes.raise_for_status()
        assert scenes.json() == {'video_source_id': identity, 'scenes': [
            {'shot_id': 'shot_001', 'start': 0, 'end': 1, 'duration': 1},
            {'shot_id': 'shot_002', 'start': 1, 'end': 2, 'duration': 1}]}
        for i in (0, 1):
            response = thumbnail(client, identity, i, i + 1)
            response.raise_for_status()
            assert response.headers['content-type'] == 'image/jpeg'
            with Image.open(BytesIO(response.content)) as image:
                assert image.format == 'JPEG' and image.size == (256, 256)
                assert (image.getpixel((16, 100))[0] > 180) is (i == 0)
                assert (image.getpixel((240, 100))[0] > 180) is (i == 1)
    assert api._project_state.model_dump() == before
    assert api._library is None and not Path(before['assets_dir']).exists()


def test_concurrent_readers_share_scan_and_persistent_cache(tmp_path, monkeypatch):
    source = write_layout_video(tmp_path / 'original.mp4')
    client = TestClient(app)
    identity = import_video(client, source)
    entered, waiting, release = Event(), Event(), Event()
    detect = scene_api.detect_scenes

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return detect(*args, **kwargs)

    class ObservedFuture(Future):
        def result(self, *args, **kwargs):
            waiting.set()
            return super().result(*args, **kwargs)

    detector = Mock(side_effect=blocked)
    monkeypatch.setattr(scene_api, 'detect_scenes', detector)
    monkeypatch.setattr(scene_api, 'Future', ObservedFuture)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(index, client, identity)
        try:
            assert entered.wait(5)
            second = pool.submit(index, client, identity)
            assert waiting.wait(5)
            preview = client.get('/api/v1/video/source', params={'identity': identity},
                                 headers={'Range': 'bytes=0-15'})
            assert preview.status_code == 206 and preview.content == source.read_bytes()[:16]
        finally:
            release.set()
        responses = [first.result(timeout=5), second.result(timeout=5)]
    assert [r.status_code for r in responses] == [200, 200]
    assert responses[0].json() == responses[1].json()
    assert detector.call_count == 1

    # Reopen the same bytes from a new path with a cold process-level cache.
    scene_api._recent.clear()
    copyfile(source, tmp_path / 'copy.mp4')
    assert import_video(client, tmp_path / 'copy.mp4') == identity
    assert index(client, identity).json() == responses[0].json()
    assert detector.call_count == 1
    monkeypatch.setattr(scene_api, 'SCENE_DETECT_VERSION', 'another-detector-version')
    assert index(client, identity).status_code == 200
    assert detector.call_count == 2


def test_failed_scan_can_be_retried_and_damaged_cache_is_rebuilt(tmp_path, monkeypatch):
    client = TestClient(app)
    identity = import_video(client, write_layout_video(tmp_path / 'retry.mp4'))
    detect = scene_api.detect_scenes
    monkeypatch.setattr(scene_api, 'detect_scenes', Mock(side_effect=RuntimeError('暂时无法解码')))
    assert index(client, identity).status_code == 503
    directory = get_runtime_paths().cache / 'scene-index'
    assert not list(directory.rglob('*.json'))
    detector = Mock(wraps=detect)
    monkeypatch.setattr(scene_api, 'detect_scenes', detector)
    previous = index(client, identity)
    previous.raise_for_status()
    (cached,) = directory.rglob('*.json')
    cached.write_bytes(b'{"ends": [NaN]}')
    scene_api._recent.clear()
    assert index(client, identity).json() == previous.json()
    assert detector.call_count == 2


def test_switch_during_real_scan_stops_obsolete_decode(tmp_path, monkeypatch, sample_video):
    client = TestClient(app)
    identity = import_video(client, write_layout_video(tmp_path / 'first.mp4'))
    entered, release = Event(), Event()
    push = SceneBoundaryDetector.push
    times = []

    def blocked(detector, time, frame):
        times.append(time)
        if len(times) == 1:
            entered.set()
            assert release.wait(5)
        return push(detector, time, frame)

    monkeypatch.setattr(SceneBoundaryDetector, 'push', blocked)
    with ThreadPoolExecutor(1) as pool:
        scan = pool.submit(index, client, identity)
        try:
            assert entered.wait(5)
            assert import_video(client, sample_video) != identity
        finally:
            release.set()
        assert scan.result(timeout=5).status_code == 409
    assert len(times) < 48
    assert not list(get_runtime_paths().cache.rglob(f'{identity}.json'))
    assert index(client, identity).status_code == 409
    assert thumbnail(client, identity, 0, 1).status_code == 409


def test_lazy_vfr_thumbnails_reuse_verified_source_and_never_borrow_frames(tmp_path, monkeypatch):
    client = TestClient(app)
    source = write_vfr(tmp_path / 'vfr.mp4')
    identity = import_video(client, source)
    hasher = Mock(wraps=playback_file.hashlib.file_digest)
    monkeypatch.setattr(playback_file.hashlib, 'file_digest', hasher)
    decode = Mock(wraps=scene_api.midpoint_frame)
    monkeypatch.setattr(scene_api, 'midpoint_frame', decode)
    monkeypatch.setattr(scene_api, 'detect_scenes', Mock(side_effect=AssertionError('不应启动整片扫描')))
    for _ in range(2):
        for start, end, color in [(0, .04, 20), (.04, .11, 100), (.11, .14, 220)]:
            response = thumbnail(client, identity, start, end)
            response.raise_for_status()
            with Image.open(BytesIO(response.content)) as image:
                assert image.getpixel((17, 11))[0] == pytest.approx(color, abs=4)
    assert hasher.call_count == 1 and decode.call_count == 3
    assert thumbnail(client, identity, .05, .10).status_code == 400
    assert thumbnail(client, identity, 0, 30).status_code == 400
    assert not get_runtime_paths().cache.exists()

    # Preserve size and last-write time after an in-place edit. Cached pictures still
    # require a verified source on each read, including Windows NTFS change time.
    before = source.stat()
    with source.open('r+b') as file:
        file.seek(-1, os.SEEK_END)
        value = file.read(1)[0]
        file.seek(-1, os.SEEK_END)
        file.write(bytes([value ^ 1]))
    os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert thumbnail(client, identity, .04, .11).status_code == 409
    assert index(client, identity).status_code == 409
    assert hasher.call_count == 2
    source.unlink()
    assert thumbnail(client, identity, .04, .11).status_code == 404


def test_long_uncut_thumbnail_seeks_near_midpoint_and_converts_one_picture(tmp_path, monkeypatch):
    source = tmp_path / 'long.mp4'
    with av.open(str(source), 'w') as output:
        stream = output.add_stream('libx264', rate=2)
        stream.width, stream.height, stream.pix_fmt = 64, 48, 'yuv420p'
        stream.options = {'x264-params': 'keyint=10:min-keyint=10:scenecut=0'}
        for i in range(200):
            pixels = np.full((48, 64, 3), i, np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format='bgr24')):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    client = TestClient(app)
    identity = import_video(client, source)
    seek = frame_sampler._decode_from_seek
    decoded = []

    def count_frames(*args):
        for frame in seek(*args):
            decoded.append(frame.pts)
            yield frame

    convert = Mock(wraps=frame_sampler.display_bgr)
    monkeypatch.setattr(frame_sampler, '_decode_from_seek', count_frames)
    monkeypatch.setattr(frame_sampler, 'display_bgr', convert)
    result = thumbnail(client, identity, 0, 100)
    result.raise_for_status()
    with Image.open(BytesIO(result.content)) as image:
        assert image.getpixel((17, 11))[0] == pytest.approx(100, abs=4)
    assert len(decoded) <= 12 and convert.call_count == 1


def test_loaded_legacy_project_uses_real_picture_duration_and_binds_its_path(tmp_path, sample_video):
    client = TestClient(app)
    original = _create_test_video(tmp_path / 'prepared.mp4', duration=4 / 24)
    missing = tmp_path / 'legacy.mp4'
    meta = VideoInfo(**{**read_video_metadata(original), 'filename': missing.name, 'duration': 3})
    library = api._get_library()
    pid = library.save_analysis(Project(project_name='legacy', video=meta, video_path=str(missing)))
    assert library.get_project(pid).video_hash.startswith('legacy:')
    original.rename(missing)
    client.post(f'/api/v1/library/projects/{pid}/load').raise_for_status()
    identity = client.get('/api/v1/project/status').json()['video_source_id']
    assert identity == str(missing)
    before = api._project_state.model_dump()
    archived = library.get_project(pid)
    assert thumbnail(client, identity, 3 / 24, .167).status_code == 200
    assert thumbnail(client, identity, 0, .168).status_code == 400
    result = index(client, identity)
    result.raise_for_status()
    assert result.json()['video_source_id'] == identity
    assert result.json()['scenes'][-1]['end'] == 4 / 24
    assert api._project_state.model_dump() == before
    assert library.get_project(pid) == archived and library.list_shots(pid) == []
    copyfile(sample_video, missing)
    assert thumbnail(client, identity, 0, .167).status_code == 409
    assert index(client, identity).status_code == 409
