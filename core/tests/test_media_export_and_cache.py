"""Tests for clip/frame media export (PyAV) and temporary cache inspection/cleanup."""

from __future__ import annotations

import os
import subprocess
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import api, scene_api
from app.main import app
from app.runtime_paths import get_runtime_paths
from tests.test_audio import write_av_video
from tests.test_selection_frames import write_vfr


def test_export_clip_produces_valid_mp4_with_frames_and_duration(sample_video):
    client = TestClient(app)

    # 未导入视频应返回 400
    assert (
        client.post(
            "/api/v1/export/clip",
            json={"video_source_id": "missing", "start": 0.0, "end": 1.0},
        ).status_code
        == 400
    )

    imported = client.post("/api/v1/video/import", json={"path": str(sample_video)})
    assert imported.status_code == 200, imported.text
    source_id = imported.json()["video_source_id"]

    # video_source_id 不匹配应返回 409
    assert (
        client.post(
            "/api/v1/export/clip",
            json={"video_source_id": "wrong-id", "start": 0.5, "end": 2.0},
        ).status_code
        == 409
    )

    # 非法范围应返回 400
    assert (
        client.post(
            "/api/v1/export/clip",
            json={"video_source_id": source_id, "start": 2.0, "end": 1.0},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/v1/export/clip",
            json={"video_source_id": source_id, "start": 0.0, "end": 99.0},
        ).status_code
        == 400
    )

    res = client.post(
        "/api/v1/export/clip",
        json={
            "video_source_id": source_id,
            "start": 0.5,
            "end": 2.5,
            "filename_prefix": "sakuga_cut",
        },
    )
    assert res.status_code == 200, res.text
    payload = res.json()
    assert payload["status"] == "ok"
    assert payload["filename"].startswith("sakuga_cut_")
    assert payload["filename"].endswith(".mp4")
    assert payload["start"] == pytest.approx(0.5)
    assert payload["end"] == pytest.approx(2.5)
    assert payload["duration"] == pytest.approx(2.0)
    assert payload["frame_count"] >= 40

    out_path = Path(payload["path"])
    assert out_path.is_file()
    assert out_path.parent == get_runtime_paths().exports / "clips"

    with av.open(str(out_path)) as container:
        assert len(container.streams.video) == 1
        vstream = container.streams.video[0]
        frames = list(container.decode(vstream))
        assert len(frames) == payload["frame_count"]
        assert vstream.width % 2 == 0 and vstream.height % 2 == 0
        if vstream.duration is not None and vstream.time_base is not None:
            actual_duration = float(vstream.duration * vstream.time_base)
            assert actual_duration == pytest.approx(2.0, abs=0.25)


def test_export_clip_preserves_aac_audio_when_present(tmp_path):
    client = TestClient(app)
    av_source = write_av_video(tmp_path / "with_audio.mp4", duration=3, audio=True)
    imported = client.post("/api/v1/video/import", json={"path": str(av_source)})
    assert imported.status_code == 200
    source_id = imported.json()["video_source_id"]

    res = client.post(
        "/api/v1/export/clip",
        json={"video_source_id": source_id, "start": 0.5, "end": 2.0},
    )
    assert res.status_code == 200, res.text
    out_path = Path(res.json()["path"])
    assert out_path.is_file()

    with av.open(str(out_path)) as container:
        assert len(container.streams.video) == 1
        assert len(container.streams.audio) == 1
        vframes = list(container.decode(video=0))
        assert len(vframes) == res.json()["frame_count"] > 0

    with av.open(str(out_path)) as container:
        astream = container.streams.audio[0]
        aframes = list(container.decode(astream))
        assert len(aframes) > 0
        total_audio_sec = sum(f.samples for f in aframes) / astream.rate
        assert total_audio_sec == pytest.approx(1.5, abs=0.2)


def test_vfr_clip_keeps_frame_spacing_duration_and_late_audio(tmp_path):
    source = tmp_path / "变帧率.mp4"
    with av.open(str(source), "w") as output:
        video = output.add_stream("libx264", rate=Fraction(24000, 1001))
        video.width, video.height, video.pix_fmt = 161, 121, "yuv444p"
        video.codec_context.time_base = Fraction(1, 24000)
        audio = output.add_stream("aac", rate=48000)
        audio.layout = "mono"
        for i, pts in enumerate((0, 1001, 3003, 4004, 8008)):
            frame = av.VideoFrame.from_ndarray(
                np.full((121, 161, 3), (i + 1) * 35, dtype=np.uint8), format="rgb24",
            )
            frame.pts, frame.time_base = 240000 + pts, Fraction(1, 24000)
            output.mux(video.encode(frame))
        output.mux(video.encode(None))
        for offset in range(0, 16000, 1024):
            signal = np.full((1, min(1024, 16000 - offset)), .5, dtype=np.float32)
            frame = av.AudioFrame.from_ndarray(signal, format="fltp", layout="mono")
            frame.sample_rate = 48000
            frame.pts, frame.time_base = 480000 + 7200 + offset, Fraction(1, 48000)
            output.mux(audio.encode(frame))
        output.mux(audio.encode(None))

    client = TestClient(app)
    source_id = client.post("/api/v1/video/import", json={"path": str(source)}).json()["video_source_id"]
    clip = client.post("/api/v1/export/clip", json={
        "video_source_id": source_id, "start": .06, "end": .23,
    })
    assert clip.status_code == 200, clip.text
    assert clip.json()["frame_count"] == 3
    with av.open(clip.json()["path"]) as exported:
        stream = exported.streams.video[0]
        assert (stream.width, stream.height) == (162, 122)
        assert float(stream.duration * stream.time_base) == pytest.approx(.17, abs=1e-6)
        frames = list(exported.decode(stream))
        assert [float(f.pts * f.time_base) for f in frames] == pytest.approx(
            [0, 3003 / 24000 - .06, 4004 / 24000 - .06], abs=1e-6,
        )
        assert frames[0].to_ndarray(format="rgb24").mean() == pytest.approx(70, abs=4)
    with av.open(clip.json()["path"]) as exported:
        stream = exported.streams.audio[0]
        assert float(stream.duration * stream.time_base) == pytest.approx(.17, abs=.001)
        samples = np.concatenate([f.to_ndarray().ravel() for f in exported.decode(stream)])
        assert float(np.sqrt(np.mean(samples[:int(.07 * stream.rate)] ** 2))) < .01
        assert np.flatnonzero(np.abs(samples) > .15)[0] / stream.rate == pytest.approx(.09, abs=.005)


def test_between_frame_boundaries_export_and_summary_count(tmp_path):
    client = TestClient(app)
    source = write_vfr(tmp_path / "short.mp4")
    source_id = client.post("/api/v1/video/import", json={"path": str(source)}).json()["video_source_id"]
    response = client.post("/api/v1/export/clip", json={
        "video_source_id": source_id, "start": .051, "end": .057,
    })
    assert response.status_code == 200, response.text
    with av.open(response.json()["path"]) as exported:
        stream = exported.streams.video[0]
        assert float(stream.duration * stream.time_base) == pytest.approx(.006, abs=1e-6)
        frame, = exported.decode(stream)
        assert frame.pts == 0
        assert frame.to_ndarray(format="rgb24").mean() == pytest.approx(100, abs=8)
    response = client.post("/api/v1/video/frame-counts", json={
        "video_source_id": source_id, "ranges": [[0, .15], [.04, .11], [.051, .057], [.11, .15]],
    })
    assert response.json() == {"frame_counts": [3, 1, 0, 1]}


def test_png_export_resolves_compositor_timestamp(tmp_path):
    source = write_av_video(tmp_path / "source.mp4", origin=10, duration=2, audio=False)
    client = TestClient(app)
    source_id = client.post("/api/v1/video/import", json={"path": str(source)}).json()["video_source_id"]
    response = client.post("/api/v1/export/frame", json={
        "video_source_id": source_id, "time": .708333, "direction": "presented",
    })
    assert response.status_code == 200, response.text
    assert response.json()["actual_time"] == 17 / 24


def test_export_frame_produces_lossless_png(sample_video):
    client = TestClient(app)
    imported = client.post("/api/v1/video/import", json={"path": str(sample_video)})
    assert imported.status_code == 200
    video_meta = imported.json()["video"]
    source_id = imported.json()["video_source_id"]

    assert (
        client.post(
            "/api/v1/export/frame",
            json={"video_source_id": source_id, "time": -0.1},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/v1/export/frame",
            json={"video_source_id": "bad-id", "time": 1.0},
        ).status_code
        == 409
    )

    res = client.post(
        "/api/v1/export/frame",
        json={
            "video_source_id": source_id,
            "time": 1.25,
            "filename_prefix": "keyframe_ref",
        },
    )
    assert res.status_code == 200, res.text
    payload = res.json()
    assert payload["status"] == "ok"
    assert payload["filename"].startswith("keyframe_ref_")
    assert payload["filename"].endswith(".png")
    assert payload["width"] == video_meta["width"]
    assert payload["height"] == video_meta["height"]
    assert 0.0 <= payload["actual_time"] <= 1.25 + 1e-6

    out_path = Path(payload["path"])
    assert out_path.is_file()
    assert out_path.parent == get_runtime_paths().exports / "frames"

    with Image.open(out_path) as img:
        assert img.format == "PNG"
        assert img.size == (payload["width"], payload["height"])


def test_cache_stats_and_clear_only_touch_temp_dirs():
    client = TestClient(app)
    paths = get_runtime_paths()

    # 创建应被保护的文件（数据库、配置、导出结果）
    paths.database.write_bytes(b"sqlite-keep")
    paths.settings.write_text('{"schema_version": 1, "dino_model_path": ""}', encoding="utf-8")
    exported_keep = paths.exports / "clips" / "keep.mp4"
    exported_keep.parent.mkdir(parents=True, exist_ok=True)
    exported_keep.write_bytes(b"exported-clip-keep")

    # 创建两类可清理临时缓存文件
    cache_file = paths.cache / "scene-index" / "v1" / "abc.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_bytes(b"1234567890")

    preview_file = paths.data_root / "selection_previews" / "tok.png"
    preview_file.parent.mkdir(parents=True, exist_ok=True)
    preview_file.write_bytes(b"png-preview-bytes")

    # 放入内存缓存条目，验证清理时会清空
    with scene_api._lock:
        scene_api._recent[("dummy", "key")] = ["cached"]

    stats_res = client.get("/api/v1/cache/stats")
    assert stats_res.status_code == 200
    stats = stats_res.json()
    expected_bytes = len(b"1234567890") + len(b"png-preview-bytes")
    assert stats["total_bytes"] == expected_bytes
    assert stats["file_count"] == 2
    by_key = {item["key"]: item for item in stats["categories"]}
    assert by_key["cache"]["bytes"] == len(b"1234567890")
    assert by_key["cache"]["file_count"] == 1
    assert by_key["selection_previews"]["bytes"] == len(b"png-preview-bytes")
    assert by_key["selection_previews"]["file_count"] == 1

    # 并发锁占用时清理返回 409
    with api._project_operation_lock:
        assert client.post("/api/v1/cache/clear").status_code == 409

    clear_res = client.post("/api/v1/cache/clear")
    assert clear_res.status_code == 200
    cleared = clear_res.json()
    assert cleared["cleared_bytes"] == expected_bytes
    assert cleared["cleared_files"] == 2
    assert cleared["remaining_bytes"] == 0

    assert not cache_file.exists()
    assert not preview_file.exists()
    with scene_api._lock:
        assert len(scene_api._recent) == 0

    # 受保护文件纹丝不动
    assert paths.database.read_bytes() == b"sqlite-keep"
    assert paths.settings.is_file()
    assert exported_keep.read_bytes() == b"exported-clip-keep"

    after_stats = client.get("/api/v1/cache/stats").json()
    assert after_stats["total_bytes"] == 0
    assert after_stats["file_count"] == 0


def test_cache_skips_directory_links_even_when_target_is_inside_data_root():
    client = TestClient(app)
    paths = get_runtime_paths()
    paths.cache.mkdir()
    paths.exports.mkdir()
    keep = paths.exports / "clip.mp4"
    keep.write_bytes(b"keep")
    for link in (paths.data_root / "selection_previews", paths.cache / "junction"):
        if os.name == "nt":
            subprocess.run(["cmd.exe", "/c", "mklink", "/J", str(link), str(paths.exports)],
                           check=True, capture_output=True)
        else:
            link.symlink_to(paths.exports, target_is_directory=True)
    assert client.get("/api/v1/cache/stats").json()["file_count"] == 0
    assert client.post("/api/v1/cache/clear").json()["cleared_files"] == 0
    assert keep.read_bytes() == b"keep"


@pytest.mark.skipif(os.name != "nt", reason="Windows file handle blocks deletion")
def test_cache_reports_a_file_locked_by_windows():
    client = TestClient(app)
    cache = get_runtime_paths().cache
    cache.mkdir()
    locked = cache / "locked.bin"
    locked.write_bytes(b"locked")
    (cache / "unlocked.bin").write_bytes(b"temp")
    with locked.open("rb"):
        cleared = client.post("/api/v1/cache/clear")
    assert cleared.json() == {
        "cleared_bytes": 4, "cleared_files": 1, "remaining_bytes": 6, "remaining_files": 1,
    }
    assert client.post("/api/v1/cache/clear").json()["remaining_files"] == 0
