"""Verify the storyboard purification workflow with real video files."""

from pathlib import Path
from unittest.mock import Mock

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import api, media_export_api, purify_api
from app.main import app
from app.runtime_paths import get_runtime_paths
from tests.test_metadata import _create_test_video
from video.purify import analyze_shot_frames, match_seed_shots

SCAN = "/api/v1/video/purify/scan"
MATCH = "/api/v1/video/purify/match"
BATCH = "/api/v1/export/clips/batch"


def _motion_frames():
    background = np.full((90, 160, 3), 55, dtype=np.uint8)
    mouth = background.copy()
    mouth[45:57, 70:94] = 200
    action = background.copy()
    action[:, :100] = 200
    return background, mouth, action


def test_shot_activity_distinguishes_flats_mouth_and_action():
    background, mouth, action = _motion_frames()
    for color in (0, 255):
        flat = np.full_like(background, color)
        result = analyze_shot_frames([flat] * 4 + [background])
        assert result["flat_ratio"] == 0.8
        assert result["activity_score"] == 0
        assert result["activity_level"] == "flat"

    assert analyze_shot_frames([background])["activity_level"] == "low"
    assert analyze_shot_frames([background] * 5)["activity_score"] == 0
    local = analyze_shot_frames([background, mouth] * 2 + [background])
    assert local["activity_level"] == "low"
    assert local["active_area_ratio"] == 0.02
    large = analyze_shot_frames([background, action] * 2 + [background])
    assert large["activity_level"] == "high"
    assert large["active_area_ratio"] == 0.625

    tokens = np.zeros((5, 11, 384), dtype=np.float32)
    tokens[::2, :, 0] = 1
    tokens[1::2, :, 1] = 1
    semantic = analyze_shot_frames([background, mouth] * 2 + [background], tokens)
    assert semantic["activity_level"] == "low"
    assert np.linalg.norm(semantic["embedding"]) == pytest.approx(1)


def test_match_weights_multiple_views_and_keeps_seeds():
    vectors = {
        "front": np.array([1, 0, 0, 0]),
        "side": np.array([0, 1, 0, 0]),
        "rear": np.array([0, 0, 1, 0]),
        "front-close": np.array([0.95, 0, 0, np.sqrt(1 - 0.95**2)]),
        "side-close": np.array([0, 0.9, 0, np.sqrt(1 - 0.9**2)]),
        "unrelated": np.array([0, 0, 0, 1]),
    }
    for count, seeds in enumerate((["front"], ["front", "side"], ["front", "side", "rear"]), 1):
        matches = match_seed_shots(vectors, seeds)
        expected = seeds + ["front-close"] + (["side-close"] if count > 1 else [])
        assert [item["shot_id"] for item in matches] == expected
        assert all(item["is_seed"] == (i < count) for i, item in enumerate(matches))
        assert matches[0]["similarity"] == 1.0
        assert matches[0]["similarity_percent"] == 100
        assert matches[count]["similarity"] == pytest.approx(0.75 * 0.95 + 0.25 * 0.95 / count)
    assert [item["shot_id"] for item in
            match_seed_shots(vectors, ["front", "side"], min_similarity=0.8)] == [
        "front", "side", "front-close",
    ]
    assert match_seed_shots(vectors, ["missing"])[0]["is_seed"] is True


@pytest.fixture
def animation_source(tmp_path):
    background, mouth, action = _motion_frames()
    pairs = [
        (np.zeros_like(background),) * 2,
        (np.full_like(background, 255),) * 2,
        (background, mouth),
        (background, action),
    ]
    source = tmp_path / "animation.mp4"
    with av.open(str(source), "w") as output:
        stream = output.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = 160, 90, "yuv420p"
        for even, odd in pairs:
            for index in range(20):
                image = (even, odd)[index // 4 % 2]
                frame = av.VideoFrame.from_ndarray(image, format="bgr24")
                output.mux(stream.encode(frame))
        output.mux(stream.encode(None))

    client = TestClient(app)
    response = client.post("/api/v1/video/import", json={"path": str(source)})
    assert response.status_code == 200, response.text
    return client, {
        "video_source_id": response.json()["video_source_id"],
        "scenes": [{"shot_id": f"shot_{index + 1:03d}", "start": index, "end": index + 1}
                   for index in range(len(pairs))],
    }


def test_scan_and_match_cache_and_fallback(animation_source, monkeypatch):
    client, request = animation_source
    scan = Mock(wraps=purify_api.scan_video_purify)
    monkeypatch.setattr(purify_api, "scan_video_purify", scan)
    first = client.post(SCAN, json=request)
    assert first.status_code == 200, first.text
    result = first.json()
    assert result["dino_available"] is False
    assert [shot["activity_level"] for shot in result["shots"]] == ["flat", "flat", "low", "high"]
    assert result["summary"] == {"total": 4, "high": 1, "medium": 0, "low": 1, "flat": 2}
    assert "embeddings" not in result
    assert client.post(SCAN, json=request).json() == result
    match = client.post(MATCH, json={**request, "seed_shot_ids": ["shot_003"]})
    assert match.status_code == 200, match.text
    assert match.json() == {
        "dino_available": False, "matches": [], "seed_shot_ids": ["shot_003"],
        "message": "未检测到视觉模型，请在设置页配置 DINOv2 权重后使用角色/场景提纯",
    }
    assert scan.call_count == 1

    request["scenes"][0]["end"] = 0.8
    request["scenes"][1]["start"] = 0.8
    assert client.post(SCAN, json=request).json()["shots"][0]["end"] == 0.8
    assert scan.call_count == 2
    cache = get_runtime_paths().cache / "purify"
    assert len(list(cache.glob("*.json"))) == 2
    assert client.post("/api/v1/cache/clear").status_code == 200
    assert not list(cache.glob("*.json"))


def test_purify_rejects_previous_source_even_with_cache(animation_source, tmp_path):
    client, request = animation_source
    assert client.post(SCAN, json=request).status_code == 200
    replacement = _create_test_video(tmp_path / "other.mp4")
    replaced = client.post("/api/v1/video/import", json={"path": str(replacement)})
    assert replaced.status_code == 200, replaced.text
    assert client.post(SCAN, json=request).status_code == 409
    assert client.post(MATCH, json={**request, "seed_shot_ids": ["shot_001"]}).status_code == 409


def test_purify_does_not_publish_a_scan_after_source_switch(animation_source, monkeypatch):
    client, request = animation_source
    real_scan = purify_api.scan_video_purify

    def switch_after_scan(*args, **kwargs):
        result = real_scan(*args, **kwargs)
        api.reset_project_state()
        return result

    monkeypatch.setattr(purify_api, "scan_video_purify", switch_after_scan)
    assert client.post(SCAN, json=request).status_code == 409
    assert not list((get_runtime_paths().cache / "purify").glob("*.json"))


def test_purify_real_dino_match_scans_once(animation_source, monkeypatch):
    from video.scene_dino import _candidate_paths

    model = next((path for _, path in _candidate_paths() if path.is_file()), None)
    if model is None:
        pytest.skip("本机未安装 DINOv2 ONNX 权重")
    monkeypatch.delenv("MRA_SCENE_ENGINE", raising=False)
    monkeypatch.setenv("MRA_DINO_ONNX_PATH", str(model))
    client, request = animation_source
    scan = Mock(wraps=purify_api.scan_video_purify)
    monkeypatch.setattr(purify_api, "scan_video_purify", scan)
    matched = client.post(MATCH, json={**request, "seed_shot_ids": ["shot_003"], "min_similarity": .1})
    assert matched.status_code == 200, matched.text
    result = matched.json()
    assert result["dino_available"] is True
    assert result["matches"][0] == {
        "shot_id": "shot_003", "similarity": 1.0, "similarity_percent": 100, "is_seed": True,
    }
    assert any(not item["is_seed"] for item in result["matches"])
    scanned = client.post(SCAN, json=request)
    assert scanned.status_code == 200, scanned.text
    assert all(item["has_embedding"] for item in scanned.json()["shots"])
    assert scan.call_count == 1


def test_batch_writes_distinct_decodable_clips_and_validates_ranges(animation_source):
    client, request = animation_source
    body = {"video_source_id": request["video_source_id"], "clips": request["scenes"][2:]}
    for invalid in ([], [*body["clips"], {"shot_id": "invalid", "start": 4, "end": 5}],
                    body["clips"] * 251):
        assert client.post(BATCH, json={**body, "clips": invalid}).status_code == 400
    assert not get_runtime_paths().exports.exists()

    first = client.post(BATCH, json=body)
    assert first.status_code == 200, first.text
    result = first.json()
    directory = Path(result["directory"])
    assert directory.parent == get_runtime_paths().exports
    assert directory.name.startswith("purified_animation_")
    assert (result["exported_count"], result["failed_count"], result["total_count"]) == (2, 0, 2)
    for index, (item, clip) in enumerate(zip(result["items"], body["clips"]), 1):
        path = Path(item["path"])
        assert path.parent == directory
        assert path.name == f'{index:03d}_{clip["shot_id"]}_00-00-{clip["start"]:02d}_20f.mp4'
        assert item["filename"] == path.name
        assert item["duration"] == 1 and item["error"] == ""
        with av.open(str(path)) as exported:
            assert len(list(exported.decode(video=0))) == item["frames"] == 20

    renamed = client.post(BATCH, json={**body, "folder_name": "../A:B"})
    assert renamed.status_code == 200, renamed.text
    folder = Path(renamed.json()["directory"])
    assert folder.parent == directory.parent
    assert folder.name == "_A_B"
    retry = client.post(BATCH, json={**body, "folder_name": "../A:B"})
    assert retry.status_code == 200, retry.text
    assert Path(retry.json()["directory"]) != folder


def test_batch_reports_single_clip_failure_and_continues(animation_source, monkeypatch):
    client, request = animation_source
    write_clip = media_export_api._write_clip

    def fail_one(video_path, output, fps, start, end):
        if start == 0:
            output.write_bytes(b"unfinished")
            raise OSError("test write failure")
        return write_clip(video_path, output, fps, start, end)

    monkeypatch.setattr(media_export_api, "_write_clip", fail_one)
    response = client.post(BATCH, json={
        "video_source_id": request["video_source_id"], "clips": request["scenes"][:2],
    })
    assert response.status_code == 200, response.text
    result = response.json()
    assert (result["exported_count"], result["failed_count"], result["total_count"]) == (1, 1, 2)
    assert result["items"][0]["error"] and result["items"][0]["path"] == ""
    assert not result["items"][1]["error"]
    assert [path.name for path in Path(result["directory"]).iterdir()] == [result["items"][1]["filename"]]
