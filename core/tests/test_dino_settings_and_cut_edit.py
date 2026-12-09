"""Tests for DINOv2 settings/status inspection and manual timeline cut editing."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app import api
from app.main import app
from video import scene_dino


class _FakeSession:
    def __init__(self, provider: str):
        self._provider = provider

    def get_providers(self):
        return [self._provider]


def test_dino_status_reports_gpu_cpu_and_fallback(tmp_path, monkeypatch):
    monkeypatch.delenv("MRA_SCENE_ENGINE", raising=False)
    monkeypatch.delenv("MRA_DINO_ONNX_PATH", raising=False)
    monkeypatch.setattr(scene_dino, "default_dino_path", lambda: tmp_path / "missing-default.onnx")
    monkeypatch.setattr(scene_dino, "_onnx_runtime_available", lambda: True)
    scene_dino.clear_dino_cache()

    # 1. 未放权重时自动回退轻量分镜
    fallback = scene_dino.inspect_dino_status("")
    assert fallback["available"] is False
    assert fallback["mode"] == "fallback"
    assert fallback["source"] == "none"

    # 2. 设置了不存在的路径时返回清晰错误提示
    missing = scene_dino.inspect_dino_status(str(tmp_path / "not_found.onnx"))
    assert missing["available"] is False
    assert missing["mode"] == "fallback"
    assert missing["error"] and "不存在" in missing["error"]

    # 3. 指向有效本地文件并模拟 DirectML GPU 加速
    model_file = tmp_path / "dinov2-s14-fp16.onnx"
    model_file.write_bytes(b"fake-onnx")
    monkeypatch.setattr(scene_dino, "_load_session", lambda path: _FakeSession("DmlExecutionProvider"))
    gpu = scene_dino.inspect_dino_status(str(model_file))
    assert gpu["available"] is True
    assert gpu["mode"] == "gpu"
    assert gpu["provider"] == "DmlExecutionProvider"
    assert gpu["source"] == "settings"
    assert gpu["active_path"] == str(model_file.resolve())

    # 4. 模拟 CPU 推理
    monkeypatch.setattr(scene_dino, "_load_session", lambda path: _FakeSession("CPUExecutionProvider"))
    cpu = scene_dino.inspect_dino_status(str(model_file))
    assert cpu["available"] is True
    assert cpu["mode"] == "cpu"
    assert cpu["provider"] == "CPUExecutionProvider"


def test_settings_and_model_status_expose_dino_path(tmp_path, monkeypatch):
    monkeypatch.delenv("MRA_SCENE_ENGINE", raising=False)
    monkeypatch.delenv("MRA_DINO_ONNX_PATH", raising=False)
    monkeypatch.setattr(scene_dino, "default_dino_path", lambda: tmp_path / "missing-default.onnx")
    monkeypatch.setattr(scene_dino, "_onnx_runtime_available", lambda: True)
    monkeypatch.setattr(scene_dino, "_load_session", lambda path: _FakeSession("DmlExecutionProvider"))
    model_file = tmp_path / "custom-dino.onnx"
    model_file.write_bytes(b"fake-onnx")

    client = TestClient(app)
    current = client.get("/api/v1/settings").json()
    current["dino_model_path"] = str(model_file)
    saved = client.put("/api/v1/settings", json=current)
    assert saved.status_code == 200
    assert saved.json()["dino_model_path"] == str(model_file)

    status = client.get("/api/v1/models/status")
    assert status.status_code == 200
    dino = status.json()["dino"]
    assert dino["available"] is True
    assert dino["mode"] == "gpu"
    assert dino["configured_path"] == str(model_file)


def test_lightweight_analysis_skips_removed_motion_and_recipe_stages(sample_video):
    client = TestClient(app)

    initial_settings = client.get("/api/v1/settings")
    assert initial_settings.status_code == 200
    assert "enable_motion_measurement" not in initial_settings.json()

    model_status = client.get("/api/v1/models/status")
    assert model_status.status_code == 200
    assert "dino" in model_status.json()
    assert "available" in model_status.json()["dino"]
    assert "mode" in model_status.json()["dino"]

    imported = client.post("/api/v1/video/import", json={"path": str(sample_video)})
    assert imported.status_code == 200

    res = client.post("/api/v1/video/analyze", json={"mode": "basic"})
    assert res.status_code == 200, res.text
    status = client.get("/api/v1/project/status").json()
    assert status["progress"]["stages"]["cv_analysis"]["status"] == "skipped"
    assert status["progress"]["stages"]["recipe_generation"]["status"] == "skipped"
    first_shot = res.json()["shots"][0]
    assert first_shot["frames"]
    assert first_shot["ae_recipe"] == {}


def test_browse_scene_index_manual_cut_edit_and_reset(sample_video):
    client = TestClient(app)
    imported = client.post("/api/v1/video/import", json={"path": str(sample_video)})
    assert imported.status_code == 200
    source_id = imported.json()["video_source_id"]

    initial = client.get(f"/api/v1/video/scene-index?identity={source_id}")
    assert initial.status_code == 200

    # 手动拆成 3 段（切点 1.5s, 3.2s）
    updated = client.put(
        "/api/v1/video/scene-index",
        json={"video_source_id": source_id, "cuts": [1.5, 3.2]},
    )
    assert updated.status_code == 200
    scenes = updated.json()["scenes"]
    assert len(scenes) == 3
    assert [s["shot_id"] for s in scenes] == ["shot_001", "shot_002", "shot_003"]
    assert abs(scenes[0]["end"] - 1.5) < 1e-6
    assert abs(scenes[1]["end"] - 3.2) < 1e-6

    # 非法切点（越界或乱序）返回 400
    bad = client.put(
        "/api/v1/video/scene-index",
        json={"video_source_id": source_id, "cuts": [3.2, 1.5]},
    )
    assert bad.status_code == 400

    # 再次 GET 读取应保留手动结果
    reloaded = client.get(f"/api/v1/video/scene-index?identity={source_id}")
    assert reloaded.status_code == 200
    assert len(reloaded.json()["scenes"]) == 3

    # 重置恢复自动分镜
    reset = client.delete(f"/api/v1/video/scene-index?identity={source_id}")
    assert reset.status_code == 200
    assert reset.json()["manual_edited"] is False


def test_analyzed_project_edit_cuts_recomputes_only_affected_and_keeps_manual_tags(sample_video):
    client = TestClient(app)
    imported = client.post("/api/v1/video/import", json={"path": str(sample_video)})
    assert imported.status_code == 200
    source_id = imported.json()["video_source_id"]

    analyzed = client.post("/api/v1/video/analyze", json={"mode": "basic"})
    assert analyzed.status_code == 200

    # 先设为清晰的两段：[0, 2.5] 和 [2.5, end]，方便精确验证“拆分第 1 段时第 2 段完全复用”
    first_edit = client.post(
        "/api/v1/shots/edit-cuts",
        json={"video_source_id": source_id, "cuts": [2.5]},
    )
    assert first_edit.status_code == 200
    shots = first_edit.json()["shots"]
    assert len(shots) == 2

    # 给两个镜头分别打手动标签，并在内存中给第 2 个镜头写入自定义观察字段以验证是否被原样保留
    shot1_id = shots[0]["library_id"]
    shot2_id = shots[1]["library_id"]
    assert shot1_id is not None and shot2_id is not None
    assert client.put(f"/api/v1/library/shots/{shot1_id}/tags", json={"tags": ["转场重点"]}).status_code == 200
    assert client.put(f"/api/v1/library/shots/{shot2_id}/tags", json={"tags": ["保留镜头"]}).status_code == 200
    api._project_state.shots[1].observations = {"subject_type": "custom_preserved_marker"}

    # 把第 1 段 [0, 2.5] 在 1.2s 处拆分；第 2 段 [2.5, end] 边界未变，应 100% 复用
    split_res = client.post(
        "/api/v1/shots/edit-cuts",
        json={"video_source_id": source_id, "cuts": [1.2, 2.5]},
    )
    assert split_res.status_code == 200
    payload = split_res.json()
    assert payload["recomputed_count"] == 2
    assert payload["preserved_count"] == 1
    assert len(payload["shots"]) == 3
    assert [s["shot_id"] for s in payload["shots"]] == ["shot_001", "shot_002", "shot_003"]
    # 第 3 个镜头（原第 2 段）原样保留了观察字段
    assert payload["shots"][2]["observations"]["subject_type"] == "custom_preserved_marker"

    # 验证数据库里手动标签全部保留：拆分出来的两段继承了 "转场重点"，复用段保留了 "保留镜头"
    lib = api._get_library()
    for shot in payload["shots"][:2]:
        detail = lib.get_shot(shot["library_id"])
        assert "转场重点" in detail.manual_tags
    detail_preserved = lib.get_shot(payload["shots"][2]["library_id"])
    assert "保留镜头" in detail_preserved.manual_tags

    # 再把前两段合并回去（cuts=[2.5]），验证编号干净连续且重开项目不重名
    merge_res = client.post(
        "/api/v1/shots/edit-cuts",
        json={"video_source_id": source_id, "cuts": [2.5]},
    )
    assert merge_res.status_code == 200
    merged_shots = merge_res.json()["shots"]
    assert [s["shot_id"] for s in merged_shots] == ["shot_001", "shot_002"]
    pid = api._project_state.library_project_id
    reloaded = client.post(f"/api/v1/library/projects/{pid}/load")
    assert reloaded.status_code == 200
    reloaded_shots = client.get("/api/v1/shots").json()["shots"]
    assert [s["shot_id"] for s in reloaded_shots] == ["shot_001", "shot_002"]
