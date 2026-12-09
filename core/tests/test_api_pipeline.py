"""Pipeline 级集成测试。"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app


def test_import_and_analyze_sample_video(sample_video):
    """端到端：导入样本视频并完成轻量化分镜分析，确认进度与 Shot 结构完整。"""
    client = TestClient(app)

    # 1. 导入视频
    res = client.post("/api/v1/video/import", json={"path": str(sample_video)})
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"

    # 2. 分析视频
    res = client.post("/api/v1/video/analyze")
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["status"] == "ok"
    assert len(data["shots"]) > 0

    # 3. 读取项目状态
    res = client.get("/api/v1/project/status")
    assert res.status_code == 200
    status = res.json()
    assert status["progress"]["status"] in {"done", "completed_with_warnings"}
    assert status["progress"]["overall_progress"] == 1.0
    assert status["progress"]["stages"]["scene_detect"]["status"] == "completed"
    assert status["progress"]["stages"]["extract_frames"]["status"] == "completed"
    assert status["progress"]["stages"]["cv_analysis"]["status"] == "skipped"
    assert status["progress"]["stages"]["recipe_generation"]["status"] == "skipped"

    # 4. Shot 详情包含起止时间与代表帧
    first_shot_id = data["shots"][0]["shot_id"]
    res = client.get(f"/api/v1/shots/{first_shot_id}")
    assert res.status_code == 200
    shot = res.json()
    assert shot["frames"]
    assert shot["frame_timestamps"]
    assert shot["time"]["end"] > shot["time"]["start"]

    # 5. 导出 Markdown
    res = client.post("/api/v1/export/markdown")
    assert res.status_code == 200
    export = res.json()
    assert Path(export["path"]).exists()
    assert first_shot_id in export["markdown"]
    assert "起止时间" in export["markdown"]
    assert "帧号" in export["markdown"]
    assert "运动 (AI)" not in export["markdown"]

    # 6. 导出 JSON
    res = client.post("/api/v1/export/json")
    assert res.status_code == 200
    export = res.json()
    assert Path(export["path"]).exists()
    assert export["data"]["shots"][0]["shot_id"] == first_shot_id
