"""Tests for stage-2 inspiration library: schema v7 migration, star/note meta, search filters, cut-edit inheritance, and direct export."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import av
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import api
from app.main import app
from db import ReferenceLibrary
from db.connection import close_connection, set_db_path
from db.schema import SCHEMA_VERSION, init_schema
from schemas import Project, Shot, TimeRange, VideoInfo
from selection.store import SelectionStore


def test_schema_v6_upgrades_losslessly_with_star_and_note_defaults(tmp_path):
    db_path = tmp_path / "legacy_v6.db"
    conn = sqlite3.connect(db_path)
    init_schema(conn)
    conn.execute(
        "INSERT INTO projects(id, name, display_name, video_filename, video_fps) "
        "VALUES (1, 'old_proj', '旧项目', 'old.mp4', 24.0)"
    )
    conn.execute(
        "INSERT INTO shots(id, project_id, shot_id, start_time, end_time, duration, observations) "
        "VALUES (10, 1, 'shot_001', 0.0, 2.0, 2.0, '{\"description\":\"legacy shot\"}')"
    )
    # Downgrade to a real v6 shot layout by removing later columns and the star index.
    conn.execute("DROP INDEX IF EXISTS idx_shots_starred")
    conn.execute("ALTER TABLE shots DROP COLUMN starred")
    conn.execute("ALTER TABLE shots DROP COLUMN note")
    conn.execute("ALTER TABLE shots DROP COLUMN embedding")
    conn.execute("ALTER TABLE shots DROP COLUMN embedding_version")
    conn.execute("PRAGMA user_version = 6")
    conn.commit()
    conn.close()

    close_connection()
    set_db_path(db_path)
    lib = ReferenceLibrary()

    assert lib._conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    columns = {row[1] for row in lib._conn.execute("PRAGMA table_info(shots)")}
    assert {"starred", "note"} <= columns
    indexes = {
        row[1] for row in lib._conn.execute("PRAGMA index_list(shots)")
    }
    assert "idx_shots_starred" in indexes

    shot = lib.get_shot(10)
    assert shot.shot_id == "shot_001"
    assert shot.observations == {"description": "legacy shot"}
    assert shot.starred is False
    assert shot.note == ""
    assert shot.project_name == "旧项目"
    assert shot.video_filename == "old.mp4"
    assert shot.video_fps == pytest.approx(24.0)

    # Opening the migrated database with SelectionStore retains the latest version.
    SelectionStore(db_path)
    with sqlite3.connect(db_path) as check:
        assert check.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_shot_meta_syncs_memory_and_survives_reanalysis_and_cut_edit(sample_video):
    client = TestClient(app)
    imported = client.post("/api/v1/video/import", json={"path": str(sample_video)})
    assert imported.status_code == 200, imported.text
    source_id = imported.json()["video_source_id"]

    analyzed = client.post("/api/v1/video/analyze", json={"mode": "basic"})
    assert analyzed.status_code == 200, analyzed.text

    # Prepare two clear shots: [0, 2.5] and [2.5, end]
    edit_res = client.post(
        "/api/v1/shots/edit-cuts",
        json={"video_source_id": source_id, "cuts": [2.5]},
    )
    assert edit_res.status_code == 200, edit_res.text
    shots = edit_res.json()["shots"]
    assert len(shots) == 2
    shot1_id = shots[0]["library_id"]
    shot2_id = shots[1]["library_id"]
    assert shot1_id is not None and shot2_id is not None

    # Update star & note via PUT /library/shots/{db_id}/meta
    meta_res = client.put(
        f"/api/v1/library/shots/{shot1_id}/meta",
        json={"starred": True, "note": "主推镜转场节奏参考"},
    )
    assert meta_res.status_code == 200, meta_res.text
    detail = meta_res.json()
    assert detail["starred"] is True
    assert detail["note"] == "主推镜转场节奏参考"

    # Update manual tags and verify in-memory sync
    tag_res = client.put(
        f"/api/v1/library/shots/{shot1_id}/tags",
        json={"tags": ["推镜", "卡点"]},
    )
    assert tag_res.status_code == 200, tag_res.text
    assert api._project_state.shots[0].starred is True
    assert api._project_state.shots[0].note == "主推镜转场节奏参考"
    assert set(api._project_state.shots[0].manual_tags) == {"推镜", "卡点"}

    # Missing db_id returns 404
    assert (
        client.put("/api/v1/library/shots/999999/meta", json={"starred": True}).status_code
        == 404
    )

    # Re-saving the exact same analysis range must preserve starred & note in DB and backfill memory
    lib = api._get_library()
    re_project = api._project_state.model_copy(deep=True)
    for item in re_project.shots:
        item.starred = False
        item.note = ""
        item.manual_tags = []
    lib.save_analysis(re_project)
    assert re_project.shots[0].library_id == shot1_id
    assert re_project.shots[0].starred is True
    assert re_project.shots[0].note == "主推镜转场节奏参考"
    assert set(re_project.shots[0].manual_tags) == {"推镜", "卡点"}

    # Reloading project into memory preserves starred, note, and manual_tags
    pid = api._project_state.library_project_id
    assert pid is not None
    load_res = client.post(f"/api/v1/library/projects/{pid}/load")
    assert load_res.status_code == 200, load_res.text
    assert api._project_state.shots[0].starred is True
    assert api._project_state.shots[0].note == "主推镜转场节奏参考"
    assert set(api._project_state.shots[0].manual_tags) == {"推镜", "卡点"}

    # Add a note to shot2 and merge both shots via cut edit -> star and both notes are inherited
    assert (
        client.put(
            f"/api/v1/library/shots/{shot2_id}/meta",
            json={"starred": False, "note": "结尾缓出"},
        ).status_code
        == 200
    )
    merged_res = client.post(
        "/api/v1/shots/edit-cuts",
        json={"video_source_id": source_id, "cuts": []},
    )
    assert merged_res.status_code == 200, merged_res.text
    merged_shots = merged_res.json()["shots"]
    assert len(merged_shots) == 1
    assert merged_shots[0]["starred"] is True
    assert "主推镜转场节奏参考" in merged_shots[0]["note"]
    assert "结尾缓出" in merged_shots[0]["note"]


def test_search_filters_by_starred_frames_and_note_tag_project_name(tmp_path):
    client = TestClient(app)
    lib = api._get_library()

    vid_a = tmp_path / "eva_op.mp4"
    vid_b = tmp_path / "akira_chase.mp4"
    vid_a.write_bytes(b"video-a")
    vid_b.write_bytes(b"video-b")

    proj_a = Project(
        project_name="eva_proj",
        display_name="新世纪福音战士OP",
        video_path=str(vid_a),
        video=VideoInfo(
            filename="eva_op.mp4",
            duration=10.0,
            width=1280,
            height=720,
            fps=24.0,
            codec="h264",
        ),
        shots=[
            # 0.5s * 24fps = 12 frames
            Shot(
                shot_id="shot_001",
                time=TimeRange(start=0.0, end=0.5, duration=0.5),
                observations={"description": "fast flash cut"},
            ),
            # 2.0s * 24fps = 48 frames
            Shot(
                shot_id="shot_002",
                time=TimeRange(start=0.5, end=2.5, duration=2.0),
                observations={"description": "slow pan"},
            ),
        ],
    )
    pid_a = lib.save_analysis(proj_a)
    lib._conn.execute("UPDATE projects SET display_name=? WHERE id=?", ("新世纪福音战士OP", pid_a))
    lib._conn.commit()
    id_a1, id_a2 = proj_a.shots[0].library_id, proj_a.shots[1].library_id
    assert id_a1 is not None and id_a2 is not None

    # Create an archived shot on project A to ensure search and starred_count ignore it
    lib.update_shot_meta(id_a1, starred=True, note="黑白闪切 字体排布")
    lib.set_manual_tags_by_id(id_a1, ["闪切", "文字排布"])

    proj_b = Project(
        project_name="akira_proj",
        display_name="阿基拉追逐",
        video_path=str(vid_b),
        video=VideoInfo(
            filename="akira_chase.mp4",
            duration=6.0,
            width=1920,
            height=1080,
            fps=30.0,
            codec="h264",
        ),
        shots=[
            # 1.0s * 30fps = 30 frames
            Shot(
                shot_id="shot_001",
                time=TimeRange(start=0.0, end=1.0, duration=1.0),
                observations={"description": "bike drift"},
            ),
        ],
    )
    pid_b = lib.save_analysis(proj_b)
    lib._conn.execute("UPDATE projects SET display_name=? WHERE id=?", ("阿基拉追逐", pid_b))
    lib._conn.commit()
    id_b1 = proj_b.shots[0].library_id
    assert id_b1 is not None
    lib.update_shot_meta(id_b1, starred=True, note="机车光轨残影")
    lib.set_manual_tags_by_id(id_b1, ["光轨"])

    # Invalid frame range rejected (422)
    assert (
        client.post("/api/v1/search", json={"min_frames": 50, "max_frames": 10}).status_code
        == 422
    )

    # Full search checks project_name, video_fps, starred_count, total_count
    all_res = client.post("/api/v1/search", json={})
    assert all_res.status_code == 200, all_res.text
    all_data = all_res.json()
    assert all_data["total_count"] == 3
    assert all_data["starred_count"] == 2
    by_id = {item["id"]: item for item in all_data["shots"]}
    assert by_id[id_a1]["project_name"] == "新世纪福音战士OP"
    assert by_id[id_a1]["video_filename"] == "eva_op.mp4"
    assert by_id[id_a1]["video_fps"] == pytest.approx(24.0)
    assert by_id[id_a1]["starred"] is True
    assert by_id[id_a1]["note"] == "黑白闪切 字体排布"
    assert set(by_id[id_a1]["manual_tags"]) == {"闪切", "文字排布"}
    assert by_id[id_b1]["project_name"] == "阿基拉追逐"
    assert by_id[id_b1]["video_fps"] == pytest.approx(30.0)

    # starred_only filter
    starred_res = client.post("/api/v1/search", json={"starred_only": True}).json()
    assert {item["id"] for item in starred_res["shots"]} == {id_a1, id_b1}
    assert starred_res["total_count"] == 2
    assert starred_res["starred_count"] == 2

    # Frame range filter: 20..40 frames should match only id_b1 (30 frames)
    frame_res = client.post(
        "/api/v1/search",
        json={"min_frames": 20, "max_frames": 40},
    ).json()
    assert [item["id"] for item in frame_res["shots"]] == [id_b1]
    assert frame_res["total_count"] == 1

    # Query matching note
    note_res = client.post("/api/v1/search", json={"query": "光轨残影"}).json()
    assert [item["id"] for item in note_res["shots"]] == [id_b1]

    # Query matching tag name
    tag_res = client.post("/api/v1/search", json={"query": "文字排布"}).json()
    assert [item["id"] for item in tag_res["shots"]] == [id_a1]

    # Query matching project display_name
    proj_res = client.post("/api/v1/search", json={"query": "福音战士"}).json()
    assert {item["id"] for item in proj_res["shots"]} == {id_a1, id_a2}

    # Query matching observations via FTS5 still works
    obs_res = client.post("/api/v1/search", json={"query": "slow pan"}).json()
    assert [item["id"] for item in obs_res["shots"]] == [id_a2]

    # Re-analyze project B with a different shot range -> old starred shot is archived & excluded
    proj_b_new = proj_b.model_copy(
        update={
            "library_project_id": pid_b,
            "shots": [
                Shot(
                    shot_id="shot_001",
                    time=TimeRange(start=0.0, end=2.0, duration=2.0),
                )
            ],
        }
    )
    lib.save_analysis(proj_b_new)
    after_re = client.post("/api/v1/search", json={"starred_only": True}).json()
    assert [item["id"] for item in after_re["shots"]] == [id_a1]
    assert after_re["starred_count"] == 1


def test_batch_star_updates_only_selected_library_ids(sample_video):
    client = TestClient(app)
    imported = client.post("/api/v1/video/import", json={"path": str(sample_video)})
    assert imported.status_code == 200, imported.text
    api._project_state.shots = [
        Shot(shot_id=f"shot_{index}", time=TimeRange(start=index, end=index + 1, duration=1))
        for index in range(3)
    ]
    assert client.post("/api/v1/project/save").status_code == 200
    first, middle, last = [shot.library_id for shot in api._project_state.shots]

    response = client.post("/api/v1/library/shots/batch-star", json={
        "shot_ids": [first, last, first, 999999], "starred": True,
    })
    assert response.status_code == 200, response.text
    assert response.json() == {"updated_ids": [first, last], "starred": True, "starred_count": 2}
    shots = client.get("/api/v1/shots").json()["shots"]
    assert [(shot["library_id"], shot["starred"]) for shot in shots] == [
        (first, True), (middle, False), (last, True),
    ]

    removed = client.post("/api/v1/library/shots/batch-star", json={
        "shot_ids": [first], "starred": False,
    }).json()
    assert removed == {"updated_ids": [first], "starred": False, "starred_count": 1}
    assert client.get("/api/v1/shots").json()["shots"][0]["starred"] is False
    reopened = client.post(f"/api/v1/library/projects/{api._project_state.library_project_id}/load")
    assert reopened.json()["shot_count"] == 3
    reused = client.post("/api/v1/library/curate-ranges", json={
        "video_source_id": imported.json()["video_source_id"],
        "ranges": [{"start": 1, "end": 2}],
    })
    assert reused.status_code == 200, reused.text
    assert reused.json()["shot_ids"] == [middle]
    assert client.get("/api/v1/shots").json()["shots"][1]["starred"] is True


def test_curate_ranges_in_browse_mode_only_extracts_selected_shots(sample_video, monkeypatch):
    client = TestClient(app)
    imported = client.post("/api/v1/video/import", json={"path": str(sample_video)})
    assert imported.status_code == 200, imported.text
    source = imported.json()["video_source_id"]
    assert imported.json()["library_project_id"] is None
    ranges = [{"start": 0, "end": 1, "shot_id": "shot_001"}, {"start": 3, "end": 4}]
    endpoint = "/api/v1/library/curate-ranges"
    assert client.post(endpoint, json={"video_source_id": "wrong", "ranges": ranges}).status_code == 409
    invalid = client.post(endpoint, json={
        "video_source_id": source, "ranges": [ranges[0], {"start": 1, "end": 6}],
    })
    assert invalid.status_code == 422
    assert client.get("/api/v1/project/status").json()["library_project_id"] is None

    response = client.post(endpoint, json={"video_source_id": source, "ranges": ranges})
    assert response.status_code == 200, response.text
    curated = response.json()
    ids = curated["shot_ids"]
    assert curated == {
        "status": "ok", "project_id": curated["project_id"], "curated_count": 2,
        "shot_ids": ids, "starred_count": 2,
    }
    assert len(set(ids)) == 2
    for db_id in ids:
        thumbnail = client.get(f"/api/v1/library/shots/{db_id}/thumbnail")
        assert thumbnail.status_code == 200, thumbnail.text
        detail = client.get(f"/api/v1/library/shots/{db_id}").json()
        assert detail["provider_versions"]["analysis_current"] is True
        assert all(Path(path).parent.name.startswith("curated_") for path in detail["frame_paths"])

    for filters in ({}, {"starred_only": True}):
        found = client.post("/api/v1/search", json=filters).json()
        assert found["total_count"] == 2
        assert {item["id"] for item in found["shots"]} == set(ids)
        assert {(item["start_time"], item["end_time"]) for item in found["shots"]} == {(0, 1), (3, 4)}

    def unexpected_sampling(*args, **kwargs):
        pytest.fail("同一区间无需重复抽帧")

    monkeypatch.setattr(api, "iter_shot_frames", unexpected_sampling)
    client.post("/api/v1/library/shots/batch-star", json={"shot_ids": [ids[0]], "starred": False})
    repeated = client.post(endpoint, json={
        "video_source_id": source,
        "ranges": [{**ranges[0], "start": 0.0005, "end": 1.0005}],
    })
    assert repeated.json()["shot_ids"] == ids[:1]
    assert repeated.json()["starred_count"] == 2

    assert client.get("/api/v1/shots").json()["shots"] == []
    assert client.post("/api/v1/project/save").status_code == 200
    reopened = client.post(f"/api/v1/library/projects/{curated['project_id']}/load")
    assert reopened.json()["shot_count"] == 0
    assert client.post("/api/v1/search", json={"starred_only": True}).json()["starred_count"] == 2


def test_library_direct_export_clip_and_frame(sample_video):
    client = TestClient(app)
    imported = client.post("/api/v1/video/import", json={"path": str(sample_video)})
    assert imported.status_code == 200, imported.text
    analyzed = client.post("/api/v1/video/analyze", json={"mode": "basic"})
    assert analyzed.status_code == 200, analyzed.text

    shots = analyzed.json()["shots"]
    assert shots
    db_id = shots[0]["library_id"]
    assert db_id is not None

    # Clear working memory to confirm library export works independently of active workspace
    api.reset_project_state()

    clip_res = client.post(f"/api/v1/library/shots/{db_id}/export/clip")
    assert clip_res.status_code == 200, clip_res.text
    clip_payload = clip_res.json()
    assert clip_payload["status"] == "ok"
    assert clip_payload["filename"].endswith(".mp4")
    assert clip_payload["frame_count"] > 0
    clip_path = Path(clip_payload["path"])
    assert clip_path.is_file()
    with av.open(str(clip_path)) as container:
        assert len(container.streams.video) == 1
        decoded = list(container.decode(video=0))
        assert len(decoded) == clip_payload["frame_count"]

    # Default frame export uses shot midpoint
    frame_res = client.post(f"/api/v1/library/shots/{db_id}/export/frame", json={})
    assert frame_res.status_code == 200, frame_res.text
    frame_payload = frame_res.json()
    assert frame_payload["status"] == "ok"
    assert frame_payload["filename"].endswith(".png")
    assert frame_payload["width"] > 0 and frame_payload["height"] > 0
    frame_path = Path(frame_payload["path"])
    assert frame_path.is_file()
    with Image.open(frame_path) as img:
        assert img.format == "PNG"
        assert img.size == (frame_payload["width"], frame_payload["height"])

    # Explicit timestamp frame export also works
    explicit_res = client.post(
        f"/api/v1/library/shots/{db_id}/export/frame",
        json={"time": shots[0]["time"]["start"]},
    )
    assert explicit_res.status_code == 200, explicit_res.text
    assert Path(explicit_res.json()["path"]).is_file()

    # Nonexistent shot returns 404
    assert client.post("/api/v1/library/shots/999999/export/clip").status_code == 404
    assert client.post("/api/v1/library/shots/999999/export/frame").status_code == 404
