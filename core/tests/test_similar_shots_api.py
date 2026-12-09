import sqlite3
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import api
from app.main import app
from db.schema import init_schema
from schemas import Shot, TimeRange
from video import scene_dino as dino


def _vector(*coordinates):
    vec = np.zeros(dino.DINO_EMBEDDING_DIM, dtype=np.float32)
    vec[:len(coordinates)] = coordinates
    return vec


def _add_shot(lib, project_id, start, *, image=None, starred=False, vec=None, current=True, version=None):
    shot = Shot(
        shot_id=f"shot_{start}",
        time=TimeRange(start=start, end=start + 1, duration=1),
        frames=[str(image)] if image else [],
        starred=starred,
        provider_versions={"analysis_current": current},
    )
    shot_id = lib.save_shot(shot, project_id)
    if vec is not None:
        lib.update_shot_embedding(shot_id, dino.encode_embedding(vec), version or dino.DINO_EMBEDDING_VERSION)
    return shot_id


@pytest.fixture
def library():
    lib = api._get_library()
    with lib._conn:
        lib._conn.executemany(
            "INSERT INTO projects(id, name) VALUES (?, ?)",
            [(1, "第一部"), (2, "第二部")],
        )
    return lib


@pytest.fixture
def stub_session(monkeypatch):
    batches = []

    class Session:
        def run(self, output_names, inputs):
            images = inputs["pixel_values"]
            assert output_names == ["features"]
            assert images.shape[1:] == (3, 126, 126)
            assert images.dtype == np.float16
            batches.append(len(images))
            features = np.zeros((len(images), 11, dino.DINO_EMBEDDING_DIM), dtype=np.float32)
            features[:, :2, 0] = 1
            return [features]

    monkeypatch.setattr(dino, "dino_session", Session)
    return batches


def test_v7_to_v8_keeps_original_metadata_and_adds_defaults(tmp_path):
    with sqlite3.connect(tmp_path / "v7.db") as conn:
        init_schema(conn)
        conn.execute("ALTER TABLE shots DROP COLUMN embedding")
        conn.execute("ALTER TABLE shots DROP COLUMN embedding_version")
        conn.execute("PRAGMA user_version = 7")
        conn.execute("INSERT INTO projects (id, name) VALUES (1, '旧项目')")
        conn.execute(
            "INSERT INTO shots (id, project_id, shot_id, start_time, end_time, duration, starred, note) "
            "VALUES (5, 1, 'old', 1, 2, 1, 1, '卡点')"
        )
        init_schema(conn)
        assert conn.execute("PRAGMA user_version").fetchone() == (8,)
        assert conn.execute("SELECT id, starred, note, embedding, embedding_version FROM shots").fetchone() == (
            5, 1, "卡点", None, "",
        )


def test_embedding_codec_and_frame_pooling():
    tokens = np.zeros((2, 11, 384), dtype=np.float32)
    tokens[0, 0] = tokens[0, 1] = _vector(1)
    tokens[1, 0] = _vector(0, 1)
    tokens[1, 1] = _vector(0, 0, 1)
    tokens[:, 2:, 3] = 1
    assert np.allclose(dino.pool_frame_embedding(tokens[0]), _vector(1))
    pooled = dino.pool_frame_embedding(tokens)
    assert np.allclose(pooled, _vector(2 ** -0.5, 0.5, 0.5))
    blob = dino.encode_embedding(pooled)
    decoded = dino.decode_embedding(blob)
    assert len(blob) == 768
    assert decoded.dtype == np.float32
    assert np.allclose(decoded, pooled, atol=0.0005)
    assert dino.decode_embedding(None) is None
    assert dino.decode_embedding(blob[:-1]) is None
    assert dino.decode_embedding(np.full(384, np.nan, dtype="<f2").tobytes()) is None
    with pytest.raises(ValueError):
        dino.encode_embedding(np.ones(383))
    with pytest.raises(ValueError):
        dino.encode_embedding(_vector(np.inf))


def test_image_batches_and_chinese_paths(tmp_path, stub_session, monkeypatch):
    monkeypatch.setattr(dino, "BATCH_SIZE", 4)
    images = [np.zeros((8, 8, 3), np.uint8)] * 5
    assert all(np.array_equal(item, _vector(1)) for item in dino.extract_image_embeddings(images))
    assert stub_session == [4, 1]
    paths = [tmp_path / f"分镜第{index}帧.png" for index in range(5)]
    for path in paths[1:]:
        Image.new("RGB", (12, 8), "orange").save(path)
    shot = dino.extract_shot_embedding_from_paths(paths)
    assert np.array_equal(shot, _vector(1))
    assert stub_session[-1] == 3


def test_similarity_pools_target_and_ranks_only_current_matching_shots(library, tmp_path, stub_session):
    thumb = tmp_path / "参照缩略图.png"
    Image.new("RGB", (16, 16), "red").save(thumb)
    target = _add_shot(library, 1, 0)
    with library._conn:
        library._conn.execute("UPDATE shots SET thumbnail_path=? WHERE id=?", (str(thumb), target))
    lower = _add_shot(library, 1, 1, starred=True, vec=_vector(3, 4))
    closer = _add_shot(library, 1, 2, vec=_vector(4, 3))
    other = _add_shot(library, 2, 0, starred=True, vec=_vector(2))
    _add_shot(library, 1, 3, starred=True, vec=_vector(1), current=False)
    _add_shot(library, 1, 4, starred=True, vec=_vector(-1))
    _add_shot(library, 1, 5, starred=True, vec=_vector(1), version="old")
    client = TestClient(app)
    route = f"/api/v1/library/shots/{target}/similar"

    response = client.get(route)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["target"]["id"] == target
    assert data["dino_available"] is True
    assert (data["total_indexed"], data["missing_indexed"]) == (5, 1)
    assert [row["id"] for row in data["items"]] == [other, closer, lower]
    assert [row["similarity"] for row in data["items"]] == [1.0, 0.8, 0.6]
    assert [row["similarity_percent"] for row in data["items"]] == [100, 80, 60]
    listed = client.get("/api/v1/library/shots").json()["shots"]
    normal_shot = next(row for row in listed if row["id"] == other)
    assert {key: data["items"][0][key] for key in normal_shot} == normal_shot
    detail = client.get(f"/api/v1/library/shots/{target}").json()
    assert "embedding" not in detail and "embedding_version" not in detail
    assert library.get_shot(target).embedding_version == dino.DINO_EMBEDDING_VERSION
    assert stub_session == [1]

    scoped = client.get(route, params={"project_id": 1, "starred_only": True}).json()
    assert [row["id"] for row in scoped["items"]] == [lower]
    assert (scoped["total_indexed"], scoped["missing_indexed"]) == (2, 1)
    assert client.get(route, params={"project_id": 1, "min_similarity": 0.7, "limit": 1}).json()["items"][0]["id"] == closer
    assert client.get(route, params={"limit": 101}).status_code == 422
    assert client.get("/api/v1/library/shots/9999/similar").status_code == 404


def test_no_model_returns_friendly_status_and_can_still_use_existing_index(library, monkeypatch):
    monkeypatch.setattr(dino, "dino_session", lambda: None)
    old = _add_shot(library, 1, 0)
    target = _add_shot(library, 1, 1, vec=_vector(1))
    match = _add_shot(library, 1, 2, vec=_vector(1))
    client = TestClient(app)
    base = "/api/v1/library/shots"
    response = client.get(f"{base}/{old}/similar")
    assert response.status_code == 200
    assert response.json()["items"] == []
    assert response.json()["dino_available"] is False
    assert "设置" in response.json()["message"]
    assert client.get(f"{base}/{target}/similar").json()["items"][0]["id"] == match
    backfill = client.post("/api/v1/library/embeddings/backfill").json()
    assert backfill["remaining"] == 1
    assert backfill["processed"] == backfill["updated"] == backfill["skipped"] == 0
    assert backfill["dino_available"] is False


def test_backfill_batches_shots_skips_missing_images_and_preserves_existing_index(library, tmp_path, stub_session):
    good = tmp_path / "镜头.png"
    Image.new("RGB", (16, 9), "blue").save(good)
    missing = _add_shot(library, 1, 0, image=tmp_path / "丢失画面.png")
    first = _add_shot(library, 1, 1, image=good)
    second = _add_shot(library, 1, 2, image=good, vec=_vector(0, 1), version="old")
    retired = _add_shot(library, 1, 3, image=good, current=False)
    elsewhere = _add_shot(library, 2, 0, image=good)
    client = TestClient(app)
    response = client.post("/api/v1/library/embeddings/backfill", json={"project_id": 1, "limit": 3})
    assert response.status_code == 200, response.text
    data = response.json()
    assert (data["processed"], data["updated"], data["skipped"], data["remaining"]) == (3, 2, 1, 1)
    assert data["dino_available"] is True
    assert stub_session == [2]
    for indexed in [first, second]:
        assert library.get_shot(indexed).embedding == dino.encode_embedding(_vector(1))
    for unindexed in [missing, retired, elsewhere]:
        assert library.get_shot(unindexed).embedding is None
    saved = library.get_shot(first)
    saved.embedding = None
    saved.embedding_version = ""
    library.save_shot(saved, 1)
    assert library.get_shot(first).embedding_version == dino.DINO_EMBEDDING_VERSION


def test_analyze_curate_and_edit_index_saved_shots(sample_video, stub_session, monkeypatch):
    client = TestClient(app)
    imported = client.post("/api/v1/video/import", json={"path": str(sample_video)})
    assert imported.status_code == 200, imported.text
    source = imported.json()["video_source_id"]
    analyzed = client.post("/api/v1/video/analyze", json={"mode": "basic"})
    assert analyzed.status_code == 200, analyzed.text
    lib = api._get_library()
    pid = api._project_state.library_project_id
    analyzed_shots = lib.list_shots(pid)
    assert analyzed_shots and all(shot.embedding for shot in analyzed_shots)

    edited = client.post("/api/v1/shots/edit-cuts", json={"video_source_id": source, "cuts": [2.5]})
    assert edited.status_code == 200, edited.text
    assert all(lib.get_shot(shot["library_id"]).embedding for shot in edited.json()["shots"])

    route = "/api/v1/library/curate-ranges"
    curated = client.post(route, json={"video_source_id": source, "ranges": [{"start": 0.25, "end": 0.9}]})
    assert curated.status_code == 200, curated.text
    assert lib.get_shot(curated.json()["shot_ids"][0]).embedding

    def broken_inference(_):
        raise RuntimeError("inference failure")

    monkeypatch.setattr(dino, "extract_shot_embedding_from_paths", broken_inference)
    curated = client.post(route, json={"video_source_id": source, "ranges": [{"start": 1.0, "end": 1.6}]})
    assert curated.status_code == 200, curated.text
    assert lib.get_shot(curated.json()["shot_ids"][0]).embedding is None


def test_real_dinov2_extracts_unit_vectors_for_identical_images(monkeypatch):
    monkeypatch.delenv("MRA_SCENE_ENGINE", raising=False)
    model = next((path for _, path in dino._candidate_paths() if path.suffix == ".onnx" and path.is_file()), None)
    if model is None:
        pytest.skip("Local DINOv2 model file is unavailable")
    assert isinstance(model, Path)
    image = np.random.default_rng(42).integers(0, 256, (180, 256, 3), dtype=np.uint8)
    first, second = dino.extract_image_embeddings([image, image.copy()])
    for vec in [first, second]:
        assert vec is not None
        assert vec.shape == (384,)
        assert vec.dtype == np.float32
        assert np.linalg.norm(vec) == pytest.approx(1, abs=1e-6)
    assert float(first @ second) > 0.99
