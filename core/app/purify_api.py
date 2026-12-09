"""Scan and match shots from the current storyboard."""

import base64
import json
from hashlib import sha256
from itertools import pairwise
from math import isfinite

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.runtime_paths import get_runtime_paths
from app.scene_api import _shared, _source
from app.settings import atomic_json
from video.purify import PURIFY_VERSION, match_seed_shots, scan_video_purify
from video.scene_dino import DINO_EMBEDDING_VERSION, decode_embedding, dino_model

router = APIRouter()


class PurifyScene(BaseModel):
    shot_id: str = Field(min_length=1)
    start: float
    end: float


class PurifyScanRequest(BaseModel):
    video_source_id: str
    scenes: list[PurifyScene] = Field(min_length=1)


class PurifyMatchRequest(PurifyScanRequest):
    seed_shot_ids: list[str] = Field(min_length=1, max_length=5)
    min_similarity: float = Field(default=0.62, ge=0.1, le=0.99)


def _scan(req: PurifyScanRequest, file, digest, check_source) -> dict:
    scenes = [scene.model_dump() for scene in req.scenes]
    if any(not (isfinite(scene.start) and isfinite(scene.end) and 0 <= scene.start < scene.end)
           for scene in req.scenes):
        raise HTTPException(400, "镜头起止时间无效，请重新打开分镜墙")
    ordered = sorted(req.scenes, key=lambda scene: scene.start)
    if any(left.end > right.start for left, right in pairwise(ordered)):
        raise HTTPException(400, "镜头时间有重叠，请重新打开分镜墙")
    shot_ids = {scene.shot_id for scene in req.scenes}
    if len(shot_ids) != len(req.scenes):
        raise HTTPException(400, "镜头编号重复，请重新打开分镜墙")
    if isinstance(req, PurifyMatchRequest) and not shot_ids.issuperset(req.seed_shot_ids):
        raise HTTPException(400, "部分示例镜头已变更，请重新选择")

    model_path, session = dino_model()
    model = None
    if session is not None:
        info = model_path.stat()
        model = [DINO_EMBEDDING_VERSION, str(model_path), info.st_size, info.st_mtime_ns]
    fingerprint = sha256(json.dumps([digest, scenes, PURIFY_VERSION, model]).encode()).hexdigest()
    path = get_runtime_paths().cache / "purify" / f"{fingerprint}.json"

    def load_or_scan():
        try:
            return json.loads(path.read_bytes())
        except (FileNotFoundError, ValueError):
            pass
        result = scan_video_purify(file, scenes, check_current=check_source, session=session)
        result["embeddings"] = {
            shot_id: base64.b64encode(blob).decode("ascii")
            for shot_id, blob in result["embeddings"].items()
        }
        check_source()
        atomic_json(path, result)
        return result

    return _shared(("purify", path, req.video_source_id), load_or_scan, remember=False)


@router.post("/video/purify/scan")
def purify_scan(req: PurifyScanRequest):
    with _source(req.video_source_id) as (file, digest, check_source):
        result = _scan(req, file, digest, check_source)
        return {key: result[key] for key in ("dino_available", "shots", "summary")}


@router.post("/video/purify/match")
def purify_match(req: PurifyMatchRequest):
    with _source(req.video_source_id) as (file, digest, check_source):
        result = _scan(req, file, digest, check_source)
        available = result["dino_available"]
        matches = []
        message = ""
        if available:
            embeddings = {}
            for shot_id, encoded in result["embeddings"].items():
                vector = decode_embedding(base64.b64decode(encoded))
                if vector is not None:
                    embeddings[shot_id] = vector
            matches = match_seed_shots(embeddings, req.seed_shot_ids, min_similarity=req.min_similarity)
        else:
            message = "未检测到视觉模型，请在设置页配置 DINOv2 权重后使用角色/场景提纯"
        return {
            "dino_available": available,
            "matches": matches,
            "seed_shot_ids": req.seed_shot_ids,
            "message": message,
        }
