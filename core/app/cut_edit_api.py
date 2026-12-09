"""Manual cut editing for analyzed projects with partial recompute and tag preservation."""

from __future__ import annotations

import logging
from copy import copy
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from PIL import Image
from pydantic import BaseModel

from app import api
from app.config import get_config
from app.scene_api import validate_cuts
from app.settings import atomic_json
from db.paths import resolve_path, video_hash
from schemas import Shot, TimeRange
from video.frame_sampler import create_contact_sheet, iter_shot_frames
from video.scene_features import SCENE_DETECT_VERSION
from video.timing import VIDEO_CLOCK_VERSION

logger = logging.getLogger(__name__)
router = APIRouter()

_RANGE_TOLERANCE_SEC = 1e-3


class EditCutsRequest(BaseModel):
    video_source_id: str
    cuts: list[float]


def _resolve_existing_frame_paths(shot: Shot, project_dir: Path) -> list[str]:
    resolved: list[str] = []
    for frame in shot.frames:
        frame_path = Path(frame)
        if frame_path.is_absolute() or len(frame_path.parts) > 1:
            candidate = resolve_path(frame)
            resolved.append(str(candidate) if candidate else frame)
        else:
            candidate = (project_dir / "shots" / shot.shot_id / frame).resolve()
            resolved.append(str(candidate))
    return resolved


def _collect_existing_shot_meta(project) -> dict[int, dict]:
    """Map old shot index -> manual_tags, starred, and note from ReferenceLibrary and memory."""
    lib = api._get_library() if project.library_project_id else None
    current_db_shots = lib._current_shots(project.library_project_id) if lib else []
    db_by_id = {item.id: item for item in current_db_shots}
    by_index: dict[int, dict] = {}
    for idx, shot in enumerate(project.shots):
        db_shot = db_by_id.get(shot.library_id) if shot.library_id is not None else None
        if db_shot is None and current_db_shots:
            db_shot = next(
                (
                    item
                    for item in current_db_shots
                    if abs(item.start_time - shot.time.start) <= _RANGE_TOLERANCE_SEC
                    and abs(item.end_time - shot.time.end) <= _RANGE_TOLERANCE_SEC
                ),
                None,
            )
        if db_shot is None and lib is not None and shot.library_id is not None:
            db_shot = lib._shots.get_by_id(shot.library_id)

        db_tags = lib._tags.manual_names(db_shot.id) if (lib is not None and db_shot is not None) else []
        merged_tags = list(dict.fromkeys([*db_tags, *shot.manual_tags]))
        starred = bool(db_shot.starred) if db_shot is not None else bool(shot.starred)
        note = db_shot.note if (db_shot is not None and db_shot.note) else (shot.note or "")
        by_index[idx] = {
            "tags": merged_tags,
            "starred": starred,
            "note": note,
        }
    return by_index


def _overlapping_meta(start: float, end: float, old_shots: list[Shot], old_meta: dict[int, dict]) -> dict:
    collected_tags: list[str] = []
    seen_tags: set[str] = set()
    starred = False
    collected_notes: list[str] = []
    seen_notes: set[str] = set()
    for idx, old_shot in enumerate(old_shots):
        meta = old_meta.get(idx)
        if not meta:
            continue
        overlap = min(end, old_shot.time.end) - max(start, old_shot.time.start)
        if overlap > _RANGE_TOLERANCE_SEC:
            for name in meta["tags"]:
                if name not in seen_tags:
                    seen_tags.add(name)
                    collected_tags.append(name)
            if meta["starred"]:
                starred = True
            note_text = (meta["note"] or "").strip()
            if note_text and note_text not in seen_notes:
                seen_notes.add(note_text)
                collected_notes.append(note_text)
    return {
        "tags": collected_tags,
        "starred": starred,
        "note": "\n".join(collected_notes),
    }


def _persist_edited_shots_to_library(project, inherited_tags: dict[int, list[str]]) -> int:
    """Save updated shot list atomically, backfilling library_id and preserving manual tags/star/note."""
    preserved_tags = 0
    try:
        lib = api._get_library()
        with lib._conn:
            pid = lib.save_project(project, commit=False)
            lib._conn.execute(
                "UPDATE shots SET provider_versions="
                "json_set(provider_versions,'$.analysis_current',json('false')) "
                "WHERE project_id=?",
                (pid,),
            )
            for idx, shot in enumerate(project.shots):
                saved_shot = copy(shot)
                saved_shot.provider_versions = {**shot.provider_versions, "analysis_current": True}
                db_id = lib.save_shot(saved_shot, pid, commit=False, index_visuals=True)
                lib._conn.execute(
                    "UPDATE shots SET shot_id=?, starred=?, note=? WHERE id=?",
                    (shot.shot_id, 1 if shot.starred else 0, shot.note or "", db_id),
                )
                shot.library_id = db_id
                tags = inherited_tags.get(idx)
                existing_manual = lib._tags.manual_names(db_id)
                if tags:
                    merged = list(dict.fromkeys([*existing_manual, *tags]))
                    if merged != existing_manual:
                        lib._tags.set_shot_tags(db_id, merged, commit=False)
                    shot.manual_tags = merged
                    preserved_tags += len(merged)
                else:
                    shot.manual_tags = list(existing_manual)
        project.library_project_id = pid
        project.library_warning = ""
        from projects.session import SessionState, write_session

        try:
            write_session(SessionState(project_id=pid))
        except OSError:
            logger.warning("手动修切点已入库，但会话恢复偏好写入失败", exc_info=True)
        return preserved_tags
    except Exception as exc:
        logger.warning("手动修切点保存到参考库失败: %s", exc)
        raise HTTPException(503, "切点未保存到分镜库，请重试") from exc


@router.post("/shots/edit-cuts")
@api._exclusive_project_operation
def edit_project_cuts(req: EditCutsRequest):
    project = api._project_state
    if project.video is None or project.video_path is None:
        raise HTTPException(400, "请先导入视频")
    if not project.shots:
        raise HTTPException(400, "当前项目还没有已分析镜头，请先运行分析或在浏览模式下调整切点")
    if api._video_source_id(project) != req.video_source_id:
        raise HTTPException(409, "切点修改请求属于另一份素材，请刷新当前项目")

    video_path = api._resolve_video_path()
    source_hash = video_hash(video_path)
    if project.source_hash and not project.source_hash.startswith("legacy:") and source_hash != project.source_hash:
        raise HTTPException(409, "源视频内容已改变，请重新导入")

    old_shots = project.shots
    duration = old_shots[-1].time.end
    cuts = validate_cuts(req.cuts, duration, project.video.fps, [shot.time.end for shot in old_shots[:-1]])

    boundaries = [0.0, *cuts, duration]
    new_ranges = [
        (boundaries[i], boundaries[i + 1])
        for i in range(len(boundaries) - 1)
    ]

    old_meta = _collect_existing_shot_meta(project)
    project_dir = api._ensure_project_dirs(project.project_name, project=project)
    config = get_config()

    reused_by_index: dict[int, Shot] = {}
    recompute_metas: list[dict] = []
    recompute_indices: list[int] = []
    inherited_tags: dict[int, list[str]] = {}
    inherited_meta: dict[int, dict] = {}
    used_old: set[int] = set()

    for idx, (start, end) in enumerate(new_ranges):
        shot_id = f"shot_{idx + 1:03d}"
        matched_idx = next(
            (
                old_idx
                for old_idx, old in enumerate(old_shots)
                if old_idx not in used_old
                and old.time.start == start
                and old.time.end == end
            ),
            None,
        )
        if matched_idx is not None:
            used_old.add(matched_idx)
            cloned = old_shots[matched_idx].model_copy(deep=True)
            cloned.shot_id = shot_id
            cloned.frames = _resolve_existing_frame_paths(old_shots[matched_idx], project_dir)
            meta_entry = old_meta.get(matched_idx, {})
            cloned.starred = bool(meta_entry.get("starred", cloned.starred))
            cloned.note = str(meta_entry.get("note", cloned.note) or "")
            if meta_entry.get("tags"):
                cloned.manual_tags = list(meta_entry["tags"])
                inherited_tags[idx] = list(meta_entry["tags"])
            reused_by_index[idx] = cloned
        else:
            recompute_indices.append(idx)
            recompute_metas.append(
                {
                    "shot_id": shot_id,
                    "start": start,
                    "end": end,
                    "duration": max(0.0, end - start),
                }
            )
            overlap_meta = _overlapping_meta(start, end, old_shots, old_meta)
            inherited_meta[idx] = overlap_meta
            if overlap_meta["tags"]:
                inherited_tags[idx] = overlap_meta["tags"]

    recomputed_by_index: dict[int, Shot] = {}
    if recompute_metas:
        edit_token = uuid4().hex[:8]
        try:
            sampled_list = list(iter_shot_frames(video_path, recompute_metas))
        except RuntimeError as exc:
            raise HTTPException(400, "有镜头范围内没有视频帧，请调整切点后重试") from exc
        for target_idx, (meta, frame_count, sampled) in zip(recompute_indices, sampled_list):
            shot_id = meta["shot_id"]
            shot_dir = project_dir / "shots" / f"edit_{edit_token}_{shot_id}"
            shot_dir.mkdir(parents=True, exist_ok=True)

            frame_files: list[str] = []
            frames = []
            for fidx, frame_info in enumerate(sampled, start=1):
                frame_path = (shot_dir / f"frame_{fidx:02d}.jpg").resolve()
                Image.fromarray(frame_info["image"][:, :, ::-1]).save(frame_path, quality=90)
                frame_files.append(str(frame_path))
                frames.append(frame_info["image"])

            create_contact_sheet(frames, shot_dir / "contact.jpg")

            meta_entry = inherited_meta.get(target_idx, {})
            shot = Shot(
                shot_id=shot_id,
                time=TimeRange(**meta),
                frames=frame_files,
                frame_timestamps=[frame["timestamp"] for frame in sampled],
                pipeline_version="mra-pipeline-v7-lightweight",
                starred=bool(meta_entry.get("starred", False)),
                note=str(meta_entry.get("note", "") or ""),
                manual_tags=list(meta_entry.get("tags", [])),
                provider_versions={
                    "video_clock": {"version": VIDEO_CLOCK_VERSION},
                    "representative_frames": {
                        "strategy": "nearest-actual-pts-half-open-unique-v1",
                        "requested_count": frame_count,
                    },
                    "scene_detection": {"version": SCENE_DETECT_VERSION, "manual_edited": True},
                    "cut_edited": True,
                },
            )

            recomputed_by_index[target_idx] = shot

    if video_hash(video_path) != source_hash:
        raise HTTPException(409, "调整切点期间源视频内容发生改变，已取消保存")

    updated_shots = [
        reused_by_index[i] if i in reused_by_index else recomputed_by_index[i]
        for i in range(len(new_ranges))
    ]
    candidate = project.model_copy(deep=True)
    candidate.shots = updated_shots
    candidate.source_hash = source_hash

    preserved_tag_count = 0
    if config.auto_save_to_library or candidate.library_project_id is not None:
        preserved_tag_count = _persist_edited_shots_to_library(candidate, inherited_tags)

    try:
        atomic_json(project_dir / "project.json", candidate.model_dump(mode="json"))
    except OSError as exc:
        logger.warning("手动修切点写入 project.json 失败: %s", exc)
        if candidate.library_project_id is None:
            raise HTTPException(503, "切点未写入项目文件，请检查文件权限后重试") from exc
        candidate.library_warning = "切点已保存到分镜库，但项目文件更新失败"
    api._project_state = candidate

    return {
        "status": "ok",
        "video_source_id": req.video_source_id,
        "shots": [api._display_working_shot(shot, candidate) for shot in candidate.shots],
        "recomputed_count": len(recomputed_by_index),
        "preserved_count": len(reused_by_index),
        "preserved_tag_count": preserved_tag_count,
        "library_warning": candidate.library_warning,
    }
