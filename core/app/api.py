import json
import logging
import re
import sqlite3
from dataclasses import asdict
from functools import wraps
from pathlib import Path
from threading import Lock, RLock
from typing import Literal
from uuid import uuid4

import av
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel

from app.config import get_config
from app.playback_response import PlaybackResponse
from app.progress import AnalysisProgressTracker
from app.runtime_paths import get_runtime_paths
from audio.analyzer import analyze_audio
from audio.cache import AudioCache
from db import ReferenceLibrary
from db.connection import get_db_path
from db.library import SourceIdentityMismatch
from db.models import FilterSet
from db.paths import resolve_path, video_hash
from db.shots import build_shot_embedding
from projects.service import ContentMismatch, ProjectService
from schemas import (
    FilterRequest,
    LibraryProjectSummary,
    LibrarySearchResponse,
    LibraryShotSummary,
    Project,
    Shot,
    ShotMetaUpdate,
    ShotTagsUpdate,
    TagCreate,
    TagResponse,
    TimeRange,
    VideoInfo,
)
from schemas.audio import AudioAnalysis
from video.frame_sampler import create_contact_sheet, iter_shot_frames
from video.metadata import read_video_metadata
from video.playback import PlaybackSourceChanged, open_playback
from video.scene_detect import detect_scene_index as detect_scenes
from video.scene_dino import DINO_EMBEDDING_VERSION, decode_embedding
from video.scene_features import SCENE_DETECT_VERSION
from video.timing import VIDEO_CLOCK_VERSION

router = APIRouter()

# MVP 阶段使用内存存储项目状态
_project_state: Project = Project()
_project_operation_lock = Lock()


def _exclusive_project_operation(operation):
    """Reject overlapping mutations of the single working project."""
    @wraps(operation)
    def guarded(*args, **kwargs):
        if not _project_operation_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="当前项目正在处理其他操作，请完成后重试")
        try:
            return operation(*args, **kwargs)
        finally:
            _project_operation_lock.release()
    return guarded

# SQLite Reference Library
_library: ReferenceLibrary | None = None
_library_lock = RLock()


def _get_library() -> ReferenceLibrary:
    """Lazy initialize the Reference Library."""
    global _library
    with _library_lock:
        if _library is None:
            _library = ReferenceLibrary()
        return _library


def reset_library() -> None:
    """Reset the library singleton. Useful for tests."""
    global _library
    from db.connection import close_connection

    with _library_lock:
        _library = None
        close_connection()


# 输出目录
OUTPUT_DIR = get_runtime_paths().projects


def _ensure_project_dirs(project_name: str, *, project: Project | None = None) -> Path:
    project = project if project is not None else _project_state
    project_dir = (resolve_path(project.assets_dir)
                   if project.project_name == project_name and project.assets_dir
                   else OUTPUT_DIR / project_name)
    (project_dir / "shots").mkdir(parents=True, exist_ok=True)
    (project_dir / "analysis").mkdir(parents=True, exist_ok=True)
    (project_dir / "thumbnails").mkdir(parents=True, exist_ok=True)
    return project_dir


class VideoImportRequest(BaseModel):
    path: str


@router.post("/video/import")
@_exclusive_project_operation
def import_video(req: VideoImportRequest):
    global _project_state

    video_path = Path(req.path)
    try:
        if not video_path.exists():
            raise FileNotFoundError(f"视频文件不存在: {video_path}")
        if not video_path.is_file():
            raise ValueError("请选择视频文件，不能导入文件夹")
        digest = video_hash(video_path)
        video = VideoInfo(**read_video_metadata(video_path))
        if video_hash(video_path) != digest:
            raise HTTPException(409, '导入期间视频内容改变，原项目保持不变，请重新导入')
        project_name = f"{video_path.stem}_{digest[:8]}"
        project = Project(
            video=video,
            video_path=str(video_path.resolve()),
            source_hash=digest,
            project_name=project_name,
            assets_dir=str((OUTPUT_DIR / project_name).resolve()),
            analysis_status="imported",
        )
        try:
            if get_db_path().is_file():
                library = _get_library()
                saved_id = library.project_id_for_hash(digest)
                if saved_id is not None:
                    project = _open_saved_project(library, saved_id, imported=project)
        except (OSError, sqlite3.Error) as exc:
            project.library_warning = f"暂时无法读取参考库：{exc}"
    except ContentMismatch as exc:
        raise HTTPException(409, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"视频文件不存在或已被移除: {video_path}") from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=f"无法读取视频，请检查文件权限: {video_path}") from exc
    except (OSError, ValueError, av.FFmpegError) as exc:
        raise HTTPException(status_code=400, detail=f"无法导入视频，请检查文件是否完整且包含视频画面: {exc}") from exc

    # Publish only a complete candidate; polling and failed imports keep the old project intact.
    _project_state = project

    return {
        "status": "ok",
        "video": _project_state.video.model_dump(),
        "video_source_id": _video_source_id(project),
        "library_project_id": project.library_project_id,
        "shot_count": len(project.shots),
        "analysis_status": project.analysis_status,
    }


def _persist_project_state() -> Path:
    """将当前项目状态写入 output/<project>/project.json。"""
    project_dir = _ensure_project_dirs(_project_state.project_name)
    output_path = project_dir / "project.json"
    output_path.write_text(
        json.dumps(_project_state.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path


def _persist_to_library(*, raise_identity_conflict: bool = False, index_visuals: bool = False) -> bool:
    """将当前项目状态和 Shots 持久化到 SQLite Reference Library。"""
    try:
        lib = _get_library()
        _project_state.library_project_id = lib.save_analysis(_project_state, index_visuals=index_visuals)
        _project_state.library_warning = ""
        from projects.session import SessionState, write_session
        try:
            write_session(SessionState(project_id=_project_state.library_project_id))
        except OSError:
            logging.getLogger(__name__).warning('分析已保存，会话恢复偏好写入失败', exc_info=True)
        return True
    except Exception as exc:
        if raise_identity_conflict and isinstance(exc, SourceIdentityMismatch):
            raise HTTPException(409, str(exc)) from exc
        logging.getLogger(__name__).warning("保存项目失败: %s", exc)
        _project_state.library_warning = f"项目保存失败，可重试: {exc}"
        return False


def _analyze_project_audio(video_path: Path, force: bool = False, *, project: Project | None = None) -> AudioAnalysis:
    project = project if project is not None else _project_state
    config = get_config()
    try:
        result = analyze_audio(video_path, sample_rate=config.audio_sample_rate,
                               hop_length=config.audio_hop_length, max_duration=config.audio_max_duration,
                               cache=AudioCache(config.audio_cache_dir), force=force)
    except Exception as exc:
        result = AudioAnalysis(status='error', message=f'音频分析失败: {exc}')
    project.audio = result
    return result


class AudioAnalyzeRequest(BaseModel):
    force: bool = False


@router.post('/video/analyze-audio')
@_exclusive_project_operation
def analyze_project_audio(req: AudioAnalyzeRequest | None = None):
    """Retry audio for the currently imported source."""
    global _project_state
    source = _resolve_video_path()
    digest = video_hash(source)
    if _project_state.source_hash and digest != _project_state.source_hash:
        raise HTTPException(409, '源视频内容已改变，请重新导入后分析音频')
    candidate = _project_state.model_copy(deep=True)
    result = _analyze_project_audio(source, force=bool(req and req.force), project=candidate)
    if video_hash(source) != digest:
        raise HTTPException(409, '音频分析期间源视频内容改变，保留原分析结果，请重新导入')
    candidate.source_hash = digest
    _project_state = candidate
    if _project_state.analysis_status in {'done', 'completed_with_warnings'}:
        _project_state.analysis_status = ('completed_with_warnings' if result.status == 'error' or
                                         any(s.analysis_error for s in _project_state.shots) else 'done')
        _project_state.analysis_message = '音频分析完成' if result.status != 'error' else result.message
        _project_state.progress.status = _project_state.analysis_status
        _project_state.progress.message = _project_state.analysis_message
        tracker = AnalysisProgressTracker(_project_state)
        tracker.complete_optional_stage(
            'audio_analysis',
            result.status,
            result.message or _project_state.analysis_message,
        )
    if get_config().auto_save_to_library and _project_state.shots:
        if not _persist_to_library() and _project_state.analysis_status == 'done':
            _project_state.analysis_status = _project_state.progress.status = 'completed_with_warnings'
    _persist_project_state()
    return {'status': 'ok', 'audio': result.model_dump(),
            'library_warning': _project_state.library_warning}


class AnalyzeRequest(BaseModel):
    mode: Literal['full', 'basic'] = 'basic'


@router.post("/video/analyze")
@_exclusive_project_operation
def analyze_video(req: AnalyzeRequest | None = None):
    global _project_state
    previous = _project_state
    tracker = AnalysisProgressTracker(_project_state)

    if _project_state.video is None or _project_state.video_path is None:
        tracker.set_error("preparing", "未导入视频")
        raise HTTPException(status_code=400, detail=_project_state.analysis_message)

    tracker.start_analysis()
    # Polling sees live progress on the old, verified result. New evidence remains
    # private until its source identity has been checked again after analysis.
    candidate = _project_state.model_copy(deep=True)

    has_warnings = False

    try:
        config = get_config()
        video_path = _resolve_video_path()
        source_hash = video_hash(video_path)
        if candidate.source_hash and source_hash != candidate.source_hash:
            raise HTTPException(409, '源视频内容已改变，请重新导入为新项目')
        if candidate.library_project_id:
            known = _get_library().get_project(candidate.library_project_id)
            if known.video_hash and not known.video_hash.startswith('legacy:') and source_hash != known.video_hash:
                raise HTTPException(409, '源视频内容已改变，请重新导入为新项目')
        # An archived import may have stored coded dimensions before display
        # orientation support. Refresh the private candidate after source verification.
        if candidate.library_project_id:
            candidate.video = VideoInfo(**read_video_metadata(video_path))
        # Each run owns its assets; archived ranges/versions must keep their frames.
        candidate.assets_dir = str((OUTPUT_DIR / candidate.project_name /
                                    'runs' / uuid4().hex).resolve())
        project_dir = _ensure_project_dirs(candidate.project_name, project=candidate)

        # 1. 分镜
        tracker.start_stage("scene_detect", "正在检测镜头切换")
        shots_meta = detect_scenes(video_path)
        tracker.complete_stage("scene_detect")

        # 2. 代表帧提取与 Contact Sheet
        tracker.start_stage("extract_frames", "正在提取代表帧")
        shots = []

        for meta, frame_count, sampled in iter_shot_frames(video_path, shots_meta):
            shot_id = meta["shot_id"]
            shot_dir = project_dir / "shots" / shot_id
            shot_dir.mkdir(parents=True, exist_ok=True)

            frame_files = []
            frames = []
            for fidx, frame_info in enumerate(sampled, start=1):
                frame_path = shot_dir / f"frame_{fidx:02d}.jpg"
                Image.fromarray(frame_info["image"][:, :, ::-1]).save(frame_path, quality=90)
                frame_files.append(frame_path.name)
                frames.append(frame_info["image"])

            contact_path = shot_dir / "contact.jpg"
            create_contact_sheet(frames, contact_path)

            shot = Shot(
                shot_id=shot_id,
                time=TimeRange(**meta),
                frames=frame_files,
                frame_timestamps=[frame['timestamp'] for frame in sampled],
                pipeline_version='mra-pipeline-v7-lightweight',
                provider_versions={
                    'video_clock': {'version': VIDEO_CLOCK_VERSION},
                    **({'scene_transition_in': meta['transition_in']} if 'transition_in' in meta else {}),
                    **({'panel_events': meta['panel_events']} if 'panel_events' in meta else {}),
                    'representative_frames': {
                        'strategy': 'nearest-actual-pts-half-open-unique-v1',
                        'requested_count': frame_count,
                    },
                    'scene_detection': {'version': SCENE_DETECT_VERSION},
                },
            )
            shots.append(shot)

        candidate.shots = shots
        tracker.complete_stage("extract_frames")

        tracker.start_stage('audio_analysis', '正在分析波形与节拍')
        audio_result = _analyze_project_audio(video_path, project=candidate)
        has_warnings = audio_result.status == 'error'
        tracker.complete_optional_stage('audio_analysis', audio_result.status, audio_result.message)

        for stage in [
            'vision_analysis',
            'cv_analysis',
            'ocr_analysis',
            'typography_analysis',
            'recipe_generation',
        ]:
            tracker.complete_optional_stage(stage, 'skipped', '已精简')

        # 3. 保存
        tracker.start_stage("saving", "正在保存分析结果")
        if video_hash(video_path) != source_hash:
            raise HTTPException(409, '分析期间源视频内容改变，结果未发布，请重新导入')
        candidate.source_hash = source_hash
        candidate.progress = _project_state.progress
        _project_state = candidate
        tracker.project = candidate
        _project_state.source_hash = source_hash
        _persist_project_state()
        _project_state.analysis_status = "completed_with_warnings" if has_warnings else "done"
        _project_state.analysis_message = '分析完成（部分步骤存在警告）' if has_warnings else '分析完成'
        library_saved = config.auto_save_to_library and _persist_to_library(index_visuals=True)
        if config.auto_save_to_library and not library_saved:
            has_warnings = True
        tracker.complete_stage("saving")

        tracker.finish_analysis(has_warnings=has_warnings)
        try:
            _persist_project_state()
        except OSError as exc:
            if not library_saved:
                raise
            _project_state.library_warning = f"分析结果已保存，项目文件写入失败: {exc}"
            tracker.finish_analysis(has_warnings=True)

        return {
            "status": "ok",
            "shots": [s.model_dump() for s in _project_state.shots],
            "library_warning": _project_state.library_warning,
        }

    except HTTPException as exc:
        _project_state = previous
        tracker.project = previous
        tracker.set_error(_project_state.progress.stage,str(exc.detail))
        raise
    except Exception as exc:
        _project_state = previous
        tracker.project = previous
        tracker.set_error(_project_state.progress.stage, f"分析失败: {exc}")
        raise HTTPException(status_code=500, detail=_project_state.analysis_message) from exc


def reset_project_state() -> None:
    """重置内存中的项目状态，主要用于测试。"""
    global _project_state
    _project_state = Project()


def _resolve_video_path() -> Path:
    """根据当前项目状态解析视频文件路径。"""
    if _project_state.video_path:
        path = Path(_project_state.video_path)
        if path.exists():
            return path

    if _project_state.video is None:
        raise HTTPException(status_code=400, detail="未导入视频")

    filename = _project_state.video.filename
    candidates = [
        OUTPUT_DIR.parent / "samples" / filename,
        Path(filename),
    ]
    for cand in candidates:
        if cand.exists():
            return cand

    raise HTTPException(status_code=404, detail=f"找不到视频文件: {filename}")


def _video_source_id(project: Project) -> str:
    if not project.video_path:
        return ""
    return project.source_hash or project.video_path


@router.get("/project/status")
def project_status():
    project = _project_state
    return {
        "status": project.analysis_status,
        "project_name": project.display_name or project.project_name,
        "message": project.analysis_message,
        "video": project.video.model_dump() if project.video else None,
        "video_path": project.video_path,
        "video_source_id": _video_source_id(project),
        "shot_count": len(project.shots),
        "progress": project.progress.model_dump_safe(),
        "library_warning": project.library_warning,
        "library_project_id": project.library_project_id,
        "audio": project.audio.model_dump(),
    }


@router.get('/video/source')
def project_video_source(identity: str | None = None):
    project = _project_state
    if identity is not None and identity not in (_video_source_id(project), project.video_path):
        raise HTTPException(409, '播放请求属于另一份素材，请重新打开镜头')
    if not project.video_path and project.video is None:
        raise HTTPException(400, '未导入视频')
    return _verified_playback(resolve_path(project.video_path), project.source_hash)


def _verified_playback(path: Path | None, expected_hash: str | None):
    if path is None or not path.is_file():
        raise HTTPException(404, '源视频缺失，请在项目页重新关联同一视频')
    try:
        digest = expected_hash if expected_hash and not expected_hash.startswith('legacy:') else None
        playable, file, key = open_playback(path, OUTPUT_DIR / 'playback_cache', digest)
        try:
            return PlaybackResponse(playable, file, key)
        except BaseException:
            file.close()
            raise
    except PlaybackSourceChanged as exc:
        raise HTTPException(409, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, '源视频缺失，请在项目页重新关联同一视频') from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f'无法准备视频播放副本: {exc}') from exc


def _display_working_shot(shot: Shot, project: Project):
    return shot.model_dump()


@router.get("/shots")
def list_shots():
    project = _project_state
    return {"shots": [_display_working_shot(s, project) for s in project.shots], "video_source_id": _video_source_id(project)}


@router.get("/shots/{shot_id}")
def get_shot(shot_id: str, library_id: int | None = None):
    project = _project_state
    for shot in project.shots:
        if shot.shot_id == shot_id and (library_id is None or shot.library_id == library_id):
            return _display_working_shot(shot, project)
    raise HTTPException(status_code=404, detail="Shot not found")


@router.get("/shots/{shot_id}/frame/{frame_name}")
def get_shot_frame(shot_id: str, frame_name: str, library_id: int | None = None):
    if _project_state.video is None:
        raise HTTPException(status_code=400, detail="未导入视频")

    project_dir = _ensure_project_dirs(_project_state.project_name)
    frame_path = project_dir / "shots" / shot_id / frame_name
    matched = False
    for shot in _project_state.shots:
        if shot.shot_id == shot_id and (library_id is None or shot.library_id == library_id):
            matched = True
            if frame_name=='contact.jpg' and shot.frames:
                original=resolve_path(shot.frames[0])
                if original and original.is_file():
                    frame_path=original.parent/'contact.jpg'
            for frame in shot.frames:
                candidate = resolve_path(frame)
                if Path(frame).name == frame_name and candidate and candidate.is_file():
                    frame_path = candidate
                    break
            break
    if library_id is not None and not matched:
        raise HTTPException(status_code=404, detail="Library Shot not found")
    if not frame_path.exists():
        raise HTTPException(status_code=404, detail="帧文件不存在")

    return FileResponse(frame_path, media_type="image/jpeg")


@router.post("/shots/{shot_id}/analyze")
def analyze_shot(shot_id: str):
    raise HTTPException(status_code=501, detail="未实现")


@router.post("/export/json")
def export_json():
    output_path = _persist_project_state()
    data = _project_state.model_dump()
    return {"path": str(output_path), "data": data}


def _audio_overview_markdown(audio: dict) -> list[str]:
    if not audio:
        return []
    status = audio.get("message") or {
        "ok": "已分析",
        "pending": "待分析",
    }.get(audio.get("status"), "不可用")
    bpm = audio.get("tempo_bpm")
    return [
        "",
        "## 音频概览",
        "",
        f"- 音频状态：{status}",
        f'- BPM（估计）：{bpm if bpm is not None else "不可用"}',
        f"- 节拍数：{len(audio.get('beat_times') or [])}",
        "",
    ]


@router.post("/export/markdown")
def export_markdown():
    project_dir = _ensure_project_dirs(_project_state.project_name)
    output_path = project_dir / "report.md"

    lines = [f"# {_project_state.display_name or _project_state.project_name}", ""]
    fps = 0.0
    if _project_state.video:
        v = _project_state.video
        fps = v.fps if v.fps and v.fps > 0 else 0.0
        lines.append(f"**视频**: {v.filename}")
        lines.append(f"**时长**: {v.duration}s")
        lines.append(f"**分辨率**: {v.width}x{v.height}")
        lines.append(f"**帧率**: {v.fps} fps")
        lines.append(f"**编码**: {v.codec}")
        lines.append("")

    lines.extend(_audio_overview_markdown(_project_state.audio.model_dump()))
    lines.extend([f"## 镜头（{len(_project_state.shots)}）", ""])
    for shot in _project_state.shots:
        lines.append(f"### {shot.shot_id}")
        if fps > 0:
            start_frame = round(shot.time.start * fps)
            end_frame = round(shot.time.end * fps)
            frame_count = max(1, end_frame - start_frame)
            lines.append(
                f"- 起止时间：{shot.time.start:.3f}s - {shot.time.end:.3f}s"
                f"（持续 {shot.time.duration:.3f}s，帧号 {start_frame} - {end_frame}，约 {frame_count} 帧）"
            )
        else:
            lines.append(
                f"- 起止时间：{shot.time.start:.3f}s - {shot.time.end:.3f}s"
                f"（持续 {shot.time.duration:.3f}s）"
            )
        lines.append(f"- 代表帧数：{len(shot.frames)}")
        lines.append("")

    md = "\n".join(lines)
    output_path.write_text(md, encoding="utf-8")
    return {"path": str(output_path), "markdown": md}


# ---------------------------------------------------------------------------
# Reference Library endpoints (Milestone 5)
# ---------------------------------------------------------------------------


@router.get("/library/projects")
def list_library_projects():
    """List all persisted projects."""
    try:
        lib = _get_library()
        projects = lib.list_projects()
        return {
            "projects": [
                LibraryProjectSummary(
                    id=p.id,
                    name=p.display_name or p.name,
                    video_filename=p.video_filename,
                    video_duration=p.video_duration,
                    analysis_status=p.analysis_status,
                    updated_at=p.updated_at,
                ).model_dump()
                for p in projects
            ]
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Library error: {exc}") from exc


def _to_shot_summary(s) -> LibraryShotSummary:
    return LibraryShotSummary(
        id=s.id,
        project_id=s.project_id,
        shot_id=s.shot_id,
        start_time=s.start_time,
        end_time=s.end_time,
        duration=s.duration,
        thumbnail_path=s.thumbnail_path,
        motion_type=s.motion_type,
        has_text=s.has_text,
        tags=s.tags,
        manual_tags=s.manual_tags,
        motion_confidence=s.motion_confidence,
        scene_type=s.scene_type,
        starred=s.starred,
        note=s.note,
        project_name=s.project_name,
        video_filename=s.video_filename,
        video_fps=s.video_fps,
    )


@router.get("/library/projects/{project_id}")
def get_library_project(project_id: int):
    """Load a project and its shots from the library."""
    try:
        lib = _get_library()
        project, shots = lib.load_project(project_id)
        return {
            "project": LibraryProjectSummary(
                id=project.id,
                name=project.display_name or project.name,
                video_filename=project.video_filename,
                video_duration=project.video_duration,
                analysis_status=project.analysis_status,
                updated_at=project.updated_at,
            ).model_dump(),
            "shots": [_to_shot_summary(s).model_dump() for s in shots],
        }
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Library error: {exc}") from exc


def _open_saved_project(lib: ReferenceLibrary, project_id: int, imported: Project | None = None) -> Project:
    project, shots = lib.load_project(project_id)
    candidate = Project(
        project_name=project.name,
        display_name=project.display_name,
        video_path=project.video_path,
        source_hash=project.video_hash if project.video_hash and not project.video_hash.startswith('legacy:') else '',
        assets_dir=str(resolve_path(project.assets_dir)) if project.assets_dir else None,
        analysis_status=project.analysis_status,
        analysis_message=project.analysis_message,
        library_project_id=project.id,
        audio=project.audio,
    )
    if project.video_filename:
        candidate.video = VideoInfo(
            filename=project.video_filename,
            duration=project.video_duration,
            width=project.video_width,
            height=project.video_height,
            fps=project.video_fps,
            codec=project.video_codec,
            has_audio=project.video_has_audio,
        )
    if candidate.analysis_status=='processing':
        candidate.analysis_status='completed_with_warnings'
        candidate.analysis_message='上次分析已中断，可重新分析'
    # Convert LibraryShot rows back to Pydantic Shot instances
    candidate.shots = [
        Shot(
            shot_id=s.shot_id,
            library_id=s.id,
            time=TimeRange(start=s.start_time, end=s.end_time, duration=s.duration),
            frames=s.frame_paths,
            observations=s.observations,
            motion=s.motion,
            measured_motion=s.measured_motion,
            motion_summary=s.motion_summary,
            typography=s.typography,
            text_regions=s.text_regions,
            typography_tracks=s.typography_tracks,
            ae_hypothesis=s.ae_hypothesis,
            ae_recipe=s.ae_recipe,
            visual_effects=s.visual_effects,
            analysis_error=s.analysis_error,
            analysis_version=s.analysis_version,
            pipeline_version=s.pipeline_version,
            provider_versions=s.provider_versions,
            starred=s.starred,
            note=s.note,
            manual_tags=list(s.manual_tags),
        )
        for s in shots
        if not s.provider_versions.get("curated_range")
    ]
    if imported is not None:
        source = Path(imported.video_path)
        if resolve_path(project.video_path) != source:
            ProjectService(lib).relink(project_id, source)
        elif source.is_file() and video_hash(source) != imported.source_hash:
            raise ContentMismatch("源视频已改变，请重新导入")
        candidate.video_path = imported.video_path
        candidate.video = imported.video
    from projects.session import SessionState, write_session
    write_session(SessionState(project_id=project.id))
    with lib._conn:
        lib._conn.execute("UPDATE projects SET last_opened_at=datetime('now') WHERE id=?",(project.id,))
    return candidate


@router.post("/library/projects/{project_id}/load")
@_exclusive_project_operation
def load_project_into_memory(project_id: int):
    """Load a persisted project back into the in-memory working state."""
    global _project_state
    try:
        _project_state = _open_saved_project(_get_library(), project_id)
        return {"status": "ok", "shot_count": len(_project_state.shots)}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Library error: {exc}") from exc


@router.delete("/library/projects/{project_id}")
def delete_library_project(project_id: int):
    """Delete a project and all its shots from the library."""
    try:
        lib = _get_library()
        if not lib.delete_project(project_id):
            raise HTTPException(status_code=404, detail="Project not found")
        return {"status": "ok"}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Library error: {exc}") from exc


@router.get("/library/shots")
def list_library_shots(project_id: int | None = None):
    """List shots across all projects or a specific project."""
    try:
        lib = _get_library()
        if project_id is not None:
            shots = lib.list_shots(project_id)
        else:
            shots = lib.search(FilterSet(limit=1000))
        return {
            "shots": [_to_shot_summary(s).model_dump() for s in shots]
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Library error: {exc}") from exc


@router.post("/shots/{shot_id}/tags")
def set_shot_tags(shot_id: str, body: ShotTagsUpdate):
    """Set tags for a shot in the current project."""
    try:
        lib = _get_library()
        project_id = lib.save_project(_project_state)
        if not lib.set_shot_tags(project_id, shot_id, body.tags):
            raise HTTPException(status_code=404, detail="Shot not found")
        return {"status": "ok", "tags": body.tags}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Library error: {exc}") from exc


@router.post("/shots/{shot_id}/tags/{tag_name}")
def add_shot_tag(shot_id: str, tag_name: str):
    """Add a single tag to a shot."""
    try:
        lib = _get_library()
        project_id = lib.save_project(_project_state)
        if not lib.tag_shot(project_id, shot_id, tag_name):
            raise HTTPException(status_code=404, detail="Shot not found")
        return {"status": "ok"}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Library error: {exc}") from exc


@router.delete("/shots/{shot_id}/tags/{tag_name}")
def remove_shot_tag(shot_id: str, tag_name: str):
    """Remove a single tag from a shot."""
    try:
        lib = _get_library()
        project_id = lib.save_project(_project_state)
        if not lib.untag_shot(project_id, shot_id, tag_name):
            raise HTTPException(status_code=404, detail="Shot or tag not found")
        return {"status": "ok"}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Library error: {exc}") from exc


@router.get("/tags")
def list_tags():
    """List all known tags."""
    try:
        lib = _get_library()
        tags = lib.list_tags()
        return {"tags": [TagResponse(id=t.id, name=t.name, color=t.color).model_dump() for t in tags]}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Library error: {exc}") from exc


@router.post("/tags")
def create_tag(body: TagCreate):
    """Create a new tag."""
    try:
        lib = _get_library()
        tag = lib._tags.ensure(body.name, body.color)
        return TagResponse(id=tag.id, name=tag.name, color=tag.color).model_dump()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Library error: {exc}") from exc


@router.post("/search")
def search_library(body: FilterRequest):
    """Search and filter shots across the library."""
    try:
        lib = _get_library()
        filters = FilterSet(**body.model_dump())
        shots = lib.search(filters)
        total_count = lib.count_search(filters)
        starred_count = lib.count_starred_shots(project_id=filters.project_id)
        return LibrarySearchResponse(
            shots=[_to_shot_summary(s) for s in shots],
            motion_types=lib.unique_motion_types(),
            starred_count=starred_count,
            total_count=total_count,
        ).model_dump()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Library error: {exc}") from exc


@router.post("/library/save")
@_exclusive_project_operation
def save_to_library():
    if not _project_state.shots:
        raise HTTPException(status_code=400, detail="没有可保存的分析结果")
    if not _persist_to_library(raise_identity_conflict=True, index_visuals=True):
        raise HTTPException(status_code=503, detail=_project_state.library_warning)
    _persist_project_state()
    return {"status": "ok", "project_id": _project_state.library_project_id}


class BatchStarRequest(BaseModel):
    shot_ids: list[int]
    starred: bool


@router.post("/library/shots/batch-star")
@_exclusive_project_operation
def batch_star_library_shots(body: BatchStarRequest):
    lib = _get_library()
    updated_ids = lib.set_shots_starred(body.shot_ids, body.starred)
    updated = set(updated_ids)
    for shot in _project_state.shots:
        if shot.library_id in updated:
            shot.starred = body.starred
    return {
        "updated_ids": updated_ids,
        "starred": body.starred,
        "starred_count": lib.count_starred_shots(),
    }


class CurateRange(BaseModel):
    start: float
    end: float
    shot_id: str | None = None


class CurateRangesRequest(BaseModel):
    video_source_id: str
    ranges: list[CurateRange]


def _matches_range(start: float, end: float, selection: CurateRange) -> bool:
    return abs(start - selection.start) <= 1e-3 and abs(end - selection.end) <= 1e-3


@router.post("/library/curate-ranges")
@_exclusive_project_operation
def curate_ranges(body: CurateRangesRequest):
    project = _project_state
    if project.video is None or not project.video_path:
        raise HTTPException(400, "请先导入视频")
    path = resolve_path(project.video_path)
    if not path.is_file():
        raise HTTPException(404, "找不到源视频，请重新关联")
    if body.video_source_id != project.source_hash or video_hash(path) != body.video_source_id:
        raise HTTPException(409, "源视频已改变，请重新导入后再选镜头")
    if not body.ranges or any(
        not 0 <= item.start < item.end <= project.video.duration + 1e-3 for item in body.ranges
    ):
        raise HTTPException(422, "请选择视频时长内的有效镜头")

    lib = _get_library()
    ids: list[int] = []
    created_dirs: list[Path] = []
    try:
        with lib._conn:
            pid = project.library_project_id or lib.save_project(project, commit=False)
            if lib.get_project(pid).video_hash != body.video_source_id:
                raise HTTPException(409, "源视频与已保存项目不一致")
            existing = lib.list_shots(pid)
            for selection in body.ranges:
                matches = [
                    shot for shot in existing
                    if _matches_range(shot.start_time, shot.end_time, selection)
                ]
                if matches:
                    match = max(matches, key=lambda shot: (
                        shot.provider_versions.get("analysis_current", True),
                        not shot.provider_versions.get("curated_range"),
                        shot.id,
                    ))
                    if not match.provider_versions.get("analysis_current", True):
                        lib._conn.execute(
                            "UPDATE shots SET provider_versions=json_set(provider_versions,"
                            "'$.analysis_current',json('true'),'$.curated_range',json('true')) WHERE id=?",
                            (match.id,),
                        )
                    lib._conn.execute(
                        "UPDATE shots SET starred=1, updated_at=datetime('now') WHERE id=?", (match.id,),
                    )
                    if match.embedding_version != DINO_EMBEDDING_VERSION or decode_embedding(match.embedding) is None:
                        blob = build_shot_embedding(match)
                        if blob is not None:
                            try:
                                lib._write_shot_embedding(match.id, blob, DINO_EMBEDDING_VERSION)
                            except sqlite3.Error:
                                logging.getLogger(__name__).warning("镜头已收录，未能保存视觉索引", exc_info=True)
                    ids.append(match.id)
                    continue

                code = selection.shot_id or "shot"
                safe_code = re.sub(r"[^a-zA-Z0-9_-]", "_", code)[:64]
                shot_dir = _ensure_project_dirs(project.project_name, project=project) / "shots" / (
                    f"curated_{uuid4().hex}_{safe_code}"
                )
                shot_dir.mkdir()
                created_dirs.append(shot_dir)
                time = TimeRange(start=selection.start, end=selection.end, duration=selection.end - selection.start)
                (_, requested, sampled), = iter_shot_frames(path, [time.model_dump()])
                frames = []
                for index, frame in enumerate(sampled, 1):
                    frame_path = shot_dir / f"frame_{index:02d}.jpg"
                    Image.fromarray(frame["image"][:, :, ::-1]).save(frame_path, quality=90)
                    frames.append(str(frame_path.resolve()))
                shot = Shot(
                    shot_id=code,
                    time=time,
                    frames=frames,
                    frame_timestamps=[frame["timestamp"] for frame in sampled],
                    starred=True,
                    provider_versions={
                        "analysis_current": True,
                        "curated_range": True,
                        "representative_frames": {"requested_count": requested},
                    },
                )
                db_id = lib.save_shot(shot, pid, commit=False, index_visuals=True)
                ids.append(db_id)
                existing.append(lib.get_shot(db_id))

            if created_dirs and video_hash(path) != body.video_source_id:
                raise HTTPException(409, "抽帧期间源视频已改变，请重新导入")
    except Exception as exc:
        for shot_dir in created_dirs:
            for frame_path in shot_dir.glob("frame_*.jpg"):
                frame_path.unlink(missing_ok=True)
            shot_dir.rmdir()
        if isinstance(exc, SourceIdentityMismatch):
            raise HTTPException(409, str(exc)) from exc
        if isinstance(exc, (av.FFmpegError, RuntimeError)):
            raise HTTPException(422, "无法从所选区间抽帧，请检查视频和镜头范围") from exc
        if isinstance(exc, (OSError, sqlite3.Error)):
            raise HTTPException(503, f"暂时无法收录镜头：{exc}") from exc
        raise

    if project.library_project_id is None:
        project.library_project_id = pid
        from projects.session import SessionState, write_session

        try:
            write_session(SessionState(project_id=pid))
        except OSError:
            logging.getLogger(__name__).warning("镜头已收录，会话恢复偏好写入失败", exc_info=True)
    for shot in project.shots:
        for selection, db_id in zip(body.ranges, ids):
            if _matches_range(shot.time.start, shot.time.end, selection):
                shot.starred = True
                shot.library_id = db_id
                break
    return {
        "status": "ok",
        "project_id": pid,
        "curated_count": len(ids),
        "shot_ids": ids,
        "starred_count": lib.count_starred_shots(),
    }


def _library_shot(db_id: int):
    try:
        return _get_library().get_shot(db_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Library error: {exc}") from exc


@router.get("/library/shots/{db_id}")
def library_shot_detail(db_id: int):
    shot = _library_shot(db_id)
    project = _get_library().get_project(shot.project_id)
    timestamps = (shot.provider_versions.get('representative_frames') or {}).get('timestamps', [])
    detail = asdict(shot)
    detail.pop("embedding")
    detail.pop("embedding_version")
    return {**detail, 'frame_timestamps': timestamps, "source": asdict(project)}


@router.get("/library/shots/{db_id}/thumbnail")
def library_thumbnail(db_id: int):
    shot = _library_shot(db_id)
    path = resolve_path(shot.thumbnail_path)
    if path is None or not path.is_file():
        project = _get_library().get_project(shot.project_id)
        path = OUTPUT_DIR / project.name / "shots" / shot.shot_id / Path(shot.thumbnail_path or '').name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="缩略图文件不存在")
    return FileResponse(path, media_type="image/jpeg")


@router.get("/library/shots/{db_id}/source")
def library_source(db_id: int):
    shot = _library_shot(db_id)
    project = _get_library().get_project(shot.project_id)
    return _verified_playback(resolve_path(project.video_path), project.video_hash)


@router.put("/library/shots/{db_id}/meta")
@_exclusive_project_operation
def library_shot_meta(db_id: int, body: ShotMetaUpdate):
    try:
        updated = _get_library().update_shot_meta(
            db_id,
            starred=body.starred,
            note=body.note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Library error: {exc}") from exc
    for shot in _project_state.shots:
        if shot.library_id == db_id:
            shot.starred = updated.starred
            shot.note = updated.note
    return library_shot_detail(db_id)


@router.put("/library/shots/{db_id}/tags")
def library_manual_tags(db_id: int, body: ShotTagsUpdate):
    _library_shot(db_id)
    lib = _get_library()
    lib.set_manual_tags_by_id(db_id, body.tags)
    manual_tags = lib._tags.manual_names(db_id)
    for shot in _project_state.shots:
        if shot.library_id == db_id:
            shot.manual_tags = list(manual_tags)
    return library_shot_detail(db_id)


@router.delete("/tags/{tag_id}")
def delete_tag(tag_id: int):
    if not _get_library()._tags.delete(tag_id):
        raise HTTPException(status_code=404, detail="Tag not found")
    return {"status": "ok"}
