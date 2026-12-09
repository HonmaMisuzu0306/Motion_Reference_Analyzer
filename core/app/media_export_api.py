"""Export selected video clips (MP4) and high-resolution frames (PNG) using PyAV."""

from __future__ import annotations

import logging
import re
from contextlib import closing
from datetime import datetime
from fractions import Fraction
from math import isfinite
from pathlib import Path
from typing import Literal
from uuid import uuid4

import av
import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from PIL import Image
from pydantic import BaseModel

from app import api
from app.runtime_paths import get_runtime_paths
from app.scene_api import _source
from db.paths import resolve_path, video_hash
from selection.frames import iter_range_frames, locate_frame

logger = logging.getLogger(__name__)
router = APIRouter()

_MAX_CLIP_DURATION_SEC = 600.0
_BOUNDARY_TOLERANCE_SEC = 1e-3
_VIDEO_TIME_BASE = Fraction(1, 1_000_000)
_UNSAFE_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_RESERVED_STEM_RE = re.compile(r"(CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])", re.IGNORECASE)


class ExportClipRequest(BaseModel):
    video_source_id: str
    start: float
    end: float
    filename_prefix: str = ""


class BatchClip(BaseModel):
    shot_id: str
    start: float
    end: float


class ExportBatchRequest(BaseModel):
    video_source_id: str
    clips: list[BatchClip]
    folder_name: str = ""


class ExportFrameRequest(BaseModel):
    video_source_id: str
    time: float
    filename_prefix: str = ""
    direction: Literal["current", "presented"] = "current"


class LibraryExportClipRequest(BaseModel):
    filename_prefix: str = ""


class LibraryExportFrameRequest(BaseModel):
    time: float | None = None
    filename_prefix: str = ""
    direction: Literal["current", "presented"] = "current"


def _sanitize_stem(prefix: str, fallback_name: str, default: str) -> str:
    raw = prefix.strip() if prefix and prefix.strip() else Path(fallback_name).stem
    cleaned = _UNSAFE_FILENAME_RE.sub("_", raw).strip(" .")
    if not cleaned:
        cleaned = default
    return cleaned[:64]


def _validated_working_source(video_source_id: str) -> tuple[Path, str, float, float, str]:
    """Verify current project video, source identity, and content hash.

    Returns (video_path, source_hash, duration, fps, filename).
    """
    project = api._project_state
    if project.video is None or project.video_path is None:
        raise HTTPException(status_code=400, detail="请先导入视频")
    if api._video_source_id(project) != video_source_id:
        raise HTTPException(status_code=409, detail="导出请求属于另一份素材，请刷新当前项目")

    video_path = resolve_path(project.video_path)
    try:
        source_hash = video_hash(video_path)
    except FileNotFoundError as exc:
        raise HTTPException(404, "源视频缺失，请重新关联同一视频") from exc
    except OSError as exc:
        raise HTTPException(403, "无法读取源视频，请检查文件权限") from exc
    if (
        project.source_hash
        and not project.source_hash.startswith("legacy:")
        and source_hash != project.source_hash
    ):
        raise HTTPException(status_code=409, detail="源视频内容已改变，请重新导入")

    duration = float(project.video.duration)
    if not isfinite(duration) or duration <= 0:
        raise HTTPException(status_code=400, detail="视频时长无效，无法导出")

    fps = float(project.video.fps) if project.video.fps and project.video.fps > 0 else 24.0
    return video_path, source_hash, duration, fps, project.video.filename


def _pad_to_even(bgr: np.ndarray) -> np.ndarray:
    """Pad odd width/height by 1px via edge replication to satisfy yuv420p/H.264."""
    height, width = bgr.shape[:2]
    pad_bottom = height % 2
    pad_right = width % 2
    if pad_bottom == 0 and pad_right == 0:
        return bgr
    return cv2.copyMakeBorder(
        bgr,
        0,
        pad_bottom,
        0,
        pad_right,
        cv2.BORDER_REPLICATE,
    )


def _add_video_stream(out_container, width: int, height: int, fps: float):
    rate = Fraction(fps).limit_denominator(100_000)
    try:
        stream = out_container.add_stream("libx264", rate=rate)
        stream.options = {"crf": "18", "bf": "0"}
    except av.codec.codec.UnknownCodecError as exc:
        logger.warning("libx264 不可用，回退至 mpeg4 编码器: %s", exc)
        stream = out_container.add_stream("mpeg4", rate=rate)
        # MPEG-4 Part 2 limits the encoder time base denominator to 65535.
        stream.codec_context.time_base = Fraction(1, 60_000)
    else:
        stream.codec_context.time_base = _VIDEO_TIME_BASE
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"
    stream.time_base = _VIDEO_TIME_BASE
    return stream


def _mux_audio_range(
    out_container,
    out_audio_stream,
    video_path: Path,
    start: float,
    end: float,
) -> None:
    """Decode and mux AAC audio for [start, end) aligned to the video clock."""
    sample_rate = out_audio_stream.rate
    layout_name = out_audio_stream.layout.name
    time_base = Fraction(1, sample_rate)
    total_samples = max(0, round((end - start) * sample_rate))
    if total_samples <= 0:
        return

    with av.open(str(video_path)) as src_container:
        if not src_container.streams.audio:
            return
        src_audio = src_container.streams.audio[0]
        src_video = src_container.streams.video[0]
        origin = (src_video.start_time or 0) * src_video.time_base
        audio_start = (src_audio.start_time or 0) * src_audio.time_base
        seek_sec = max(audio_start, start + origin - 1.0)
        try:
            src_container.seek(
                int(seek_sec / src_audio.time_base),
                stream=src_audio,
                backward=True,
            )
        except av.FFmpegError:
            pass

        resampler = av.AudioResampler(
            format="fltp",
            layout=layout_name,
            rate=sample_rate,
        )
        written_samples = 0
        fallback_cursor: int | None = None

        def write_samples(samples: np.ndarray) -> None:
            nonlocal written_samples
            out_frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout=layout_name)
            out_frame.sample_rate = sample_rate
            out_frame.pts = written_samples
            out_frame.time_base = time_base
            written_samples += samples.shape[1]
            for packet in out_audio_stream.encode(out_frame):
                out_container.mux(packet)

        def emit_resampled(frame) -> None:
            nonlocal fallback_cursor
            if frame.pts is not None and frame.time_base is not None:
                frame_start = round((float(frame.pts * frame.time_base - origin) - start) * sample_rate)
            elif fallback_cursor is not None:
                frame_start = fallback_cursor
            else:
                frame_start = 0
            fallback_cursor = frame_start + frame.samples

            clip_left = max(written_samples, frame_start)
            clip_right = min(total_samples, fallback_cursor)
            if clip_right <= clip_left:
                return

            arr = frame.to_ndarray()
            while written_samples < clip_left:
                count = min(clip_left - written_samples, 4096)
                write_samples(np.zeros((arr.shape[0], count), dtype=np.float32))
            write_samples(np.ascontiguousarray(arr[:, clip_left - frame_start : clip_right - frame_start]))

        for frame in src_container.decode(src_audio):
            if (
                frame.pts is not None
                and frame.time_base is not None
                and float(frame.pts * frame.time_base - origin) >= end
            ):
                break
            for converted in resampler.resample(frame):
                emit_resampled(converted)
        for converted in resampler.resample(None):
            emit_resampled(converted)

    for packet in out_audio_stream.encode(None):
        out_container.mux(packet)


def _probe_audio_spec(video_path: Path) -> tuple[int, str] | None:
    with av.open(str(video_path)) as container:
        if not container.streams.audio:
            return None
        src_audio = container.streams.audio[0]
        rate = src_audio.rate
        if rate not in av.Codec("aac", "w").audio_rates:
            rate = 48000
        return rate, "mono" if src_audio.channels == 1 else "stereo"


def _encode_video(out_container, stream, frames, first, first_bgr, start, end) -> int:
    time_base = stream.codec_context.time_base
    end_pts = max(1, round((end - start) / time_base))
    height, width = first_bgr.shape[:2]
    durations = {}

    def mux(packets):
        for packet in packets:
            packet.duration = durations.pop(packet.pts)
            out_container.mux(packet)

    def encode(bgr, pts, next_pts):
        frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
        frame.pts = pts
        frame.time_base = time_base
        durations[pts] = next_pts - pts
        mux(stream.encode(frame))

    pts = max(0, round((first.identity.actual_time - start) / time_base))
    bgr = first_bgr
    count = 1
    for resolved in frames:
        next_pts = max(pts + 1, round((resolved.identity.actual_time - start) / time_base))
        if next_pts >= end_pts:
            break
        encode(bgr, pts, next_pts)
        bgr = _pad_to_even(resolved.image)
        if bgr.shape[:2] != (height, width):
            bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
        pts = next_pts
        count += 1
    encode(bgr, pts, max(end_pts, pts + 1))
    mux(stream.encode(None))
    return count


def _remove_partial_export(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning("无法移除未完成的导出：%s", path, exc_info=True)


def _validated_library_source(db_id: int):
    """Verify a library shot's project source video path and content hash."""
    shot = api._library_shot(db_id)
    try:
        project = api._get_library().get_project(shot.project_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    video_path = resolve_path(project.video_path)
    if video_path is None:
        raise HTTPException(status_code=404, detail="源视频缺失，请在项目页重新关联同一视频")
    try:
        source_hash = video_hash(video_path)
    except FileNotFoundError as exc:
        raise HTTPException(404, "源视频缺失，请在项目页重新关联同一视频") from exc
    except OSError as exc:
        raise HTTPException(403, "无法读取源视频，请检查文件权限") from exc
    if (
        project.video_hash
        and not project.video_hash.startswith("legacy:")
        and source_hash != project.video_hash
    ):
        raise HTTPException(status_code=409, detail="源视频内容已改变，请重新导入")

    duration = float(project.video_duration)
    if not isfinite(duration) or duration <= 0:
        duration = max(float(shot.end_time), 0.0)
    if not isfinite(duration) or duration <= 0:
        raise HTTPException(status_code=400, detail="视频时长无效，无法导出")

    fps = float(project.video_fps) if project.video_fps and project.video_fps > 0 else 24.0
    filename = project.video_filename or video_path.name
    return shot, project, video_path, source_hash, duration, fps, filename


def _validate_clip_range(start: float, end: float, duration: float) -> float:
    if not (isfinite(start) and isfinite(end)):
        raise HTTPException(status_code=400, detail="起止时间必须为有效数字")
    if start < 0 or start >= end or end > duration + _BOUNDARY_TOLERANCE_SEC:
        raise HTTPException(
            status_code=400,
            detail="结束时间必须晚于开始时间，且起止时间都须在视频范围内",
        )

    clip_end = min(end, duration)
    if clip_end <= start:
        raise HTTPException(status_code=400, detail="选区时长过短，无法导出片段")

    max_allowed = min(duration, _MAX_CLIP_DURATION_SEC)
    if clip_end - start > max_allowed + _BOUNDARY_TOLERANCE_SEC:
        raise HTTPException(
            status_code=400,
            detail=f"单次片段导出时长不能超过 {int(_MAX_CLIP_DURATION_SEC)} 秒",
        )
    return clip_end


def _write_clip(video_path: Path, out_path: Path, fps: float, start: float, end: float) -> int:
    audio_spec = _probe_audio_spec(video_path)
    with closing(iter_range_frames(video_path, start, end, include_start_frame=True)) as frames:
        first = next(frames, None)
        if first is None:
            raise HTTPException(status_code=400, detail="选区内没有可解码的视频帧")
        first_bgr = _pad_to_even(first.image)
        height, width = first_bgr.shape[:2]
        with av.open(
            str(out_path), mode="w", options={"movie_timescale": str(_VIDEO_TIME_BASE.denominator)},
        ) as out_container:
            vstream = _add_video_stream(out_container, width, height, fps)
            astream = None
            if audio_spec is not None:
                rate, layout = audio_spec
                astream = out_container.add_stream("aac", rate=rate)
                astream.layout = layout
            written_frames = _encode_video(out_container, vstream, frames, first, first_bgr, start, end)
            if astream is not None:
                _mux_audio_range(out_container, astream, video_path, start, end)
    return written_frames


def _export_clip_from_source(
    video_path: Path,
    source_hash: str,
    duration: float,
    fps: float,
    filename: str,
    start: float,
    end: float,
    filename_prefix: str = "",
) -> dict:
    clip_end = _validate_clip_range(start, end, duration)
    safe_stem = _sanitize_stem(filename_prefix, filename, "clip")
    clips_dir = get_runtime_paths().exports / "clips"
    out_path = clips_dir / f"{safe_stem}_{start:.2f}s-{clip_end:.2f}s_{uuid4().hex[:6]}.mp4"

    try:
        clips_dir.mkdir(parents=True, exist_ok=True)
        written_frames = _write_clip(video_path, out_path, fps, start, clip_end)
        if video_hash(video_path) != source_hash:
            raise HTTPException(status_code=409, detail="导出期间源视频内容发生改变，已取消导出")
    except HTTPException:
        _remove_partial_export(out_path)
        raise
    except Exception as exc:
        _remove_partial_export(out_path)
        logger.exception("导出视频片段失败")
        raise HTTPException(status_code=500, detail="导出视频片段失败，请检查源视频和导出目录") from exc

    return {
        "status": "ok",
        "path": str(out_path),
        "filename": out_path.name,
        "start": start,
        "end": clip_end,
        "duration": clip_end - start,
        "frame_count": written_frames,
    }


def _export_frame_from_source(
    video_path: Path,
    source_hash: str,
    duration: float,
    filename: str,
    target_time: float,
    filename_prefix: str = "",
    direction: Literal["current", "presented"] = "current",
) -> dict:
    if not isfinite(target_time) or target_time < 0 or target_time > duration + _BOUNDARY_TOLERANCE_SEC:
        raise HTTPException(
            status_code=400,
            detail="请选择视频范围内的时间点",
        )

    clamped_time = min(target_time, duration)
    try:
        resolved = locate_frame(video_path, clamped_time, direction=direction)
    except (ValueError, OSError, av.FFmpegError) as exc:
        raise HTTPException(status_code=400, detail=f"无法定位目标帧: {exc}") from exc

    safe_stem = _sanitize_stem(filename_prefix, filename, "frame")
    frames_dir = get_runtime_paths().exports / "frames"
    out_path = (
        frames_dir
        / f"{safe_stem}_{resolved.identity.actual_time:.3f}s_{uuid4().hex[:6]}.png"
    )

    height, width = resolved.image.shape[:2]
    try:
        frames_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(resolved.image[:, :, ::-1]).save(out_path, format="PNG")
        if video_hash(video_path) != source_hash:
            raise HTTPException(status_code=409, detail="导出期间源视频内容发生改变，请重试")
    except HTTPException:
        _remove_partial_export(out_path)
        raise
    except OSError as exc:
        _remove_partial_export(out_path)
        logger.exception("无法写入 PNG 帧文件")
        raise HTTPException(status_code=503, detail="无法写入 PNG 帧文件，请检查导出目录") from exc

    return {
        "status": "ok",
        "path": str(out_path),
        "filename": out_path.name,
        "actual_time": resolved.identity.actual_time,
        "width": int(width),
        "height": int(height),
    }


@router.post("/export/clip")
def export_clip(req: ExportClipRequest):
    video_path, source_hash, duration, fps, filename = _validated_working_source(
        req.video_source_id
    )
    return _export_clip_from_source(
        video_path=video_path,
        source_hash=source_hash,
        duration=duration,
        fps=fps,
        filename=filename,
        start=req.start,
        end=req.end,
        filename_prefix=req.filename_prefix,
    )


@router.post("/export/clips/batch")
def export_clips_batch(req: ExportBatchRequest):
    if not 1 <= len(req.clips) <= 500:
        raise HTTPException(400, "每次可导出 1 到 500 个镜头")

    with _source(req.video_source_id) as (_, _, check_source):
        project = api._project_state
        if project.video is None:
            raise HTTPException(400, "请先导入视频")
        video_path = resolve_path(project.video_path)
        duration = float(project.video.duration)
        if not isfinite(duration) or duration <= 0:
            raise HTTPException(400, "视频时长无效，无法导出")
        fps = project.video.fps if project.video.fps and project.video.fps > 0 else 24.0
        ends = [_validate_clip_range(clip.start, clip.end, duration) for clip in req.clips]

        stem = _sanitize_stem("", project.video.filename, "video")
        default = f"purified_{stem}_{datetime.now():%Y%m%d_%H%M%S}"
        folder = _sanitize_stem(req.folder_name, "", default) if req.folder_name.strip() else default
        if _RESERVED_STEM_RE.fullmatch(folder.split(".")[0].rstrip()):
            folder = f"_{folder}"
        root = get_runtime_paths().exports
        directory = root / folder
        check_source()
        try:
            directory.mkdir(parents=True)
        except FileExistsError:
            directory = root / f"{folder}_{uuid4().hex[:8]}"
            directory.mkdir(parents=True)

        items = []
        for number, (clip, end) in enumerate(zip(req.clips, ends), 1):
            check_source()
            shot = _sanitize_stem(clip.shot_id, "", "shot")
            minutes, seconds = divmod(int(clip.start), 60)
            stamp = f"{minutes // 60:02d}-{minutes % 60:02d}-{seconds:02d}"
            name = f"{number:03d}_{shot}_{stamp}"
            partial = directory / f"{number:03d}.partial.mp4"
            item = {"shot_id": clip.shot_id, "path": "", "filename": "", "frames": 0,
                    "duration": end - clip.start, "error": ""}
            try:
                frames = _write_clip(video_path, partial, fps, clip.start, end)
            except HTTPException as exc:
                item["error"] = str(exc.detail)
            except Exception as exc:
                logger.warning("导出镜头 %s 失败：%s", clip.shot_id, exc, exc_info=True)
                item["error"] = "无法导出这个镜头，请检查源视频和导出目录"
            try:
                check_source()
                if not item["error"]:
                    out_path = directory / f"{name}_{frames}f.mp4"
                    partial.rename(out_path)
                    item.update(path=str(out_path), filename=out_path.name, frames=frames)
            except OSError:
                item["error"] = "无法写入这个镜头，请检查导出目录"
            finally:
                _remove_partial_export(partial)
            items.append(item)

        exported = sum(not item["error"] for item in items)
        return {
            "directory": str(directory),
            "exported_count": exported,
            "failed_count": len(items) - exported,
            "total_count": len(items),
            "items": items,
        }


@router.post("/export/frame")
def export_frame(req: ExportFrameRequest):
    video_path, source_hash, duration, _, filename = _validated_working_source(
        req.video_source_id
    )
    return _export_frame_from_source(
        video_path=video_path,
        source_hash=source_hash,
        duration=duration,
        filename=filename,
        target_time=req.time,
        filename_prefix=req.filename_prefix,
        direction=req.direction,
    )


@router.post("/library/shots/{db_id}/export/clip")
def export_library_shot_clip(db_id: int, req: LibraryExportClipRequest | None = None):
    shot, project, video_path, source_hash, duration, fps, filename = _validated_library_source(db_id)
    prefix = (
        req.filename_prefix
        if req is not None and req.filename_prefix.strip()
        else f"{project.display_name or project.name}_{shot.shot_id}"
    )
    return _export_clip_from_source(
        video_path=video_path,
        source_hash=source_hash,
        duration=duration,
        fps=fps,
        filename=filename,
        start=shot.start_time,
        end=shot.end_time,
        filename_prefix=prefix,
    )


@router.post("/library/shots/{db_id}/export/frame")
def export_library_shot_frame(db_id: int, req: LibraryExportFrameRequest | None = None):
    shot, project, video_path, source_hash, duration, _, filename = _validated_library_source(db_id)
    target_time = (
        req.time
        if req is not None and req.time is not None
        else (shot.start_time + shot.end_time) / 2.0
    )
    prefix = (
        req.filename_prefix
        if req is not None and req.filename_prefix.strip()
        else f"{project.display_name or project.name}_{shot.shot_id}"
    )
    direction = req.direction if req is not None else "current"
    return _export_frame_from_source(
        video_path=video_path,
        source_hash=source_hash,
        duration=duration,
        filename=filename,
        target_time=target_time,
        filename_prefix=prefix,
        direction=direction,
    )
