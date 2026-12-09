"""Temporary cache inspection and safe one-click cleanup endpoints."""

from __future__ import annotations

import logging
import stat
from pathlib import Path

from fastapi import APIRouter

from app import api, scene_api
from app.runtime_paths import get_runtime_paths
from selection import api as selection_api

logger = logging.getLogger(__name__)
router = APIRouter()


def _cache_categories() -> list[tuple[str, str, Path]]:
    paths = get_runtime_paths()
    return [
        ("cache", "分析与音频缓存", paths.cache),
        ("selection_previews", "帧预览临时图", paths.data_root / "selection_previews"),
    ]


def _cache_entries(root: Path):
    """Walk bottom up, skipping links and Windows junctions, including the root."""
    def walk(path):
        try:
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode) or (
                getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ):
                return
            if stat.S_ISDIR(info.st_mode):
                for entry in path.iterdir():
                    yield from walk(entry)
                if path != root:
                    yield path, None
            elif path != root and stat.S_ISREG(info.st_mode):
                if not scene_api.is_legacy_manual_index(root, path):
                    yield path, info.st_size
        except FileNotFoundError:
            pass
        except OSError:
            logger.warning("无法读取临时缓存项：%s", path, exc_info=True)

    yield from walk(root)


def _scan_dir(root: Path) -> tuple[int, int]:
    total_bytes = file_count = 0
    for _, size in _cache_entries(root):
        if size is not None:
            total_bytes += size
            file_count += 1
    return total_bytes, file_count


def _clear_dir(root: Path) -> tuple[int, int]:
    cleared_bytes = 0
    cleared_files = 0
    for entry, size in _cache_entries(root):
        try:
            if entry.resolve() != entry.absolute():
                continue
            if size is not None:
                entry.unlink()
                cleared_bytes += size
                cleared_files += 1
            else:
                try:
                    entry.rmdir()
                except OSError:
                    pass
        except FileNotFoundError:
            continue
        except OSError as exc:
            logger.warning("清理临时缓存项失败 (%s): %s", entry, exc)
    return cleared_bytes, cleared_files


@router.get("/cache/stats")
def cache_stats():
    categories = []
    total_bytes = 0
    total_files = 0
    for key, label, path in _cache_categories():
        size, count = _scan_dir(path)
        categories.append(
            {
                "key": key,
                "label": label,
                "bytes": size,
                "file_count": count,
            }
        )
        total_bytes += size
        total_files += count
    return {
        "total_bytes": total_bytes,
        "file_count": total_files,
        "categories": categories,
    }


@router.post("/cache/clear")
@api._exclusive_project_operation
def clear_cache():
    categories = _cache_categories()
    cleared_bytes = 0
    cleared_files = 0
    with scene_api._lock:
        scene_api._recent.clear()
    with selection_api._preview_lock:
        for _, _, path in categories:
            size, count = _clear_dir(path)
            cleared_bytes += size
            cleared_files += count
        selection_api._previews.clear()

    remaining_bytes = remaining_files = 0
    for _, _, path in categories:
        size, count = _scan_dir(path)
        remaining_bytes += size
        remaining_files += count
    return {
        "cleared_bytes": cleared_bytes,
        "cleared_files": cleared_files,
        "remaining_bytes": remaining_bytes,
        "remaining_files": remaining_files,
    }
