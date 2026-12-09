"""Reference Library main facade: project and shot persistence."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from copy import copy
from typing import Any

import numpy as np

from db.automatic_tags import automatic_tags
from db.connection import get_sqlite_connection
from db.models import FilterSet, LibraryProject, LibraryShot
from db.paths import ROOT, resolve_path, store_path, video_hash
from db.schema import init_schema
from db.search import SearchRepository
from db.shots import ShotRepository, build_shot_embedding, shot_image_paths
from db.tags import TagRepository
from schemas.audio import normalize_audio_payload
from video import scene_dino

logger = logging.getLogger(__name__)

_INDEXED_SHOT = "COALESCE(s.embedding_version = ? AND typeof(s.embedding) = 'blob' AND length(s.embedding) = ?, 0)"
_NO_DINO = "未检测到可用的视觉模型。请在设置中配置 DINOv2，再试一次。"


def _dino_available() -> bool:
    try:
        return scene_dino.dino_session() is not None
    except Exception:
        logger.warning("Could not check DINOv2 availability", exc_info=True)
        return False


class SourceIdentityMismatch(ValueError):
    """The result's captured source does not match the target project or file."""


class ReferenceLibrary:
    """Main entry point for the SQLite Reference Library."""

    def __init__(self) -> None:
        self._fts5_enabled = init_schema(self._conn)

    # The API facade is shared by worker threads; repositories and transactions
    # must always use the calling thread's connection, including lib._tags calls.
    @property
    def _conn(self):
        return get_sqlite_connection()

    @property
    def _projects(self):
        return ProjectRepository(self._conn)

    @property
    def _shots(self):
        return ShotRepository()

    @property
    def _tags(self):
        return TagRepository()

    @property
    def _search(self):
        return SearchRepository()

    @property
    def fts5_enabled(self) -> bool:
        return self._fts5_enabled

    # Project operations
    def save_project(self, project: Any, commit: bool = True) -> int:
        """Persist or update a project from Pydantic Project."""
        return self._projects.upsert_from_pydantic(project, commit=commit)

    def save_analysis(self, project: Any, *, index_visuals: bool = False) -> int:
        """One transaction: a failed save never leaves a partially imported analysis."""
        saved_pairs: list[tuple[Any, int]] = []
        with self._conn:
            pid = self.save_project(project, commit=False)
            self._conn.execute("UPDATE shots SET provider_versions="
                               "json_set(provider_versions,'$.analysis_current',json('false')) "
                               "WHERE project_id=? "
                               "AND COALESCE(json_extract(provider_versions,'$.curated_range'),0)=0", (pid,))
            for shot in project.shots:
                saved_shot = copy(shot)
                saved_shot.provider_versions = {**shot.provider_versions, 'analysis_current': True}
                db_id = (
                    self.save_shot(saved_shot, pid, commit=False, index_visuals=True)
                    if index_visuals
                    else self.save_shot(saved_shot, pid, commit=False)
                )
                saved_pairs.append((shot, db_id))
        for shot, db_id in saved_pairs:
            if hasattr(shot, "library_id"):
                shot.library_id = db_id
            persisted = self.get_shot(db_id)
            if hasattr(shot, "starred"):
                shot.starred = persisted.starred
            if hasattr(shot, "note"):
                shot.note = persisted.note
            if hasattr(shot, "manual_tags"):
                shot.manual_tags = list(persisted.manual_tags)
        return pid

    def load_project(self, project_id: int) -> tuple[LibraryProject, list[LibraryShot]]:
        project = self.get_project(project_id)
        shots = self._current_shots(project_id)
        for shot in shots:
            shot.tags = [t.name for t in self._tags.get_shot_tags(shot.id)]
            shot.manual_tags = self._tags.manual_names(shot.id)
            shot.automatic_tags = self._tags.automatic_names(shot.id)
        return project, shots

    def _current_shots(self, project_id: int) -> list[LibraryShot]:
        shots = self._shots.list_by_project(project_id)
        return [shot for shot in shots if shot.provider_versions.get('analysis_current', True)]

    def count_current_shots(self, project_id: int) -> int:
        return sum(not shot.provider_versions.get('curated_range') for shot in self._current_shots(project_id))

    def get_project(self, project_id: int) -> LibraryProject:
        project = self._projects.get(project_id)
        if project is None:
            raise ValueError(f"Project {project_id} not found")
        return project

    def project_id_for_hash(self, digest: str) -> int | None:
        row = self._conn.execute("SELECT id FROM projects WHERE video_hash=?", (digest,)).fetchone()
        return row["id"] if row else None

    def list_projects(self) -> list[LibraryProject]:
        return self._projects.list_all()

    def delete_project(self, project_id: int) -> bool:
        return self._projects.delete(project_id)

    # Shot operations
    def save_shot(
        self, shot: Any, project_id: int, commit: bool = True, *, index_visuals: bool = False,
    ) -> int:
        """Persist a single shot. Accepts Pydantic Shot or LibraryShot."""
        if isinstance(shot, LibraryShot):
            db_id = self._shots.save(shot, commit=False)
        else:
            db_id = self._shots.upsert_from_pydantic(shot, project_id, commit=False, index_visuals=index_visuals)
        stored = self._conn.execute("SELECT * FROM shots WHERE id=?", (db_id,)).fetchone()
        from db.shots import _row_to_shot

        self._tags.refresh_automatic(db_id, automatic_tags(_row_to_shot(stored)))
        if commit:
            self._conn.commit()
        return db_id

    def save_shots(self, shots: list[Any], project_id: int) -> list[int]:
        """Persist multiple shots."""
        ids = []
        for shot in shots:
            ids.append(self.save_shot(shot, project_id))
        return ids

    def list_shots(self, project_id: int) -> list[LibraryShot]:
        shots = self._shots.list_by_project(project_id)
        for shot in shots:
            shot.tags = [t.name for t in self._tags.get_shot_tags(shot.id)]
            shot.manual_tags = self._tags.manual_names(shot.id)
            shot.automatic_tags = self._tags.automatic_names(shot.id)
        return shots

    def get_shot(self, db_id: int) -> LibraryShot:
        shot = self._shots.get_by_id(db_id)
        if shot is None:
            raise ValueError("Shot not found")
        shot.manual_tags = self._tags.manual_names(db_id)
        shot.automatic_tags = self._tags.automatic_names(db_id)
        shot.tags = sorted(set(shot.manual_tags + shot.automatic_tags))
        return shot

    def update_shot_embedding(self, shot_id: int, embedding: bytes, version: str) -> None:
        with self._conn:
            self._write_shot_embedding(shot_id, embedding, version)

    def _write_shot_embedding(self, shot_id: int, embedding: bytes, version: str) -> int:
        return self._conn.execute(
            "UPDATE shots SET embedding=?, embedding_version=? WHERE id=?",
            (embedding, version, shot_id),
        ).rowcount

    @staticmethod
    def _embedding_key(version: str) -> tuple[str, int]:
        return version, 2 * scene_dino.DINO_EMBEDDING_DIM

    def count_embedding_coverage(
        self, version: str, *, project_id: int | None = None, starred_only: bool = False,
    ) -> tuple[int, int]:
        where, params = self._search._build_where(FilterSet(project_id=project_id, starred_only=starred_only))
        indexed, total = self._conn.execute(
            f"SELECT COALESCE(SUM({_INDEXED_SHOT}), 0), COUNT(*) FROM shots s WHERE {where}",
            (*self._embedding_key(version), *params),
        ).fetchone()
        return indexed, total - indexed

    def find_similar_shots(
        self, shot_id: int, *, limit: int = 24, min_similarity: float = 0.0,
        project_id: int | None = None, starred_only: bool = False,
    ) -> dict:
        target = self.get_shot(shot_id)
        version = scene_dino.DINO_EMBEDDING_VERSION
        available = _dino_available()
        vec = scene_dino.decode_embedding(target.embedding) if target.embedding_version == version else None
        if available and (vec is None or not np.any(vec)):
            blob = build_shot_embedding(target)
            if blob is not None:
                vec = scene_dino.decode_embedding(blob)
                try:
                    self.update_shot_embedding(shot_id, blob, version)
                except sqlite3.Error:
                    logger.warning("Could not save the similarity index for shot %s", shot_id, exc_info=True)

        indexed, missing = self.count_embedding_coverage(version, project_id=project_id, starred_only=starred_only)
        result = {
            "target": target,
            "items": [],
            "total_indexed": indexed,
            "missing_indexed": missing,
            "dino_available": available,
            "message": "",
        }
        if vec is None or not np.any(vec):
            result["message"] = "暂时无法分析参照镜头。请检查代表帧或缩略图是否可用。" if available else _NO_DINO
            return result

        where, params = self._search._build_where(FilterSet(project_id=project_id, starred_only=starred_only))
        rows = self._conn.execute(
            f"SELECT s.id, s.embedding FROM shots s WHERE {where} AND s.id != ? AND {_INDEXED_SHOT} ORDER BY s.id",
            (*params, shot_id, *self._embedding_key(version)),
        )
        ids, vectors = [], []
        for row in rows:
            candidate = scene_dino.decode_embedding(row["embedding"])
            if candidate is not None and np.any(candidate):
                ids.append(row["id"])
                vectors.append(candidate)

        items = []
        if vectors:
            matrix = np.stack(vectors)
            unit_target = vec / np.linalg.norm(vec)
            scores = (matrix @ unit_target) / np.linalg.norm(matrix, axis=1)
            scores = np.minimum(scores, 1.0)
            best = np.argsort(-scores, kind="stable")[:limit]
            for index in best:
                score = float(scores[index])
                if score < min_similarity:
                    break
                try:
                    shot = self.get_shot(ids[index])
                except ValueError:
                    continue
                items.append({"shot": shot, "similarity": round(score, 4), "similarity_percent": round(score * 100)})
        result["items"] = items
        if not available:
            result["message"] = _NO_DINO
        elif not items:
            result["message"] = "暂未找到相似镜头。"
        return result

    def backfill_missing_embeddings(self, *, project_id: int | None = None, limit: int = 200) -> dict:
        version = scene_dino.DINO_EMBEDDING_VERSION
        available = _dino_available()
        processed = updated = 0
        if available:
            where, params = self._search._build_where(FilterSet(project_id=project_id))
            rows = self._conn.execute(
                f"SELECT s.id, s.frame_paths, s.thumbnail_path FROM shots s WHERE {where} "
                f"AND NOT {_INDEXED_SHOT} ORDER BY s.id",
                (*params, *self._embedding_key(version)),
            )
            pending, path_groups = [], []
            without_images = 0
            for row in rows:
                paths = shot_image_paths(json.loads(row["frame_paths"] or "[]"), row["thumbnail_path"])
                if not any(path.is_file() for path in paths):
                    without_images += 1
                    continue
                pending.append(row)
                path_groups.append(paths)
                if len(pending) == limit:
                    break
            rows.close()
            vectors = scene_dino.extract_shot_embeddings_from_paths(path_groups)
            with self._conn:
                for row, vec in zip(pending, vectors):
                    if vec is not None:
                        # A reanalysis or another backfill may have updated the shot while inference ran.
                        updated += self._conn.execute(
                            f"UPDATE shots AS s SET embedding=?, embedding_version=? WHERE {where} "
                            f"AND s.id=? AND s.frame_paths IS ? AND s.thumbnail_path IS ? AND NOT {_INDEXED_SHOT}",
                            (scene_dino.encode_embedding(vec), version, *params, row["id"],
                             row["frame_paths"], row["thumbnail_path"], *self._embedding_key(version)),
                        ).rowcount
            processed = min(limit, len(pending) + without_images)

        _, remaining = self.count_embedding_coverage(version, project_id=project_id)
        skipped = processed - updated
        return {
            "processed": processed,
            "updated": updated,
            "skipped": skipped,
            "remaining": remaining,
            "dino_available": available,
            "message": f"已为 {updated} 个镜头建索引，跳过 {skipped} 个，还剩 {remaining} 个。" if available else _NO_DINO,
        }

    def update_shot_meta(
        self,
        db_id: int,
        *,
        starred: bool | None = None,
        note: str | None = None,
    ) -> LibraryShot:
        existing = self._conn.execute("SELECT id FROM shots WHERE id = ?", (db_id,)).fetchone()
        if existing is None:
            raise ValueError("Shot not found")
        updates: list[str] = []
        params: list[Any] = []
        if starred is not None:
            updates.append("starred = ?")
            params.append(1 if starred else 0)
        if note is not None:
            updates.append("note = ?")
            params.append(note)
        updates.append("updated_at = datetime('now')")
        params.append(db_id)
        with self._conn:
            self._conn.execute(
                f"UPDATE shots SET {', '.join(updates)} WHERE id = ?",
                params,
            )
        return self.get_shot(db_id)

    def count_starred_shots(self, project_id: int | None = None) -> int:
        sql = (
            "SELECT COUNT(*) FROM shots s "
            "WHERE s.starred = 1 "
            "AND COALESCE(json_extract(s.provider_versions, '$.analysis_current'), 1) != 0"
        )
        params: list[Any] = []
        if project_id is not None:
            sql += " AND s.project_id = ?"
            params.append(project_id)
        row = self._conn.execute(sql, params).fetchone()
        return int(row[0]) if row else 0

    def set_shots_starred(self, shot_ids: list[int], starred: bool) -> list[int]:
        with self._conn:
            return [
                shot_id for shot_id in dict.fromkeys(shot_ids)
                if self._conn.execute(
                    "UPDATE shots SET starred=?, updated_at=datetime('now') WHERE id=?",
                    (int(starred), shot_id),
                ).rowcount
            ]

    def delete_shot(self, shot_id: str, project_id: int) -> bool:
        return self._shots.delete(shot_id, project_id)

    # Tag operations
    def set_manual_tags_by_id(self, db_id: int, tag_names: list[str]) -> bool:
        if self._shots.get_by_id(db_id) is None:
            return False
        self._tags.set_shot_tags(db_id, tag_names)
        return True

    def _tag_target(self, project_id: int, shot_id: str) -> LibraryShot | None:
        matches = [shot for shot in self._current_shots(project_id) if shot.shot_id == shot_id]
        # Before current-set markers existed, duplicate labels targeted the latest row.
        return max(matches, key=lambda shot: shot.id, default=None)

    def tag_shot(self, project_id: int, shot_id: str, tag_name: str) -> bool:
        shot = self._tag_target(project_id, shot_id)
        if shot is None:
            return False
        self._tags.add_shot_tag(shot.id, tag_name)
        return True

    def untag_shot(self, project_id: int, shot_id: str, tag_name: str) -> bool:
        shot = self._tag_target(project_id, shot_id)
        if shot is None:
            return False
        return self._tags.remove_shot_tag(shot.id, tag_name)

    def set_shot_tags(self, project_id: int, shot_id: str, tag_names: list[str]) -> bool:
        shot = self._tag_target(project_id, shot_id)
        if shot is None:
            return False
        self._tags.set_shot_tags(shot.id, tag_names)
        return True

    def list_tags(self) -> list[Any]:
        return self._tags.list_all()

    # Search / filters
    def search(self, filters: FilterSet) -> list[LibraryShot]:
        return self._search.search(filters)

    def count_search(self, filters: FilterSet) -> int:
        return self._search.count(filters)

    def unique_motion_types(self) -> list[str]:
        return self._search.get_unique_motion_types()


class ProjectRepository:
    """Repository for Project persistence."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    def _row_to_project(self, row: Any) -> LibraryProject:
        return LibraryProject(
            id=row["id"],
            name=row["name"],
            video_path=str(resolve_path(row["video_path"])) if row["video_path"] else None,
            video_filename=row["video_filename"] or "",
            video_duration=row["video_duration"] or 0.0,
            video_width=row["video_width"] or 0,
            video_height=row["video_height"] or 0,
            video_fps=row["video_fps"] or 0.0,
            video_codec=row["video_codec"] or "",
            analysis_status=row["analysis_status"] or "idle",
            analysis_message=row["analysis_message"] or "",
            created_at=row["created_at"] or "",
            updated_at=row["updated_at"] or "",
            video_hash=row["video_hash"],
            assets_dir=row["assets_dir"],
            audio=normalize_audio_payload(json.loads(row["audio_json"] or "{}")),
            video_has_audio=bool(row["video_has_audio"]),
            display_name=(row["display_name"] or row["name"])
            if "display_name" in row.keys()
            else row["name"],
            last_opened_at=row["last_opened_at"] or "" if "last_opened_at" in row.keys() else "",
        )

    def upsert_from_pydantic(self, project: Any, commit: bool = True) -> int:
        data = project.model_dump() if hasattr(project, "model_dump") else dict(project)
        video = data.get("video") or {}
        name = data.get("project_name", "untitled")
        source = data.get("video_path")
        path = resolve_path(source)
        captured = data.get("source_hash") or None
        if captured is not None:
            if not isinstance(captured, str) or not re.fullmatch(r'[0-9a-fA-F]{64}', captured):
                raise ValueError("已验证的视频内容身份无效，请重新导入")
            captured = captured.lower()
        known_id = data.get("library_project_id")
        if known_id is not None:
            known = self.get(known_id)
            if known is None:
                raise ValueError("已保存项目不存在，请重新打开项目")
            if captured is not None and captured != known.video_hash:
                raise SourceIdentityMismatch("分析来源与已保存项目不一致，请重新导入为新项目，旧分析保持原样")
            if (
                path
                and path.is_file()
                and known.video_hash
                and not known.video_hash.startswith("legacy:")
            ):
                if video_hash(path) != known.video_hash:
                    raise SourceIdentityMismatch("源视频内容已改变，请重新导入为新项目，旧分析保持原样")
            if captured and video and path and path.is_file():
                self._conn.execute(
                    "UPDATE projects SET video_width=?,video_height=?,video_duration=?,video_fps=? WHERE id=?",
                    (video['width'], video['height'], video['duration'], video['fps'], known_id),
                )
                self._conn.execute("UPDATE videos SET metadata_json=? WHERE content_hash=?",
                                   (json.dumps(video), captured))
            # Update the exact persisted identity even if the original file disappeared.
            # Never create a legacy hash/new row for an already-saved project.
            self._conn.execute(
                "UPDATE projects SET video_path=?,analysis_status=?,analysis_message=?,assets_dir=?,audio_json=?,updated_at=datetime('now') WHERE id=?",
                (
                    store_path(source),
                    data.get("analysis_status", "idle"),
                    data.get("analysis_message", ""),
                    store_path(data.get("assets_dir") or known.assets_dir),
                    json.dumps(data.get("audio", {}), ensure_ascii=False),
                    known_id,
                ),
            )
            if commit:
                self._conn.commit()
            return known_id
        digest = video_hash(path) if path and path.is_file() else None
        if captured is not None and digest is not None and digest != captured:
            raise SourceIdentityMismatch("源视频内容已改变，请重新导入为新项目，旧分析保持原样")
        # A missing file does not erase the identity verified during analysis.
        # Only historical objects without that evidence need a legacy identity.
        identity = captured or digest or "legacy:" + hashlib.sha256(f"{name}:{source}".encode()).hexdigest()
        self._conn.execute(
            """INSERT INTO videos(content_hash,source_path,metadata_json) VALUES (?,?,?)
            ON CONFLICT(content_hash) DO UPDATE SET source_path=excluded.source_path,metadata_json=excluded.metadata_json""",
            (identity, store_path(source) or "", json.dumps(video)),
        )
        vid = self._conn.execute(
            "SELECT id FROM videos WHERE content_hash=?", (identity,)
        ).fetchone()[0]
        existing = self._conn.execute(
            "SELECT id,name FROM projects WHERE video_hash=?", (identity,)
        ).fetchone()
        if existing:
            name = existing["name"]
        else:
            same_name = self.get_by_name(name)
            if same_name and same_name.video_hash is None and same_name.video_path == str(path):
                self._conn.execute(
                    "UPDATE projects SET video_hash=? WHERE id=?", (identity, same_name.id)
                )
            elif same_name:
                name = f"{name}_{hashlib.sha256(identity.encode()).hexdigest()[:8]}"
        self._conn.execute(
            """
            INSERT INTO projects (
                name, video_path, video_filename, video_duration, video_width,
                video_height, video_fps, video_codec, analysis_status, analysis_message,
                video_hash, assets_dir, video_id, audio_json, video_has_audio
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                video_path = excluded.video_path,
                video_filename = excluded.video_filename,
                video_duration = excluded.video_duration,
                video_width = excluded.video_width,
                video_height = excluded.video_height,
                video_fps = excluded.video_fps,
                video_codec = excluded.video_codec,
                analysis_status = excluded.analysis_status,
                analysis_message = excluded.analysis_message,
                video_hash = excluded.video_hash,
                assets_dir = excluded.assets_dir,
                video_id = excluded.video_id,
                audio_json = excluded.audio_json,
                video_has_audio = excluded.video_has_audio,
                updated_at = datetime('now')
            """,
            (
                name,
                store_path(source),
                video.get("filename", ""),
                video.get("duration", 0.0),
                video.get("width", 0),
                video.get("height", 0),
                video.get("fps", 0.0),
                video.get("codec", ""),
                data.get("analysis_status", "idle"),
                data.get("analysis_message", ""),
                identity,
                store_path(
                    data.get("assets_dir") or ROOT / "output" / data.get("project_name", "untitled")
                ),
                vid,
                json.dumps(data.get("audio", {}), ensure_ascii=False),
                video.get("has_audio", False),
            ),
        )
        if commit:
            self._conn.commit()
        return self._conn.execute(
            "SELECT id FROM projects WHERE video_hash=?", (identity,)
        ).fetchone()[0]

    def get(self, project_id: int) -> LibraryProject | None:
        row = self._conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if row is None:
            return None
        return self._row_to_project(row)

    def get_by_name(self, name: str) -> LibraryProject | None:
        row = self._conn.execute("SELECT * FROM projects WHERE name = ?", (name,)).fetchone()
        if row is None:
            return None
        return self._row_to_project(row)

    def list_all(self) -> list[LibraryProject]:
        rows = self._conn.execute(
            "SELECT * FROM projects ORDER BY updated_at DESC, id DESC"
        ).fetchall()
        return [self._row_to_project(row) for row in rows]

    def delete(self, project_id: int) -> bool:
        cursor = self._conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
        self._conn.commit()
        return cursor.rowcount > 0
