"""Search and filtering for the Reference Library."""

from __future__ import annotations

import logging
import re
import sqlite3
from typing import Any

from db.connection import get_sqlite_connection
from db.models import FilterSet, LibraryShot
from db.shots import _row_to_shot
from db.tags import TagRepository

logger = logging.getLogger(__name__)


def _fts5_enabled(conn: sqlite3.Connection) -> bool:
    """Check whether the shots_fts virtual table exists."""
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='shots_fts'"
    ).fetchone()
    return row is not None


class SearchRepository:
    """Search and filter shots across projects."""

    def __init__(self) -> None:
        self._conn = get_sqlite_connection()
        self._fts5 = _fts5_enabled(self._conn)
        self._tags = TagRepository()

    def _build_where(self, filters: FilterSet) -> tuple[str, list[Any]]:
        params: list[Any] = []
        conditions: list[str] = [
            "COALESCE(json_extract(s.provider_versions, '$.analysis_current'), 1) != 0"
        ]

        query = (filters.query or "").strip()
        if query:
            escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            like = f"%{escaped}%"
            query_clauses = [
                "s.note LIKE ? ESCAPE '\\'",
                "s.shot_id LIKE ? ESCAPE '\\'",
                "p.display_name LIKE ? ESCAPE '\\'",
                "p.name LIKE ? ESCAPE '\\'",
                "p.video_filename LIKE ? ESCAPE '\\'",
                """s.id IN (
                    SELECT st.shot_id FROM (
                        SELECT shot_id, tag_id FROM shot_tags
                        UNION SELECT shot_id, tag_id FROM automatic_shot_tags
                    ) st JOIN tags t ON t.id = st.tag_id
                    WHERE t.name LIKE ? ESCAPE '\\'
                )""",
            ]
            params.extend([like, like, like, like, like, like])
            if self._fts5:
                tokens = re.findall(r"\w+", query, re.UNICODE)
                if tokens:
                    query_clauses.append(
                        "s.id IN (SELECT rowid FROM shots_fts WHERE shots_fts MATCH ?)"
                    )
                    params.append(
                        " AND ".join('"' + token.replace('"', '""') + '"' for token in tokens)
                    )
            else:
                query_clauses.extend(
                    [
                        "s.observations LIKE ? ESCAPE '\\'",
                        "s.motion_type LIKE ? ESCAPE '\\'",
                        "s.text_regions LIKE ? ESCAPE '\\'",
                        "s.typography_tracks LIKE ? ESCAPE '\\'",
                    ]
                )
                params.extend([like, like, like, like])
            conditions.append("(" + " OR ".join(query_clauses) + ")")

        if filters.starred_only:
            conditions.append("s.starred = 1")

        if filters.motion_types:
            placeholders = ",".join("?" for _ in filters.motion_types)
            conditions.append(f"s.motion_type IN ({placeholders})")
            params.extend(filters.motion_types)

        if filters.has_text is not None:
            conditions.append("s.has_text = ?")
            params.append(1 if filters.has_text else 0)

        if filters.min_duration is not None:
            conditions.append("s.duration >= ?")
            params.append(filters.min_duration)

        if filters.max_duration is not None:
            conditions.append("s.duration <= ?")
            params.append(filters.max_duration)

        frame_expr = (
            "MAX(1, CAST(ROUND(COALESCE(s.duration, 0) * "
            "CASE WHEN p.video_fps > 0 THEN p.video_fps ELSE 24.0 END) AS INTEGER))"
        )
        if filters.min_frames is not None:
            conditions.append(f"{frame_expr} >= ?")
            params.append(filters.min_frames)

        if filters.max_frames is not None:
            conditions.append(f"{frame_expr} <= ?")
            params.append(filters.max_frames)

        if filters.tags:
            placeholders = ",".join("?" for _ in filters.tags)
            conditions.append(
                f"""
                s.id IN (
                    SELECT st.shot_id FROM (
                        SELECT shot_id,tag_id FROM shot_tags
                        UNION SELECT shot_id,tag_id FROM automatic_shot_tags
                    ) st JOIN tags t ON t.id=st.tag_id
                    WHERE t.name IN ({placeholders})
                    GROUP BY st.shot_id
                    HAVING COUNT(DISTINCT t.name) = ?
                )
                """
            )
            names = sorted(set(filters.tags))
            # Input duplicates represent the same label.
            params.extend(filters.tags)
            params.append(len(names))

        if filters.project_id is not None:
            conditions.append("s.project_id = ?")
            params.append(filters.project_id)
        if filters.min_confidence is not None:
            conditions.append("s.motion_confidence >= ?")
            params.append(filters.min_confidence)
        if filters.max_confidence is not None:
            conditions.append("s.motion_confidence <= ?")
            params.append(filters.max_confidence)

        return " AND ".join(conditions), params

    def search(self, filters: FilterSet) -> list[LibraryShot]:
        where_sql, params = self._build_where(filters)
        sql = f"""
            SELECT DISTINCT s.*,
                   COALESCE(NULLIF(p.display_name, ''), p.name) AS project_name,
                   COALESCE(p.video_filename, '') AS video_filename,
                   COALESCE(p.video_fps, 0.0) AS video_fps
            FROM shots s
            JOIN projects p ON p.id = s.project_id
            WHERE {where_sql}
            ORDER BY s.project_id DESC, s.start_time ASC, s.id ASC
            LIMIT ? OFFSET ?
        """
        rows = self._conn.execute(sql, [*params, filters.limit, filters.offset]).fetchall()
        shots = [_row_to_shot(row) for row in rows]
        # Populate tags for each shot
        for shot in shots:
            shot.tags = [t.name for t in self._tags.get_shot_tags(shot.id)]
            shot.manual_tags = self._tags.manual_names(shot.id)
            shot.automatic_tags = self._tags.automatic_names(shot.id)
        return shots

    def count(self, filters: FilterSet) -> int:
        where_sql, params = self._build_where(filters)
        sql = f"""
            SELECT COUNT(DISTINCT s.id)
            FROM shots s
            JOIN projects p ON p.id = s.project_id
            WHERE {where_sql}
        """
        row = self._conn.execute(sql, params).fetchone()
        return int(row[0]) if row else 0

    def get_unique_motion_types(self) -> list[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT motion_type FROM shots WHERE motion_type != '' ORDER BY motion_type"
        ).fetchall()
        return [r["motion_type"] for r in rows]
