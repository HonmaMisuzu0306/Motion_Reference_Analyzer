"""Find visually similar shots in the local reference library."""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.api import _get_library, _to_shot_summary

router = APIRouter()


class BackfillRequest(BaseModel):
    project_id: int | None = None
    limit: int = Field(default=200, ge=1)


@router.get("/library/shots/{db_id}/similar")
def find_similar_shots(
    db_id: int,
    limit: Annotated[int, Query(ge=1, le=100)] = 24,
    min_similarity: Annotated[float, Query(ge=0.0, le=1.0)] = 0.0,
    project_id: int | None = None,
    starred_only: bool = False,
):
    library = _get_library()
    try:
        result = library.find_similar_shots(
            db_id, limit=limit, min_similarity=min_similarity, project_id=project_id, starred_only=starred_only,
        )
    except ValueError as exc:
        raise HTTPException(404, "找不到这个镜头") from exc
    return {
        **result,
        "target": _to_shot_summary(result["target"]).model_dump(),
        "items": [
            {
                **_to_shot_summary(item["shot"]).model_dump(),
                "similarity": item["similarity"],
                "similarity_percent": item["similarity_percent"],
            }
            for item in result["items"]
        ],
    }


@router.post("/library/embeddings/backfill")
def backfill_embeddings(body: BackfillRequest | None = None):
    request = body or BackfillRequest()
    return _get_library().backfill_missing_embeddings(project_id=request.project_id, limit=request.limit)
