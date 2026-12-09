from fastapi import APIRouter, HTTPException

from app import api
from app.config import reset_config
from app.settings import SettingsStore
from schemas.settings import UserSettings
from video.scene_dino import clear_dino_cache

router = APIRouter()


@router.get("/settings")
def settings():
    try:
        return SettingsStore().load()
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.put("/settings")
@api._exclusive_project_operation
def save_settings(value: UserSettings):
    try:
        SettingsStore().save(value)
    except OSError as exc:
        raise HTTPException(503, "无法保存设置，请检查数据目录权限后重试") from exc
    reset_config()
    clear_dino_cache()
    return value
