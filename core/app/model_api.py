from fastapi import APIRouter, HTTPException

from app.settings import SettingsStore
from video.scene_dino import inspect_dino_status

router = APIRouter()


@router.get("/models/status")
def status():
    try:
        settings = SettingsStore().load()
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    ram = None
    try:
        import psutil

        ram = psutil.virtual_memory().total
    except ImportError:
        pass
    return {
        "dino": inspect_dino_status(settings.dino_model_path),
        "hardware": {"ram_bytes": ram, "gpu_name": None, "vram_bytes": None},
    }
