"""Save & Restart routes (desktop only)."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict

from backend.api.save_and_restart import SaveRestartUnavailable, save_and_restart
from backend.shared.config import system_config

router = APIRouter(prefix="/api/system", tags=["system"])


class SaveRestartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirm: bool = False


def _require_desktop() -> None:
    if system_config.generic_mode:
        raise HTTPException(status_code=501, detail="Save & Restart is only available in the desktop app.")


@router.get("/restart")
async def get_save_restart_status():
    """What a restart would resume now, whether it can run, and the last resume's result."""
    _require_desktop()
    return await save_and_restart.status()


@router.post("/restart", status_code=202)
async def request_save_restart(request: SaveRestartRequest):
    """Save progress, restart the backend, and resume what was running."""
    _require_desktop()
    if not request.confirm:
        raise HTTPException(status_code=400, detail="Send confirm=true to restart MOTO.")
    try:
        return await save_and_restart.request_restart()
    except SaveRestartUnavailable as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
