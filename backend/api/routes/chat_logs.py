"""Desktop-only Save chat logs setting, saved-run listing and submission export.

Every route answers 501 in generic (hosted) mode: hosted MOTO never writes
complete model conversations to disk.
"""
import asyncio
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from backend.shared.chat_log_export import (
    ChatLogExportError,
    ExportRequest,
    build_export,
    export_path,
)
from backend.shared.chat_log_recorder import chat_log_recorder
from backend.shared.config import system_config
from backend.shared.runtime_settings import RuntimeSettingsError, save_chat_log_runtime_settings

router = APIRouter(prefix="/api/chat-logs", tags=["Chat logs"])

_HOSTED_DETAIL = "Saved chat logs are a desktop-only feature."


class ChatLogSettings(BaseModel):
    capture_enabled: bool


class ChatLogSettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    capture_enabled: bool


class ChatLogRun(BaseModel):
    workflow_mode: str
    run_id: str
    folder: str
    model_calls: int
    lean_checks: int
    first_event_at: Optional[str] = None
    last_event_at: Optional[str] = None
    size_bytes: int


class ChatLogRunList(BaseModel):
    capture_enabled: bool
    runs: List[ChatLogRun]


class ChatLogExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_folders: List[str] = Field(min_length=1, max_length=50)
    task_id: str = Field(min_length=1, max_length=300)
    task_bundle_sha256: str = Field(min_length=1, max_length=80)
    final_proof_sha256: Optional[str] = Field(default=None, max_length=80)
    final_proof_text: Optional[str] = Field(default=None, max_length=5_000_000)
    final_proof_filename: str = Field(default="Solution.lean", max_length=120)
    submission_id: Optional[str] = Field(default=None, max_length=300)


class ChatLogExportCheck(BaseModel):
    name: str
    result: str
    evidence: object = None


class ChatLogExportResult(BaseModel):
    file_name: str
    sha256: str
    size_bytes: int
    events: int
    artifacts: int
    ready_for_submission: bool
    missing_evidence: List[str]
    checks: List[ChatLogExportCheck]


def _require_desktop() -> None:
    if system_config.generic_mode:
        raise HTTPException(status_code=501, detail=_HOSTED_DETAIL)


@router.get("/settings", response_model=ChatLogSettings)
async def get_settings(response: Response) -> ChatLogSettings:
    _require_desktop()
    response.headers["Cache-Control"] = "no-store"
    return ChatLogSettings(capture_enabled=bool(system_config.chat_log_capture_enabled))


@router.post("/settings", response_model=ChatLogSettings)
async def update_settings(request: ChatLogSettingsUpdate) -> ChatLogSettings:
    _require_desktop()
    previous = bool(system_config.chat_log_capture_enabled)
    system_config.chat_log_capture_enabled = bool(request.capture_enabled)
    try:
        await asyncio.to_thread(save_chat_log_runtime_settings)
    except RuntimeSettingsError:
        # A choice that was not saved would quietly revert at the next start.
        system_config.chat_log_capture_enabled = previous
        raise HTTPException(status_code=500, detail="Could not save the Save chat logs setting. Try again.")
    return ChatLogSettings(capture_enabled=bool(system_config.chat_log_capture_enabled))


@router.get("/runs", response_model=ChatLogRunList)
async def list_runs(response: Response) -> ChatLogRunList:
    _require_desktop()
    response.headers["Cache-Control"] = "no-store"
    runs = await asyncio.to_thread(chat_log_recorder.list_runs)
    return ChatLogRunList(
        capture_enabled=bool(system_config.chat_log_capture_enabled),
        runs=[ChatLogRun(**run) for run in runs],
    )


@router.post("/export", response_model=ChatLogExportResult)
async def export_runs(request: ChatLogExportRequest) -> ChatLogExportResult:
    _require_desktop()
    try:
        result = await asyncio.to_thread(build_export, ExportRequest(**request.model_dump()))
    except ChatLogExportError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return ChatLogExportResult(**result)


@router.get("/exports/{file_name}")
async def download_export(file_name: str) -> FileResponse:
    _require_desktop()
    try:
        path = export_path(file_name)
    except ChatLogExportError:
        raise HTTPException(status_code=404, detail="Export not found")
    return FileResponse(path, media_type="application/zip", filename=path.name)
