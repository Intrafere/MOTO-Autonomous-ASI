"""Read-only access to the sessions of earlier 24/7 Director episodes.

Each Director episode runs in its own Autonomous session; a new episode retires the
previous session. Its brainstorms, papers, and proofs stay on disk and are read here,
by session, so the Stage tabs keep showing them and the Director can browse them.
Nothing here writes to a session.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.shared.config import system_config
from backend.shared.path_safety import resolve_path_within_root, validate_single_path_component

logger = logging.getLogger(__name__)


def session_dir(session_id: str) -> Optional[Path]:
    """The folder of one Autonomous session, or None when it is not a valid existing session."""
    try:
        safe = validate_single_path_component(str(session_id or ""), "session ID")
        path = resolve_path_within_root(Path(system_config.auto_sessions_base_dir), safe)
    except ValueError:
        return None
    return path if path.is_dir() else None


def _brainstorms(session_path: Path):
    from backend.autonomous.memory.brainstorm_memory import BrainstormMemory

    scoped = BrainstormMemory()
    scoped._base_dir = session_path / "brainstorms"
    return scoped


def _papers(session_path: Path):
    from backend.autonomous.memory.paper_library import PaperLibrary

    return PaperLibrary._build_scoped_library(session_path / "papers")


async def list_brainstorms(session_id: str) -> List[Any]:
    path = session_dir(session_id)
    if path is None:
        return []
    try:
        return await _brainstorms(path).get_all_brainstorms()
    except Exception:
        logger.debug("Could not list an earlier episode's brainstorms", exc_info=True)
        return []


async def brainstorm_content(session_id: str, topic_id: str, *, strip_proofs: bool = True) -> Optional[str]:
    """A brainstorm's accepted ideas (None when the topic is not in that session)."""
    path = session_dir(session_id)
    if path is None:
        return None
    scoped = _brainstorms(path)
    try:
        if await scoped.get_metadata(topic_id) is None:
            return None
        return await scoped.get_database_content(topic_id, strip_proofs=strip_proofs)
    except ValueError:
        return None


async def brainstorm_detail(session_id: str, topic_id: str) -> Optional[Dict[str, Any]]:
    path = session_dir(session_id)
    if path is None:
        return None
    scoped = _brainstorms(path)
    try:
        metadata = await scoped.get_metadata(topic_id)
        if metadata is None:
            return None
        content = await scoped.get_database_content(topic_id)
    except ValueError:
        return None
    return {
        "session_id": session_id,
        "topic_id": metadata.topic_id,
        "topic_prompt": metadata.topic_prompt,
        "status": metadata.status,
        "submission_count": metadata.submission_count,
        "papers_generated": list(metadata.papers_generated or []),
        "created_at": metadata.created_at.isoformat() if metadata.created_at else None,
        "content": content,
    }


async def list_papers(session_id: str) -> List[Any]:
    path = session_dir(session_id)
    if path is None or not (path / "papers").exists():
        return []
    try:
        return await _papers(path).get_all_papers(validate_completeness=True)
    except Exception:
        logger.debug("Could not list an earlier episode's papers", exc_info=True)
        return []


async def paper_content(session_id: str, paper_id: str) -> Optional[str]:
    """A completed paper's text without its appended proofs (None when it is not there)."""
    path = session_dir(session_id)
    if path is None:
        return None
    scoped = _papers(path)
    try:
        metadata = await scoped.get_metadata(paper_id)
        if metadata is None or metadata.status != "complete":
            return None
        return await scoped.get_paper_content(paper_id, strip_proofs=True)
    except ValueError:
        return None


async def list_proofs(session_id: str) -> List[Dict[str, Any]]:
    path = session_dir(session_id)
    if path is None or not (path / "proofs").exists():
        return []
    from backend.autonomous.memory.proof_database import proof_database

    try:
        return await proof_database._list_proofs_from_directory(path / "proofs", session_id, "all")
    except Exception:
        logger.debug("Could not list an earlier episode's proofs", exc_info=True)
        return []


async def proof_detail(session_id: str, proof_id: str) -> Optional[Dict[str, Any]]:
    if session_dir(session_id) is None:
        return None
    from backend.autonomous.memory.proof_database import proof_database

    try:
        return await proof_database.get_library_proof(session_id, proof_id)
    except ValueError:
        return None


async def episode_listing(session_id: str) -> Dict[str, Any]:
    """Metadata of everything one earlier episode's session produced (no full text)."""
    brainstorms = await list_brainstorms(session_id)
    papers = await list_papers(session_id)
    proofs = await list_proofs(session_id)
    return {
        "brainstorms": [
            {
                "topic_id": item.topic_id,
                "topic_prompt": item.topic_prompt,
                "status": item.status,
                "submission_count": item.submission_count,
                "papers_generated": list(item.papers_generated or []),
                "created_at": item.created_at.isoformat() if item.created_at else None,
                "last_activity": item.last_activity.isoformat() if item.last_activity else None,
            }
            for item in brainstorms
        ],
        "papers": [
            {
                "paper_id": item.paper_id,
                "title": item.title,
                "abstract": item.abstract,
                "word_count": item.word_count,
                "total_word_count": item.total_word_count,
                "proof_count": item.proof_count,
                "source_brainstorm_ids": list(item.source_brainstorm_ids or []),
                "created_at": item.created_at.isoformat() if item.created_at else None,
            }
            for item in papers
        ],
        "proofs": [
            {
                "proof_id": item.get("proof_id", ""),
                "theorem_name": item.get("theorem_name", ""),
                "theorem_statement": item.get("theorem_statement", ""),
                "novelty_tier": item.get("novelty_tier", ""),
                "proof_kind": item.get("proof_kind", "individual"),
                "source_type": item.get("source_type", ""),
                "source_title": item.get("source_title", ""),
                "created_at": item.get("created_at", ""),
            }
            for item in proofs
        ],
    }
