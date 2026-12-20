"""Read-only access to the sessions of earlier 24/7 Director episodes.

Each Director episode runs in its own Autonomous session; a new episode retires the
previous session. Its brainstorms, papers, and proofs stay on disk and are read here,
by session, so the Stage tabs keep showing them and the Director can browse them.
Nothing here writes to a session. The brainstorm list and detail shapes are shared with
the current session's routes and the Stage 1 brainstorm history of every run, so the
same views render any of them.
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


def brainstorm_store(session_path: Path):
    """A brainstorm store rooted at one session folder's ``brainstorms`` directory."""
    from backend.autonomous.memory.brainstorm_memory import BrainstormMemory

    scoped = BrainstormMemory()
    scoped._base_dir = session_path / "brainstorms"
    return scoped


def _iso(value: Any) -> Optional[str]:
    return value.isoformat() if value else None


def brainstorm_list_entry(metadata: Any) -> Dict[str, Any]:
    """One brainstorm as the Stage 1 brainstorm list shows it."""
    return {
        "topic_id": metadata.topic_id,
        "topic_prompt": metadata.topic_prompt,
        "status": metadata.status,
        "submission_count": metadata.submission_count,
        "papers_generated": metadata.papers_generated,
        "created_at": _iso(metadata.created_at),
        "last_activity": _iso(metadata.last_activity),
    }


async def list_history_brainstorms() -> List[Dict[str, Any]]:
    """Every brainstorm of every research run, newest first, for the Stage 1 history.

    Covers the legacy (pre-session) storage as session ``legacy`` and each
    Autonomous session folder. Entries have the Stage 1 list shape plus
    ``session_id``, ``history_id`` (``{session_id}:{topic_id}``), and the run's
    ``user_prompt``.
    """
    from backend.autonomous.memory.brainstorm_memory import BrainstormMemory
    from backend.autonomous.memory.paper_library import history_user_prompt

    stores = [("legacy", BrainstormMemory())]
    sessions_root = Path(system_config.auto_sessions_base_dir)
    if sessions_root.is_dir():
        stores.extend(
            (path.name, brainstorm_store(path))
            for path in sorted((p for p in sessions_root.iterdir() if p.is_dir()), reverse=True)
        )

    entries: List[Dict[str, Any]] = []
    for session_id, store in stores:
        brainstorms = await store.get_all_brainstorms()
        if not brainstorms:
            continue
        user_prompt = await history_user_prompt(session_id)
        entries.extend(
            {
                **brainstorm_list_entry(metadata),
                "session_id": session_id,
                "history_id": f"{session_id}:{metadata.topic_id}",
                "user_prompt": user_prompt,
            }
            for metadata in brainstorms
        )
    entries.sort(key=lambda entry: entry.get("created_at") or "", reverse=True)
    return entries


async def brainstorm_view(store: Any, topic_id: str) -> Optional[Dict[str, Any]]:
    """One brainstorm as its reader shows it: metadata, full text with the proof
    appendix, and the parsed submissions. None when the topic is not in ``store``;
    an invalid topic ID raises ValueError.
    """
    metadata = await store.get_metadata(topic_id)
    if metadata is None:
        return None
    return {
        **brainstorm_list_entry(metadata),
        "content": await store.get_database_content(topic_id),
        "submissions": await store.get_submissions_list(topic_id),
    }


def _papers(session_path: Path):
    from backend.autonomous.memory.paper_library import PaperLibrary

    return PaperLibrary._build_scoped_library(session_path / "papers")


async def list_brainstorms(session_id: str) -> List[Any]:
    path = session_dir(session_id)
    if path is None:
        return []
    try:
        return await brainstorm_store(path).get_all_brainstorms()
    except Exception:
        logger.debug("Could not list an earlier episode's brainstorms", exc_info=True)
        return []


async def brainstorm_content(session_id: str, topic_id: str, *, strip_proofs: bool = True) -> Optional[str]:
    """A brainstorm's accepted ideas (None when the topic is not in that session)."""
    path = session_dir(session_id)
    if path is None:
        return None
    scoped = brainstorm_store(path)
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
    try:
        view = await brainstorm_view(brainstorm_store(path), topic_id)
    except ValueError:
        return None
    return None if view is None else {"session_id": session_id, **view}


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


async def _paper_entries(session_id: str, path: Path) -> Dict[str, List[Dict[str, Any]]]:
    """A session's papers and pruned papers in the Stage 2 history entry shape."""
    papers_dir = path / "papers"
    if not papers_dir.exists():
        return {"papers": [], "pruned_papers": []}
    library = _papers(path)
    try:
        papers = await library._list_history_papers_from_directory(papers_dir, session_id)
        pruned = await library._list_pruned_history_papers_from_directory(papers_dir, session_id)
    except Exception:
        logger.debug("Could not list an earlier episode's papers", exc_info=True)
        return {"papers": [], "pruned_papers": []}
    return {"papers": papers, "pruned_papers": pruned}


async def episode_listing(session_id: str) -> Dict[str, Any]:
    """Lists of everything one earlier episode's session produced (no full text).

    Brainstorms have the Stage 1 list shape; papers and pruned papers have the
    Stage 2 history entry shape (the current paper list's fields plus
    ``session_id``/``history_id``); proofs are a summary.
    """
    path = session_dir(session_id)
    if path is None:
        return {"brainstorms": [], "papers": [], "pruned_papers": [], "proofs": []}
    brainstorms = await list_brainstorms(session_id)
    proofs = await list_proofs(session_id)
    return {
        "brainstorms": [brainstorm_list_entry(item) for item in brainstorms],
        **(await _paper_entries(session_id, path)),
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
