"""Shared proof-search service used by routes and future AI tool adapters."""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from backend.shared.config import system_config
from backend.shared.proof_search.indexer import ProofSearchIndexer
from backend.shared.proof_identity import CANONICAL_PROOF_IDENTITY_VERSION
from backend.shared.proof_search.models import (
    CorpusOverview,
    ProofSearchAccessContext,
    ProofSearchRequest,
    ProofSearchResponse,
    UnifiedProofSearchRecord,
    default_proof_search_corpora,
)
from backend.shared.proof_search.moto_sources import load_moto_proof_records
from backend.shared.proof_search.syntheticlib4_sources import (
    load_syntheticlib4_fixture_records,
    normalize_syntheticlib4_record,
)
from backend.shared.syntheticlib4_client import SyntheticLib4Client, syntheticlib4_client

logger = logging.getLogger(__name__)


class ProofSearchService:
    """Coordinates source normalization and the local SQLite proof-search index."""

    def __init__(
        self,
        index_path: Path | None = None,
        *,
        syntheticlib4_source: SyntheticLib4Client | None = None,
    ) -> None:
        self._explicit_index_path = Path(index_path) if index_path else None
        self._syntheticlib4_source = syntheticlib4_source or syntheticlib4_client
        self._lock = asyncio.Lock()
        self._corpus_counts: tuple[Path, dict[str, int]] | None = None
        self._corpus_counts_task: asyncio.Task[None] | None = None
        self._corpus_counts_failure: tuple[Path, str] | None = None

    @property
    def index_path(self) -> Path:
        if self._explicit_index_path is not None:
            return self._explicit_index_path
        return Path(system_config.data_dir) / "proof_search" / "proof_search.sqlite"

    async def rebuild_index(self, *, include_disabled: bool = False) -> CorpusOverview:
        """Rebuild the unified index from currently available local sources."""
        async with self._lock:
            records = await self._load_records()
            indexer = ProofSearchIndexer(self.index_path)
            await asyncio.to_thread(indexer.rebuild, records)
            return await asyncio.to_thread(
                indexer.overview,
                None if include_disabled else default_proof_search_corpora(),
            )

    async def overview(self, *, include_disabled: bool = False) -> CorpusOverview:
        await self._ensure_index()
        return await asyncio.to_thread(
            ProofSearchIndexer(self.index_path).overview,
            None if include_disabled else default_proof_search_corpora(),
        )

    def cached_corpus_counts(self) -> dict[str, int] | None:
        """Return the last counted records per corpus from memory, or None if not yet counted.

        Fast status routes read this instead of ``overview()``, which may walk the
        proof stores and rebuild the index. Call ``refresh_corpus_counts_in_background()``
        to bring it up to date off the request path.
        """
        cached = self._corpus_counts
        if cached is None or cached[0] != self.index_path:
            return None
        return dict(cached[1])

    def corpus_count_refresh_failure(self) -> str | None:
        """Return the error type of the latest failed count refresh for the active index, if any."""
        failure = self._corpus_counts_failure
        if failure is None or failure[0] != self.index_path:
            return None
        return failure[1]

    def refresh_corpus_counts_in_background(self) -> None:
        """Start one background index-freshness check and recount unless one is running."""
        if self._corpus_counts_task is not None and not self._corpus_counts_task.done():
            return
        self._corpus_counts_task = asyncio.get_running_loop().create_task(self._refresh_corpus_counts())

    async def _refresh_corpus_counts(self) -> None:
        index_path = self.index_path
        try:
            await self._ensure_index()
            counts = await asyncio.to_thread(ProofSearchIndexer(index_path).corpus_counts)
        except Exception as exc:
            # Keep the previous counts; the next status read schedules another refresh.
            logger.warning("Proof-search corpus count refresh failed: %s", type(exc).__name__)
            self._corpus_counts_failure = (index_path, type(exc).__name__)
            return
        self._corpus_counts = (index_path, counts)
        self._corpus_counts_failure = None

    async def search(
        self,
        request: ProofSearchRequest,
        *,
        access: ProofSearchAccessContext | None = None,
    ) -> ProofSearchResponse:
        request = self._filter_request_corpora(request)
        if not request.corpora:
            return ProofSearchResponse(
                results=[],
                result_count=0,
                searched_corpora=[],
                corpus_counts={},
                ranking_notes="All proof-search memory corpora are disabled.",
                weak_result_warning="No proof-search corpora are enabled for this request.",
            )
        await self._ensure_index()
        trusted_access = access or ProofSearchAccessContext()
        return await asyncio.to_thread(
            ProofSearchIndexer(self.index_path).search,
            request,
            requesting_run_id=trusted_access.requesting_run_id,
            filter_live_context=trusted_access.filters_live_context,
        )

    async def search_candidate_pool(
        self,
        request: ProofSearchRequest,
        *,
        pool_limit: int,
        exclude_corpus_scopes: list[str] | None = None,
        exclude_session_ids: list[str] | None = None,
        exclude_run_ids: list[str] | None = None,
        access: ProofSearchAccessContext | None = None,
    ) -> list[UnifiedProofSearchRecord]:
        """Return a wider internal candidate pool for Assistant ranking.

        Public route/tool search remains capped by the indexer's normal result
        cap; this internal path lets Assistant gather enough verified candidates
        for visit-count P-UCB/MMR selection without changing the REST contract.
        """
        request = self._filter_request_corpora(request)
        if not request.corpora:
            return []
        await self._ensure_index()
        trusted_access = access or ProofSearchAccessContext()
        return await asyncio.to_thread(
            ProofSearchIndexer(self.index_path).search_candidate_pool,
            request,
            pool_limit=pool_limit,
            exclude_corpus_scopes=exclude_corpus_scopes,
            exclude_session_ids=exclude_session_ids,
            exclude_run_ids=exclude_run_ids,
            requesting_run_id=trusted_access.requesting_run_id,
            filter_live_context=trusted_access.filters_live_context,
        )

    async def exact_identity_neighborhood(
        self,
        *,
        theorem_statement_hashes: list[str],
        lean_code_hashes: list[str],
        corpora: list[str],
        exclude_run_ids: list[str] | None = None,
        exclude_session_ids: list[str] | None = None,
        identity_version: str = CANONICAL_PROOF_IDENTITY_VERSION,
        limit: int = 256,
    ) -> list[UnifiedProofSearchRecord]:
        enabled = set(default_proof_search_corpora())
        filtered = [corpus for corpus in corpora if corpus in enabled]
        if not filtered:
            return []
        await self._ensure_index()
        return await asyncio.to_thread(
            ProofSearchIndexer(self.index_path).exact_identity_neighborhood,
            theorem_statement_hashes=theorem_statement_hashes,
            lean_code_hashes=lean_code_hashes,
            corpora=filtered,
            exclude_run_ids=exclude_run_ids,
            exclude_session_ids=exclude_session_ids,
            identity_version=identity_version,
            limit=limit,
        )

    async def get_record(
        self,
        *,
        corpus: str,
        proof_id: str,
        session_id: str | None = None,
        search_id: str | None = None,
        run_id: str | None = None,
        access: ProofSearchAccessContext | None = None,
    ) -> UnifiedProofSearchRecord | None:
        """Fetch one indexed proof and hydrate SyntheticLib4 fixture code when available."""
        records = await self.get_records(
            [
                {
                    "corpus": corpus,
                    "proof_id": proof_id,
                    "session_id": session_id,
                    "search_id": search_id,
                    "run_id": run_id,
                }
            ],
            access=access,
        )
        return records[0]

    async def get_records(
        self,
        lookups: list[dict[str, Any]],
        *,
        access: ProofSearchAccessContext | None = None,
    ) -> list[UnifiedProofSearchRecord | None]:
        """Fetch several indexed proofs, checking index freshness only once.

        Each lookup takes the keyword arguments of ``get_record``; results keep the
        lookups' order, with None for a proof that is missing or not visible.
        """
        enabled = set(default_proof_search_corpora())
        if not any(str(lookup.get("corpus") or "") in enabled for lookup in lookups):
            return [None for _ in lookups]
        await self._ensure_index()
        indexer = ProofSearchIndexer(self.index_path)

        def read_all() -> list[UnifiedProofSearchRecord | None]:
            return [
                indexer.get_record(
                    corpus=str(lookup.get("corpus") or ""),
                    proof_id=str(lookup.get("proof_id") or ""),
                    session_id=lookup.get("session_id"),
                    search_id=lookup.get("search_id"),
                    run_id=lookup.get("run_id"),
                )
                if str(lookup.get("corpus") or "") in enabled
                else None
                for lookup in lookups
            ]

        records = await asyncio.to_thread(read_all)
        return [await self._visible_hydrated_record(record, access) for record in records]

    async def _visible_hydrated_record(
        self,
        record: UnifiedProofSearchRecord | None,
        access: ProofSearchAccessContext | None,
    ) -> UnifiedProofSearchRecord | None:
        trusted_access = access or ProofSearchAccessContext()
        if record is not None and trusted_access.filters_live_context:
            status = str(record.live_context_status or "").strip().lower()
            owner = str(record.live_context_owner_run_id or "").strip()
            requester = str(trusted_access.requesting_run_id or "").strip()
            if status not in {"active", "pruned"}:
                return None
            if status == "pruned" and (not requester or not owner or owner == requester):
                return None

        if record is None or record.corpus != "syntheticlib4" or record.lean_code:
            return record

        hydrated = await asyncio.to_thread(
            self._syntheticlib4_source.hydrate_proof,
            record.external_fingerprint or record.proof_id,
        )
        if not hydrated or not str(hydrated.get("lean_code") or "").strip():
            return record

        hydrated_record = normalize_syntheticlib4_record(
            hydrated,
            release_id=record.release_id,
            channel=record.corpus_scope or "stable",
        )
        if hydrated_record.theorem_statement_hash != record.theorem_statement_hash:
            raise ValueError("SyntheticLib4 hydration theorem-statement hash mismatch")
        if hydrated_record.lean_code_hash != record.lean_code_hash:
            raise ValueError("SyntheticLib4 hydration Lean-code hash mismatch")
        return hydrated_record

    async def support_lineage(
        self,
        *,
        theorem_statement_hash: str,
        lean_code_hash: str,
        corpora: list[str],
        exclude_run_ids: list[str],
        exclude_session_ids: list[str],
        offset: int,
        limit: int,
    ) -> tuple[int, list[dict[str, str]]]:
        enabled = set(default_proof_search_corpora())
        filtered = [corpus for corpus in corpora if corpus in enabled]
        if not filtered:
            return 0, []
        await self._ensure_index()
        return await asyncio.to_thread(
            ProofSearchIndexer(self.index_path).support_lineage,
            theorem_statement_hash=theorem_statement_hash,
            lean_code_hash=lean_code_hash,
            corpora=filtered,
            exclude_run_ids=exclude_run_ids,
            exclude_session_ids=exclude_session_ids,
            offset=offset,
            limit=limit,
        )

    async def _ensure_index(self) -> None:
        indexer = ProofSearchIndexer(self.index_path)
        if (
            self.index_path.exists()
            and await asyncio.to_thread(indexer.is_compatible)
            and not await asyncio.to_thread(self._sources_are_newer_than_index)
        ):
            return
        await self.rebuild_index()

    def _filter_request_corpora(self, request: ProofSearchRequest) -> ProofSearchRequest:
        enabled = set(default_proof_search_corpora())
        requested = [corpus for corpus in request.corpora if corpus in enabled]
        if requested == request.corpora:
            return request
        return request.model_copy(update={"corpora": requested})

    def _sources_are_newer_than_index(self) -> bool:
        try:
            index_mtime = self.index_path.stat().st_mtime
        except OSError:
            return True
        data_root = Path(system_config.data_dir)
        source_roots = [
            data_root / "proofs",
            data_root / "manual_proofs",
            data_root / "manual_proof_runs",
            data_root / "auto_sessions",
            data_root / "leanoj_sessions",
            data_root / "leanoj_partial_proofs",
            data_root / "syntheticlib4",
        ]
        for root in source_roots:
            if not root.exists():
                continue
            try:
                files = root.rglob("*")
                for path in files:
                    if not path.is_file() or path.suffix.lower() not in {".json", ".jsonl", ".lean"}:
                        continue
                    # Master proof scaffold state is working state, never an indexed proof.
                    if "master_proofs" in path.parts:
                        continue
                    if path.stat().st_mtime > index_mtime:
                        return True
            except OSError:
                # If source freshness cannot be determined, rebuild rather than
                # serving stale proof-history records.
                return True
        return False

    async def _load_records(self) -> list[UnifiedProofSearchRecord]:
        records: list[UnifiedProofSearchRecord] = []
        try:
            records.extend(
                load_syntheticlib4_fixture_records(self._syntheticlib4_source)
            )
        except Exception:
            # SyntheticLib4 is optional; local MOTO proof search should still work.
            records.extend([])
        records.extend(await load_moto_proof_records())
        return records


proof_search_service = ProofSearchService()

