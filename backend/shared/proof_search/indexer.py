"""SQLite/FTS index for unified proof search."""
from __future__ import annotations

import json
import re
import sqlite3
import uuid
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Any, Iterable

from backend.shared.atomic_json import replace_file
from backend.shared.proof_identity import CANONICAL_PROOF_IDENTITY_VERSION
from backend.shared.proof_search.models import (
    CorpusOverview,
    ProofSearchRequest,
    ProofSearchResponse,
    UnifiedProofSearchRecord,
)

RESULT_CAP = 7
PROOF_SEARCH_INDEX_SCHEMA_VERSION = 8


class ProofSearchIndexer:
    """Small local SQLite FTS index for proof metadata and bounded retrieval."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    def rebuild(self, records: Iterable[UnifiedProofSearchRecord]) -> None:
        """Build a complete sibling index and atomically publish it."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        unique_records = {record.search_id: record for record in records}
        temporary_path = self.db_path.with_name(
            f".{self.db_path.name}.rebuild-{uuid.uuid4().hex}"
        )
        temporary_indexer = ProofSearchIndexer(temporary_path)
        try:
            temporary_indexer._populate_new_index(unique_records.values())
            if not temporary_indexer.is_compatible():
                raise RuntimeError("Rebuilt proof-search index failed compatibility validation")
            replace_file(temporary_path, self.db_path)
        finally:
            for candidate in (
                temporary_path,
                Path(f"{temporary_path}-wal"),
                Path(f"{temporary_path}-shm"),
            ):
                try:
                    candidate.unlink()
                except FileNotFoundError:
                    pass

    def _populate_new_index(
        self,
        records: Iterable[UnifiedProofSearchRecord],
    ) -> None:
        """Populate a newly created derived index before publication."""
        records = tuple(records)
        with closing(self._connect()) as conn:
            self._create_schema(conn)
            conn.executemany(
                _PROOF_RECORD_INSERT_SQL,
                (self._record_payload(record) for record in records),
            )
            conn.executemany(
                _PROOF_FTS_INSERT_SQL,
                (self._fts_payload(record) for record in records),
            )
            conn.execute(f"PRAGMA user_version = {PROOF_SEARCH_INDEX_SCHEMA_VERSION}")
            conn.execute(
                "INSERT OR REPLACE INTO proof_index_metadata(key, value) VALUES (?, ?)",
                ("canonical_identity_version", CANONICAL_PROOF_IDENTITY_VERSION),
            )
            conn.commit()

    def is_compatible(self) -> bool:
        """Return whether this derived index matches current schema/identity versions."""
        if not self.db_path.exists():
            return False
        try:
            with closing(self._connect()) as conn:
                schema_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
                row = conn.execute(
                    "SELECT value FROM proof_index_metadata WHERE key = ?",
                    ("canonical_identity_version",),
                ).fetchone()
            return (
                schema_version == PROOF_SEARCH_INDEX_SCHEMA_VERSION
                and row is not None
                and str(row["value"]) == CANONICAL_PROOF_IDENTITY_VERSION
            )
        except (sqlite3.Error, TypeError, ValueError):
            return False

    def search(
        self,
        request: ProofSearchRequest,
        *,
        requesting_run_id: str = "",
        filter_live_context: bool = False,
    ) -> ProofSearchResponse:
        if not self.db_path.exists():
            return ProofSearchResponse(
                results=[],
                result_count=0,
                weak_result_warning="Proof-search index is not built yet.",
            )

        with closing(self._connect()) as conn:
            self._create_schema(conn)
            candidates = self._query_candidates(
                conn,
                request,
                requesting_run_id=requesting_run_id,
                filter_live_context=filter_live_context,
            )
            records = self._dedupe_and_limit(candidates, request, result_cap=RESULT_CAP)
            corpus_counts = self._corpus_counts(conn, request.corpora)

        if not request.hydrate_lean_code:
            records = [record.model_copy(update={"lean_code": ""}) for record in records]

        warning = None
        if not records:
            warning = (
                "No proof records matched this query. Try a theorem name, dependency, "
                "module, import, or a broader goal statement."
            )

        return ProofSearchResponse(
            results=records,
            result_count=len(records),
            next_cursor=None,
            searched_corpora=sorted(set(request.corpora)),
            corpus_counts=corpus_counts,
            ranking_notes=(
                "Ranked with SQLite FTS lexical matching, exact import/dependency boosts, "
                "and duplicate suppression by fingerprint/local ID/hash."
            ),
            weak_result_warning=warning,
        )

    def search_candidate_pool(
        self,
        request: ProofSearchRequest,
        *,
        pool_limit: int,
        exclude_corpus_scopes: Iterable[str] | None = None,
        exclude_session_ids: Iterable[str] | None = None,
        exclude_run_ids: Iterable[str] | None = None,
        requesting_run_id: str = "",
        filter_live_context: bool = False,
    ) -> list[UnifiedProofSearchRecord]:
        """Return a wider internal candidate pool without changing public route caps."""
        if not self.db_path.exists():
            return []

        with closing(self._connect()) as conn:
            self._create_schema(conn)
            candidates = self._query_candidates(
                conn,
                request,
                candidate_limit=pool_limit * 4,
                exclude_corpus_scopes=exclude_corpus_scopes,
                exclude_session_ids=exclude_session_ids,
                exclude_run_ids=exclude_run_ids,
                requesting_run_id=requesting_run_id,
                filter_live_context=filter_live_context,
            )
            records = self._dedupe_and_limit(candidates, request, result_cap=pool_limit)

        if not request.hydrate_lean_code:
            records = [record.model_copy(update={"lean_code": ""}) for record in records]
        return records

    def exact_identity_neighborhood(
        self,
        *,
        theorem_statement_hashes: Iterable[str],
        lean_code_hashes: Iterable[str],
        corpora: Iterable[str],
        exclude_run_ids: Iterable[str] | None = None,
        exclude_session_ids: Iterable[str] | None = None,
        identity_version: str = CANONICAL_PROOF_IDENTITY_VERSION,
        limit: int = 256,
    ) -> list[UnifiedProofSearchRecord]:
        """Resolve exact artifacts to their exact occurrence neighborhoods.

        Occurrence identity is composite.  Never independently union run,
        session, and source columns: values can be reused by unrelated records.
        """
        if not self.db_path.exists():
            return []
        statement_hashes = sorted({value for value in theorem_statement_hashes if value})
        code_hashes = sorted({value for value in lean_code_hashes if value})
        corpus_values = sorted({value for value in corpora if value})
        if not (statement_hashes or code_hashes) or not corpus_values:
            return []
        excluded_runs = sorted({value for value in (exclude_run_ids or []) if value})
        excluded_sessions = sorted({value for value in (exclude_session_ids or []) if value})
        identity_predicates: list[str] = []
        if statement_hashes:
            identity_predicates.append(
                "EXISTS (SELECT 1 FROM requested_statement_hashes requested "
                "WHERE requested.value = records.canonical_theorem_statement_hash)"
            )
        if code_hashes:
            identity_predicates.append(
                "EXISTS (SELECT 1 FROM requested_code_hashes requested "
                "WHERE requested.value = records.canonical_lean_code_hash)"
            )
        exact_identity_sql = " AND ".join(identity_predicates)
        with closing(self._connect()) as conn:
            self._create_schema(conn)
            conn.executescript(
                """
                CREATE TEMP TABLE requested_statement_hashes (
                    value TEXT PRIMARY KEY
                ) WITHOUT ROWID;
                CREATE TEMP TABLE requested_code_hashes (
                    value TEXT PRIMARY KEY
                ) WITHOUT ROWID;
                CREATE TEMP TABLE requested_corpora (
                    value TEXT PRIMARY KEY
                ) WITHOUT ROWID;
                CREATE TEMP TABLE excluded_neighborhood_runs (
                    value TEXT PRIMARY KEY
                ) WITHOUT ROWID;
                CREATE TEMP TABLE excluded_neighborhood_sessions (
                    value TEXT PRIMARY KEY
                ) WITHOUT ROWID;
                CREATE TEMP TABLE exact_occurrence_keys (
                    corpus TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    PRIMARY KEY (corpus, run_id, session_id, source_type, source_id)
                ) WITHOUT ROWID;
                """
            )
            conn.executemany(
                "INSERT INTO requested_statement_hashes(value) VALUES (?)",
                ((value,) for value in statement_hashes),
            )
            conn.executemany(
                "INSERT INTO requested_code_hashes(value) VALUES (?)",
                ((value,) for value in code_hashes),
            )
            conn.executemany(
                "INSERT INTO requested_corpora(value) VALUES (?)",
                ((value,) for value in corpus_values),
            )
            conn.executemany(
                "INSERT INTO excluded_neighborhood_runs(value) VALUES (?)",
                ((value,) for value in excluded_runs),
            )
            conn.executemany(
                "INSERT INTO excluded_neighborhood_sessions(value) VALUES (?)",
                ((value,) for value in excluded_sessions),
            )
            conn.execute(
                f"""
                INSERT INTO exact_occurrence_keys (
                    corpus, run_id, session_id, source_type, source_id
                )
                SELECT DISTINCT
                    records.corpus,
                    COALESCE(records.run_id, ''),
                    COALESCE(records.session_id, ''),
                    COALESCE(records.source_type, ''),
                    COALESCE(records.source_id, '')
                FROM proof_records AS records
                INNER JOIN requested_corpora AS requested_corpus
                    ON requested_corpus.value = records.corpus
                WHERE {exact_identity_sql}
                  AND records.canonical_identity_version = ?
                  AND NOT EXISTS (
                      SELECT 1 FROM excluded_neighborhood_runs excluded
                      WHERE excluded.value = COALESCE(records.run_id, '')
                  )
                  AND NOT EXISTS (
                      SELECT 1 FROM excluded_neighborhood_sessions excluded
                      WHERE excluded.value = COALESCE(records.session_id, '')
                  )
                """,
                (identity_version,),
            )
            if conn.execute("SELECT 1 FROM exact_occurrence_keys LIMIT 1").fetchone() is None:
                return []
            rows = conn.execute(
                f"""
                SELECT records.*
                FROM proof_records AS records
                INNER JOIN exact_occurrence_keys AS occurrence
                    ON occurrence.corpus = records.corpus
                   AND occurrence.run_id = COALESCE(records.run_id, '')
                   AND occurrence.session_id = COALESCE(records.session_id, '')
                   AND occurrence.source_type = COALESCE(records.source_type, '')
                   AND occurrence.source_id = COALESCE(records.source_id, '')
                WHERE NOT EXISTS (
                          SELECT 1 FROM excluded_neighborhood_runs excluded
                          WHERE excluded.value = COALESCE(records.run_id, '')
                      )
                  AND NOT EXISTS (
                          SELECT 1 FROM excluded_neighborhood_sessions excluded
                          WHERE excluded.value = COALESCE(records.session_id, '')
                      )
                ORDER BY
                    CASE WHEN {exact_identity_sql}
                              AND records.canonical_identity_version = ? THEN 0 ELSE 1 END,
                    records.created_at DESC,
                    records.search_id ASC
                LIMIT ?
                """,
                (identity_version, max(1, limit)),
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def get_record(
        self,
        *,
        corpus: str,
        proof_id: str,
        session_id: str | None = None,
        search_id: str | None = None,
        run_id: str | None = None,
    ) -> UnifiedProofSearchRecord | None:
        """Fetch one indexed record for detail/hydration flows."""
        if not self.db_path.exists():
            return None

        with closing(self._connect()) as conn:
            self._create_schema(conn)
            clauses = ["corpus = ?"]
            params: list[Any] = [corpus]
            if search_id:
                clauses.append("search_id = ?")
                params.append(search_id)
            else:
                clauses.append("(proof_id = ? OR search_id = ?)")
                params.extend([proof_id, proof_id])
            if session_id:
                clauses.append("session_id = ?")
                params.append(session_id)
            if run_id:
                clauses.append("run_id = ?")
                params.append(run_id)
            row = conn.execute(
                f"""
                SELECT *
                FROM proof_records
                WHERE {' AND '.join(clauses)}
                ORDER BY
                    CASE corpus_scope
                        WHEN 'active' THEN 0
                        WHEN 'current' THEN 1
                        ELSE 2
                    END,
                    created_at DESC
                LIMIT 1
                """,
                params,
            ).fetchone()

        return self._row_to_record(row) if row else None

    def support_lineage(
        self,
        *,
        theorem_statement_hash: str,
        lean_code_hash: str,
        corpora: Iterable[str],
        exclude_run_ids: Iterable[str] | None,
        exclude_session_ids: Iterable[str] | None,
        offset: int,
        limit: int,
    ) -> tuple[int, list[dict[str, str]]]:
        """Return an authoritative metadata-only page for an exact artifact."""
        corpus_values = sorted({value for value in corpora if value})
        identities = [
            ("theorem_statement_hash = ?", theorem_statement_hash),
            ("lean_code_hash = ?", lean_code_hash),
        ]
        identities = [(clause, value) for clause, value in identities if value]
        if not self.db_path.exists() or not corpus_values or not identities:
            return 0, []
        clauses = [
            f"({' AND '.join(clause for clause, _ in identities)})",
            f"corpus IN ({','.join('?' for _ in corpus_values)})",
        ]
        params: list[Any] = [value for _, value in identities] + corpus_values
        for column, values in (
            ("run_id", sorted({v for v in (exclude_run_ids or []) if v})),
            ("session_id", sorted({v for v in (exclude_session_ids or []) if v})),
        ):
            if values:
                clauses.append(f"COALESCE({column}, '') NOT IN ({','.join('?' for _ in values)})")
                params.extend(values)
        where = " AND ".join(clauses)
        with closing(self._connect()) as conn:
            self._create_schema(conn)
            total = int(conn.execute(f"SELECT COUNT(*) FROM proof_records WHERE {where}", params).fetchone()[0])
            rows = conn.execute(
                f"""SELECT search_id, corpus, corpus_scope, session_id, run_id,
                           source_type, source_id, source_title
                    FROM proof_records WHERE {where}
                    ORDER BY created_at DESC, search_id ASC LIMIT ? OFFSET ?""",
                [*params, limit, offset],
            ).fetchall()
        return total, [{key: str(row[key] or "") for key in row.keys()} for row in rows]

    def corpus_counts(self) -> dict[str, int]:
        """Return the number of indexed records per corpus."""
        if not self.db_path.exists():
            return {}
        with closing(self._connect()) as conn:
            self._create_schema(conn)
            rows = conn.execute(
                "SELECT corpus, COUNT(*) FROM proof_records GROUP BY corpus"
            ).fetchall()
        return {str(row[0]): int(row[1]) for row in rows}

    def overview(self, corpora: Iterable[str] | None = None) -> CorpusOverview:
        if not self.db_path.exists():
            return CorpusOverview(
                total_records=0,
                verified_records=0,
                partial_records=0,
                failed_attempt_records=0,
                corpora=[],
                search_fields=_SEARCH_FIELDS,
                recommended_queries=_RECOMMENDED_QUERIES,
            )

        with closing(self._connect()) as conn:
            self._create_schema(conn)
            if corpora is None:
                rows = conn.execute("SELECT * FROM proof_records").fetchall()
            else:
                corpus_list = list(corpora)
                if corpus_list:
                    placeholders = ",".join("?" for _ in corpus_list)
                    rows = conn.execute(
                        f"SELECT * FROM proof_records WHERE corpus IN ({placeholders})",
                        corpus_list,
                    ).fetchall()
                else:
                    rows = []

        records = [self._row_to_record(row) for row in rows]
        corpus_counts: Counter[str] = Counter(record.corpus for record in records)
        source_counts: Counter[str] = Counter(record.source_kind for record in records)
        novelty_counts: Counter[str] = Counter(
            record.novelty_tier or "unknown" for record in records
        )
        module_counts: Counter[str] = Counter(
            value for record in records for value in [record.module or record.source_path] if value
        )
        import_counts: Counter[str] = Counter(
            value for record in records for value in record.imports if value
        )
        dependency_counts: Counter[str] = Counter(
            value for record in records for value in record.dependency_names if value
        )
        tag_counts: Counter[str] = Counter(
            value for record in records for value in [*record.topic_tags, *record.domain_tags] if value
        )

        corpora = [
            {
                "id": corpus,
                "count": count,
                "freshness": self._freshness_for_corpus(corpus, records),
                "description": _CORPUS_DESCRIPTIONS.get(corpus, "Proof records"),
            }
            for corpus, count in sorted(corpus_counts.items())
        ]

        return CorpusOverview(
            total_records=len(records),
            verified_records=source_counts.get("verified_proof", 0),
            partial_records=source_counts.get("partial_proof", 0),
            failed_attempt_records=source_counts.get("failed_attempt", 0),
            corpora=corpora,
            novelty_distribution=dict(novelty_counts),
            top_modules=_top_counts(module_counts),
            top_imports=_top_counts(import_counts),
            top_dependencies=_top_counts(dependency_counts),
            top_tags=_top_counts(tag_counts),
            search_fields=_SEARCH_FIELDS,
            recommended_queries=_RECOMMENDED_QUERIES,
        )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _create_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS proof_records (
                search_id TEXT PRIMARY KEY,
                corpus TEXT NOT NULL,
                corpus_scope TEXT NOT NULL,
                source_kind TEXT NOT NULL,
                proof_id TEXT NOT NULL,
                external_fingerprint TEXT NOT NULL,
                release_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                run_id TEXT NOT NULL DEFAULT '',
                source_type TEXT NOT NULL,
                source_id TEXT NOT NULL,
                source_title TEXT NOT NULL,
                display_title TEXT NOT NULL,
                theorem_name TEXT NOT NULL,
                theorem_statement TEXT NOT NULL,
                informal_statement TEXT NOT NULL,
                proof_description TEXT NOT NULL,
                formal_sketch TEXT NOT NULL,
                lean_code TEXT NOT NULL,
                lean_code_hash TEXT NOT NULL,
                theorem_statement_hash TEXT NOT NULL,
                canonical_identity_version TEXT NOT NULL DEFAULT '',
                canonical_lean_code_hash TEXT NOT NULL DEFAULT '',
                canonical_theorem_statement_hash TEXT NOT NULL DEFAULT '',
                client_proof_id TEXT NOT NULL DEFAULT '',
                canonical_locator_json TEXT NOT NULL DEFAULT '',
                canonical_locator_digest TEXT NOT NULL DEFAULT '',
                imports_json TEXT NOT NULL,
                dependency_names_json TEXT NOT NULL,
                topic_tags_json TEXT NOT NULL,
                domain_tags_json TEXT NOT NULL,
                module TEXT NOT NULL,
                source_path TEXT NOT NULL,
                novelty_tier TEXT NOT NULL,
                novelty_reasoning TEXT NOT NULL,
                novelty_scope TEXT NOT NULL DEFAULT 'standalone',
                novelty_group_claim TEXT NOT NULL DEFAULT '',
                novelty_group_proof_ids_json TEXT NOT NULL DEFAULT '[]',
                hypothesis_status_reason TEXT NOT NULL DEFAULT '',
                verified INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                live_context_status TEXT NOT NULL DEFAULT 'active',
                live_context_owner_run_id TEXT NOT NULL DEFAULT '',
                live_context_pruned_at TEXT NOT NULL DEFAULT '',
                live_context_pruned_by TEXT NOT NULL DEFAULT '',
                canonical_uri TEXT NOT NULL,
                metadata_json TEXT NOT NULL
            )
            """
        )
        columns = {str(row["name"]) for row in conn.execute("PRAGMA table_info(proof_records)")}
        if "run_id" not in columns:
            conn.execute("ALTER TABLE proof_records ADD COLUMN run_id TEXT NOT NULL DEFAULT ''")
        if "canonical_identity_version" not in columns:
            conn.execute(
                "ALTER TABLE proof_records ADD COLUMN canonical_identity_version TEXT NOT NULL DEFAULT ''"
            )
        if "canonical_lean_code_hash" not in columns:
            conn.execute(
                "ALTER TABLE proof_records ADD COLUMN canonical_lean_code_hash TEXT NOT NULL DEFAULT ''"
            )
        if "canonical_theorem_statement_hash" not in columns:
            conn.execute(
                "ALTER TABLE proof_records ADD COLUMN canonical_theorem_statement_hash TEXT NOT NULL DEFAULT ''"
            )
        if "client_proof_id" not in columns:
            conn.execute(
                "ALTER TABLE proof_records ADD COLUMN client_proof_id TEXT NOT NULL DEFAULT ''"
            )
        if "canonical_locator_json" not in columns:
            conn.execute(
                "ALTER TABLE proof_records ADD COLUMN canonical_locator_json TEXT NOT NULL DEFAULT ''"
            )
        if "canonical_locator_digest" not in columns:
            conn.execute(
                "ALTER TABLE proof_records ADD COLUMN canonical_locator_digest TEXT NOT NULL DEFAULT ''"
            )
        if "novelty_scope" not in columns:
            conn.execute(
                "ALTER TABLE proof_records ADD COLUMN novelty_scope TEXT NOT NULL DEFAULT 'standalone'"
            )
        if "novelty_group_claim" not in columns:
            conn.execute(
                "ALTER TABLE proof_records ADD COLUMN novelty_group_claim TEXT NOT NULL DEFAULT ''"
            )
        if "hypothesis_status_reason" not in columns:
            conn.execute(
                "ALTER TABLE proof_records ADD COLUMN hypothesis_status_reason TEXT NOT NULL DEFAULT ''"
            )
        if "novelty_group_proof_ids_json" not in columns:
            conn.execute(
                "ALTER TABLE proof_records ADD COLUMN novelty_group_proof_ids_json TEXT NOT NULL DEFAULT '[]'"
            )
        if "live_context_status" not in columns:
            conn.execute(
                "ALTER TABLE proof_records ADD COLUMN live_context_status TEXT NOT NULL DEFAULT 'active'"
            )
        if "live_context_owner_run_id" not in columns:
            conn.execute(
                "ALTER TABLE proof_records ADD COLUMN live_context_owner_run_id TEXT NOT NULL DEFAULT ''"
            )
        if "live_context_pruned_at" not in columns:
            conn.execute(
                "ALTER TABLE proof_records ADD COLUMN live_context_pruned_at TEXT NOT NULL DEFAULT ''"
            )
        if "live_context_pruned_by" not in columns:
            conn.execute(
                "ALTER TABLE proof_records ADD COLUMN live_context_pruned_by TEXT NOT NULL DEFAULT ''"
            )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_proof_records_live_context "
            "ON proof_records(live_context_owner_run_id, live_context_status)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS proof_index_metadata "
            "(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS proof_fts USING fts5(
                search_id UNINDEXED,
                theorem_name,
                theorem_statement,
                informal_statement,
                proof_description,
                formal_sketch,
                source_title,
                module,
                source_path,
                novelty_reasoning,
                dependencies,
                imports,
                tags,
                display_title
            )
            """
        )

    def _record_payload(self, record: UnifiedProofSearchRecord) -> dict[str, Any]:
        payload = record.model_dump(mode="json")
        return {
            **payload,
            "canonical_locator_json": (
                json.dumps(
                    record.canonical_locator.model_dump(mode="json"),
                    sort_keys=True,
                    separators=(",", ":"),
                )
                if record.canonical_locator is not None
                else ""
            ),
            "imports_json": json.dumps(record.imports),
            "dependency_names_json": json.dumps(record.dependency_names),
            "topic_tags_json": json.dumps(record.topic_tags),
            "domain_tags_json": json.dumps(record.domain_tags),
            "novelty_group_proof_ids_json": json.dumps(record.novelty_group_proof_ids),
            "metadata_json": json.dumps(record.metadata),
            "verified": 1 if record.verified else 0,
        }

    def _fts_payload(self, record: UnifiedProofSearchRecord) -> tuple[str, ...]:
        return (
            record.search_id,
            record.theorem_name,
            record.theorem_statement,
            record.informal_statement,
            record.proof_description,
            record.formal_sketch,
            record.source_title,
            record.module,
            record.source_path,
            record.novelty_reasoning,
            " ".join(record.dependency_names),
            " ".join(record.imports),
            " ".join([*record.topic_tags, *record.domain_tags]),
            record.display_title,
        )

    def _upsert_record(self, conn: sqlite3.Connection, record: UnifiedProofSearchRecord) -> None:
        conn.execute(
            _PROOF_RECORD_INSERT_SQL,
            self._record_payload(record),
        )
        conn.execute("DELETE FROM proof_fts WHERE search_id = ?", (record.search_id,))
        conn.execute(
            _PROOF_FTS_INSERT_SQL,
            self._fts_payload(record),
        )

    def _query_candidates(
        self,
        conn: sqlite3.Connection,
        request: ProofSearchRequest,
        *,
        candidate_limit: int | None = None,
        exclude_corpus_scopes: Iterable[str] | None = None,
        exclude_session_ids: Iterable[str] | None = None,
        exclude_run_ids: Iterable[str] | None = None,
        requesting_run_id: str = "",
        filter_live_context: bool = False,
    ) -> list[tuple[UnifiedProofSearchRecord, float]]:
        clauses = []
        params: list[Any] = []

        if request.corpora:
            placeholders = ",".join("?" for _ in request.corpora)
            clauses.append(f"r.corpus IN ({placeholders})")
            params.extend(request.corpora)
        if request.verified_only:
            clauses.append("r.verified = 1")
        if not request.include_partial:
            clauses.append("r.source_kind != 'partial_proof'")
        if not request.include_failed:
            clauses.append("r.source_kind != 'failed_attempt'")
        if request.novelty_filters:
            placeholders = ",".join("?" for _ in request.novelty_filters)
            clauses.append(f"r.novelty_tier IN ({placeholders})")
            params.extend(request.novelty_filters)
        if request.module_filters:
            module_clauses = []
            for module in request.module_filters:
                module_clauses.append("(r.module LIKE ? OR r.source_path LIKE ?)")
                params.extend([f"%{module}%", f"%{module}%"])
            clauses.append(f"({' OR '.join(module_clauses)})")
        if request.source_filters:
            placeholders = ",".join("?" for _ in request.source_filters)
            clauses.append(f"r.source_type IN ({placeholders})")
            params.extend(request.source_filters)
        if request.exclude_ids:
            placeholders = ",".join("?" for _ in request.exclude_ids)
            clauses.append(f"r.search_id NOT IN ({placeholders})")
            params.extend(request.exclude_ids)
        excluded_scopes = [scope for scope in (exclude_corpus_scopes or []) if scope]
        if excluded_scopes:
            placeholders = ",".join("?" for _ in excluded_scopes)
            clauses.append(f"(r.corpus = 'syntheticlib4' OR r.corpus_scope NOT IN ({placeholders}))")
            params.extend(excluded_scopes)
        excluded_sessions = [session_id for session_id in (exclude_session_ids or []) if session_id]
        if excluded_sessions:
            placeholders = ",".join("?" for _ in excluded_sessions)
            clauses.append(f"r.session_id NOT IN ({placeholders})")
            params.extend(excluded_sessions)
        excluded_runs = [run_id for run_id in (exclude_run_ids or []) if run_id]
        if excluded_runs:
            placeholders = ",".join("?" for _ in excluded_runs)
            clauses.append(f"r.run_id NOT IN ({placeholders})")
            params.extend(excluded_runs)
        if filter_live_context:
            requester = str(requesting_run_id or "").strip()
            if not requester:
                clauses.append("r.live_context_status = 'active'")
            else:
                clauses.append(
                    "(r.live_context_status = 'active' OR "
                    "(r.live_context_status = 'pruned' AND "
                    "r.live_context_owner_run_id != ?))"
                )
                params.append(requester)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        fts_query = _build_fts_query(
            " ".join(
                [
                    request.query,
                    request.goal_statement,
                    " ".join(request.imports),
                    " ".join(request.dependency_names),
                ]
            )
        )
        limit = candidate_limit or max(RESULT_CAP * 4, min(request.limit, RESULT_CAP) * 4)

        if fts_query:
            sql = f"""
                SELECT r.*, bm25(proof_fts) AS rank
                FROM proof_fts
                JOIN proof_records r ON r.search_id = proof_fts.search_id
                {where_sql} {'AND' if where_sql else 'WHERE'} proof_fts MATCH ?
                ORDER BY rank ASC, r.search_id ASC
                LIMIT ?
            """
            rows = conn.execute(sql, [*params, fts_query, limit]).fetchall()
        else:
            sql = f"SELECT r.*, 0.0 AS rank FROM proof_records r {where_sql} ORDER BY r.search_id ASC LIMIT ?"
            rows = conn.execute(sql, [*params, limit]).fetchall()

        candidates: list[tuple[UnifiedProofSearchRecord, float]] = []
        for row in rows:
            record = self._row_to_record(row)
            score = -float(row["rank"] or 0.0)
            score += self._exact_boost(record, request)
            candidates.append((record, score))

        candidates.sort(key=lambda item: (-item[1], item[0].search_id))
        return candidates

    def _dedupe_and_limit(
        self,
        candidates: list[tuple[UnifiedProofSearchRecord, float]],
        request: ProofSearchRequest,
        *,
        result_cap: int,
    ) -> list[UnifiedProofSearchRecord]:
        result_limit = min(request.limit, result_cap)
        used_keys: set[str] = set()
        records: list[UnifiedProofSearchRecord] = []

        for record, _score in candidates:
            keys = record.dedupe_keys()
            if keys and any(key in used_keys for key in keys):
                continue
            used_keys.update(keys)
            records.append(record)
            if len(records) >= result_limit:
                break

        return records

    def _exact_boost(self, record: UnifiedProofSearchRecord, request: ProofSearchRequest) -> float:
        boost = 0.0
        imports = {value.lower() for value in request.imports}
        dependencies = {value.lower() for value in request.dependency_names}
        if imports.intersection(value.lower() for value in record.imports):
            boost += 3.0
        if dependencies.intersection(value.lower() for value in record.dependency_names):
            boost += 3.0
        query = (request.query or "").strip().lower()
        if query and query in record.theorem_name.lower():
            boost += 4.0
        if record.verified:
            boost += 1.0
        return boost

    def _row_to_record(self, row: sqlite3.Row) -> UnifiedProofSearchRecord:
        def _json_list(field: str) -> list[str]:
            try:
                value = json.loads(row[field] or "[]")
                return [str(item) for item in value if str(item).strip()]
            except json.JSONDecodeError:
                return []

        try:
            metadata = json.loads(row["metadata_json"] or "{}")
        except json.JSONDecodeError:
            metadata = {}

        return UnifiedProofSearchRecord(
            search_id=row["search_id"],
            corpus=row["corpus"],
            corpus_scope=row["corpus_scope"],
            source_kind=row["source_kind"],
            proof_id=row["proof_id"],
            external_fingerprint=row["external_fingerprint"],
            release_id=row["release_id"],
            session_id=row["session_id"],
            run_id=row["run_id"],
            source_type=row["source_type"],
            source_id=row["source_id"],
            source_title=row["source_title"],
            display_title=row["display_title"],
            theorem_name=row["theorem_name"],
            theorem_statement=row["theorem_statement"],
            informal_statement=row["informal_statement"],
            proof_description=row["proof_description"],
            formal_sketch=row["formal_sketch"],
            lean_code=row["lean_code"],
            lean_code_hash=row["lean_code_hash"],
            theorem_statement_hash=row["theorem_statement_hash"],
            canonical_identity_version=str(
                row["canonical_identity_version"] or ""
            ),
            canonical_lean_code_hash=str(
                row["canonical_lean_code_hash"] or ""
            ),
            canonical_theorem_statement_hash=str(
                row["canonical_theorem_statement_hash"] or ""
            ),
            client_proof_id=str(row["client_proof_id"] or ""),
            canonical_locator=(
                json.loads(str(row["canonical_locator_json"]))
                if str(row["canonical_locator_json"] or "")
                else None
            ),
            canonical_locator_digest=str(row["canonical_locator_digest"] or ""),
            imports=_json_list("imports_json"),
            dependency_names=_json_list("dependency_names_json"),
            topic_tags=_json_list("topic_tags_json"),
            domain_tags=_json_list("domain_tags_json"),
            module=row["module"],
            source_path=row["source_path"],
            novelty_tier=row["novelty_tier"],
            novelty_reasoning=row["novelty_reasoning"],
            novelty_scope=row["novelty_scope"],
            novelty_group_claim=row["novelty_group_claim"],
            novelty_group_proof_ids=_json_list("novelty_group_proof_ids_json"),
            hypothesis_status_reason=row["hypothesis_status_reason"],
            verified=bool(row["verified"]),
            created_at=row["created_at"],
            live_context_status=row["live_context_status"],
            live_context_owner_run_id=row["live_context_owner_run_id"],
            live_context_pruned_at=row["live_context_pruned_at"],
            live_context_pruned_by=row["live_context_pruned_by"],
            canonical_uri=row["canonical_uri"],
            metadata=metadata,
        )

    def _corpus_counts(self, conn: sqlite3.Connection, corpora: Iterable[str] | None = None) -> dict[str, int]:
        corpus_list = list(corpora or [])
        if corpus_list:
            placeholders = ",".join("?" for _ in corpus_list)
            rows = conn.execute(
                f"""
                SELECT corpus, COUNT(*) AS count
                FROM proof_records
                WHERE corpus IN ({placeholders})
                GROUP BY corpus
                """,
                corpus_list,
            ).fetchall()
        elif corpora is not None:
            rows = []
        else:
            rows = conn.execute(
                "SELECT corpus, COUNT(*) AS count FROM proof_records GROUP BY corpus"
            ).fetchall()
        return {str(row["corpus"]): int(row["count"]) for row in rows}

    def _freshness_for_corpus(
        self,
        corpus: str,
        records: list[UnifiedProofSearchRecord],
    ) -> str:
        if corpus == "syntheticlib4":
            release_ids = sorted({record.release_id for record in records if record.release_id})
            return f"release {release_ids[-1]}" if release_ids else "local fixture"
        return "current"


def _build_fts_query(raw_query: str) -> str:
    terms = [term for term in re.findall(r"[A-Za-z0-9_'.]+", raw_query or "") if len(term) > 1]
    unique_terms = []
    for term in terms:
        cleaned = term.replace("'", "''")
        if cleaned not in unique_terms:
            unique_terms.append(cleaned)
    return " OR ".join(f'"{term}"' for term in unique_terms[:16])


def _top_counts(counter: Counter[str], limit: int = 10) -> list[dict[str, Any]]:
    return [{"value": value, "count": count} for value, count in counter.most_common(limit)]


_PROOF_RECORD_INSERT_SQL = """
    INSERT OR REPLACE INTO proof_records (
        search_id, corpus, corpus_scope, source_kind, proof_id,
        external_fingerprint, release_id, session_id, run_id, source_type, source_id,
        source_title, display_title, theorem_name, theorem_statement,
        informal_statement, proof_description, formal_sketch, lean_code,
        lean_code_hash, theorem_statement_hash, canonical_identity_version,
        canonical_lean_code_hash, canonical_theorem_statement_hash, imports_json,
        client_proof_id, canonical_locator_json, canonical_locator_digest,
        dependency_names_json, topic_tags_json, domain_tags_json, module,
        source_path, novelty_tier, novelty_reasoning, novelty_scope,
        novelty_group_claim, novelty_group_proof_ids_json, hypothesis_status_reason,
        verified, created_at,
        live_context_status, live_context_owner_run_id, live_context_pruned_at,
        live_context_pruned_by, canonical_uri, metadata_json
    ) VALUES (
        :search_id, :corpus, :corpus_scope, :source_kind, :proof_id,
        :external_fingerprint, :release_id, :session_id, :run_id, :source_type, :source_id,
        :source_title, :display_title, :theorem_name, :theorem_statement,
        :informal_statement, :proof_description, :formal_sketch, :lean_code,
        :lean_code_hash, :theorem_statement_hash, :canonical_identity_version,
        :canonical_lean_code_hash, :canonical_theorem_statement_hash, :imports_json,
        :client_proof_id, :canonical_locator_json, :canonical_locator_digest,
        :dependency_names_json, :topic_tags_json, :domain_tags_json, :module,
        :source_path, :novelty_tier, :novelty_reasoning, :novelty_scope,
        :novelty_group_claim, :novelty_group_proof_ids_json, :hypothesis_status_reason,
        :verified, :created_at,
        :live_context_status, :live_context_owner_run_id, :live_context_pruned_at,
        :live_context_pruned_by, :canonical_uri, :metadata_json
    )
"""

_PROOF_FTS_INSERT_SQL = """
    INSERT INTO proof_fts (
        search_id, theorem_name, theorem_statement, informal_statement,
        proof_description, formal_sketch, source_title, module, source_path,
        novelty_reasoning, dependencies, imports, tags, display_title
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


_CORPUS_DESCRIPTIONS = {
    "moto": "Autonomous MOTO proof records from canonical ProofDatabase stores",
    "manual": "Active and archived manual Aggregator/Compiler proof records",
    "leanoj": "LeanOJ verified proof records registered into MOTO proof storage",
    "syntheticlib4": "Authorized local SyntheticLib4 snapshot or offline fixtures",
}

_SEARCH_FIELDS = [
    "theorem_name",
    "theorem_statement",
    "informal_statement",
    "proof_description",
    "formal_sketch",
    "source_title",
    "module",
    "source_path",
    "imports",
    "dependency_names",
    "topic_tags",
    "domain_tags",
]

_RECOMMENDED_QUERIES = [
    "Search by theorem goal: finite sum cancellation over Nat",
    "Search by dependency: Finset.sum_congr Nat.add_comm",
    "Search by module or source path: SyntheticLib4.Finset",
]

