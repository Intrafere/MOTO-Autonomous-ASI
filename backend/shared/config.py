"""
Configuration for the ASI Aggregator System.
Defines RAG parameters, context allocation, and system constants.
"""
from pathlib import Path
from typing import List, Optional

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from backend.shared.lean_workspace_paths import lean_workspace_dir_for


class RAGConfig(BaseSettings):
    """RAG system configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
    
    # Chunk size configurations (chars)
    submitter_chunk_intervals: List[int] = [256, 512, 768, 1024]
    validator_chunk_size: int = 512
    chunk_overlap_percentage: float = 0.20
    
    # Quality thresholds
    coverage_threshold: float = 0.25
    answerability_threshold: float = 0.15
    
    # Context allocation (tokens). Runtime workflow starts must set these from
    # explicit user/provider settings before any model call.
    submitter_context_window: int = 0
    validator_context_window: int = 0
    context_buffer_tokens: int = 500  # Small buffer for token counting estimation errors
    output_reserve_tokens: int = 0
    rag_allocation_percentage: float = 0.85  # 85% RAG, 15% direct injection (of remaining context)
    
    # Output token limits (user-configurable)
    submitter_max_output_tokens: int = 0
    validator_max_output_tokens: int = 0
    
    # Memory limits
    max_documents: int = 10000  # For RAG document cache; user files never evicted; high for infinite runtime
    max_chunks_per_size: int = 10000  # Per-size chunk cap; oldest non-permanent trimmed when exceeded
    max_shared_training_insights: int = 999999  # Effectively unlimited for infinite runtime
    max_local_rejections: int = 5  # Per rules: "last 5 rejections"
    
    # Cache settings
    rewrite_cache_size: int = 500
    rewrite_cache_ttl: int = 1800  # 30 minutes
    bm25_cache_size: int = 1000
    bm25_cache_ttl: int = 3600  # 1 hour
    context_pack_cache_size: int = 300
    
    # Retrieval settings
    query_rewrite_variants: int = 5
    hybrid_recall_top_k: int = 120
    vector_weight: float = 0.60
    bm25_weight: float = 0.40
    mmr_lambda: float = 0.80  # 80% relevance, 20% diversity
    similarity_threshold: float = 0.85
    
    # LM Studio API
    lm_studio_base_url: str = Field(
        default="http://127.0.0.1:1234",
        validation_alias=AliasChoices("MOTO_LM_STUDIO_BASE_URL", "LM_STUDIO_BASE_URL"),
    )
    embedding_model: str = "text-embedding-nomic-embed-text-v1.5"
    
    # OpenRouter API (Global Configuration)
    # This is the default OpenRouter API key used for per-role model selection.
    # API Boost can also reuse it unless the boost modal supplies an override key.
    openrouter_api_key: Optional[str] = None
    openrouter_enabled: bool = False  # True when API key is set and validated
    
    # Debug
    debug_mode: bool = False
    
    def get_available_input_tokens(self, context_window: int, output_tokens: int = None) -> int:
        """
        Calculate available tokens for INPUT prompt (excluding output reserve).
        This is the maximum tokens that can be used for the assembled input prompt.
        
        Formula: context_window - output_reserve - buffer
        
        The buffer accounts for token counting estimation errors.
        
        Args:
            context_window: Total context window size
            output_tokens: Optional output tokens to reserve (defaults to self.output_reserve_tokens)
            
        Returns:
            Available tokens for input prompt assembly
        """
        if int(context_window or 0) <= 0:
            raise ValueError("Context window must be explicitly configured as a positive integer.")

        # Use provided output tokens or fall back to process state set by the active workflow.
        output_reserve = output_tokens if output_tokens is not None else self.output_reserve_tokens
        if int(output_reserve or 0) <= 0:
            raise ValueError("Max output tokens must be explicitly configured as a positive integer.")
        
        # Fixed buffer for token counting estimation errors (industry standard approach)
        buffer = self.context_buffer_tokens
        available_input = context_window - output_reserve - buffer
        if available_input <= 0:
            raise ValueError(
                "Configured context window is too small for the selected max output tokens and safety buffer."
            )

        # A model verified to count more tokens than MOTO's estimate has its window
        # treated as proportionally smaller. The budget is never raised, and a window
        # too small to shrink keeps its configured budget.
        from backend.shared.token_calibration import token_calibration

        measured_window = token_calibration.adjusted_context_window(context_window)
        if measured_window < context_window:
            measured_input = measured_window - output_reserve - buffer
            if measured_input > 0:
                return measured_input

        return available_input
    
    def get_prompt_assembly_overhead_estimate(self) -> int:
        """
        Estimate additional tokens added during prompt assembly.
        Includes: separators (\n---\n), headers (USER PROMPT:, SUBMISSION TO VALIDATE:, etc.)
        Updated estimate: ~1000 tokens for formatting (increased from 600 for accuracy)
        """
        return 1000  # Realistic: separators (100) + headers (150) + JSON schemas (500) + RAG headers (150) + buffer (100)
    
    def get_minimum_rag_allocation(self, context_window: int, output_tokens: int = None) -> int:
        """Minimum tokens reserved for RAG retrieval for a given context window."""
        available_input = self.get_available_input_tokens(context_window, output_tokens)
        return int(available_input * 0.15)
    
    def get_chunk_overlap(self, chunk_size: int) -> int:
        """Calculate overlap for a given chunk size."""
        return int(chunk_size * self.chunk_overlap_percentage)


class SystemConfig(BaseSettings):
    """System-wide configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Deployment mode
    generic_mode: bool = False
    syntheticlib_product_state: str = Field(
        default="coming_soon",
        validation_alias=AliasChoices(
            "MOTO_SYNTHETICLIB_PRODUCT_STATE",
            "SYNTHETICLIB_PRODUCT_STATE",
        ),
    )
    syntheticlib_developer_preview_authorized: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "MOTO_SYNTHETICLIB_DEVELOPER_PREVIEW_AUTHORIZED",
            "SYNTHETICLIB_DEVELOPER_PREVIEW_AUTHORIZED",
        ),
    )

    # Instance/runtime identity
    instance_id: str = Field(
        default="default",
        validation_alias=AliasChoices("MOTO_INSTANCE_ID", "INSTANCE_ID"),
    )
    backend_host: str = Field(
        default="127.0.0.1",
        validation_alias=AliasChoices("MOTO_BACKEND_HOST", "HOST"),
    )
    backend_port: int = Field(
        default=8000,
        validation_alias=AliasChoices("MOTO_BACKEND_PORT", "PORT"),
    )
    frontend_port: int = Field(
        default=5173,
        validation_alias=AliasChoices("MOTO_FRONTEND_PORT", "FRONTEND_PORT"),
    )
    secret_namespace: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("MOTO_SECRET_NAMESPACE", "SECRET_NAMESPACE"),
    )
    internal_proxy_secret: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("MOTO_INTERNAL_PROXY_SECRET", "INTERNAL_PROXY_SECRET"),
    )
    generic_max_request_bytes: int = Field(
        default=16 * 1024 * 1024,
        validation_alias=AliasChoices("MOTO_GENERIC_MAX_REQUEST_BYTES", "GENERIC_MAX_REQUEST_BYTES"),
    )
    pdf_max_html_bytes: int = Field(
        default=2 * 1024 * 1024,
        validation_alias=AliasChoices("MOTO_PDF_MAX_HTML_BYTES", "PDF_MAX_HTML_BYTES"),
    )
    pdf_max_outline_bytes: int = Field(
        default=1 * 1024 * 1024,
        validation_alias=AliasChoices("MOTO_PDF_MAX_OUTLINE_BYTES", "PDF_MAX_OUTLINE_BYTES"),
    )
    pdf_max_metadata_bytes: int = Field(
        default=64 * 1024,
        validation_alias=AliasChoices("MOTO_PDF_MAX_METADATA_BYTES", "PDF_MAX_METADATA_BYTES"),
    )
    api_log_store_full_payloads: bool = Field(
        default=False,
        validation_alias=AliasChoices("MOTO_API_LOG_STORE_FULL_PAYLOADS", "API_LOG_STORE_FULL_PAYLOADS"),
    )
    # Desktop-only opt-in: save complete model calls and Lean checks per run
    # under <data root>/chat_logs (persisted in runtime settings; never in generic mode).
    chat_log_capture_enabled: bool = False
    desktop_api_token: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("MOTO_DESKTOP_API_TOKEN", "DESKTOP_API_TOKEN"),
    )
    frontend_storage_prefix: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("MOTO_FRONTEND_STORAGE_PREFIX", "FRONTEND_STORAGE_PREFIX"),
    )
    
    # Aggregator submitter settings (configurable 1-10 submitters)
    default_num_submitters: int = 3  # Default number of submitters
    max_submitters: int = 10  # Hard cap on submitters
    min_submitters: int = 1  # Minimum submitters
    queue_overflow_threshold: int = 10
    per_submitter_queue_threshold: int = 4  # Pause an individual submitter when it already has more than this many submissions queued (fairness cap)
    # Calls at once per loaded LM Studio instance, and Auto Top-p Translate's batch size
    # for other providers. OpenRouter and cloud provider calls are not capped by it.
    max_model_concurrency_per_model: int = Field(
        default=3,
        validation_alias=AliasChoices(
            "MOTO_MAX_MODEL_CONCURRENCY_PER_MODEL",
            "MAX_MODEL_CONCURRENCY_PER_MODEL",
        ),
    )
    
    # Compiler settings (Phase 2). Set from explicit user/provider settings at runtime.
    compiler_validator_context_window: int = 0
    compiler_writer_context_window: int = 0
    compiler_high_param_context_window: int = 0  # Rigor & Proofs submitter
    compiler_critique_submitter_context_window: int = 0  # Deprecated alias mirrored from Rigor & Proofs
    
    # Compiler output token limits (user-configurable)
    compiler_validator_max_output_tokens: int = 0
    compiler_writer_max_output_tokens: int = 0
    compiler_high_param_max_output_tokens: int = 0  # Rigor & Proofs submitter
    compiler_critique_submitter_max_tokens: int = 0  # Deprecated alias mirrored from Rigor & Proofs
    
    # Compiler model selections (set at runtime by API)
    compiler_critique_submitter_model: str = ""  # Deprecated alias mirrored from Rigor & Proofs
    
    # Autonomous Research settings (Part 3)
    # Context windows (separate for each role, set from user settings)
    autonomous_submitter_context_window: int = 0
    autonomous_validator_context_window: int = 0
    autonomous_writer_context_window: int = 0
    autonomous_high_param_context_window: int = 0
    
    # Autonomous output token limits (user-configurable)
    autonomous_submitter_max_tokens: int = 0
    autonomous_validator_max_tokens: int = 0
    autonomous_writer_max_tokens: int = 0
    autonomous_high_param_max_tokens: int = 0
    
    # Autonomous workflow settings
    autonomous_completion_review_interval: int = 10  # Every 10 acceptances
    autonomous_paper_redundancy_interval: int = 3  # Every 3 completed papers
    autonomous_topic_cycle_max_reference_papers: int = 3  # Max pre-brainstorm + additional references per topic cycle
    autonomous_tier3_short_form_max_reference_papers: int = 6  # Max references for Tier 3 short-form selection
    
    # Wolfram Alpha integration (optional)
    wolfram_alpha_enabled: bool = False
    wolfram_alpha_api_key: Optional[str] = None

    # Optional proof-search and memory connectivity toggles. These are
    # user-facing runtime switches, not credential/snapshot deletion flags.
    syntheticlib4_enabled: bool = True
    agent_conversation_memory_enabled: bool = True

    # Lean 4 proof verification integration (optional)
    lean4_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("MOTO_LEAN4_ENABLED", "LEAN4_ENABLED"),
    )
    lean4_runtime_available: Optional[bool] = Field(
        default=None,
        validation_alias=AliasChoices(
            "MOTO_LEAN4_RUNTIME_AVAILABLE",
            "LEAN4_RUNTIME_AVAILABLE",
        ),
    )
    lean4_user_enabled: Optional[bool] = None
    lean4_unavailable_reason: str = Field(
        default="",
        validation_alias=AliasChoices(
            "MOTO_LEAN4_UNAVAILABLE_REASON",
            "LEAN4_UNAVAILABLE_REASON",
        ),
    )
    lean4_lsp_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("MOTO_LEAN4_LSP_ENABLED", "LEAN4_LSP_ENABLED"),
    )
    lean4_path: str = Field(
        default="",
        validation_alias=AliasChoices("MOTO_LEAN4_PATH", "LEAN4_PATH"),
    )
    lean4_workspace_dir: str = Field(
        default="",
        validation_alias=AliasChoices("MOTO_LEAN4_WORKSPACE_DIR", "LEAN4_WORKSPACE_DIR"),
    )
    lean4_proof_timeout: int = Field(
        default=2000,
        validation_alias=AliasChoices("MOTO_LEAN4_PROOF_TIMEOUT", "LEAN4_PROOF_TIMEOUT"),
    )
    lean4_lsp_idle_timeout: int = Field(
        default=600,
        validation_alias=AliasChoices("MOTO_LEAN4_LSP_IDLE_TIMEOUT", "LEAN4_LSP_IDLE_TIMEOUT"),
    )
    # Most subprocess Lean checks that may run at once. Each further check past
    # the first starts only while enough memory is free for another Mathlib load.
    lean4_max_parallel_checks: int = Field(
        default=3,
        validation_alias=AliasChoices(
            "MOTO_LEAN4_MAX_PARALLEL_CHECKS", "LEAN4_MAX_PARALLEL_CHECKS"
        ),
    )
    leanoj_auto_resume_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("MOTO_LEANOJ_AUTO_RESUME_ENABLED", "LEANOJ_AUTO_RESUME_ENABLED"),
    )
    # Desktop only: start a stopped Autonomous run again after a recoverable stop
    # or a backend restart (see backend/api/autonomous_auto_resume.py).
    autonomous_auto_resume_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "MOTO_AUTONOMOUS_AUTO_RESUME_ENABLED", "AUTONOMOUS_AUTO_RESUME_ENABLED"
        ),
    )
    # Maximum number of theorem candidates whose Lean 4 formalization attempts
    # may run concurrently within a single proof-verification stage. Defaults to
    # six; zero remains the explicit unlimited override.
    # Novelty assessment and proof-database persistence remain serialized after
    # each candidate's Lean pipeline completes.
    proof_max_parallel_candidates: int = Field(
        default=6,
        validation_alias=AliasChoices(
            "MOTO_PROOF_MAX_PARALLEL_CANDIDATES",
            "PROOF_MAX_PARALLEL_CANDIDATES",
        ),
    )

    # Which kinds of proof the shared proof stage may propose. Single-shot
    # proofs get the individual Lean attempt budget; master proofs are solved
    # as a scaffold of `sorry` obligations. At least one stays enabled.
    proof_single_shot_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("MOTO_PROOF_SINGLE_SHOT_ENABLED", "PROOF_SINGLE_SHOT_ENABLED"),
    )
    proof_master_proofs_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("MOTO_PROOF_MASTER_PROOFS_ENABLED", "PROOF_MASTER_PROOFS_ENABLED"),
    )

    # Optional SMT / Z3 integration foundation (Build 4)
    smt_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("MOTO_SMT_ENABLED", "SMT_ENABLED"),
    )
    z3_path: str = Field(
        default="",
        validation_alias=AliasChoices("MOTO_Z3_PATH", "Z3_PATH"),
    )
    smt_timeout: int = Field(
        default=300,
        validation_alias=AliasChoices("MOTO_SMT_TIMEOUT", "SMT_TIMEOUT"),
    )
    
    # File paths
    data_dir: str = Field(
        default="backend/data",
        validation_alias=AliasChoices("MOTO_DATA_ROOT", "DATA_DIR"),
    )
    logs_dir: Optional[str] = Field(
        default="backend/logs",
        validation_alias=AliasChoices("MOTO_LOG_ROOT", "LOGS_DIR"),
    )
    user_uploads_dir: Optional[str] = None
    chroma_db_dir: Optional[str] = None
    
    shared_training_file: Optional[str] = None
    compiler_outline_file: Optional[str] = None
    compiler_paper_file: Optional[str] = None
    compiler_rejections_file: Optional[str] = None
    compiler_acceptances_file: Optional[str] = None
    compiler_declines_file: Optional[str] = None
    
    # ========================================================================
    # AUTONOMOUS RESEARCH FILE PATHS (Part 3) - DUAL-PATH ARCHITECTURE
    # ========================================================================
    #
    # The autonomous research system uses TWO storage modes:
    #
    # 1. LEGACY PATHS (for backward compatibility):
    #    - auto_brainstorms_dir, auto_papers_dir, etc.
    #    - Used when existing legacy data is detected
    #    - Preserved for users with existing research
    #
    # 2. SESSION-BASED PATHS (preferred for new sessions):
    #    - auto_sessions_base_dir/{session_id}/brainstorms/
    #    - auto_sessions_base_dir/{session_id}/papers/
    #    - auto_sessions_base_dir/{session_id}/final_answer/
    #    - Created for new research sessions
    #
    # IMPORTANT: Do NOT add helper methods here for path resolution!
    # Path resolution is handled by memory modules (paper_library, brainstorm_memory,
    # etc.) which are session-aware. Using hardcoded paths from config can cause
    # critiques and other data to be stored in wrong locations.
    #
    # ========================================================================
    
    # Legacy paths (backward compatibility - do not use for new features)
    auto_brainstorms_dir: Optional[str] = None
    auto_papers_dir: Optional[str] = None
    auto_papers_archive_dir: Optional[str] = None
    auto_research_metadata_file: Optional[str] = None
    auto_research_stats_file: Optional[str] = None
    auto_workflow_state_file: Optional[str] = None
    auto_research_topic_rejections_file: Optional[str] = None
    
    # Session-based organization (preferred for new features)
    auto_sessions_base_dir: Optional[str] = None
    runtime_root_generation: int = 0

    _DERIVED_DATA_PATHS = {
        "user_uploads_dir": ("user_uploads",),
        "chroma_db_dir": ("chroma_db",),
        "shared_training_file": ("rag_shared_training.txt",),
        "compiler_outline_file": ("compiler_outline.txt",),
        "compiler_paper_file": ("compiler_paper.txt",),
        "compiler_rejections_file": ("compiler_last_10_rejections.txt",),
        "compiler_acceptances_file": ("compiler_last_10_acceptances.txt",),
        "compiler_declines_file": ("compiler_last_10_declines.txt",),
        "auto_brainstorms_dir": ("auto_brainstorms",),
        "auto_papers_dir": ("auto_papers",),
        "auto_papers_archive_dir": ("auto_papers", "archive"),
        "auto_research_metadata_file": ("auto_research_metadata.json",),
        "auto_research_stats_file": ("auto_research_stats.json",),
        "auto_workflow_state_file": ("auto_workflow_state.json",),
        "auto_research_topic_rejections_file": ("auto_research_topic_rejections.txt",),
        "auto_sessions_base_dir": ("auto_sessions",),
    }

    @staticmethod
    def _normalized_root(value: str | Path, label: str) -> Path:
        raw = str(value or "").strip()
        if not raw:
            raise ValueError(f"{label} must be a non-empty path.")
        return Path(raw).expanduser().resolve(strict=False)

    def runtime_root_identity(self) -> tuple[str, str, int]:
        """Return the stable identity used by late-bound mutable stores."""
        return (
            str(self._normalized_root(self.data_dir, "data root")),
            str(self._normalized_root(self.logs_dir or "", "logs root")),
            self.runtime_root_generation,
        )

    def assert_path_in_data_root(self, path: str | Path, label: str = "mutable path") -> Path:
        """Validate that a mutable path belongs to the currently bound data root."""
        root = self._normalized_root(self.data_dir, "data root")
        candidate = Path(path).expanduser().resolve(strict=False)
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise RuntimeError(
                f"Stale {label} is outside the active data root: {candidate} (active root: {root})."
            ) from exc
        return candidate

    def bind_runtime_roots(
        self,
        data_root: str | Path,
        logs_root: str | Path | None = None,
    ) -> tuple[str, str, int]:
        """Atomically bind and validate the complete mutable runtime path graph."""
        data_path = self._normalized_root(data_root, "data root")
        logs_path = (
            self._normalized_root(logs_root, "logs root")
            if logs_root is not None
            else (
                Path("backend/logs").resolve(strict=False)
                if data_path == Path("backend/data").resolve(strict=False)
                else data_path / "_logs"
            )
        )

        derived = {
            field_name: str(data_path.joinpath(*parts))
            for field_name, parts in self._DERIVED_DATA_PATHS.items()
        }
        # The Lean workspace is a derived Mathlib cache. On Windows it moves to a
        # per-data-root folder under %LOCALAPPDATA% when the in-root path is too
        # long for Lean's tools; that is the only path allowed outside the root.
        lean_workspace = str(lean_workspace_dir_for(data_path))
        relocated_lean_workspace = lean_workspace != str(data_path / "lean4_workspace")

        # Validate the complete graph before mutating any field.
        for field_name, candidate in {**derived, "lean4_workspace_dir": lean_workspace}.items():
            if field_name == "lean4_workspace_dir" and relocated_lean_workspace:
                continue
            candidate_path = Path(candidate).resolve(strict=False)
            try:
                candidate_path.relative_to(data_path)
            except ValueError as exc:
                raise ValueError(f"Derived runtime path escaped data root: {field_name}") from exc

        self.data_dir = str(data_path)
        self.logs_dir = str(logs_path)
        for field_name, value in derived.items():
            setattr(self, field_name, value)
        self.lean4_workspace_dir = lean_workspace
        self.runtime_root_generation += 1
        return self.runtime_root_identity()

    @model_validator(mode="after")
    def _derive_instance_paths(self) -> "SystemConfig":
        """Derive all mutable runtime paths from the instance data root."""
        default_data_dir = Path("backend/data")
        current_data_dir = Path(self.data_dir)
        current_logs_dir = Path(self.logs_dir) if self.logs_dir else None

        if current_logs_dir is None:
            self.logs_dir = "backend/logs" if current_data_dir == default_data_dir else str(current_data_dir / "_logs")
        elif current_logs_dir == Path("backend/logs") and current_data_dir != default_data_dir:
            self.logs_dir = str(current_data_dir / "_logs")

        def _join_data_path(*parts: str) -> str:
            return str(current_data_dir.joinpath(*parts))

        if not self.user_uploads_dir:
            self.user_uploads_dir = _join_data_path("user_uploads")
        if not self.chroma_db_dir:
            self.chroma_db_dir = _join_data_path("chroma_db")

        if not self.shared_training_file:
            self.shared_training_file = _join_data_path("rag_shared_training.txt")
        if not self.compiler_outline_file:
            self.compiler_outline_file = _join_data_path("compiler_outline.txt")
        if not self.compiler_paper_file:
            self.compiler_paper_file = _join_data_path("compiler_paper.txt")
        if not self.compiler_rejections_file:
            self.compiler_rejections_file = _join_data_path("compiler_last_10_rejections.txt")
        if not self.compiler_acceptances_file:
            self.compiler_acceptances_file = _join_data_path("compiler_last_10_acceptances.txt")
        if not self.compiler_declines_file:
            self.compiler_declines_file = _join_data_path("compiler_last_10_declines.txt")

        if not self.auto_brainstorms_dir:
            self.auto_brainstorms_dir = _join_data_path("auto_brainstorms")
        if not self.auto_papers_dir:
            self.auto_papers_dir = _join_data_path("auto_papers")
        if not self.auto_papers_archive_dir:
            self.auto_papers_archive_dir = _join_data_path("auto_papers", "archive")
        if not self.auto_research_metadata_file:
            self.auto_research_metadata_file = _join_data_path("auto_research_metadata.json")
        if not self.auto_research_stats_file:
            self.auto_research_stats_file = _join_data_path("auto_research_stats.json")
        if not self.auto_workflow_state_file:
            self.auto_workflow_state_file = _join_data_path("auto_workflow_state.json")
        if not self.auto_research_topic_rejections_file:
            self.auto_research_topic_rejections_file = _join_data_path("auto_research_topic_rejections.txt")
        if not self.auto_sessions_base_dir:
            self.auto_sessions_base_dir = _join_data_path("auto_sessions")
        if not self.lean4_workspace_dir:
            self.lean4_workspace_dir = str(lean_workspace_dir_for(current_data_dir))

        if self.secret_namespace is not None:
            self.secret_namespace = self.secret_namespace.strip() or None

        if self.internal_proxy_secret is not None:
            self.internal_proxy_secret = self.internal_proxy_secret.strip() or None

        if self.desktop_api_token is not None:
            self.desktop_api_token = self.desktop_api_token.strip() or None

        if self.frontend_storage_prefix is not None:
            self.frontend_storage_prefix = self.frontend_storage_prefix.strip() or None

        return self


# Global configuration instances
rag_config = RAGConfig()
system_config = SystemConfig()


def bind_runtime_roots(
    data_root: str | Path,
    logs_root: str | Path | None = None,
) -> tuple[str, str, int]:
    """Supported process-wide API for atomically rebinding mutable runtime roots."""
    return system_config.bind_runtime_roots(data_root, logs_root)

