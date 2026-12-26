"""
Final Answer Memory - State management for Tier 3 final answer generation.
Handles volume organization, chapter tracking, and Tier 3-specific rejection logs.

IMPORTANT: Tier 3 operates ONLY on Tier 2 papers, NOT on Tier 1 brainstorm databases.
This ensures the final answer is synthesized from validated, complete research papers.
"""
import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional
from datetime import datetime
import aiofiles

from backend.shared.atomic_json import atomic_write_text
from backend.shared.config import system_config
from backend.shared.log_redaction import redact_log_text
from backend.shared.path_safety import (
    resolve_path_within_root,
    validate_single_path_component,
)
from backend.shared.paper_proofs import analyze_paper_content, paper_metric_fields
from backend.shared.models import (
    FinalAnswerState,
    CertaintyAssessment,
    AnswerFormatSelection,
    VolumeOrganization,
    VolumeChapter,
    ModelUsageTracker,
    ModelUsageEntry
)

logger = logging.getLogger(__name__)


class FinalAnswerMemory:
    """
    Manages Tier 3 final answer state and persistence.
    
    Key responsibilities:
    - Store and manage FinalAnswerState
    - Track volume organization (long form)
    - Maintain Tier 3-specific rejection logs (independent from Tiers 1/2)
    - Handle crash recovery via state persistence
    
    Supports both:
    - Legacy mode: Uses system_config.data_dir / "auto_final_answer"
    - Session mode: Uses session_manager.get_final_answer_dir()
    """
    
    def __init__(self):
        self._lock = asyncio.Lock()
        self._base_dir = Path(system_config.data_dir) / "auto_final_answer"
        self._state_path = self._base_dir / "final_answer_state.json"
        self._volume_path = self._base_dir / "volume_organization.json"
        self._rejections_path = self._base_dir / "tier3_rejections.txt"
        self._final_volume_path = self._base_dir / "final_volume.txt"
        
        # In-memory state
        self._state: Optional[FinalAnswerState] = None
        self._session_manager = None

    @classmethod
    def build_scoped_memory(cls, base_dir: Path) -> "FinalAnswerMemory":
        """Create a temporary instance rooted at one validated final-answer directory."""
        memory = cls()
        memory._base_dir = base_dir
        memory._state_path = base_dir / "final_answer_state.json"
        memory._volume_path = base_dir / "volume_organization.json"
        memory._rejections_path = base_dir / "tier3_rejections.txt"
        memory._final_volume_path = base_dir / "final_volume.txt"
        return memory

    @staticmethod
    def resolve_answer_base_dir(answer_id: str) -> Optional[Path]:
        """Resolve a legacy or session-based final-answer directory safely."""
        if answer_id == "legacy":
            base_dir = Path(system_config.data_dir) / "auto_final_answer"
        else:
            try:
                session_dir = resolve_path_within_root(
                    Path(system_config.auto_sessions_base_dir),
                    validate_single_path_component(answer_id, "final answer ID"),
                )
            except ValueError:
                return None

            base_dir = session_dir / "final_answer"

        return base_dir if base_dir.exists() else None

    @staticmethod
    def _normalize_user_prompt(prompt: Any) -> str:
        """Normalize prompt values loaded from mixed legacy/session metadata."""
        return prompt.strip() if isinstance(prompt, str) else ""

    @classmethod
    def _derive_prompt_from_session_id(cls, session_id: str) -> str:
        """Recover a readable prompt from the session folder slug when metadata is blank."""
        if session_id == "legacy":
            return "Legacy research session"

        prompt_slug = re.sub(r"_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}$", "", session_id or "")
        prompt = prompt_slug.replace("_", " ").strip()
        if not prompt:
            return "Unknown research question"

        return prompt[0].upper() + prompt[1:]

    @classmethod
    def _select_user_prompt(cls, session_id: str, *candidates: Any) -> str:
        """Choose the best available prompt, falling back to a readable session slug."""
        for candidate in candidates:
            prompt = cls._normalize_user_prompt(candidate)
            if prompt and prompt != "Unknown research question":
                return prompt

        return cls._derive_prompt_from_session_id(session_id)

    @classmethod
    async def _read_session_metadata_prompt(cls, session_id: str, base_dir: Optional[Path] = None) -> str:
        """Read the prompt from sibling session metadata for legacy and session-scoped answers."""
        if session_id == "legacy":
            metadata_path = Path(system_config.auto_research_metadata_file)
        elif base_dir is not None:
            metadata_path = base_dir.parent / "session_metadata.json"
        else:
            try:
                session_dir = resolve_path_within_root(
                    Path(system_config.auto_sessions_base_dir),
                    validate_single_path_component(session_id, "final answer ID"),
                )
            except ValueError:
                return cls._derive_prompt_from_session_id(session_id)

            metadata_path = session_dir / "session_metadata.json"

        if not metadata_path.exists():
            return cls._derive_prompt_from_session_id(session_id)

        try:
            async with aiofiles.open(metadata_path, 'r', encoding='utf-8') as f:
                metadata = json.loads(await f.read())
        except Exception as e:
            logger.warning(
                "Failed to read final answer prompt metadata for %s: %s",
                redact_log_text(session_id, 160),
                redact_log_text(e, 240),
            )
            return cls._derive_prompt_from_session_id(session_id)

        return cls._select_user_prompt(
            session_id,
            metadata.get("user_prompt"),
            metadata.get("user_research_prompt"),
        )

    @classmethod
    def _extract_user_prompt_from_state(
        cls,
        session_id: str,
        state_data: Dict[str, Any],
        session_metadata_prompt: str,
    ) -> str:
        """Resolve the display prompt from Tier 3 state with metadata and slug fallbacks."""
        model_usage = state_data.get("model_usage", {}) or {}
        cert_assess = state_data.get("certainty_assessment", {}) or {}

        return cls._select_user_prompt(
            session_id,
            model_usage.get("user_prompt"),
            cert_assess.get("user_prompt"),
            session_metadata_prompt,
        )
    
    def set_session_manager(self, session_manager) -> None:
        """Set session manager for session-based path resolution."""
        self._session_manager = session_manager
        if session_manager and session_manager.is_session_active:
            self._base_dir = session_manager.get_final_answer_dir()
            self._state_path = self._base_dir / "final_answer_state.json"
            self._volume_path = self._base_dir / "volume_organization.json"
            self._rejections_path = self._base_dir / "tier3_rejections.txt"
            self._final_volume_path = self._base_dir / "final_volume.txt"
            logger.info(f"Final answer memory using session path: {self._base_dir}")
        else:
            self._base_dir = Path(system_config.data_dir) / "auto_final_answer"
            self._state_path = self._base_dir / "final_answer_state.json"
            self._volume_path = self._base_dir / "volume_organization.json"
            self._rejections_path = self._base_dir / "tier3_rejections.txt"
            self._final_volume_path = self._base_dir / "final_volume.txt"
            logger.info(f"Final answer memory using legacy path: {self._base_dir}")

        self._state = None
    
    async def initialize(self) -> None:
        """Initialize the final answer memory directories and load state."""
        # If session manager is active, use its path
        if self._session_manager and self._session_manager.is_session_active:
            self._base_dir = self._session_manager.get_final_answer_dir()
            self._state_path = self._base_dir / "final_answer_state.json"
            self._volume_path = self._base_dir / "volume_organization.json"
            self._rejections_path = self._base_dir / "tier3_rejections.txt"
            self._final_volume_path = self._base_dir / "final_volume.txt"
        
        self._base_dir.mkdir(parents=True, exist_ok=True)
        
        # Load existing state if available
        if self._state_path.exists():
            await self._load_state()
        else:
            self._state = FinalAnswerState()
        
        logger.info(f"Final answer memory initialized at {self._base_dir}")
    
    # ========================================================================
    # STATE MANAGEMENT
    # ========================================================================
    
    async def _load_state(self) -> None:
        """Load state from file."""
        try:
            async with aiofiles.open(self._state_path, 'r', encoding='utf-8') as f:
                content = await f.read()
                data = json.loads(content)
                
                # Handle nested objects
                if data.get("certainty_assessment"):
                    data["certainty_assessment"] = CertaintyAssessment(**data["certainty_assessment"])
                if data.get("volume_organization"):
                    vol_data = data["volume_organization"]
                    if vol_data.get("chapters"):
                        vol_data["chapters"] = [VolumeChapter(**ch) for ch in vol_data["chapters"]]
                    data["volume_organization"] = VolumeOrganization(**vol_data)
                
                # Handle model_usage (with nested ModelUsageEntry objects)
                if data.get("model_usage"):
                    usage_data = data["model_usage"]
                    if usage_data.get("models"):
                        # Convert each model entry dict to ModelUsageEntry
                        for model_id, entry_data in usage_data["models"].items():
                            usage_data["models"][model_id] = ModelUsageEntry(**entry_data)
                    data["model_usage"] = ModelUsageTracker(**usage_data)
                
                self._state = FinalAnswerState(**data)
                logger.info(f"Loaded Tier 3 state: status={self._state.status}")
        except Exception as e:
            logger.error(f"Failed to load final answer state: {e}")
            await self._preserve_unreadable_state_file()
            self._state = FinalAnswerState()

    async def _preserve_unreadable_state_file(self) -> None:
        """Move an unreadable state file aside before defaults replace it.

        The next save would otherwise overwrite it; a `.corrupt-<timestamp>`
        sibling keeps the prior Tier 3 progress recoverable.
        """
        path = self._state_path
        backup_path = path.with_name(
            f"{path.name}.corrupt-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        )
        try:
            await asyncio.to_thread(path.replace, backup_path)
        except OSError as exc:
            logger.error("Could not preserve unreadable final answer state file: %s", exc)
            return
        logger.error("Unreadable final answer state file preserved as %s", backup_path.name)
    
    async def _save_state(self) -> None:
        """Save state to file."""
        try:
            data = self._state.model_dump()
            
            # Handle datetime serialization
            def serialize_datetimes(obj):
                if isinstance(obj, datetime):
                    return obj.isoformat()
                elif isinstance(obj, dict):
                    return {k: serialize_datetimes(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [serialize_datetimes(item) for item in obj]
                return obj
            
            data = serialize_datetimes(data)
            
            await asyncio.to_thread(atomic_write_text, self._state_path, json.dumps(data, indent=2))
        except Exception as e:
            logger.error(f"Failed to save final answer state: {e}")
    
    def get_state(self) -> FinalAnswerState:
        """Get current state."""
        if self._state is None:
            self._state = FinalAnswerState()
        return self._state
    
    async def update_state(self, **kwargs) -> None:
        """Update state with given values."""
        async with self._lock:
            if self._state is None:
                self._state = FinalAnswerState()
            
            for key, value in kwargs.items():
                if hasattr(self._state, key):
                    setattr(self._state, key, value)
            
            self._state.timestamp = datetime.now()
            await self._save_state()
    
    async def set_active(self, is_active: bool) -> None:
        """Set whether Tier 3 is active."""
        await self.update_state(is_active=is_active)
        if is_active:
            logger.info("Tier 3 Final Answer activated")
        else:
            logger.info("Tier 3 Final Answer deactivated")
    
    async def set_status(self, status: str) -> None:
        """Update the Tier 3 status."""
        await self.update_state(status=status)
        logger.info(f"Tier 3 status: {status}")
    
    # ========================================================================
    # CERTAINTY ASSESSMENT
    # ========================================================================
    
    async def save_certainty_assessment(self, assessment: CertaintyAssessment) -> None:
        """Save certainty assessment from Phase 1."""
        async with self._lock:
            self._state.certainty_assessment = assessment
            self._state.timestamp = datetime.now()
            await self._save_state()
            logger.info(f"Certainty assessment saved: {assessment.certainty_level}")
    
    def get_certainty_assessment(self) -> Optional[CertaintyAssessment]:
        """Get the certainty assessment."""
        if self._state:
            return self._state.certainty_assessment
        return None
    
    # ========================================================================
    # ANSWER FORMAT
    # ========================================================================
    
    async def set_answer_format(self, format_selection: AnswerFormatSelection) -> None:
        """Set the selected answer format from Phase 2."""
        async with self._lock:
            self._state.answer_format = format_selection.answer_format
            self._state.timestamp = datetime.now()
            await self._save_state()
            logger.info(f"Answer format selected: {format_selection.answer_format}")
    
    def get_answer_format(self) -> Optional[str]:
        """Get the answer format."""
        if self._state:
            return self._state.answer_format
        return None
    
    # ========================================================================
    # SHORT FORM TRACKING
    # ========================================================================
    
    async def set_short_form_paper_id(self, paper_id: str) -> None:
        """Set the paper ID for short form answer."""
        await self.update_state(short_form_paper_id=paper_id)
        logger.info(f"Short form paper ID: {paper_id}")
    
    async def set_short_form_references(self, paper_ids: List[str]) -> None:
        """Set reference papers for short form answer."""
        await self.update_state(short_form_reference_papers=paper_ids)
        logger.info(f"Short form reference papers: {paper_ids}")
    
    # ========================================================================
    # VOLUME ORGANIZATION (LONG FORM)
    # ========================================================================
    
    async def save_volume_organization(self, volume: VolumeOrganization) -> None:
        """Save volume organization."""
        async with self._lock:
            self._state.volume_organization = volume
            self._state.timestamp = datetime.now()
            await self._save_state()
            
            # Also save to dedicated volume file
            try:
                vol_data = volume.model_dump()
                for key, value in vol_data.items():
                    if isinstance(value, datetime):
                        vol_data[key] = value.isoformat()
                for ch in vol_data.get("chapters", []):
                    for k, v in ch.items():
                        if isinstance(v, datetime):
                            ch[k] = v.isoformat()
                
                await asyncio.to_thread(atomic_write_text, self._volume_path, json.dumps(vol_data, indent=2))
            except Exception as e:
                logger.error(f"Failed to save volume organization file: {e}")
            
            logger.info(f"Volume organization saved: {volume.volume_title} ({len(volume.chapters)} chapters)")
    
    def get_volume_organization(self) -> Optional[VolumeOrganization]:
        """Get the volume organization."""
        if self._state:
            return self._state.volume_organization
        return None
    
    async def update_chapter_status(self, chapter_order: int, status: str, paper_id: str = None) -> None:
        """Update status of a specific chapter."""
        async with self._lock:
            if self._state and self._state.volume_organization:
                for chapter in self._state.volume_organization.chapters:
                    if chapter.order == chapter_order:
                        chapter.status = status
                        if paper_id:
                            chapter.paper_id = paper_id
                        break
                
                # Track completed chapters
                if status == "complete" and chapter_order not in self._state.completed_chapters:
                    self._state.completed_chapters.append(chapter_order)
                
                await self._save_state()
                logger.info(f"Chapter {chapter_order} status updated: {status}")
    
    async def set_current_writing_chapter(self, chapter_order: Optional[int]) -> None:
        """Set the chapter currently being written."""
        await self.update_state(current_writing_chapter=chapter_order)
        if chapter_order:
            logger.info(f"Now writing chapter {chapter_order}")
    
    def get_next_chapter_to_write(self) -> Optional[VolumeChapter]:
        """
        Get the next chapter that needs to be written.
        Writing order:
        1. Gap papers (body chapters) in order
        2. Conclusion paper
        3. Introduction paper
        """
        if not self._state or not self._state.volume_organization:
            return None
        
        chapters = self._state.volume_organization.chapters
        
        # First, write any pending gap papers in order
        gap_papers = sorted(
            [ch for ch in chapters if ch.chapter_type == "gap_paper" and ch.status == "pending"],
            key=lambda x: x.order
        )
        if gap_papers:
            return gap_papers[0]
        
        # Then conclusion
        conclusion = next(
            (ch for ch in chapters if ch.chapter_type == "conclusion" and ch.status == "pending"),
            None
        )
        if conclusion:
            return conclusion
        
        # Finally introduction
        introduction = next(
            (ch for ch in chapters if ch.chapter_type == "introduction" and ch.status == "pending"),
            None
        )
        if introduction:
            return introduction
        
        return None
    
    def is_volume_complete(self) -> bool:
        """Check if all chapters are complete."""
        if not self._state or not self._state.volume_organization:
            return False
        
        return all(
            ch.status == "complete" 
            for ch in self._state.volume_organization.chapters
        )
    
    # ========================================================================
    # REJECTION LOG (TIER 3 SPECIFIC - INDEPENDENT FROM TIERS 1/2)
    # ========================================================================
    
    async def add_rejection(
        self,
        phase: str,
        rejection_summary: str,
        submission_preview: str
    ) -> None:
        """
        Add a rejection to the Tier 3 rejection log.
        
        Args:
            phase: The phase that was rejected (assessment, format, volume, writing)
            rejection_summary: Validator's summary (max 750 chars)
            submission_preview: Preview of rejected submission (max 500 chars)
        """
        async with self._lock:
            # Update rejection counter
            if phase == "assessment":
                self._state.tier3_assessment_rejections += 1
            elif phase == "format":
                self._state.tier3_format_rejections += 1
            elif phase == "volume":
                self._state.tier3_volume_rejections += 1
            elif phase == "writing":
                self._state.tier3_writing_rejections += 1
            
            await self._save_state()
            
            # Append to rejection log file
            try:
                entry = {
                    "timestamp": datetime.now().isoformat(),
                    "phase": phase,
                    "summary": rejection_summary[:750],
                    "submission_preview": submission_preview[:500]
                }
                
                # Load existing rejections
                rejections = []
                if self._rejections_path.exists():
                    async with aiofiles.open(self._rejections_path, 'r', encoding='utf-8') as f:
                        content = await f.read()
                        if content.strip():
                            try:
                                rejections = json.loads(content)
                            except json.JSONDecodeError:
                                rejections = []
                
                # Add new and keep last 10
                rejections.append(entry)
                rejections = rejections[-10:]
                
                await asyncio.to_thread(atomic_write_text, self._rejections_path, json.dumps(rejections, indent=2))
                
                logger.info(f"Tier 3 rejection logged: phase={phase}")
            except Exception as e:
                logger.error(f"Failed to write Tier 3 rejection log: {e}")
    
    async def get_rejections(self, phase: str = None) -> List[Dict[str, Any]]:
        """
        Get Tier 3 rejections, optionally filtered by phase.
        
        Args:
            phase: Optional filter for specific phase
        
        Returns:
            List of rejection entries
        """
        if not self._rejections_path.exists():
            return []
        
        try:
            async with aiofiles.open(self._rejections_path, 'r', encoding='utf-8') as f:
                content = await f.read()
                if not content.strip():
                    return []
                
                rejections = json.loads(content)
                
                if phase:
                    rejections = [r for r in rejections if r.get("phase") == phase]
                
                return rejections
        except Exception as e:
            logger.error(f"Failed to read Tier 3 rejection log: {e}")
            return []
    
    def format_rejection_context(self, phase: str) -> str:
        """
        Format rejections for a specific phase as context for the next attempt.
        Follows the same enhanced format as other tiers.
        """
        # This is a synchronous wrapper - call get_rejections from async context
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # Can't use sync wrapper in async context
                return ""
        except RuntimeError:
            return ""
        return ""
    
    async def get_rejection_context_async(self, phase: str) -> str:
        """Format rejections for prompt context."""
        rejections = await self.get_rejections(phase)
        return self.render_rejection_context(phase, rejections[-5:])

    @staticmethod
    def render_rejection_context(
        phase: str,
        rejections: Iterable[Mapping[str, Any]],
    ) -> str:
        """Render a caller-selected whole-entry Tier 3 rejection projection."""
        recent = tuple(rejections)
        if not recent:
            return ""

        lines = [f"PREVIOUS TIER 3 {phase.upper()} REJECTIONS (learn from these):\n"]
        for i, r in enumerate(recent, 1):
            lines.append(f"\n--- Rejection {i} ---")
            lines.append(f"🚫 REJECTED BECAUSE: {r.get('summary', 'Unknown')}")
            lines.append(f"Submission preview: {r.get('submission_preview', '')[:300]}...")
        
        return "\n".join(lines)
    
    # ========================================================================
    # MODEL USAGE TRACKING (FOR AUTHOR ATTRIBUTION AND CREDITS)
    # ========================================================================
    
    async def initialize_model_tracking(self, user_prompt: str) -> None:
        """
        Initialize model usage tracking for a new Tier 3 session.
        Called when Tier 3 starts.
        
        Args:
            user_prompt: The user's original research prompt for attribution
        """
        async with self._lock:
            if self._state is None:
                self._state = FinalAnswerState()
            
            self._state.model_usage = ModelUsageTracker(
                models={},
                user_prompt=user_prompt,
                generation_date=datetime.now(),
                total_api_calls=0
            )
            await self._save_state()
            logger.info("Model usage tracking initialized for Tier 3")
    
    async def ensure_model_tracking(self, user_prompt: str) -> None:
        """Resume Tier 3 with its saved model usage, starting a count only when none exists."""
        async with self._lock:
            has_tracking = self._state is not None and self._state.model_usage is not None
        if not has_tracking:
            await self.initialize_model_tracking(user_prompt)

    async def track_model_call(self, model_id: str) -> None:
        """
        Track an API call for a model.
        Same model used in multiple instances counts as ONE author,
        but all API calls are still tallied.
        
        Args:
            model_id: The model identifier (e.g., "deepseek-r1:70b")
        """
        async with self._lock:
            if self._state is None or self._state.model_usage is None:
                # Model tracking not initialized - likely a mid-generation volume
                # Gracefully skip tracking
                logger.debug(f"Model tracking not initialized, skipping call tracking for {model_id}")
                return
            
            # Track the call using the tracker's built-in method
            self._state.model_usage.track_call(model_id)
            await self._save_state()
            logger.debug(f"Tracked API call for model {model_id} (total: {self._state.model_usage.total_api_calls})")
    
    def get_author_attribution_text(self) -> str:
        """
        Generate the author attribution section text for the beginning of the volume.
        
        Format:
        ================================================================================
        AUTONOMOUS AI SOLUTION

        Disclaimer: This content is for informational purposes only...

        User's Research Prompt: [prompt text here]

        AI Model Authors: model_name_1, model_name_2, model_name_3

        Generated: 2025-12-31
        ================================================================================
        
        Returns:
            Formatted author attribution text, or empty string if tracking not available
        """
        if self._state is None or self._state.model_usage is None:
            return ""
        
        tracker = self._state.model_usage
        
        # Get unique authors (model IDs without call counts)
        authors = tracker.get_unique_authors()
        if not authors:
            return ""
        
        # Format the author list
        author_list = ", ".join(authors)
        
        # Format the date
        gen_date = tracker.generation_date.strftime("%Y-%m-%d")
        
        # Truncate prompt for attribution header to prevent embedding entire uploaded papers.
        # The full prompt is preserved in session_metadata.json for reference.
        MAX_PROMPT_LENGTH = 500
        display_prompt = tracker.user_prompt
        if len(display_prompt) > MAX_PROMPT_LENGTH:
            display_prompt = display_prompt[:MAX_PROMPT_LENGTH].rstrip() + "... [truncated]"
        
        # Build the attribution section
        lines = [
            "=" * 80,
            "AUTONOMOUS AI SOLUTION",
            "",
            "Disclaimer: This content is provided for informational purposes only. This paper was autonomously generated with the novelty-seeking MOTO harness without peer review or user oversight beyond the original prompt. It may contain incorrect, incomplete, misleading, or fabricated claims presented with high confidence. Use of this content is at your own risk. You are solely responsible for reviewing and independently verifying any output before relying on it, and the developers, operators, and contributors are not responsible for errors, omissions, decisions made from this content, or any resulting loss, damage, cost, or liability.",
            "",
            f"User's Research Prompt: {display_prompt}",
            "",
            f"AI Model Authors: {author_list}",
            "",
            f"Generated: {gen_date}",
            "=" * 80,
            ""
        ]
        
        return "\n".join(lines)
    
    def get_model_credits_text(self) -> str:
        """
        Generate the model credits section text for the end of the volume.
        
        Format:
        ================================================================================
        MODEL CREDITS

        This autonomous solution attempt was generated with the Intrafere LLC AI Harness, 
        MOTO, and the following model(s):

        - deepseek-r1:70b (127 API calls)
        - qwen-2.5:32b (43 API calls)
        - llama-3.1:70b (18 API calls)

        Total API Calls: 188
        ================================================================================
        
        Returns:
            Formatted model credits text, or empty string if tracking not available
        """
        if self._state is None or self._state.model_usage is None:
            return ""
        
        tracker = self._state.model_usage
        
        # Get models sorted by usage (descending)
        models_by_usage = tracker.get_models_by_usage()
        if not models_by_usage:
            return ""
        
        # Build the credits section
        lines = [
            "",
            "=" * 80,
            "MODEL CREDITS",
            "",
            "This autonomous solution attempt was generated with the Intrafere LLC AI Harness,",
            "MOTO, and the following model(s):",
            ""
        ]
        
        # Add each model with its call count
        for entry in models_by_usage:
            lines.append(f"- {entry.model_id} ({entry.api_call_count} API calls)")
        
        lines.extend([
            "",
            f"Total API Calls: {tracker.total_api_calls}",
            "=" * 80
        ])
        
        return "\n".join(lines)
    
    # ========================================================================
    # CHAPTER PAPER FILES
    # ========================================================================
    
    def _get_chapter_paper_path(self, chapter_order: int) -> Path:
        """Get path for chapter paper file."""
        return self._base_dir / f"chapter_{chapter_order:02d}_paper.txt"
    
    def _get_chapter_outline_path(self, chapter_order: int) -> Path:
        """Get path for chapter outline file."""
        return self._base_dir / f"chapter_{chapter_order:02d}_outline.txt"
    
    def _get_source_papers_dir(self) -> Path:
        """Get path to source papers archive directory."""
        return self._base_dir / "source_papers"
    
    def _get_source_brainstorms_dir(self) -> Path:
        """Get path to source brainstorms archive directory."""
        return self._base_dir / "source_brainstorms"

    def _get_archived_paper_paths(self, paper_id: str) -> Dict[str, Path]:
        """Return root-confined paths for one archived paper ID."""
        safe_id = validate_single_path_component(paper_id, "paper ID")
        source_papers_dir = self._get_source_papers_dir()
        return {
            "content": resolve_path_within_root(source_papers_dir, f"paper_{safe_id}.txt"),
            "abstract": resolve_path_within_root(source_papers_dir, f"paper_{safe_id}_abstract.txt"),
            "outline": resolve_path_within_root(source_papers_dir, f"paper_{safe_id}_outline.txt"),
            "metadata": resolve_path_within_root(source_papers_dir, f"paper_{safe_id}_metadata.json"),
        }

    def _get_archived_brainstorm_paths(self, topic_id: str) -> Dict[str, Path]:
        """Return root-confined paths for one archived brainstorm ID."""
        safe_id = validate_single_path_component(topic_id, "topic ID")
        source_brainstorms_dir = self._get_source_brainstorms_dir()
        return {
            "content": resolve_path_within_root(source_brainstorms_dir, f"brainstorm_{safe_id}.txt"),
            "metadata": resolve_path_within_root(source_brainstorms_dir, f"brainstorm_{safe_id}_metadata.json"),
        }
    
    async def save_chapter_paper(
        self,
        chapter_order: int,
        content: str,
        outline: str = ""
    ) -> None:
        """Save a chapter paper (for gap/intro/conclusion papers)."""
        async with self._lock:
            # Save paper content
            paper_path = self._get_chapter_paper_path(chapter_order)
            await asyncio.to_thread(atomic_write_text, paper_path, content)
            
            # Save outline if provided
            if outline:
                outline_path = self._get_chapter_outline_path(chapter_order)
                await asyncio.to_thread(atomic_write_text, outline_path, outline)
            
            logger.info(f"Saved chapter {chapter_order} paper ({len(content)} chars)")
    
    async def get_chapter_paper(self, chapter_order: int) -> str:
        """Get chapter paper content."""
        paper_path = self._get_chapter_paper_path(chapter_order)
        if not paper_path.exists():
            return ""
        
        try:
            async with aiofiles.open(paper_path, 'r', encoding='utf-8') as f:
                return await f.read()
        except Exception as e:
            logger.error(f"Failed to read chapter {chapter_order} paper: {e}")
            return ""
    
    # ========================================================================
    # RESEARCH LINEAGE ARCHIVAL (PAPERS AND BRAINSTORMS)
    # ========================================================================
    
    async def _archive_paper(self, paper_id: str) -> bool:
        """
        Copy a paper and all its files to the source_papers archive.
        
        Args:
            paper_id: Paper ID to archive
        
        Returns:
            True if successful, False otherwise
        """
        from backend.autonomous.memory.paper_library import paper_library
        
        try:
            source_papers_dir = self._get_source_papers_dir()
            source_papers_dir.mkdir(parents=True, exist_ok=True)
            archive_paths = self._get_archived_paper_paths(paper_id)
            
            # Copy paper content
            content = await paper_library.get_paper_content(paper_id)
            if content:
                await asyncio.to_thread(atomic_write_text, archive_paths["content"], content)
            
            # Copy abstract
            abstract = await paper_library.get_abstract(paper_id)
            if abstract:
                await asyncio.to_thread(atomic_write_text, archive_paths["abstract"], abstract)
            
            # Copy outline
            outline = await paper_library.get_outline(paper_id)
            if outline:
                await asyncio.to_thread(atomic_write_text, archive_paths["outline"], outline)
            
            # Copy metadata
            metadata = await paper_library.get_metadata(paper_id)
            if metadata:
                metadata_data = metadata.model_dump()
                for key, value in metadata_data.items():
                    if isinstance(value, datetime):
                        metadata_data[key] = value.isoformat()
                
                await asyncio.to_thread(atomic_write_text, archive_paths["metadata"], json.dumps(metadata_data, indent=2))
            
            logger.info(f"Archived paper {paper_id} to final answer source_papers")
            return True
            
        except Exception as e:
            logger.error(f"Failed to archive paper {paper_id}: {e}")
            return False
    
    async def _archive_brainstorm(self, topic_id: str) -> bool:
        """
        Copy a brainstorm and its metadata to the source_brainstorms archive.
        
        Args:
            topic_id: Brainstorm topic ID to archive
        
        Returns:
            True if successful, False otherwise
        """
        from backend.autonomous.memory.brainstorm_memory import brainstorm_memory
        
        try:
            source_brainstorms_dir = self._get_source_brainstorms_dir()
            source_brainstorms_dir.mkdir(parents=True, exist_ok=True)
            archive_paths = self._get_archived_brainstorm_paths(topic_id)
            
            # Copy brainstorm database
            content = await brainstorm_memory.get_database_content(topic_id)
            if content:
                await asyncio.to_thread(atomic_write_text, archive_paths["content"], content)
            
            # Copy metadata
            metadata = await brainstorm_memory.get_metadata(topic_id)
            if metadata:
                metadata_data = metadata.model_dump()
                for key, value in metadata_data.items():
                    if isinstance(value, datetime):
                        metadata_data[key] = value.isoformat()
                
                await asyncio.to_thread(atomic_write_text, archive_paths["metadata"], json.dumps(metadata_data, indent=2))
            
            logger.info(f"Archived brainstorm {topic_id} to final answer source_brainstorms")
            return True
            
        except Exception as e:
            logger.error(f"Failed to archive brainstorm {topic_id}: {e}")
            return False
    
    async def _archive_all_referenced_resources(
        self,
        paper_ids: List[str]
    ) -> Dict[str, Any]:
        """
        Archive all papers and their source brainstorms for the final answer.
        
        Args:
            paper_ids: List of paper IDs to archive
        
        Returns:
            Dictionary with archive statistics
        """
        from backend.autonomous.memory.paper_library import paper_library
        
        archived_papers = []
        archived_brainstorms = []
        brainstorm_ids_seen = set()
        
        logger.info(f"Starting archival of {len(paper_ids)} papers and their source brainstorms")
        
        # Archive each paper
        for paper_id in paper_ids:
            success = await self._archive_paper(paper_id)
            if success:
                archived_papers.append(paper_id)
                
                # Get paper metadata to find source brainstorms
                metadata = await paper_library.get_metadata(paper_id)
                if metadata and metadata.source_brainstorm_ids:
                    for brainstorm_id in metadata.source_brainstorm_ids:
                        if brainstorm_id not in brainstorm_ids_seen:
                            brainstorm_ids_seen.add(brainstorm_id)
        
        # Archive each unique brainstorm
        for brainstorm_id in brainstorm_ids_seen:
            success = await self._archive_brainstorm(brainstorm_id)
            if success:
                archived_brainstorms.append(brainstorm_id)
        
        logger.info(
            f"Archival complete: {len(archived_papers)} papers, "
            f"{len(archived_brainstorms)} brainstorms"
        )
        
        return {
            "papers_archived": len(archived_papers),
            "brainstorms_archived": len(archived_brainstorms),
            "paper_ids": archived_papers,
            "brainstorm_ids": archived_brainstorms
        }
    
    async def get_archived_papers_list(self) -> List[Dict[str, Any]]:
        """
        Get list of all archived papers with metadata.
        
        Returns:
            List of paper metadata dictionaries
        """
        papers = []
        source_papers_dir = self._get_source_papers_dir()
        
        if not source_papers_dir.exists():
            return papers
        
        for metadata_path in source_papers_dir.glob("paper_*_metadata.json"):
            try:
                async with aiofiles.open(metadata_path, 'r', encoding='utf-8') as f:
                    content = await f.read()
                    data = json.loads(content)
                    paper_id = str(data.get("paper_id") or "")
                    if paper_id:
                        paper_path = self._get_archived_paper_paths(paper_id)["content"]
                        if paper_path.exists():
                            async with aiofiles.open(paper_path, "r", encoding="utf-8") as paper_file:
                                metrics = paper_metric_fields(await paper_file.read())
                            data.update(metrics)
                            data["word_count"] = metrics["total_word_count"]
                    papers.append(data)
            except Exception as e:
                logger.error(f"Failed to read archived paper metadata: {e}")
        
        # Sort by title
        papers.sort(key=lambda x: x.get('title', ''))
        return papers
    
    async def get_archived_paper(self, paper_id: str) -> Optional[Dict[str, Any]]:
        """
        Get full archived paper content.
        
        Args:
            paper_id: Paper ID
        
        Returns:
            Dictionary with paper content, abstract, outline, metadata
        """
        archive_paths = self._get_archived_paper_paths(paper_id)
        
        try:
            # Read content
            paper_path = archive_paths["content"]
            if not paper_path.exists():
                return None
            
            async with aiofiles.open(paper_path, 'r', encoding='utf-8') as f:
                content = await f.read()
            
            # Read abstract
            abstract_path = archive_paths["abstract"]
            abstract = ""
            if abstract_path.exists():
                async with aiofiles.open(abstract_path, 'r', encoding='utf-8') as f:
                    abstract = await f.read()
            
            # Read outline
            outline_path = archive_paths["outline"]
            outline = ""
            if outline_path.exists():
                async with aiofiles.open(outline_path, 'r', encoding='utf-8') as f:
                    outline = await f.read()
            
            # Read metadata
            metadata_path = archive_paths["metadata"]
            metadata = {}
            if metadata_path.exists():
                async with aiofiles.open(metadata_path, 'r', encoding='utf-8') as f:
                    metadata = json.loads(await f.read())
            metrics = paper_metric_fields(content)
            analysis = analyze_paper_content(content)
            metadata.update(metrics)
            metadata["word_count"] = metrics["total_word_count"]
            
            return {
                "paper_id": paper_id,
                "content": content,
                "abstract": abstract,
                "outline": outline,
                "metadata": metadata,
                "paper_content": analysis["paper_content"],
                "proofs": analysis["proofs"],
                **metrics,
            }
        except Exception as e:
            logger.error(
                "Failed to read archived paper %s: %s",
                redact_log_text(paper_id, 120),
                redact_log_text(e, 240),
            )
            return None
    
    async def get_archived_brainstorms_list(self) -> List[Dict[str, Any]]:
        """
        Get list of all archived brainstorms with metadata.
        
        Returns:
            List of brainstorm metadata dictionaries
        """
        brainstorms = []
        source_brainstorms_dir = self._get_source_brainstorms_dir()
        
        if not source_brainstorms_dir.exists():
            return brainstorms
        
        for metadata_path in source_brainstorms_dir.glob("brainstorm_*_metadata.json"):
            try:
                async with aiofiles.open(metadata_path, 'r', encoding='utf-8') as f:
                    content = await f.read()
                    data = json.loads(content)
                    brainstorms.append(data)
            except Exception as e:
                logger.error("Failed to read archived brainstorm metadata: %s", redact_log_text(e, 240))
        
        # Sort by topic_id
        brainstorms.sort(key=lambda x: x.get('topic_id', ''))
        return brainstorms
    
    async def get_archived_brainstorm(self, topic_id: str) -> Optional[Dict[str, Any]]:
        """
        Get full archived brainstorm content.
        
        Args:
            topic_id: Brainstorm topic ID
        
        Returns:
            Dictionary with brainstorm content and metadata
        """
        archive_paths = self._get_archived_brainstorm_paths(topic_id)
        
        try:
            # Read database content
            db_path = archive_paths["content"]
            if not db_path.exists():
                return None
            
            async with aiofiles.open(db_path, 'r', encoding='utf-8') as f:
                content = await f.read()
            
            # Read metadata
            metadata_path = archive_paths["metadata"]
            metadata = {}
            if metadata_path.exists():
                async with aiofiles.open(metadata_path, 'r', encoding='utf-8') as f:
                    metadata = json.loads(await f.read())
            
            return {
                "topic_id": topic_id,
                "content": content,
                "metadata": metadata
            }
        except Exception as e:
            logger.error(
                "Failed to read archived brainstorm %s: %s",
                redact_log_text(topic_id, 120),
                redact_log_text(e, 240),
            )
            return None

    
    # ========================================================================
    # FINAL VOLUME ASSEMBLY
    # ========================================================================
    
    async def assemble_final_volume(self) -> str:
        """
        Assemble the final volume from all chapters.
        Returns the complete volume text.
        
        Includes:
        - Author attribution section at the beginning (if model tracking available)
        - Volume content (title, TOC, chapters)
        - Model credits section at the end (if model tracking available)
        - **Archives all referenced papers and their source brainstorms**
        """
        if not self._state or not self._state.volume_organization:
            return ""
        
        volume = self._state.volume_organization
        
        # ====================================================================
        # ARCHIVE ALL REFERENCED PAPERS AND BRAINSTORMS
        # ====================================================================
        # Extract all paper IDs from existing_paper chapters
        paper_ids_to_archive = []
        for chapter in volume.chapters:
            if chapter.chapter_type == "existing_paper" and chapter.paper_id:
                paper_ids_to_archive.append(chapter.paper_id)
        
        if paper_ids_to_archive:
            logger.info(f"Archiving {len(paper_ids_to_archive)} papers and their source brainstorms")
            archive_stats = await self._archive_all_referenced_resources(paper_ids_to_archive)
            logger.info(f"Archive stats: {archive_stats}")
        
        parts = []
        
        # ====================================================================
        # AUTHOR ATTRIBUTION (at the very beginning)
        # ====================================================================
        author_attribution = self.get_author_attribution_text()
        if author_attribution:
            parts.append(author_attribution)
            parts.append("")
        
        # ====================================================================
        # VOLUME HEADER AND METADATA
        # ====================================================================
        parts.append("=" * 80)
        parts.append(f"FINAL ANSWER VOLUME")
        parts.append(f"Title: {volume.volume_title}")
        parts.append(f"Generated: {datetime.now().isoformat()}")
        parts.append("=" * 80)
        parts.append("")
        
        # Table of contents
        parts.append("TABLE OF CONTENTS")
        parts.append("-" * 40)
        for chapter in sorted(volume.chapters, key=lambda x: x.order):
            chapter_type_label = chapter.chapter_type.replace("_", " ").title()
            parts.append(f"  {chapter.order}. {chapter.title} [{chapter_type_label}]")
        parts.append("")
        parts.append("=" * 80)
        parts.append("")
        
        # ====================================================================
        # CHAPTERS
        # ====================================================================
        for chapter in sorted(volume.chapters, key=lambda x: x.order):
            parts.append(f"{'#' * 80}")
            parts.append(f"# CHAPTER {chapter.order}: {chapter.title}")
            parts.append(f"# Type: {chapter.chapter_type.replace('_', ' ').title()}")
            parts.append(f"{'#' * 80}")
            parts.append("")
            
            if chapter.chapter_type == "existing_paper" and chapter.paper_id:
                # Load existing paper from paper library
                from backend.autonomous.memory.paper_library import paper_library
                content = await paper_library.get_paper_content(chapter.paper_id)
                parts.append(content)
            else:
                # Load from chapter file
                content = await self.get_chapter_paper(chapter.order)
                parts.append(content)
            
            parts.append("")
            parts.append("")
        
        # ====================================================================
        # VOLUME FOOTER
        # ====================================================================
        parts.append("=" * 80)
        parts.append("END OF VOLUME")
        parts.append("=" * 80)
        
        # ====================================================================
        # MODEL CREDITS (at the very end)
        # ====================================================================
        model_credits = self.get_model_credits_text()
        if model_credits:
            parts.append(model_credits)
        
        final_text = "\n".join(parts)
        
        # Save to file
        try:
            await asyncio.to_thread(atomic_write_text, self._final_volume_path, final_text)
            logger.info(f"Final volume assembled: {len(final_text)} chars")
        except Exception as e:
            logger.error(f"Failed to save final volume: {e}")
        
        return final_text
    
    async def get_final_volume(self) -> str:
        """Get the assembled final volume."""
        if not self._final_volume_path.exists():
            return ""
        
        try:
            async with aiofiles.open(self._final_volume_path, 'r', encoding='utf-8') as f:
                return await f.read()
        except Exception as e:
            logger.error(f"Failed to read final volume: {e}")
            return ""
    
    async def assemble_short_form_paper(self, paper_content: str, paper_title: str) -> str:
        """
        Assemble a short-form final answer paper with author attribution and credits.
        
        Args:
            paper_content: The raw paper content from the compiler
            paper_title: The paper title
        
        Returns:
            Complete paper text with author attribution at beginning and credits at end
            **Also archives all referenced papers and their source brainstorms**
        """
        # ====================================================================
        # ARCHIVE ALL REFERENCED PAPERS AND BRAINSTORMS
        # ====================================================================
        if self._state and self._state.short_form_reference_papers:
            paper_ids = self._state.short_form_reference_papers
            logger.info(f"Archiving {len(paper_ids)} reference papers and their source brainstorms")
            archive_stats = await self._archive_all_referenced_resources(paper_ids)
            logger.info(f"Archive stats: {archive_stats}")
        
        parts = []
        
        # ====================================================================
        # AUTHOR ATTRIBUTION (at the very beginning)
        # ====================================================================
        author_attribution = self.get_author_attribution_text()
        if author_attribution:
            parts.append(author_attribution)
            parts.append("")
        
        # ====================================================================
        # PAPER HEADER
        # ====================================================================
        parts.append("=" * 80)
        parts.append("FINAL ANSWER")
        parts.append(f"Title: {paper_title}")
        parts.append(f"Generated: {datetime.now().isoformat()}")
        parts.append("=" * 80)
        parts.append("")
        
        # ====================================================================
        # PAPER CONTENT
        # ====================================================================
        parts.append(paper_content)
        
        # ====================================================================
        # PAPER FOOTER
        # ====================================================================
        parts.append("")
        parts.append("=" * 80)
        parts.append("END OF PAPER")
        parts.append("=" * 80)
        
        # ====================================================================
        # MODEL CREDITS (at the very end)
        # ====================================================================
        model_credits = self.get_model_credits_text()
        if model_credits:
            parts.append(model_credits)
        
        final_text = "\n".join(parts)
        
        # Save to file
        try:
            short_form_path = self._base_dir / "final_short_form_paper.txt"
            await asyncio.to_thread(atomic_write_text, short_form_path, final_text)
            logger.info(f"Short-form final answer assembled: {len(final_text)} chars")
        except Exception as e:
            logger.error(f"Failed to save short-form final answer: {e}")
        
        return final_text
    
    async def get_short_form_paper(self) -> str:
        """Get the assembled short-form final answer paper."""
        short_form_path = self._base_dir / "final_short_form_paper.txt"
        if not short_form_path.exists():
            return ""
        
        try:
            async with aiofiles.open(short_form_path, 'r', encoding='utf-8') as f:
                return await f.read()
        except Exception as e:
            logger.error(f"Failed to read short-form final answer: {e}")
            return ""
    
    # ========================================================================
    # CLEAR / RESET
    # ========================================================================
    
    async def clear(self) -> None:
        """Clear all Tier 3 state and files."""
        async with self._lock:
            self._state = FinalAnswerState()
            
            # Remove all files in the directory
            if self._base_dir.exists():
                import shutil
                try:
                    shutil.rmtree(self._base_dir)
                    self._base_dir.mkdir(parents=True, exist_ok=True)
                except Exception as e:
                    logger.error(f"Failed to clear final answer directory: {e}")
            
            logger.info("Tier 3 final answer memory cleared")
    
    async def reset_for_new_trigger(self) -> None:
        """
        Reset state for a new Tier 3 trigger while preserving statistics.
        Called when Tier 3 needs to re-evaluate after more papers are written.
        """
        async with self._lock:
            # Preserve statistics
            stats = {
                "tier3_assessment_rejections": self._state.tier3_assessment_rejections if self._state else 0,
                "tier3_format_rejections": self._state.tier3_format_rejections if self._state else 0,
                "tier3_volume_rejections": self._state.tier3_volume_rejections if self._state else 0,
                "tier3_writing_rejections": self._state.tier3_writing_rejections if self._state else 0,
            }
            
            # Reset state
            self._state = FinalAnswerState(**stats)
            await self._save_state()
            
            logger.info("Tier 3 state reset for new trigger")
    
    async def reset_title_selection(self) -> None:
        """Reset paper title selection, clearing selected title and restarting title selection phase."""
        async with self._lock:
            if self._state:
                self._state.paper_title = None
                self._state.tier3_phase = "title_selection"
                await self._save_state()
                logger.info("Tier 3 title selection reset")
    
    async def reset_current_chapter(self, chapter_index: int) -> None:
        """
        Reset a specific chapter in volume organization.
        Marks chapter as pending and clears any associated paper file.
        
        Args:
            chapter_index: Index of chapter to reset
        """
        async with self._lock:
            if self._state and self._state.volume_organization:
                chapters = self._state.volume_organization.chapters
                if 0 <= chapter_index < len(chapters):
                    chapters[chapter_index].status = "pending"
                    await self._save_state()
                    
                    # Saved chapter files are keyed by the chapter's order, not its list index.
                    chapter_order = chapters[chapter_index].order
                    chapter_file = self._get_chapter_paper_path(chapter_order)
                    if chapter_file.exists():
                        chapter_file.unlink()
                        logger.info(f"Deleted chapter {chapter_index} paper file")

                    # Delete chapter outline file if exists
                    outline_file = self._get_chapter_outline_path(chapter_order)
                    if outline_file.exists():
                        outline_file.unlink()
                        logger.info(f"Deleted chapter {chapter_index} outline file")
                    
                    logger.info(f"Tier 3 chapter {chapter_index} reset to pending")
    
    # ========================================================================
    # FINAL ANSWER LIBRARY - Browse all completed volumes/papers
    # ========================================================================
    
    async def list_all_final_answers(self) -> List[Dict[str, Any]]:
        """
        List all completed final answers from all sessions (legacy + session-based).
        
        Returns a list of dictionaries with metadata about each final answer:
        - answer_id: Unique identifier
        - format: "short_form" or "long_form"
        - title: Volume/paper title
        - user_prompt: Research question
        - certainty_level: Assessment result
        - word_count: Total words
        - chapter_count: Number of chapters (long form only)
        - completion_date: When it was completed
        - location: Logical answer scope (never an absolute filesystem path)
        - session_id: Session identifier (or "legacy" for old format)
        """
        final_answers = []
        
        # ====================================================================
        # LEGACY LOCATION (auto_final_answer/)
        # ====================================================================
        legacy_dir = Path(system_config.data_dir) / "auto_final_answer"
        if legacy_dir.exists():
            legacy_state_path = legacy_dir / "final_answer_state.json"
            if legacy_state_path.exists():
                try:
                    async with aiofiles.open(legacy_state_path, 'r', encoding='utf-8') as f:
                        content = await f.read()
                        state_data = json.loads(content)
                    
                    # Only include if status is "complete"
                    if state_data.get("status") == "complete":
                        answer_format = state_data.get("answer_format", "unknown")
                        
                        # Get content and calculate word count
                        if answer_format == "long_form":
                            volume_path = legacy_dir / "final_volume.txt"
                            if volume_path.exists():
                                async with aiofiles.open(volume_path, 'r', encoding='utf-8') as f:
                                    content = await f.read()
                                    metrics = paper_metric_fields(content)
                                    word_count = metrics["total_word_count"]
                            else:
                                content = ""
                                metrics = paper_metric_fields(content)
                                word_count = 0
                            
                            volume_org = state_data.get("volume_organization", {})
                            title = volume_org.get("volume_title", "Untitled Volume")
                            chapter_count = len(volume_org.get("chapters", []))
                        else:
                            paper_path = legacy_dir / "final_short_form_paper.txt"
                            if paper_path.exists():
                                async with aiofiles.open(paper_path, 'r', encoding='utf-8') as f:
                                    content = await f.read()
                                    metrics = paper_metric_fields(content)
                                    word_count = metrics["total_word_count"]
                            else:
                                content = ""
                                metrics = paper_metric_fields(content)
                                word_count = 0
                            
                            title = state_data.get("short_form_title", "Untitled Paper")
                            chapter_count = 0
                        
                        session_metadata_prompt = await self._read_session_metadata_prompt("legacy", legacy_dir)
                        user_prompt = self._extract_user_prompt_from_state(
                            "legacy",
                            state_data,
                            session_metadata_prompt,
                        )
                        
                        certainty_level = state_data.get("certainty_assessment", {}).get("certainty_level", "unknown")
                        completion_date = state_data.get("timestamp", datetime.now().isoformat())
                        
                        final_answers.append({
                            "answer_id": "legacy",
                            "format": answer_format,
                            "title": title,
                            "user_prompt": user_prompt,
                            "certainty_level": certainty_level,
                            "word_count": word_count,
                            **metrics,
                            "chapter_count": chapter_count,
                            "completion_date": completion_date,
                            "location": "legacy",
                            "session_id": "legacy"
                        })
                except Exception as e:
                    logger.error(f"Failed to read legacy final answer: {e}")
        
        # ====================================================================
        # SESSION-BASED LOCATIONS (auto_sessions/)
        # ====================================================================
        sessions_dir = Path(system_config.data_dir) / "auto_sessions"
        if sessions_dir.exists():
            for session_folder in sessions_dir.iterdir():
                if not session_folder.is_dir():
                    continue
                
                final_answer_dir = session_folder / "final_answer"
                if not final_answer_dir.exists():
                    continue
                
                state_path = final_answer_dir / "final_answer_state.json"
                if not state_path.exists():
                    continue
                
                try:
                    async with aiofiles.open(state_path, 'r', encoding='utf-8') as f:
                        content = await f.read()
                        state_data = json.loads(content)
                    
                    # Only include if status is "complete"
                    if state_data.get("status") == "complete":
                        answer_format = state_data.get("answer_format", "unknown")
                        
                        # Get content and calculate word count
                        if answer_format == "long_form":
                            volume_path = final_answer_dir / "final_volume.txt"
                            if volume_path.exists():
                                async with aiofiles.open(volume_path, 'r', encoding='utf-8') as f:
                                    content = await f.read()
                                    metrics = paper_metric_fields(content)
                                    word_count = metrics["total_word_count"]
                            else:
                                content = ""
                                metrics = paper_metric_fields(content)
                                word_count = 0
                            
                            volume_org = state_data.get("volume_organization", {})
                            title = volume_org.get("volume_title", "Untitled Volume")
                            chapter_count = len(volume_org.get("chapters", []))
                        else:
                            paper_path = final_answer_dir / "final_short_form_paper.txt"
                            if paper_path.exists():
                                async with aiofiles.open(paper_path, 'r', encoding='utf-8') as f:
                                    content = await f.read()
                                    metrics = paper_metric_fields(content)
                                    word_count = metrics["total_word_count"]
                            else:
                                content = ""
                                metrics = paper_metric_fields(content)
                                word_count = 0
                            
                            title = state_data.get("short_form_title", "Untitled Paper")
                            chapter_count = 0
                        
                        session_metadata_prompt = await self._read_session_metadata_prompt(
                            session_folder.name,
                            final_answer_dir,
                        )
                        user_prompt = self._extract_user_prompt_from_state(
                            session_folder.name,
                            state_data,
                            session_metadata_prompt,
                        )
                        
                        certainty_level = state_data.get("certainty_assessment", {}).get("certainty_level", "unknown")
                        completion_date = state_data.get("timestamp", datetime.now().isoformat())
                        
                        final_answers.append({
                            "answer_id": session_folder.name,
                            "format": answer_format,
                            "title": title,
                            "user_prompt": user_prompt,
                            "certainty_level": certainty_level,
                            "word_count": word_count,
                            **metrics,
                            "chapter_count": chapter_count,
                            "completion_date": completion_date,
                            "location": session_folder.name,
                            "session_id": session_folder.name
                        })
                except Exception as e:
                    logger.error(f"Failed to read final answer from {session_folder.name}: {e}")
        
        # Sort by completion date (newest first)
        final_answers.sort(key=lambda x: x["completion_date"], reverse=True)
        
        return final_answers
    
    async def get_final_answer_by_id(self, answer_id: str) -> Optional[Dict[str, Any]]:
        """
        Get full content of a specific final answer by its ID.
        
        Args:
            answer_id: Either "legacy" or a session folder name
        
        Returns:
            Dictionary with:
            - metadata: Same as list_all_final_answers entry
            - content: Full text of volume/paper
            - chapters: List of chapter details (long form only)
        """
        base_dir = self.resolve_answer_base_dir(answer_id)
        if not base_dir:
            return None
        
        state_path = base_dir / "final_answer_state.json"
        if not state_path.exists():
            return None
        
        try:
            # Load state
            async with aiofiles.open(state_path, 'r', encoding='utf-8') as f:
                content = await f.read()
                state_data = json.loads(content)
            
            if state_data.get("status") != "complete":
                return None
            
            answer_format = state_data.get("answer_format", "unknown")
            
            # Get metadata
            if answer_format == "long_form":
                volume_org = state_data.get("volume_organization", {})
                title = volume_org.get("volume_title", "Untitled Volume")
                chapters = volume_org.get("chapters", [])
                
                # Get content
                volume_path = base_dir / "final_volume.txt"
                if volume_path.exists():
                    async with aiofiles.open(volume_path, 'r', encoding='utf-8') as f:
                        full_content = await f.read()
                else:
                    full_content = ""
            else:
                title = state_data.get("short_form_title", "Untitled Paper")
                chapters = []
                
                # Get content
                paper_path = base_dir / "final_short_form_paper.txt"
                if paper_path.exists():
                    async with aiofiles.open(paper_path, 'r', encoding='utf-8') as f:
                        full_content = await f.read()
                else:
                    full_content = ""
            
            session_metadata_prompt = await self._read_session_metadata_prompt(answer_id, base_dir)
            user_prompt = self._extract_user_prompt_from_state(
                answer_id,
                state_data,
                session_metadata_prompt,
            )
            
            certainty_level = state_data.get("certainty_assessment", {}).get("certainty_level", "unknown")
            completion_date = state_data.get("timestamp", datetime.now().isoformat())
            
            analysis = analyze_paper_content(full_content)
            metrics = paper_metric_fields(full_content)
            return {
                "metadata": {
                    "answer_id": answer_id,
                    "format": answer_format,
                    "title": title,
                    "user_prompt": user_prompt,
                    "certainty_level": certainty_level,
                    "word_count": metrics["total_word_count"],
                    **metrics,
                    "chapter_count": len(chapters),
                    "completion_date": completion_date,
                    "location": answer_id,
                    "session_id": answer_id
                },
                "content": full_content,
                "paper_content": analysis["paper_content"],
                "proofs": analysis["proofs"],
                "chapters": chapters
            }
        except Exception as e:
            logger.error(
                "Failed to get final answer %s: %s",
                redact_log_text(answer_id, 160),
                redact_log_text(e, 240),
            )
            return None


# Global instance
final_answer_memory = FinalAnswerMemory()

