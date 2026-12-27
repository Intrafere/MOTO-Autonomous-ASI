"""
Boost Manager - Singleton for managing API boost configuration and task selection.
Tracks which workflow tasks should use the boost OpenRouter API key.

Supports three boost modes:
1. Boost Next X Calls - Counter-based, applies to next X API calls regardless of task ID
2. Category Boost - Role-based, boosts all calls matching a role prefix (e.g., all Submitter 1 calls)
3. Always Prefer Boost - Every API call attempts boost first; falls back to primary on failure

Autonomous Research mode agents use the same role prefixes as their parent roles:
- Topic Selector, Completion Reviewer, Reference Selector, Paper Title Selector,
  Certainty Assessor, Format Selector, Volume Organizer → agg_sub1 (Submitter 1)
- Topic Validator, Redundancy Checker → agg_val (Agg Validator)
- Brainstorm aggregation submitters/validator → agg_sub1..10, agg_val (via Coordinator)
- Paper compilation → comp_writer, comp_hp, comp_val (critique generation aliases to comp_hp)
- LeanOJ path-decision calls use `leanoj_path_*` task IDs for workflow display, but belong to the
  Final Solver boost category (`leanoj_final`) because that role owns final-readiness decisions.

State is persisted to backend/data/boost_state.json for crash recovery.
"""
import asyncio
import json
import logging
import os
import re
from typing import Optional, Set, Callable, Any, Dict, List

from backend.shared.config import rag_config, system_config
from backend.shared.log_redaction import redact_log_text
from backend.shared.models import BoostConfig

logger = logging.getLogger(__name__)

# Category prefixes for different roles — labels match Settings panel titles exactly.
# Autonomous Research agents share the same prefixes as their parent roles
# (see module docstring for full mapping).
CATEGORY_PREFIXES = {
    # Aggregator
    "agg_sub1": "Submitter 1",
    "agg_sub2": "Submitter 2",
    "agg_sub3": "Submitter 3",
    "agg_sub4": "Submitter 4",
    "agg_sub5": "Submitter 5",
    "agg_sub6": "Submitter 6",
    "agg_sub7": "Submitter 7",
    "agg_sub8": "Submitter 8",
    "agg_sub9": "Submitter 9",
    "agg_sub10": "Submitter 10",
    "agg_val": "Agg Validator",
    # Compiler
    "comp_writer": "Writing Submitter",
    "comp_hp": "Rigor & Proofs Submitter",
    "comp_val": "Compiler Validator",
    # LeanOJ
    "leanoj_topic": "Proof Solver Topic Generator",
    "leanoj_topic_val": "Proof Solver Topic Validator",
    "leanoj_topic_sub1": "Proof Solver Topic Submitter 1",
    "leanoj_topic_sub2": "Proof Solver Topic Submitter 2",
    "leanoj_topic_sub3": "Proof Solver Topic Submitter 3",
    "leanoj_topic_sub4": "Proof Solver Topic Submitter 4",
    "leanoj_topic_sub5": "Proof Solver Topic Submitter 5",
    "leanoj_topic_sub6": "Proof Solver Topic Submitter 6",
    "leanoj_topic_sub7": "Proof Solver Topic Submitter 7",
    "leanoj_topic_sub8": "Proof Solver Topic Submitter 8",
    "leanoj_topic_sub9": "Proof Solver Topic Submitter 9",
    "leanoj_topic_sub10": "Proof Solver Topic Submitter 10",
    "leanoj_brainstorm_sub1": "Proof Solver Brainstorm Submitter 1",
    "leanoj_brainstorm_sub2": "Proof Solver Brainstorm Submitter 2",
    "leanoj_brainstorm_sub3": "Proof Solver Brainstorm Submitter 3",
    "leanoj_brainstorm_sub4": "Proof Solver Brainstorm Submitter 4",
    "leanoj_brainstorm_sub5": "Proof Solver Brainstorm Submitter 5",
    "leanoj_brainstorm_sub6": "Proof Solver Brainstorm Submitter 6",
    "leanoj_brainstorm_sub7": "Proof Solver Brainstorm Submitter 7",
    "leanoj_brainstorm_sub8": "Proof Solver Brainstorm Submitter 8",
    "leanoj_brainstorm_sub9": "Proof Solver Brainstorm Submitter 9",
    "leanoj_brainstorm_sub10": "Proof Solver Brainstorm Submitter 10",
    "leanoj_brainstorm_val": "Proof Solver Brainstorm Validator",
    "leanoj_sufficiency": "Proof Solver Sufficiency Check",
    "leanoj_path_val": "Proof Solver Path Validator",
    "leanoj_final": "Proof Solver Final Solver",
}

CATEGORY_ALIASES = {
    "_".join(("comp", "hc")): "comp_writer",
    # Path decisions are absorbed into the dominant Final Solver role.
    "leanoj_path": "leanoj_final",
    # Critique generation is owned by Rigor & Proofs; validation/cleanup stay on Validator.
    "comp_crit": "comp_hp",
    "critique_val": "comp_val",
    "critique_cleanup": "comp_val",
    **{f"critique_sub{i}": "comp_hp" for i in range(1, 11)},
}


# Suffixes a role appends to its own task ID for a bounded retry of the same call.
_RETRY_SUFFIX = re.compile(r"(?:_(?:json_|batch_)?retry\d*|_repair|_fallback)+$")


class BoostManager:
    """
    Singleton manager for API boost configuration.
    Manages which tasks use the boost OpenRouter model.
    
    Supports three boost modes:
    - boost_next_count: Boost the next X API calls (counter-based)
    - boosted_categories: Boost all calls for specific role categories
    - boost_always_prefer: Try boost first for every API call, fall back on failure
    
    State is automatically persisted to disk for crash recovery.
    """
    
    _instance = None
    _lock = asyncio.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self.boost_config: Optional[BoostConfig] = None
        self.boosted_task_ids: Set[str] = set()
        self._broadcast_callback: Optional[Callable] = None
        
        # Counter-based boost mode
        self.boost_next_count: int = 0
        
        # Category-based boost mode (role prefixes like "agg_sub1", "comp_writer")
        self.boosted_categories: Set[str] = set()
        
        # Always-prefer boost mode: try boost for every call, fall back on failure
        self.boost_always_prefer: bool = False
        
        self._initialized = True
        
        # Load persisted state on initialization
        self._load_state()
        
        logger.info("BoostManager initialized")

    @staticmethod
    def _get_state_file() -> str:
        """Return the instance-scoped boost state file."""
        return str(os.path.join(system_config.data_dir, "boost_state.json"))

    @staticmethod
    def _canonical_category(category: str) -> str:
        """Map absorbed/legacy category prefixes to their owning role category."""
        return CATEGORY_ALIASES.get(category, category)

    @classmethod
    def _canonical_task_id(cls, task_id: str) -> str:
        """Map exact task IDs with legacy role prefixes to current task IDs."""
        parts = task_id.rsplit("_", 1)
        if len(parts) != 2:
            return cls._canonical_category(task_id)
        prefix, sequence = parts
        return f"{cls._canonical_category(prefix)}_{sequence}"
    
    def _load_state(self) -> None:
        """Load persisted boost state from disk."""
        try:
            state_file = self._get_state_file()
            if os.path.exists(state_file):
                with open(state_file, 'r', encoding='utf-8') as f:
                    state = json.load(f)
                
                legacy_key_present = bool(state.get('api_key'))

                # Restore boost config if it was enabled. Legacy plaintext
                # `api_key` values are intentionally ignored and scrubbed below.
                if state.get('enabled') and state.get('model_id'):
                    self.boost_config = BoostConfig(
                        enabled=True,
                        openrouter_api_key='',
                        boost_model_id=state.get('model_id'),
                        boost_provider=state.get('provider'),
                        boost_reasoning_effort=state.get('reasoning_effort', 'auto'),
                        boost_temperature=state.get('temperature'),
                        boost_context_window=state.get('context_window') or 0,
                        boost_max_output_tokens=state.get('max_output_tokens') or 0
                    )
                
                # Restore boost modes
                self.boost_next_count = state.get('boost_next_count', 0)
                self.boosted_categories = {
                    self._canonical_category(category)
                    for category in state.get('boosted_categories', [])
                }
                self.boost_always_prefer = state.get('boost_always_prefer', False)
                self.boosted_task_ids = {
                    self._canonical_task_id(task_id)
                    for task_id in state.get('boosted_task_ids', [])
                }
                
                logger.info(
                    "Loaded boost state: enabled=%s, model=%s, next_count=%s, categories=%s, always_prefer=%s",
                    state.get("enabled"),
                    redact_log_text(state.get("model_id"), 160),
                    self.boost_next_count,
                    len(self.boosted_categories),
                    self.boost_always_prefer,
                )
                if legacy_key_present:
                    self._save_state()
                    logger.info("Scrubbed legacy plaintext boost API key from persisted state")
        except Exception as e:
            logger.warning("Failed to load boost state: %s", redact_log_text(e, 240))
    
    def _save_state(self) -> None:
        """Persist current boost state to disk."""
        try:
            # Ensure data directory exists
            state_file = self._get_state_file()
            os.makedirs(os.path.dirname(state_file), exist_ok=True)
            
            state = {
                'enabled': self.boost_config is not None and self.boost_config.enabled,
                'model_id': self.boost_config.boost_model_id if self.boost_config else None,
                'provider': self.boost_config.boost_provider if self.boost_config else None,
                'reasoning_effort': self.boost_config.boost_reasoning_effort if self.boost_config else 'auto',
                'temperature': self.boost_config.boost_temperature if self.boost_config else None,
                'context_window': self.boost_config.boost_context_window if self.boost_config else 0,
                'max_output_tokens': self.boost_config.boost_max_output_tokens if self.boost_config else 0,
                'boost_next_count': self.boost_next_count,
                'boosted_categories': list(self.boosted_categories),
                'boost_always_prefer': self.boost_always_prefer,
                'boosted_task_ids': list(self.boosted_task_ids)
            }
            
            with open(state_file, 'w', encoding='utf-8') as f:
                json.dump(state, f, indent=2)
            
            logger.debug("Boost state saved to disk")
        except Exception as e:
            logger.warning("Failed to save boost state: %s", redact_log_text(e, 240))
    
    def set_broadcast_callback(self, callback: Callable) -> None:
        """Set callback for broadcasting WebSocket events."""
        self._broadcast_callback = callback
    
    async def _broadcast(self, event: str, data: Dict[str, Any] = None) -> None:
        """Broadcast an event through WebSocket."""
        if self._broadcast_callback:
            await self._broadcast_callback(event, data or {})
    
    async def set_boost_config(self, config: BoostConfig) -> None:
        """
        Set boost configuration and enable boost mode.
        
        Args:
            config: Boost configuration with API key and model
        """
        async with self._lock:
            self.boost_config = config
            provider_info = (
                f", provider={redact_log_text(config.boost_provider, 120)}"
                if config.boost_provider
                else " (auto-routing)"
            )
            logger.info(
                "Boost enabled: model=%s%s, reasoning=%s, context=%s, max_tokens=%s",
                redact_log_text(config.boost_model_id, 160),
                provider_info,
                redact_log_text(config.boost_reasoning_effort, 40),
                redact_log_text(config.boost_context_window, 40),
                redact_log_text(config.boost_max_output_tokens, 40),
            )
            
            # Persist state
            self._save_state()
            
            await self._broadcast("boost_enabled", {
                "model_id": config.boost_model_id,
                "provider": config.boost_provider,
                "reasoning_effort": config.boost_reasoning_effort,
                "temperature": config.boost_temperature,
                "context_window": config.boost_context_window,
                "max_output_tokens": config.boost_max_output_tokens
            })
    
    async def clear_boost(self) -> None:
        """Disable boost mode and clear configuration."""
        async with self._lock:
            if self.boost_config:
                logger.info("Boost disabled")
                self.boost_config = None
                self.boosted_task_ids.clear()
                self.boosted_categories.clear()
                self.boost_next_count = 0
                self.boost_always_prefer = False
                
                # Persist state
                self._save_state()
                
                await self._broadcast("boost_disabled", {})
    
    async def toggle_task_boost(self, task_id: str) -> bool:
        """
        Toggle boost for a specific task.
        
        Args:
            task_id: Task ID to toggle
            
        Returns:
            True if task is now boosted, False if unboosted
        """
        task_id = self._canonical_task_id(task_id)
        async with self._lock:
            if task_id in self.boosted_task_ids:
                self.boosted_task_ids.remove(task_id)
                boosted = False
                logger.debug("Task %s boost disabled", redact_log_text(task_id, 120))
            else:
                self.boosted_task_ids.add(task_id)
                boosted = True
                logger.debug("Task %s boost enabled", redact_log_text(task_id, 120))
            
            # Persist state
            self._save_state()
            
            await self._broadcast("task_boost_toggled", {
                "task_id": task_id,
                "boosted": boosted
            })
            
            return boosted
    
    def is_task_boosted(self, task_id: str) -> bool:
        """
        Check if a task should use the boost (legacy method for exact task ID match).
        
        Args:
            task_id: Task ID to check
            
        Returns:
            True if task is boosted and boost is enabled
        """
        return (
            self.boost_config is not None and 
            self.boost_config.enabled and 
            self._canonical_task_id(task_id) in self.boosted_task_ids
        )
    
    async def set_boost_next_count(self, count: int) -> None:
        """
        Set the number of next API calls to boost.
        
        Args:
            count: Number of next API calls to boost (0 to disable)
        """
        async with self._lock:
            self.boost_next_count = max(0, count)
            logger.info(f"Boost next count set to {self.boost_next_count}")
            
            # Persist state
            self._save_state()
            
            await self._broadcast("boost_next_count_updated", {
                "count": self.boost_next_count
            })
    
    async def set_always_prefer(self, enabled: bool) -> None:
        """
        Enable or disable always-prefer-boost mode.
        
        When enabled, every API call attempts boost first and falls back to the
        primary model on any failure. Mutually exclusive with next_count and
        category modes (caller should clear those before enabling this).
        
        Args:
            enabled: True to enable, False to disable
        """
        async with self._lock:
            self.boost_always_prefer = enabled
            logger.info(f"Boost always-prefer {'enabled' if enabled else 'disabled'}")
            
            # Persist state
            self._save_state()
            
            await self._broadcast("boost_always_prefer_updated", {
                "enabled": enabled
            })

    async def toggle_category_boost(self, category: str) -> bool:
        """
        Toggle boost for an entire category (role prefix).
        
        Args:
            category: Category prefix (e.g., "agg_sub1", "comp_writer", "agg_val")
            
        Returns:
            True if category is now boosted, False if unboosted
        """
        category = self._canonical_category(category)
        async with self._lock:
            if category in self.boosted_categories:
                self.boosted_categories.remove(category)
                boosted = False
                logger.info("Category %s boost disabled", redact_log_text(category, 120))
            else:
                self.boosted_categories.add(category)
                boosted = True
                logger.info("Category %s boost enabled", redact_log_text(category, 120))
            
            # Persist state
            self._save_state()
            
            await self._broadcast("category_boost_toggled", {
                "category": category,
                "boosted": boosted,
                "all_categories": list(self.boosted_categories)
            })
            
            return boosted

    def _extract_role_prefix(self, task_id: str) -> str:
        """
        Extract role prefix from task ID.
        
        Everything before the sequence number is the prefix. Aggregator and
        Compiler IDs may carry more segments (a retry suffix, or a parent-role
        task such as a direct answer or Director review); those belong to the
        exposed category they start with. Other IDs only lose a retry suffix, so
        LeanOJ helper tasks never join a category they are not listed under.

        Examples:
            "agg_sub1_001" -> "agg_sub1"
            "agg_sub1_001_retry" -> "agg_sub1"
            "agg_sub1_direct_answer_001" -> "agg_sub1"
            "comp_writer_005" -> "comp_writer"
        """
        prefix = _RETRY_SUFFIX.sub("", task_id).rsplit("_", 1)[0]
        category = self._canonical_category(prefix)
        if category in CATEGORY_PREFIXES or not prefix.startswith(("agg_", "comp_", "critique_")):
            return category
        parent = prefix
        while "_" in parent:
            parent = parent.rsplit("_", 1)[0]
            parent_category = self._canonical_category(parent)
            if parent_category in CATEGORY_PREFIXES:
                return parent_category
        return category
    
    def should_use_boost(self, task_id: str) -> bool:
        """
        Unified check for whether a task should use boost.
        
        Checks in order:
        1. Is boost enabled at all?
        2. Is boost_next_count > 0? (will be decremented after use)
        3. Is the task's category in boosted_categories?
        4. Is the exact task_id in boosted_task_ids?
        
        Args:
            task_id: Task ID to check
            
        Returns:
            True if task should use boost
        """
        # Must have boost config enabled
        if not self.boost_config or not self.boost_config.enabled:
            return False
        
        # Check always-prefer mode (every call uses boost, fall back on failure)
        if self.boost_always_prefer:
            return True
        
        # Check boost_next_count first (counter-based mode)
        if self.boost_next_count > 0:
            return True
        
        # Check category boost (role-based mode)
        role_prefix = self._extract_role_prefix(task_id)
        if role_prefix in self.boosted_categories:
            return True
        
        # Check exact task ID (legacy per-task mode)
        if self._canonical_task_id(task_id) in self.boosted_task_ids:
            return True
        
        return False
    
    async def consume_boost_count(self) -> None:
        """
        Decrement the boost_next_count after a boost is used.
        Should be called after a successful boosted API call.
        """
        async with self._lock:
            if self.boost_next_count > 0:
                self.boost_next_count -= 1
                logger.debug(f"Boost count consumed, remaining: {self.boost_next_count}")
                
                # Persist state
                self._save_state()
                
                await self._broadcast("boost_next_count_updated", {
                    "count": self.boost_next_count
                })
    
    def get_boost_status(self) -> Dict[str, Any]:
        """
        Get current boost status.
        
        Returns:
            Dict with boost configuration and active tasks
        """
        if not self.boost_config:
            return {
                "enabled": False,
                "model_id": None,
                "has_available_key": bool(rag_config.openrouter_api_key),
                "needs_key": False,
                "boosted_task_count": 0,
                "boost_next_count": 0,
                "boosted_categories": [],
                "boost_always_prefer": False,
                "boosted_tasks": []
            }
        
        has_available_key = bool(
            (self.boost_config.openrouter_api_key or "").strip()
            or (rag_config.openrouter_api_key or "").strip()
        )
        return {
            "enabled": self.boost_config.enabled,
            "model_id": self.boost_config.boost_model_id,
            "provider": self.boost_config.boost_provider,
            "reasoning_effort": self.boost_config.boost_reasoning_effort,
            "temperature": self.boost_config.boost_temperature,
            "context_window": self.boost_config.boost_context_window,
            "max_output_tokens": self.boost_config.boost_max_output_tokens,
            "has_available_key": has_available_key,
            "needs_key": bool(self.boost_config.enabled and not has_available_key),
            "boosted_task_count": len(self.boosted_task_ids),
            "boosted_tasks": list(self.boosted_task_ids),
            "boost_next_count": self.boost_next_count,
            "boosted_categories": list(self.boosted_categories),
            "boost_always_prefer": self.boost_always_prefer
        }
    
    def get_available_categories(self, mode: str = "all") -> List[Dict[str, str]]:
        """
        Get list of all boost categories in the same order as Settings panels.
        All categories are always returned regardless of mode.
        
        Autonomous Research agents automatically inherit boosts from their parent roles:
        - Submitter 1 (agg_sub1) covers: Topic Selector, Completion Reviewer,
          Reference Selector, Paper Title Selector, Certainty Assessor, Format Selector,
          Volume Organizer
        - Agg Validator (agg_val) covers: Topic Validator, Redundancy Checker
        - Compiler roles cover paper compilation phases
        
        Args:
            mode: ignored — kept for API compatibility
            
        Returns:
            List of category dicts with id, label, and group
        """
        categories = []
        
        # Aggregator (matches AggregatorSettings order: Submitters 1-10, then Validator)
        for i in range(1, 11):
            categories.append({
                "id": f"agg_sub{i}",
                "label": f"Submitter {i}",
                "group": "Aggregator"
            })
        categories.append({
            "id": "agg_val",
            "label": "Agg Validator",
            "group": "Aggregator"
        })
        
        # Compiler (matches CompilerSettings order: Validator, Writing Submitter, Rigor & Proofs)
        categories.extend([
            {"id": "comp_val", "label": "Compiler Validator", "group": "Compiler"},
            {"id": "comp_writer", "label": "Writing Submitter", "group": "Compiler"},
            {"id": "comp_hp", "label": "Rigor & Proofs Submitter", "group": "Compiler"},
        ])

        categories.extend([
            {"id": "leanoj_topic", "label": "Topic Generator", "group": "Proof Solver"},
            {"id": "leanoj_topic_val", "label": "Topic Validator", "group": "Proof Solver"},
            {"id": "leanoj_brainstorm_val", "label": "Brainstorm Validator", "group": "Proof Solver"},
            {"id": "leanoj_sufficiency", "label": "Sufficiency Check", "group": "Proof Solver"},
            {"id": "leanoj_path_val", "label": "Path Validator", "group": "Proof Solver"},
            {"id": "leanoj_final", "label": "Final Solver", "group": "Proof Solver"},
        ])
        for i in range(1, 11):
            categories.append({
                "id": f"leanoj_topic_sub{i}",
                "label": f"Topic Submitter {i}",
                "group": "Proof Solver",
            })
            categories.append({
                "id": f"leanoj_brainstorm_sub{i}",
                "label": f"Brainstorm Submitter {i}",
                "group": "Proof Solver",
            })
        
        return categories
    
    def is_role_boosted(self, role_prefix: str) -> bool:
        """
        Check if ANY task for a given role prefix is boosted.
        
        This is a fallback check when exact task_id matching fails.
        For example, role_prefix="agg_sub1" matches "agg_sub1_001".
        
        Args:
            role_prefix: Role prefix (e.g., "agg_sub1", "comp_writer", "auto_ts")
            
        Returns:
            True if any task for this role is boosted
        """
        if not self.boost_config or not self.boost_config.enabled:
            return False
        
        role_prefix = self._canonical_category(role_prefix)
        for task_id in self.boosted_task_ids:
            if self._canonical_task_id(task_id).startswith(role_prefix):
                return True
        return False
    
    def get_boosted_roles(self) -> set:
        """
        Get set of role prefixes that have boosted tasks.
        
        Returns:
            Set of role prefixes (e.g., {"agg_sub1", "comp_val"})
        """
        roles = set()
        for task_id in self.boosted_task_ids:
            # Split on last underscore to get role prefix
            # e.g., "agg_sub1_001" -> "agg_sub1"
            parts = task_id.rsplit('_', 1)
            if len(parts) == 2:
                roles.add(self._canonical_category(parts[0]))
        return roles
    
    def get_next_boosted_task_for_role(self, role_prefix: str) -> Optional[str]:
        """
        Get the next boosted task ID for a role prefix.
        
        Args:
            role_prefix: Role prefix (e.g., "agg_sub1", "comp_writer")
            
        Returns:
            Task ID if found, None otherwise
        """
        if not self.boost_config or not self.boost_config.enabled:
            return None
        
        # Find all matching tasks and return the one with lowest sequence number
        role_prefix = self._canonical_category(role_prefix)
        matching_tasks = [
            self._canonical_task_id(task_id) for task_id in self.boosted_task_ids
            if self._canonical_task_id(task_id).startswith(role_prefix)
        ]
        
        if not matching_tasks:
            return None
        
        # Sort by sequence number (last part after underscore)
        try:
            matching_tasks.sort(key=lambda t: int(t.rsplit('_', 1)[1]))
            return matching_tasks[0]
        except (ValueError, IndexError):
            return matching_tasks[0] if matching_tasks else None


# Global singleton instance
boost_manager = BoostManager()

