"""
FastAPI main application.
"""
import asyncio
import os
import secrets
from pathlib import Path
from typing import Optional
from fastapi import FastAPI
from contextlib import asynccontextmanager
import logging

from backend.api.middleware import setup_middleware
from backend.api.routes import (
    aggregator,
    chat_logs,
    websocket,
    compiler,
    autonomous,
    boost,
    workflow,
    openrouter,
    download,
    features,
    health,
    proofs,
    proof_search,
    proof_competition_benchmarks,
    syntheticlib4,
    system_restart,
    connectivity,
    update,
    leanoj,
    cloud_access,
    translation,
)
from backend.shared.build_info import get_build_info
from backend.shared.lm_studio_client import lm_studio_client
from backend.shared.config import rag_config, system_config
from backend.shared.lean4_client import clear_lean4_client, close_lean4_client
from backend.shared.runtime_settings import apply_persisted_runtime_settings
from backend.shared.trade_data_boundary import install_trade_data_log_boundary
from backend.shared.workflow_start_guard import workflow_start_guard
from backend.aggregator.core.coordinator import coordinator
from backend.compiler.core.compiler_coordinator import compiler_coordinator
from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator
from backend.leanoj.core.leanoj_coordinator import leanoj_coordinator

# Setup logging with millisecond precision for log correlation
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s.%(msecs)03d - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
install_trade_data_log_boundary()
logger = logging.getLogger(__name__)


def _set_windows_console_title() -> None:
    title = os.environ.get("MOTO_BACKEND_CONSOLE_TITLE", "").strip()
    if os.name != "nt" or not title:
        return
    try:
        import ctypes

        ctypes.windll.kernel32.SetConsoleTitleW(title)
    except (AttributeError, OSError):
        logger.debug("Could not set the Windows backend console title", exc_info=True)


_set_windows_console_title()

# Suppress noisy HTTP client logs (keep only WARNING/ERROR level)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpx2").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)

build_info = get_build_info()

_TRUTHY_ENV_VALUES = {"1", "true", "yes", "on"}


def _env_flag_enabled(name: str) -> bool:
    """Return True when an environment flag is set to a truthy value."""
    return os.environ.get(name, "").strip().lower() in _TRUTHY_ENV_VALUES


def _apply_generic_mode_from_env() -> None:
    """Enable generic mode from the explicit hosted deployment env var."""
    if _env_flag_enabled("MOTO_GENERIC_MODE"):
        system_config.generic_mode = True


def _validate_generic_mode_startup_env() -> None:
    """Fail closed when hosted runtime auth inputs are missing."""
    if not system_config.generic_mode:
        return

    missing: list[str] = []

    if not any(os.environ.get(name, "").strip() for name in ("MOTO_INSTANCE_ID", "INSTANCE_ID")):
        missing.append("MOTO_INSTANCE_ID")
    if not system_config.internal_proxy_secret:
        missing.append("MOTO_INTERNAL_PROXY_SECRET")

    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(
            f"Generic mode requires the following environment variables before startup: {joined}."
        )


def _ensure_desktop_api_token() -> None:
    """Ensure default-mode HTTP/WebSocket routes have an instance token."""
    if system_config.generic_mode:
        return

    if not system_config.desktop_api_token:
        system_config.desktop_api_token = secrets.token_urlsafe(32)
        logger.warning(
            "Generated a runtime desktop API token because MOTO_DESKTOP_API_TOKEN was not provided. "
            "Launch through moto_launcher.py so the frontend receives the same token."
        )


def _apply_generic_mode_openrouter_env(api_client_manager) -> None:
    """Load the hosted OpenRouter key from env without using the desktop keyring."""
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        logger.info(
            "Generic mode started without OPENROUTER_API_KEY; OpenRouter can be configured later via proxied API routes."
        )
        return

    rag_config.openrouter_api_key = api_key
    rag_config.openrouter_enabled = True
    api_client_manager.set_openrouter_api_key(api_key)
    logger.info("Loaded OpenRouter API key from OPENROUTER_API_KEY for generic-mode startup")


def _restore_desktop_provider_credentials(api_client_manager) -> None:
    """Restore persisted desktop credentials from the OS-backed keyring."""
    from backend.shared.runtime_settings import get_persisted_connectivity_toggles
    from backend.shared.secret_store import (
        SecretStoreError,
        load_openrouter_api_key,
        load_wolfram_api_key,
    )
    from backend.shared.wolfram_alpha_client import initialize_wolfram_client

    # NOTE: We intentionally do NOT log `get_active_service_name()` or
    # `system_config.secret_namespace` here. Both values are purely diagnostic
    # identifiers (they contain no credential material), but CodeQL's
    # "clear-text logging of sensitive information" query treats any field
    # whose name starts with `secret_` as tainted, and any string derived
    # from it — including the OS-keyring service name — as sensitive. Logging
    # a boolean flag instead gives operators the diagnostic signal they need
    # (namespaced vs. default instance) without tripping the static analyzer.
    logger.info(
        "Secret store active: namespaced_instance=%s",
        bool(system_config.secret_namespace),
    )

    try:
        openrouter_api_key = load_openrouter_api_key()
        if openrouter_api_key:
            rag_config.openrouter_api_key = openrouter_api_key
            rag_config.openrouter_enabled = True
            api_client_manager.set_openrouter_api_key(openrouter_api_key)
            logger.info("Restored OpenRouter API key from secure backend storage")
        else:
            logger.info(
                "No OpenRouter API key found in secure backend storage for this namespace"
            )

    except SecretStoreError as exc:
        logger.warning("OpenRouter secure credential restore unavailable: %s", exc)
    except Exception as exc:
        logger.warning("Failed to restore OpenRouter credentials on startup: %s", exc)

    try:
        wolfram_api_key = load_wolfram_api_key()
        if wolfram_api_key:
            initialize_wolfram_client(wolfram_api_key)
            system_config.wolfram_alpha_api_key = wolfram_api_key
            persisted_toggles = get_persisted_connectivity_toggles()
            system_config.wolfram_alpha_enabled = persisted_toggles.get("wolfram_alpha_enabled", True)
            logger.info("Restored Wolfram Alpha API key from secure backend storage")
        else:
            logger.info(
                "No Wolfram Alpha API key found in secure backend storage for this namespace"
            )
    except SecretStoreError as exc:
        logger.warning("Wolfram Alpha secure credential restore unavailable: %s", exc)
    except Exception as exc:
        logger.warning("Failed to restore Wolfram Alpha credentials on startup: %s", exc)


async def _restore_leanoj_session(*, allow_auto_start: bool = True) -> None:
    """Restore saved LeanOJ state for the UI; launch model work only when explicitly requested.

    Lean 4 being enabled is not enough to imply that LM Studio/OpenRouter
    models are loaded and ready at backend startup. Auto Top-p Translate scans
    again once the restore finishes, so the restored run translates as the
    Proof Solver's current run rather than as older output.
    """
    from backend.shared.translation.service import translation_service

    try:
        auto_resume_leanoj = (
            allow_auto_start
            and system_config.lean4_enabled
            and system_config.leanoj_auto_resume_enabled
        )
        await leanoj_coordinator.restore_latest_session(auto_resume=False)
        translation_service.note_outputs_changed("leanoj_restored")
        if auto_resume_leanoj and leanoj_coordinator._request is not None:
            async with workflow_start_guard.reserve():
                if workflow_start_guard.active_owner is None:
                    from backend.api.routes.leanoj import (
                        commit_leanoj_workflow_lease,
                        release_leanoj_workflow_lease,
                    )
                    if leanoj_coordinator.start_in_background():
                        commit_leanoj_workflow_lease()
                        if not leanoj_coordinator.is_active:
                            release_leanoj_workflow_lease()
    except Exception as exc:
        logger.warning("Failed to restore LeanOJ session state on startup: %s", exc)


@asynccontextmanager
async def _application_lifespan(app: FastAPI):
    """Lifespan events for the FastAPI app."""
    _ensure_desktop_api_token()

    # Startup
    logger.info(
        "Starting ASI Aggregator System instance '%s' (data_dir=%s, logs_dir=%s)",
        system_config.instance_id,
        system_config.data_dir,
        system_config.logs_dir,
    )

    # Ensure per-instance mutable directories exist before subsystems touch them.
    Path(system_config.data_dir).mkdir(parents=True, exist_ok=True)
    Path(system_config.logs_dir).mkdir(parents=True, exist_ok=True)
    Path(system_config.user_uploads_dir).mkdir(parents=True, exist_ok=True)
    apply_persisted_runtime_settings()
    from backend.autonomous.core.proof_run_manager import proof_run_manager
    await proof_run_manager.purge_legacy_state(Path(system_config.data_dir))

    from backend.aggregator.core.rag_manager import rag_manager
    await rag_manager.prepare_process_generation_cache()

    from backend.shared.api_client_manager import api_client_manager

    if system_config.generic_mode:
        logger.info("Generic mode enabled - LM Studio and OS keyring restore are bypassed")
        _apply_generic_mode_openrouter_env(api_client_manager)
    else:
        # Restore securely persisted provider credentials before the UI checks status.
        _restore_desktop_provider_credentials(api_client_manager)

        # Test LM Studio connection (non-blocking - system works without it)
        connected = await lm_studio_client.test_connection()
        if not connected:
            logger.warning("LM Studio not available. System will default to OpenRouter when configured.")
    
    # CRITICAL: Restore session context on startup to display existing data
    # This ensures brainstorms and papers are loaded from the correct session directory
    # without requiring the user to click "Start" first
    try:
        from backend.autonomous.memory.session_manager import session_manager
        from backend.autonomous.memory.brainstorm_memory import brainstorm_memory
        from backend.autonomous.memory.paper_library import paper_library
        from backend.autonomous.memory.research_metadata import research_metadata
        from backend.autonomous.memory.final_answer_memory import final_answer_memory
        from backend.autonomous.memory.proof_database import manual_proof_database, proof_database
        from backend.aggregator.memory.event_log import event_log
        from backend.aggregator.memory.shared_training import shared_training_memory
        from backend.compiler.memory.outline_memory import outline_memory
        from backend.compiler.memory.paper_memory import paper_memory
        
        # Check for a resumable session
        interrupted_session = await session_manager.find_interrupted_session(system_config.auto_sessions_base_dir)
        if interrupted_session:
            session_id = interrupted_session["session_id"]
            logger.info(f"Found resumable session on startup: {session_id}")
            
            # Resume the session to set the correct path context
            await session_manager.resume_session(session_id, system_config.auto_sessions_base_dir)
            
            # Set session manager on all memory modules so they use session paths
            brainstorm_memory.set_session_manager(session_manager)
            paper_library.set_session_manager(session_manager)
            research_metadata.set_session_manager(session_manager)
            final_answer_memory.set_session_manager(session_manager)
            proof_database.set_session_manager(session_manager)
            
            logger.info(f"Session context restored - brainstorms and papers will load from session: {session_id}")
        else:
            logger.info("No resumable session found - using legacy paths")
            proof_database.set_session_manager(None)

        await proof_database.initialize()
        await manual_proof_database.initialize()
        await shared_training_memory.initialize()
        await event_log.initialize()
        await outline_memory.initialize()
        await paper_memory.initialize()
    except Exception as e:
        logger.warning(f"Failed to restore session context on startup: {e}")
        # Non-fatal - continue with legacy paths
    
    # Set WebSocket broadcaster
    coordinator.set_websocket_broadcaster(websocket.broadcast_event)
    compiler_coordinator.set_websocket_broadcaster(websocket.broadcast_event)
    autonomous_coordinator.set_broadcast_callback(websocket.broadcast_event)
    leanoj_coordinator.set_broadcast_callback(websocket.broadcast_event)
    
    # Set boost manager broadcaster
    from backend.shared.boost_manager import boost_manager
    boost_manager.set_broadcast_callback(websocket.broadcast_event)
    
    # Set API client manager broadcaster (token tracking, rate limits, fallbacks)
    api_client_manager.set_broadcast_callback(websocket.broadcast_event)

    # Prices the user entered for OpenAI-compatible endpoint models feed the spend meter.
    from backend.shared.spend_meter import spend_meter as _spend_meter
    from backend.shared.subscription_providers.registry import openai_compatible_client

    _spend_meter.register_price_source(openai_compatible_client.price_per_million)

    # Auto Top-p Translate is a background service beside every workflow; it
    # never takes a workflow lease, and a startup failure leaves the app running.
    from backend.shared.translation.service import translation_service
    try:
        await translation_service.start()
    except Exception as exc:
        logger.warning("Auto Top-p Translate failed to start: %s", type(exc).__name__)

    # A Save & Restart the user asked for resumes what was running; its plan
    # decides over the opt-in boot resumes below.
    from backend.api.save_and_restart import save_and_restart
    restart_plan = save_and_restart.take_plan_at_boot()
    save_and_restart.restore_provider_cooldowns(restart_plan)

    await _restore_leanoj_session(
        allow_auto_start=save_and_restart.allows_leanoj_boot_start(restart_plan)
    )

    # Opt-in: resume an Autonomous run the last backend left running or due.
    from backend.api.autonomous_auto_resume import autonomous_auto_resume
    if not save_and_restart.resumes_autonomous(restart_plan):
        autonomous_auto_resume.resume_at_boot()
    from backend.autonomous.core.autonomous_director import autonomous_director
    autonomous_director.resume_at_boot(force=save_and_restart.resumes_director(restart_plan))

    logger.info("ASI Aggregator System ready")

    # Let the local `moto` command find this backend (desktop mode only).
    from backend.shared.cli_control import remove_control_file, write_control_file
    write_control_file(version=build_info.version)
    save_and_restart.schedule_restore(restart_plan)

    yield

    # Shutdown
    remove_control_file()
    logger.info("Shutting down ASI Aggregator System...")
    try:
        await save_and_restart.shutdown()
    except Exception:
        logger.exception("Save & Restart shutdown cleanup failed")
    autonomous_auto_resume.note_backend_shutdown(autonomous_coordinator.is_active)
    from backend.autonomous.core.autonomous_director import autonomous_director
    await autonomous_director.shutdown()
    try:
        await autonomous_auto_resume.shutdown()
    except Exception:
        logger.exception("Autonomous auto-resume shutdown cleanup failed")
    try:
        from backend.shared.spend_meter import spend_meter

        await spend_meter.flush()
    except Exception:
        logger.exception("Spend meter shutdown flush failed")
    try:
        await translation_service.shutdown()
    except Exception:
        logger.exception("Auto Top-p Translate shutdown cleanup failed")
    try:
        for label, stop in (
            ("Aggregator", coordinator.stop),
            ("Compiler", compiler_coordinator.stop),
            ("Autonomous Research", autonomous_coordinator.stop),
            ("Proof Solver", leanoj_coordinator.stop),
        ):
            try:
                await stop()
            except Exception:
                logger.exception("%s shutdown cleanup failed", label)
    finally:
        workflow_start_guard.release_all()
    try:
        await proof_run_manager.shutdown_all()
    except Exception:
        logger.exception("Manual proof-run shutdown cleanup failed")
    try:
        await rag_manager.close()
    except Exception:
        logger.exception("Chroma shutdown cleanup failed")
    await close_lean4_client()
    clear_lean4_client()
    await lm_studio_client.close()
    from backend.shared.openai_codex_client import openai_codex_client
    from backend.shared.subscription_providers.registry import close_api_key_subscription_clients
    from backend.shared.xai_grok_client import xai_grok_client
    await openai_codex_client.close()
    await xai_grok_client.close()
    await close_api_key_subscription_clients()
    logger.info("Shutdown complete")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Hold authoritative data-root ownership for the complete app lifespan."""
    _apply_generic_mode_from_env()
    _validate_generic_mode_startup_env()
    from backend.shared.runtime_root_lock import RuntimeRootLease

    runtime_root_lease = RuntimeRootLease(system_config.data_dir).acquire()
    try:
        async with _application_lifespan(app):
            yield
    finally:
        runtime_root_lease.release()


# Create FastAPI app
app = FastAPI(
    title="ASI Aggregator System",
    description="AI-powered aggregator with RAG and multi-agent validation",
    version=build_info.version,
    lifespan=lifespan
)

# Setup middleware
setup_middleware(app)

# Include routers
app.include_router(aggregator.router)
app.include_router(compiler.router)
app.include_router(autonomous.router)
app.include_router(boost.router)
app.include_router(workflow.router)
app.include_router(features.router)
app.include_router(health.router)
app.include_router(proofs.router)
app.include_router(proof_search.router)
app.include_router(proof_competition_benchmarks.router)
app.include_router(syntheticlib4.router)
app.include_router(system_restart.router)
app.include_router(connectivity.router)
app.include_router(openrouter.router)
app.include_router(cloud_access.router)
app.include_router(download.router)
app.include_router(update.router)
app.include_router(leanoj.router)
app.include_router(translation.router)
app.include_router(chat_logs.router)
app.include_router(websocket.router)


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "ASI Aggregator System",
        "version": build_info.version,
        "status": "running"
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=system_config.backend_host,
        port=system_config.backend_port,
        access_log=False,
    )

