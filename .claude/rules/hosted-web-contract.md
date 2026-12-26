---
description: Hybrid deployment contract — generic_mode, hosted sandbox, proxy auth, web-team boundary, updater policy
---

# Hybrid Deployment Contract (intrafere.ai / Hosted Web Product)

MOTO is ONE codebase serving TWO deployment targets. A single `generic_mode` boolean switches between them. All features, fixes, and improvements ship to both targets simultaneously.

## Two Deployment Targets

- **Default mode (`generic_mode=False`)**: GitHub open-source release. Desktop app with `.bat` / PowerShell launchers. LM Studio + OpenRouter + desktop provider add-ons such as OpenAI Codex OAuth, xAI Grok OAuth, Kimi Code, Sakana Fugu, Claude API, or Amazon Bedrock API keys, user-run vLLM servers, and any user-added OpenAI-compatible endpoint. User runs locally.
- **Generic mode (`generic_mode=True`)**: Hosted web backend. API-only sandbox on Blaxel, fronted by the Intrafere website/control plane on AWS. FastEmbed embeddings and OpenRouter-only LLM inference; hosted clients should not use LM Studio diagnostics even if legacy endpoints still exist for the shared route surface.

## Two-Team Boundary (Strict)

| Team | Repo | Owns |
|------|------|------|
| **Upgrade Team** | MOTO repo | `generic_mode` conditional branches, FastEmbed provider, hosted runtime contract, proxy auth plumbing, `/api/features`, `/api/health`, build metadata, desktop launchers + updater contract |
| **Web Team** | Separate repo | Website frontend, Clerk auth, Stripe billing, AWS control plane, Blaxel sandbox lifecycle, same-domain proxy, dashboard update UX, CI/CD image pipeline |

The Web Team consumes MOTO as a pre-built image. They never commit into the MOTO repo. Their website wraps private MOTO sandboxes — handles auth, billing, proxying, and instance lifecycle while MOTO handles all research orchestration.

## Hosted Container Artifacts

- The MOTO repo provides the canonical hosted container files: `Dockerfile`, `.dockerignore`, and `docker/entrypoint.sh`.
- Those files define the API-only `python:3.12-slim` generic-mode runtime contract. Image publish, rollout, and redeploy automation still belong to the separate Web Team repo.
- The image build pre-caches the FastEmbed model and the tiktoken `cl100k_base` encoding (`TIKTOKEN_CACHE_DIR=/opt/tiktoken-cache`, outside `MOTO_DATA_ROOT`), so `count_tokens()` never downloads the encoding on the event loop in a new sandbox.

## The `generic_mode` Flag

`SystemConfig` field in `backend/shared/config.py`:
```python
generic_mode: bool = False
```

Canonical hosted launches toggle this with `MOTO_GENERIC_MODE=true`, read explicitly in `main.py` lifespan. `SystemConfig` may still receive direct pydantic-settings env values for its plain fields; launcher/control-plane configuration should use the `MOTO_*` contract names.

When `False`: program behaves as the existing open-source desktop release. When `True`: activates conditional code paths. No existing default-mode behavior is modified.

## Decision Points

1. **`api_client_manager.get_embeddings()`** — generic mode early-returns to in-process `FastEmbedProvider` before the LM Studio → OpenRouter fallback chain
2. **`rag_manager.py`** — no mode branch for locking: in both modes it computes embeddings before taking the global RAG lock itself, which guards ChromaDB work (a caller already holding that lock for a full rebuild keeps it while embedding); synchronous ChromaDB calls and CPU-heavy RAG scoring must run off the FastAPI event loop
3. **`main.py` lifespan** — generic mode skips LM Studio connection test; auto-loads `OPENROUTER_API_KEY` from env if present
4. **`openrouter.py` LM Studio availability** — generic mode returns `{available: false, generic_mode: true}` without pinging LM Studio; workflow inference paths are OpenRouter-only even if hidden legacy diagnostics still exist. Compiler model diagnostics (`POST /api/compiler/test-models`) return unavailable in generic mode instead of touching LM Studio.
4b. **`cloud_access.py` desktop OAuth providers** — desktop/default mode only; generic mode returns unavailable for OAuth login/model routes until hosted callback/proxy login is explicitly designed. Hosted/generic settings should not poll desktop OAuth status/model endpoints when `/api/features` reports OAuth unavailable. Default-mode OAuth model listings normalize provider catalog context/output fields for UI auto-fill; Codex product limits are distinct from regular OpenAI API limits, while xAI Grok/SuperGrok uses xAI subscription model metadata, filters catalog entries not accepted by the OAuth chat-completions route, and keeps loopback-only callback binding.
4c. **vLLM local servers** — desktop/default mode only. Generic mode reports `vllm_available=false`, returns unavailable for `/api/cloud-access/vllm/status` and `/availability` without contacting any server, returns `501` for the vLLM models/test/config/clear routes, and normalizes a `vllm` role to OpenRouter.
4d. **OpenAI-compatible endpoints** — desktop/default mode only, same pattern: `openai_compatible_available=false`, `/api/cloud-access/openai-compatible/status` reports unconfigured without network, its models/catalog/config/clear routes return `501`, and an `openai_compatible` role normalizes to OpenRouter.
5. **`download.py` PDF** — generic mode returns `501` (hosted Chromium browser runtime is not installed)
6. **Frontend** — calls `GET /api/features` on mount; when `generic_mode=True`, hosted clients hide LM Studio UI and default everything to OpenRouter. The bundled desktop frontend may still surface backend capability errors for desktop-only features.
7. **`middleware.py` + `websocket.py`** — generic mode validates internal proxy auth (`X-Moto-*` signed headers) on all non-allowlisted routes
8. **Long-running workflow isolation** — research/proof/RAG/Lean jobs may run in background tasks, but must not block the FastAPI event loop that serves GUI/status/health/API-key routes
9. **SyntheticLib4 / unified proof search** — generic mode keeps Lean execution gated as today, but authorized corpus search may still work through local snapshots or hosted SyntheticLib4 APIs when configured. SyntheticLib4 secrets follow generic-mode in-memory/env handling and must not be written to desktop keyring, runtime settings, prompts, API logs, or snapshot files.

## Instance-Scoped Runtime Contract (Both Modes)

One process pair = one MOTO instance (local or sandbox). Canonical env inputs/families:
- Instance/runtime: `MOTO_INSTANCE_ID` / `INSTANCE_ID`, `MOTO_BACKEND_HOST` / `HOST`, `MOTO_BACKEND_PORT` / `PORT`, `MOTO_FRONTEND_PORT` / `FRONTEND_PORT`
- Runtime roots/secrets/UI scope: `MOTO_DATA_ROOT` / `DATA_DIR`, optional `MOTO_LOG_ROOT` / `LOGS_DIR`, optional `MOTO_SECRET_NAMESPACE` / `SECRET_NAMESPACE`, optional `MOTO_FRONTEND_STORAGE_PREFIX` / `FRONTEND_STORAGE_PREFIX` for launch/control-plane config (browser code consumes the projected `VITE_MOTO_STORAGE_PREFIX`), optional `MOTO_CORS_ORIGINS` / `CORS_ORIGINS`, optional `MOTO_LM_STUDIO_BASE_URL`
- Hosted auth/body caps: `MOTO_INTERNAL_PROXY_SECRET` / `INTERNAL_PROXY_SECRET`, optional `MOTO_GENERIC_MAX_REQUEST_BYTES` / `GENERIC_MAX_REQUEST_BYTES`
- Desktop/debug caps: optional PDF request caps and `MOTO_API_LOG_STORE_FULL_PAYLOADS` / `API_LOG_STORE_FULL_PAYLOADS`
- Default desktop launches bind backend and bundled Vite frontend to loopback and require `MOTO_DESKTOP_API_TOKEN` / `VITE_MOTO_DESKTOP_API_TOKEN` on protected HTTP routes, except read-only proof certificate exports (`/api/proofs/{id}/certificate[.lean]`) which may be direct local browser downloads. Desktop WebSockets use one-time tickets minted by authenticated `POST /api/ws-ticket`; hosted generic mode continues to use proxy HMAC auth instead.
- Desktop `moto` CLI (`moto_cli.py`): the ready backend writes `<data root>/.moto_control.json` (loopback URL, per-launch desktop token, owning PID; removed at shutdown by its owner) and saves each successful workflow start request, credentials stripped, under `<data root>/cli_start_templates/`. The CLI uses only existing REST/WebSocket routes, so it adds no REST contract. Generic mode writes neither file.

Hosted sandboxes reuse this exact contract (`MOTO_DATA_ROOT=/app/backend/data`). No separate hosted-only env model.

## Proxy Auth Contract (Generic Mode Only)

Browser reaches sandboxes only through the authenticated control-plane proxy, never via direct sandbox URLs.

- **Proxy path**: `https://app.intrafere.com/instances/{instance_id}/moto/api/...` and `wss://.../moto/ws`
- Proxy strips `/instances/{instance_id}/moto` prefix before forwarding
- Control plane injects signed headers: `X-Moto-Instance-Id`, `X-Moto-Proxy-Timestamp`, `X-Moto-Proxy-Signature`, and `X-Moto-Body-SHA256` for body-capable protected requests
- Signature payload binds `{instance_id}`, `{timestamp}`, uppercase method, stripped path, raw query string, and the `X-Moto-Body-SHA256` value (empty hash for WebSockets/bodyless requests)
- Sandbox validates instance ID match, timestamp skew ≤60s, HMAC digest, query string, that the signed body hash matches the actual received request body, and rejects replayed signatures inside the accepted skew window
- Protected hosted HTTP requests with `Content-Length` above `MOTO_GENERIC_MAX_REQUEST_BYTES` / `GENERIC_MAX_REQUEST_BYTES` (default 16 MiB) are rejected before route handling; the control-plane proxy should enforce the same or stricter body-size cap before forwarding
- The signature over the claimed body hash is verified before any request body is read; the body read is then capped at the same limit even without `Content-Length` and checked against that hash
- If `generic_mode=True` and neither `MOTO_INSTANCE_ID` nor `INSTANCE_ID`, or neither `MOTO_INTERNAL_PROXY_SECRET` nor `INTERNAL_PROXY_SECRET`, is present: fail closed at startup
- Allowlisted without proxy auth: `GET /health`, `GET /api/health`, `GET /api/features`, `OPTIONS` preflight
- `Authorization` header is NOT reused for sandbox auth (existing MOTO routes use it for OpenRouter key passthrough)
- Allowlist, desktop-token, proxy-signature, and WebSocket auth decisions use the routed ASGI path/query (`routed_path`/`routed_query`), never `request.url`, which is rebuilt from the client-controlled `Host` header

Implementation: centralized in `middleware.py` (HTTP) and `websocket.py` (before `accept()`). No per-route auth changes.

## `/api/features` Endpoint (Both Modes)

Returns a typed capability-only response:
```python
{
    "version": str,
    "build_commit": str,  # authoritative update key
    "update_channel": str,  # defaults to "main" unless manifest/env overrides it
    "api_contract_version": str,  # concrete value from build_info/manifest
    "generic_mode": bool,
    "lm_studio_enabled": bool,
    "pdf_download_available": bool,
    "openai_codex_oauth_available": bool,
    "xai_grok_oauth_available": bool,
    "sakana_fugu_available": bool,
    "kimi_code_available": bool,
    "claude_api_available": bool,
    "amazon_bedrock_available": bool,
    "vllm_available": bool,
    "openai_compatible_available": bool,
    "chat_log_capture_available": bool,
    "save_restart_available": bool,
    "autonomous_director_available": bool,
    "subscription_providers": [{"id": str, "label": str, "auth_kind": "oauth_pkce" | "api_key" | "local_server" | "custom_endpoint", "available": bool}],
 "syntheticlib_product_state": "coming_soon" | "developer_preview" | "launched",
}
```

`POST /api/auto-research/start` accepts optional `max_runtime_seconds` (at least 60; omitted or null = no limit) in both modes. It limits that one Start, is echoed in the start response, is never saved into CLI start templates, and ends the run like Stop with terminal reason `max_runtime_reached`. While a limited run is active, `GET /api/auto-research/status` adds `runtime_limit` (`max_runtime_seconds`, `started_at`, `deadline_at`, `remaining_seconds`); otherwise it is null.

`POST /api/auto-research/start` also accepts `direct_answer_enabled` (default false; both allowed outputs may then be false): the run ends with one plain-text model answer to the user's question, written when its first topic cycle finishes, at the runtime limit, or on `POST /api/auto-research/direct-answer/finish` (400 unless a direct-answer run is active). `GET /api/auto-research/direct-answer` returns `has_answer`, `writing`, and the newest `answer` record (question, answer text, reason, basis); status adds `direct_answer` (`enabled`, `state` pending/writing/ready, `reason`, `exploration_complete`, `created_at`) or null. Additive events `direct_answer_started` and `direct_answer_ready` carry IDs and counts, never the answer text; terminal reasons add `direct_answer_complete` and `direct_answer_failed`.

`POST /api/auto-research/start` also accepts `autonomous_director_enabled` (default false; 501 in generic mode, 400 with `direct_answer_enabled`) plus `director_no_progress_seconds` (1800 s to 7 days) and `director_resume_on_restart` (default false). `GET /api/auto-research/director` returns the Director state, decision history, and verified solution; `POST /api/auto-research/director/options` changes its no-progress time and optional `resume_on_restart`; `GET /api/auto-research/director/episodes` lists earlier episodes' retired sessions (episode, session ID, focus, and their brainstorms and papers in the shapes the current Stage tabs list, pruned papers, and proof summaries) and `GET /api/auto-research/director/episodes/{session_id}/brainstorm/{topic_id}` reads one of those brainstorms (404 for any other session; papers and proofs use the existing paper-history and proof-library reads); `POST /api/auto-research/director/control` takes `review_now`, `stop_after_episode`, or `cancel_stop_after_episode` (400 when not directing). Status adds `director` (state summary, including `prompts_started`: new episode prompts the Director started) or null; `/api/features` adds `autonomous_director_available`. Additive events `director_episode_started`, `director_review_started`, `director_decision` (decision, route changes, bounded progress assessment), `director_verification_failed`, `director_goal_solved`, `director_waiting` (`new_episode` false when the coming start resumes the current episode), `director_start_failed`, `director_review_failed`, `director_stopped` (`reason` `repair_required`, `repair_reason`, `episode`: direction ended until the user repairs and starts again; status adds `repair_reason`), with `director_episode_started.resumed` marking a resume of the same episode; terminal reasons add `director_new_episode`, `director_solved`, and `director_stopped_after_episode`.

`/api/chat-logs/*` (desktop only; every route answers 501 in generic mode and `/api/features` reports `chat_log_capture_available=false`): `GET`/`POST /settings` (`capture_enabled`), `GET /runs` (saved runs with call/check counts and size), `POST /export` (selected run folders plus the task ID, task bundle and optional final-proof hash, final proof text and submission ID; returns the ZIP name, SHA-256, size, counts, readiness, missing evidence and checks), and `GET /exports/{file_name}` (the ZIP). Hosted mode never writes full model conversations to disk.

`/api/system/restart` (desktop only; both methods answer 501 in generic mode and `/api/features` reports `save_restart_available=false`): `GET` returns the process `boot_id`, whether a restart can run now (`available`, `unavailable_reason`: only a launcher-started backend), `restart_pending`, a `plan` summary of what would resume (workflow label and each manual proof check), and the last resume's `restore` items (`resumed`/`failed`); `POST` with `{confirm: true}` answers 202 (`restart_id`, `boot_id`, `plan`; 400 without confirm, 409 when unavailable), then the backend closes normally and the launcher helper reopens it with a new `boot_id` (main rule 1e).

`GET /api/spend` (both modes, fast) reports the persistent spend meter: per-model tokens and cost from user-entered (or endpoint-supplied) prices per million tokens, today's cost, an optional daily target with pace, and the last 14 days; `POST /api/spend/settings` sets prices and the daily target; `POST /api/spend/reset` clears counts. `GET /api/token-stats` adds `spend`. The meter only reports; it never stops or slows work.

Autonomous terminal reasons also include recoverable `internal_error` (an unexpected error; `error_detail` is the exception type only) and `proof_stage_error` (a preserved proof-stage error). Desktop-only opt-in auto-resume (main rule 1c) adds Live Activity events `autonomous_auto_resume_scheduled` (`reason`, `delay_seconds`, `attempt`), `autonomous_auto_resume_started`, and `autonomous_auto_resume_failed` (`error_type`, bounded `error_detail`); generic mode never enables it.

The current contract includes typed durable Autonomous terminal/provider-repair state with provider route identity, bounded proof-truncation recovery, run-scoped candidate-list review activity, provider usage-limit cooldown/resume activity, nonfatal proof versus fatal workflow context-overflow activity, and process-local manual proof-run discovery/Stop/live-context controls. Manual proof-run terminal events and reconnect records expose bounded secret-redacted error summaries when available; clients use generic terminal reasons only as fallback. Proof context overflow durably stops Autonomous only when nothing in the round can reach the model; a single candidate's overflow sets it aside while siblings and later rounds continue. Manual proof runs have no Resume or Next Round REST authority and are not reconstructed after backend restart. Exact release chronology belongs in release notes, tests, and git history rather than this always-injected rule.

Provider recovery is provider-neutral: timed usage windows use stop-aware waiting with success-confirmed recovery (a user's Start/Stop/Clear forgets every cooldown and backoff and sends web-consumed `provider_cooldowns_cleared` {`reason`, `providers`, `reset_roles`, `message`}; only Save & Restart carries cooldowns over), while untimed spending/entitlement remains repair-required. HTTP Retry-After is a 429 throttle window, not a spending reset. `/api/cloud-access/provider-recovery/events` is the typed durable alias for provider notifications; the legacy provider-notifications route remains compatible.

Must remain capability-only. Must NOT expose per-user or per-instance state (e.g. whether an OpenRouter key or OAuth login is set).

`GET /api/token-calibration` (fast, in-memory) reports each measured model's token-count check: `state` (`measuring`, `matches`, `counts_more`), sample counts, verified `ratio`, whether it is `applied`, and configured versus effective context windows. `POST /api/token-calibration/settings` sets `adjust_enabled`; `POST /api/token-calibration/reset` discards one model's measurements or all. Both modes; measuring uses only token counts completed calls already return.

SyntheticLib lifecycle values are normalized fail-closed. Prelaunch backend
execution requires separate explicit local preview authority and remains unavailable
in generic/hosted mode; browser developer mode is presentation state only. The
SyntheticLib4 search corpus is backend-gated the same way before launch and is a
product capability in both modes after launch. Developer tooling (ledger status/
controls other than snapshot create and batch prepare, archive deletion,
authorization readiness) always needs local preview authority, even after launch.
The product-authority `POST /api/syntheticlib4/developer/legacy-port/migrate`
explicitly ports released-build proofs (desktop only, refused during active runs). Every route is covered by a route-inventory denial
test. The product-authority `GET /api/syntheticlib4/developer/trade-evidence` audit is read-only,
path-free, and metadata-only, and always reports `eligible_to_offer=false`. The
developer-tooling-gated `GET /api/syntheticlib4/developer/trade-ledger` status is read-only,
reports fail-closed ledger states by reason code, and always reports
`upload_enabled=false`. Its developer-tooling-gated controls (snapshot create and batch prepare use product authority) under
`/api/syntheticlib4/developer/trade-ledger/*` (entries, snapshot select/reconcile/
cancel, batch prepare/cancel, confirmed archive/reset or archive deletion) mutate only local metadata,
are denied in generic mode, never upload, and never claim server-side deletion.
The developer-tooling-gated `GET /api/syntheticlib4/developer/trade-authorization` readiness
is read-only and metadata-only, never creates identity or credentials, and always
reports `authorization_enabled=false` and `upload_enabled=false`.
Unhandled route errors return a generic 500 detail; handled 500s likewise carry a fixed message, never the exception text (which may name data-root paths), and keep the detail in the backend log.

Desktop canonical proof records may expose additive versioned local locator and
opaque client-proof identity fields. These derive only from canonical persistence:
the installation identity is independent of runtime instance/keyring namespaces,
stores own stable random IDs, manual archival preserves identity, and legacy records
without complete persisted identity remain unqualified until the explicit legacy-port migration. Root-copy/move mismatch
fails closed pending explicit desktop recovery. Hosted/generic mode must not create
proof-trade installation authority, and proof-search indexes remain derived consumers.
Proof and certificate records may expose persisted versioned compile receipts,
checked-source hashes, explicit imports, portable dependencies, and evidence
status. These derive from the actual successful Lean check; certificate reads
must never inspect the current workspace to invent historical toolchain evidence.
Legacy records remain readable; records stored by released builds (no client identity, compile receipt, or novelty receipt) gain identity only through the explicit, product-authority legacy-port migration, refused while any workflow or manual proof run is active. It mints a client proof ID/locator and a digest-bound legacy-port receipt (stored rank) without changing Lean source or inventing proof-time evidence; legacy ports need no compile or novelty receipt or complete portable dependencies, while new records still do. Hosted read/export remains Lean-free.

Every role config and start request carries an optional per-role temperature beside its reasoning effort (`temperature` on submitter/role/snapshot/competition/translation configs, `<role>_temperature` on flat Aggregator/Compiler/Autonomous/critique fields, `boost_temperature` on Boost enable/update requests, returned as `temperature` by Boost status and enable/update responses): `null` sends none, a number 0-2 is sent where the route accepts one. Beside it, an optional per-role Max call time (`max_call_seconds` on those configs, `<role>_max_call_seconds` on the flat fields; Boost has none): `null` is off, 60-86400 stops a longer role call and retries it. Beside every `supercharge_enabled` field sits a Supercharge Acceptance Depth (`supercharge_acceptance_depth` on those configs, `<role>_supercharge_acceptance_depth` on the flat fields; Boost has none): any integer of at least 1, default 3, the number of Validator-accepted successive answers a Supercharged role call needs.

Codex role reasoning uses existing `openrouter_reasoning_effort` request/snapshot fields with provider-aware validation: literal `max` is accepted only for registry-flagged providers (Codex, Kimi Code, Claude API, Amazon Bedrock, OpenAI-compatible, vLLM), while OpenRouter and Boost preserve their existing enums. Desktop Codex model metadata supplies supported reasoning levels; hosted OAuth unavailability remains unchanged.

Paper summary/detail responses expose canonical paper-only, proof-only, and combined
word/character metrics plus proof count. Existing `word_count` remains the combined
compatibility total. Rendered clients may collapse embedded proofs without changing raw
paper or export content.

## `/api/health` Endpoint

Richer readiness endpoint available in both modes. `/health` remains a minimal health check, while `/api/health` returns readiness plus slim instance/build metadata (`instance_id`, `generic_mode`, `version`, `build_commit`). `/api/features` is the full public build identity/capability contract.

## FastAPI Responsiveness Contract

GUI loads, hosted control-plane probes, and desktop status polling share the same FastAPI app as long-running MOTO workflows. Any code reachable from background research/proof tasks must preserve event-loop responsiveness:

- Do not run synchronous ChromaDB operations, large in-memory RAG scoring, Lean temp-file writes/deletes, workspace repair deletes, subprocess waits, or `time.sleep()` on the event loop.
- Use async subprocess APIs for external tools and `asyncio.to_thread()` for unavoidable synchronous filesystem, ChromaDB, or CPU-heavy scoring work.
- Status/health/capability/key-status endpoints must be fast-lane routes: return cached/in-memory state only and must not trigger ChromaDB scans, OpenRouter model-list fetches, large session-directory walks, or Lean workspace bootstrap. Cached build-identity resolution may perform a short git HEAD lookup; `/api/proofs/status` reports cached Lean bootstrap state and may retain the existing short timeout-bounded Z3 check.
- Do not paper over event-loop starvation with multiple Uvicorn workers unless coordinator state, WebSockets, and runtime memory have first been externalized; current singleton coordinators assume one backend process per instance.

## Embedding Strategy (Generic Mode)

FastEmbed by Qdrant — in-process ONNX Runtime using `nomic-ai/nomic-embed-text-v1.5` for hosted embeddings. The hosted image currently installs `requirements.txt` through `requirements-generic.txt`, so PyTorch-adjacent transitive dependencies from default-mode packages may still be present even though FastEmbed itself uses ONNX Runtime.

- Dependency in `requirements-generic.txt` (additive, not in main `requirements.txt`)
- `fastembed_provider.py` wraps the library; lazy-imported so default installs are unaffected
- If `generic_mode=True` and `fastembed` is missing: fail fast with clear error
- Batch query variant optimization: `_vector_search()` batches all query embeddings into one `get_embeddings()` call (benefits both modes)

## Dependency Handling

`requirements-generic.txt`:
```
-r requirements.txt
fastembed>=0.3.6
onnxruntime>=1.18.0,<2.0
```
Hosted image installs both files but does NOT run `playwright install chromium`; the Python Playwright package may be installed, but the hosted Chromium browser runtime is not.

## Frontend Serving (Generic Mode)

Sandbox is API-only. The MOTO React frontend is NOT served from the hosted sandbox. The Web Team builds their own frontend (website + dashboard + embedded MOTO UI). In default mode, the bundled frontend is served by Vite / static build as today.

## PDF Download

- Default mode: `POST /api/download/pdf` works via Playwright, but submitted HTML is untrusted; server-side rendering must sanitize/allowlist content, enforce PDF-specific size caps, disable JavaScript, and block external browser network requests
- Generic mode: backend returns `501` ("PDF generation unavailable in web mode. Use raw text download."); clients should prefer raw export or handle the backend unavailability response. `/api/features.pdf_download_available` reflects this backend capability, but the bundled desktop frontend may simply surface the `501` instead of hiding every PDF control.
- Web Team may implement client-side PDF in their frontend independently

## Secret Handling (Generic Mode)

- Desktop default: `secret_store.py` uses OS keyring, restored on startup
- Hosted generic mode: provider keys are env-injected at sandbox launch and/or set via proxied MOTO API routes. `secret_store` persistence is bypassed; keys live in sandbox memory only. Re-injection required after sandbox recreation.
- Generic-mode OpenRouter and Wolfram routes update runtime memory only; they do not write to or clear the desktop keyring.
- Provider credential candidates are authenticated without mutating active state. OpenRouter uses its authenticated key endpoint rather than the public model catalog; status distinguishes presence from validity. Desktop keyring replacement/deletion and OAuth token-bundle publication are transactional, while hosted credentials remain runtime-only.
- Generic mode persists API-call observability as bounded secret-redacted previews/metadata, never full prompt/response payloads, even if a full-payload environment flag is supplied. Previews may contain ordinary user or research text; redaction is pattern-based rather than a general PII/confidential-data filter.
- Control plane NEVER stores, logs, or persists user provider keys in its own database

## Data Persistence

- `backend/data/` is the default desktop working set
- ChromaDB is derived cache state, not authoritative research state. Windows desktop replaces prior-process Chroma state before the first native open and lazily rebuilds sources; hosted Linux retains persistent-cache behavior. One backend process holds an OS-backed lease for each active data root for its full lifespan.
- Hosted: `MOTO_DATA_ROOT=/app/backend/data` so Blaxel storage mounts to one unambiguous path
- Non-secret `runtime_settings.json` also lives under the active data root; it may persist runtime knobs, never provider keys or prompt/response payloads
- ChromaDB SQLite files stay on Blaxel sandbox storage (local file semantics required)
- SyntheticLib4 snapshots and unified proof-search indexes are data-root artifacts when implemented. They must be activated only after manifest/hash/index checks pass, and a failed refresh must leave the previous active snapshot usable.
- Sandbox recall/resume returns the same filesystem state; redeploy/recreate advances to the newest image
- Uploads: server-side enforcement of `.txt` and `.lean` UTF-8 text files only, 5 MB max, filename sanitization, path traversal rejection, and logical-filename deletion for user-cleared uploads

## Updater Policy

- **Authoritative update source**: GitHub `main` branch (not GitHub Releases)
- **Desktop**: launcher compares local build metadata against GitHub `main`. Remote update identity resolves from GitHub branch HEAD via the GitHub REST API, metadata uses the REST contents API instead of raw GitHub files, ZIP overlays write the resolved manifest after apply to avoid stale committed-manifest loops, and update notices are exposed via `GET /api/update-notice`; if no launcher notice exists, the running desktop backend may refresh the same notice at most every 4 hours while excluding only the current instance from active-instance auto-apply checks. Launcher auto-apply is only for clean `origin/main` git checkouts or ZIP/extracted installs with no launcher-managed instances still running. The backend `POST /api/update/pull` route has its own lighter git/ZIP update checks and should not be described as enforcing the full launcher preflight. ZIP updates preserve active data/log roots, instance storage, launcher state, env files, and keyring-related namespaces. A ZIP overlay that fails partway restores every file changed so far from its backups; the backups are kept if that restore fails.
- Desktop launcher/updater HTTPS must preserve hostname and certificate verification, honor explicit operator CA configuration, and use native Windows certificate-chain validation before the first update request with a verified standard-library fallback. Desktop launchers install frontend dependencies from the committed `frontend/package-lock.json`, using `npm ci` for fresh installs and non-destructive locked reconciliation for existing `node_modules`. User-machine launches use only read-only high/critical `npm audit` warnings and must not run `npm audit fix` / `--force`. Dependency remediation belongs in the tested maintainer/CI release flow with an updated lockfile. Windows Node.js bootstrap uses bounded `winget` source/package/scope fallbacks before manual-install guidance. Before enabling Lean/Mathlib, the launcher verifies Git and may install `Git.Git` through bounded winget scope fallbacks; successful execution, not installer status alone, is authoritative, and unavailable Git disables optional Lean proof support without blocking MOTO startup. After Python dependency installation, Windows must verify ChromaDB's native binding before service startup and may repair a missing architecture-matched Microsoft Visual C++ runtime through winget; successful re-import, not installer status alone, authorizes startup.
- **Hosted**: sandboxes do NOT self-mutate. Redeploy/recreate uses the latest approved `main`-derived image. Recall/resume keeps the existing image. Hosted `POST /api/update/pull` must return unavailable instead of attempting in-place update; `GET /api/update/pull-status` may remain the generic pull-task status surface and does not need a separate hosted-unavailable marker.
- **Build metadata**: `version`, `build_commit`, `update_channel`, and `api_contract_version` exposed via `/api/features`; git checkouts resolve `build_commit` from HEAD, GitHub-generated ZIP installs prefer `.git_archival.txt` export-subst commit metadata before the stamped local manifest, and the committed `main`-branch manifest lives at `moto-update-manifest.json`

## Canonical Runtime Baselines

- **Desktop release**: Windows (release-blocking); Ubuntu 24.04 LTS (validation target, separate launcher effort)
- **Hosted sandbox**: Debian/glibc via `python:3.12-slim`
- **Unsupported**: Alpine/musl (Python + ONNX + Chroma stack needs glibc)

## What Stays the Same (Both Modes)

All RAG pipeline logic, coordinator logic, prompt engineering, WebSocket routing, paper/brainstorm/outline memory management, ChromaDB usage, and REST route surface remain shared. Generic mode adds proxy auth and hides LM Studio options; proof execution routes may exist but must report disabled/unavailable capability unless the required runtime flags and toolchains are present.

## Integration Contract Rule

Any REST shape, auth contract, or WebSocket event change that affects the website must update **code, this rule, the live `/openapi.json` schema, and `api_contract_version` in `/api/features`** in the same approved `main` merge. The live backend's `GET /openapi.json` is the machine-readable REST schema contract.

User-facing Live Activity events retain their established event names and outer
`type`/`data`/`timestamp` WebSocket shape while carrying additive normalized activity
metadata. Model failures, retry waits, validator outcomes, and terminal lifecycle
events include stable event-instance identity across repeated attempts/rounds/subjects,
owning workflow/run/lifecycle scope, explicit classification, rendered bounded validator
feedback, and bounded secret-redacted normalized and legacy detail. Provider/API-error
events also carry structured route identity (workflow mode, role, model, provider, route
kind, OpenRouter configured/upstream host) plus a composed `route_identity` that the
rendered line shows once; legacy records without it render unchanged. Infrastructure
failures are not semantic validator rejections. Durable status/recovery hydration uses
the same normalized identity and must not duplicate an already observed terminal or
recovery item.
Fixed-duration retry events are emitted and durably recorded atomically with their
stop-aware wait; repeated chunks within one API-call retry episode keep one correlation
and distinct attempt identities, while separate calls receive separate correlations.
If retry-notification persistence fails, live delivery continues with an explicit
degraded-durability marker instead of claiming reconnect recovery.
Model-output contract activity is additive and route-identified: informational
`model_output_normalized` (each guarded repair applied), operational
`model_output_contract_failed` / `validator_output_contract_failed` (and Compiler
`compiler_warning` reason `model_output_contract_failure`, with `retry_attempt`), each
carrying a per-occurrence `event_id` so repeated failures stay distinct; operational
`validator_batch_interrupted` (internal batch error before any decision: `error_type`,
`batch_size`, restored submission IDs, never exception text or a contract stage); additive
`proof_framing_decided.unresolved`, and an errored `proof_check_complete` that adds
`error_kind`/`error_stage`/contract fields with a typed message naming item and field
(`proof_candidate_list_review_interrupted.error_kind` is `model_output_contract_error`,
`context_error`, or `internal_error`). Critique routes answer 502 with a sanitized detail
when the critique still breaks its contract after one retry.
A reply that reaches its output limit before any answer adds values to existing events
only: each resend (an Auto step-down, or an unlimited note-only resend when the effort
cannot be lowered) is a 0-second `provider_retry_cooldown` with reason
`reasoning_output_exhausted` whose `message` names the error and the lower effort or extra
try (one correlation per call, one `retry_attempt` per resend); when a resend fails or is
stopped and the cut-off goes back, one `model_output_contract_failed` with `contract_stage`
`output_limit`.

## Auto Top-p Translate (Both Modes)

Background translation of user-readable outputs, not a workflow mode. REST under `/api/translation`: `GET /status` (fast in-memory snapshot), `GET`/`PUT /settings` (settings include `modes`; a save preserves enabled/paused/`translate_all` and keeps `modes` when omitted), `POST /control` (enable, disable, pause, resume, retry, `translate_all`, `cancel_translate_all`), `GET /languages`, `POST /languages/probe`, `POST /documents` (register displayed documents, returns per-language status and translated parts when complete; optional `request: true` saves a user's translation request so the documents keep translating after the viewer closes), `POST /documents/lookup` (optional `viewing` refreshes viewing priority), read-only `POST /documents/progress` (each document's progress in every selected language; never registers, views, or requests it), and `DELETE /cache?confirm=true`. `GET /api/connectivity/status` adds `skills.auto_translate`. Status adds `modes`, `parallel_jobs_unlimited` (true when batch translation has no MOTO job limit, a desktop vLLM translator and validator), a `translate_all` block (requested, state off/preparing/translating/waiting, counts, message), per-language background pending counts, and a queue `background` flag. Document status rows carry translated/total units, a live queue position, and `requested`/`automatic` flags (user request; checked mode's current run). `GET /api/aggregator/results` adds `manual_database`. Web-consumed events: `translation_status_changed`, `translation_progress`, `translation_queue_changed`, `translation_attempt_accepted`, `translation_attempt_rejected`, `translation_attempt_kept`, `translation_part_finalized`, `translation_attempt_check_failed`, `translation_validator_contract_retry`, `translation_translate_all` (started/cancelled/finished), and the route-attributed `translation_repair_required`; provider retry activity carries workflow mode `translation`, and status `recent_activity` keeps route-attributed retry, credit-wait, and repair entries. Active rows carry `keep_count` and a `part_start`/`part_end` of 0 while the translator chooses its part; `translation_part_finalized` reports units that got their last confirmation (`finalized_units`, `accepted_count`, `keep_count`, `translated_units`, `total_units`); attempt numbers and `target_hash` are per document and language; `translation_repair_required` with `doc_hash` concerns only that document, which status also lists in `set_aside` and its document row explains in `waiting_reason`. Events carry IDs, counts, and bounded feedback, never translated text. Hosted mode accepts OpenRouter translator roles only, persists settings as non-secret runtime state, and keeps the translation cache under the active data root.

## Autonomous Proof Competition

Autonomous proof competition is default-off, scoped to its session/run snapshots and Autonomous-owned checkpoints, user/history checks, and child compiler rigor; Manual and LeanOJ behavior is unchanged. Ordered secondary formalizers receive isolated five-attempt budgets only after predecessor exhaustion, with per-model pipelining and serialized Lean/registration. Secondary route failures remain visible but do not stop the parent; cancellation, shared infrastructure, and post-Lean failures retain their existing authority. Durable session-scoped benchmark reports are independent of API logs and compare only shared actually-attempted candidates, separating interrupted outcomes and conditional rescue rates with evolving-context caveats. Authenticated report routes and the Completed Works Benchmarks tab expose these reports without adding work to health/status polling. User-triggered checks on Autonomous sources send the current settings' enabled secondaries in their request snapshot. Under competition, proof attempt events add `competitor_index` and `competitor_model`, and a secondary's attempts are distinct activity items from the primary's same-numbered attempts. Benchmark configured routes add an optional `temperature`; route fingerprints leave a blank temperature out so pre-upgrade checkpoints still resume. Benchmark records add outcome `integrity_rejected` (Lean-accepted code the integrity check refused: a completed loss, never verified or a rescue) and reports add its total. Records also add optional `target_match` (`matched`, `different_statement`, `unchecked`; whether a verified outcome proved the intended statement), `novelty_tier`, and `model_calls` (completed proof-writing calls; Supercharge counts every call the role made for the answer), fill `input_tokens`/`output_tokens` and `context_revision` (a proof-set revision or `base_prompt_only`) when known, and reports add `secondary_rescues_matched`; null always means not recorded, never zero.

## Proof Integration Contract (Builds 1-6, optional, gated off by default)

Lean 4 and SMT behavior is gated by runtime flags. Effective `lean4_enabled` is the conjunction of immutable process toolchain availability and the durable user preference; persisted settings and runtime APIs cannot override unavailable Git/Lean/Lake capability. Proof status exposes availability, preference, effective state, a bounded unavailable reason (including desktop `lean_workspace_path_too_long`), and a failed workspace's kind and in-place retry availability. An unusable workspace stops the owning workflow with the `lean_workspace_repair_required` WebSocket event or terminal reason and a resumable checkpoint. `lean4_lsp_enabled` gates only the optional persistent LSP optimization, and `smt_enabled` gates Z3/SMT hint generation. All three default false; when disabled they must not invoke their corresponding proof toolchains, spend proof-model calls, or block workflows. Hosted sandboxes ship with them disabled.

- **Hosted image stays Lean-free and Z3-free.** No Lean toolchain, no `z3` binary, and no Python wheel for either is permitted in `Dockerfile`, `docker/entrypoint.sh`, or `requirements-generic.txt`. Proof features are desktop-opt-in only for the current contract.
- **Lean 4 remains authoritative** for every stored proof. The `Lean4Result` contract is unchanged by SMT; SMT (when enabled) produces tactic hints consumed by the formalization agent, never a standalone proof artifact.
- **Lean workspace startup is lazy and single-flight.** Backend startup, settings changes, and proof-status reads never bootstrap Lean. A committed proof-capable workflow/check may start preparation without awaiting it; only actual Mathlib/Lean-dependent work waits on the shared bootstrap, while workflow Start and proof-run queue responses remain immediate.
- **Subprocess fallback must keep working** when `lean4_lsp_enabled=False`. LSP is a latency optimization, not a replacement.
- **Proof routes under `/api/proofs/*`** are additive to the hosted REST contract. Stored proof list/detail/library/certificate records expose stable run/prompt provenance, display novelty, independent novelty tier/reasoning, exact-duplicate proof/run provenance, and versioned canonical theorem/Lean hashes, plus optional `hypothesis_status` (`unconditional`, `shown_live`, `unverified`, `reduces_to_solved`, `contradictory`, `unclassified`), `hypothesis_status_reason`, and `hypothesis_probe` (the Lean hypothesis check: `contradictory`, `not_shown`, `not_applicable`, `unavailable`). Legacy records receive safe response-time defaults without mutation. Read routes remain available without Lean; `POST /api/proofs/check` and `GET /api/proofs/runs/by-source` accept desktop-session `{session_id}:{topic_id}` brainstorm sources like `{session_id}:{paper_id}` history papers, plus `source_type="proof_set"` with `{session_id}:{category}` (one session's verified proofs in a Proof Library category; records it stores carry that source type); current versus archived manual scope and Lean-gated dependency/check routes retain their existing behavior. The current-store proof routes (list, novel/known, detail, certificates, master-proof, novelty-group, dependencies, graph, Mathlib dependents, single and bulk live-context) and `GET`/`DELETE /api/auto-research/brainstorm/{topic_id}` accept an optional Autonomous `session_id` (an earlier session folder; 404 when missing, 400 for manual scope; empty or active means the active store), `GET /api/proofs/library/{session_id}/{proof_id}` returns the full record with `lean_code`, and `proof_live_context_updated` carries `session_id`. Proof status and settings expose the desktop proof-kind runtime settings (`proof_single_shot_enabled` / `proof_master_proofs_enabled`, updated through optional `single_shot_proofs_enabled` / `master_proofs_enabled`; turning both off is a 400). Proof-run activity carries a per-run `proof_run_activity_sequence`; `GET /api/proofs/runs/{proof_run_id}/activity` replays the bounded process-local journal so reloaded, resumed, or newly opened tabs recover missed Live Activity once (manual Aggregator runs use their durable event log instead). `proof_run_round_complete` carries `round_outcome` (`completed`, `error`, `fatal_stop`); only a completed round reports a candidate count or an automatic next round. A proof check that ends on an error sends `proof_check_complete` with `had_error: true` and is never shown as completed.
- **LeanOJ routes** are additive to the hosted REST contract: start (which resumes matching saved progress when available), stop, status, clear, skip-brainstorm, force-brainstorm, master-proof draft/edit summaries, current-run proofs, historical completed-run proof-library endpoints, and current/archive novelty-group JSON exports live under `/api/leanoj/*`. `GET /api/leanoj/library` excludes the currently loaded run; that run is exposed only by `GET /api/leanoj/proofs`. Group exports resolve a complete finite same-run member set or fail without mixing runs.
- **Creativity Emphasis Boost** is an optional developer-gated start-request field (`creativity_emphasis_boost_enabled`) for Aggregator, Autonomous Research, and LeanOJ; accepted/rejected brainstorm WebSocket payloads may include `creativity_emphasized`, and prompt-budget overflow falls back to the normal prompt for that slot.
- **Pruned Stage 2 paper routes** are additive: pruned papers are removed from model context/RAG but remain downloadable under `/api/auto-research/paper-history/pruned*`; hard deletion is limited to explicit delete-all-pruned endpoints. `GET /api/auto-research/brainstorm-history` lists every session's brainstorms (legacy included) with `session_id`, `history_id`, and `user_prompt`.
- **Bulk paper/proof pruning routes** provide checkbox-driven all-or-none mutation. Paper identities remain session-qualified. Proof batches use one authoritative proof-set revision plus per-occurrence run/artifact fences; user reasons are optional and automatic semantic-prune reasons remain required.
- Bulk mutation publication is cancellation-safe and storage-scope serialized. Paper rollback touches only selected transaction paths, and process-current RAG eviction is fenced to the same active session generation.
- **WebSocket progress events** for LeanOJ, compiler critique, provider/OAuth failures, and proof workflows are part of the web-surface contract only when consumed by the hosted wrapper or frontend. Keep them descriptive and stable enough for UI state, but avoid treating every internal progress notification as a permanent rule-level invariant. Actual provider/API retry waits and provider/API-error events emit additive scoped live activity with route identity (workflow mode, role, model, provider, route kind, OpenRouter configured/upstream host, composed `route_identity`), attempt, cooldown duration, and bounded secret-redacted provider error detail when available, while preserving existing provider, proof, usage-limit, and free-model events. OAuth provider failures tell desktop users to reconnect the provider in OpenRouter/OAuth after unrecoverable auth/model-call failure; provider max-output truncation before usable Lean code should appear as a failed proof attempt, not as an unrecoverable provider failure. Autonomous proof checkpoint progress events may include `proof_round_index` and `proof_max_rounds`; post-Lean novelty review exposes safe start activity before classification; `proof_verified` must only emit after proof registration/reuse and include `proof_id`; `proof_integrity_rejected.category` adds `forbidden_axiom_dependency` and `axiom_audit_blocked` (kernel axiom audit) and `forbidden_proof_shortcut` (pre-Lean source scan); proof novelty and duplicate-registration result events include `novelty_tier` and `novelty_reasoning` for live activity display, plus the same three hypothesis fields. Manual proof events must remain isolated from autonomous proof activity/notifications/graphs unless event payloads become explicitly scoped; `POST /api/proofs/check` provider activity uses workflow mode `manual_proof_check` (not the concurrently active workflow), and its provider retry events carry run-scoped `source_type`/`source_id`/`proof_run_id` so clients route them to the source's owning feed.
- **Wolfram Alpha activity**: additive web-consumed `wolfram_tool_used` reports one role answer that checked calculations with Wolfram Alpha (role route identity, `query_count`, `max_calls`, `message`; a manual proof check's row adds its source fields). It never carries query or result text. Paper construction keeps `compiler_wolfram_call`.
- **Proof model on proof activity**: proof-stage, compiler-rigor, and LeanOJ proof events add `proof_model` (the model doing the proof work; a competing model's own ID under competition), and proof-stage events also add `validator_model`; every Live Activity proof line shows it once, like brainstorm submitter lines (Validator decisions name the Validator model).
- **Master proof progress** is one additive web-consumed event, `master_proof_progress`, with a `kind` (scaffold accepted, attempt started/failed, sorry closed/expanded, scaffold change review/accepted/rejected/unreviewed, completed, failed, waiting for another check building the same master proof), the obligation, attempt, open/closed counts, a rendered `message`, and bounded feedback. It never carries Lean source. A verified master proof then emits the usual proof events. Candidate-list review-started and candidates-found events add `master_proof_count` so a list of separate master proofs is not read as one proof's steps; candidates-found adds `resumed_master_count` (unfinished master proofs continued from saved state, not counted in `approved_count`). `POST /api/auto-research/start` accepts optional `proof_selection` (a proof role that selects proofs in Autonomous proof checks; null = Rigor & Proofs selects).
- **Master proof records and export**: proof list/detail/library records add `proof_kind` and, for a master proof, a `master_proof` build summary (steps, attempts). `GET /api/proofs/{proof_id}/master-proof` and `GET /api/proofs/library/{session_id}/{proof_id}/master-proof` return one JSON bundle (full Lean file, solved template, each step's verified declaration, supporting declarations); they are Lean-free reads and 404 for an individual proof. Proof certificates carry the same `proof_kind` and `master_proof` summary. The web-consumed `master_proof_context_expanded` event reports a model viewing any outlined verified proof (role route identity, `proof_kind`, outcome, kept declaration names, context moved or removed, which may name `assistant`; `master_proof_id` holds the `pf_` prompt handle of any proof); it never carries Lean source. The master-proof bundle's `solved_template` outlines every declaration one layer deep. Proof-search record `metadata` adds `proof_kind`, `master_proof_root_name`, and `master_proof_step_names` for master proofs; the latest Assistant pack's results (REST and `assistant_proof_pack_updated`) carry `proof_kind` and, for master proofs, those names (names only, never Lean source).
- **Proof exports stay text-based**: each proof retains its individual `.lean` source and JSON certificate; a group-scoped novelty rank additionally exposes a separate JSON bundle containing the finite cited same-run proof occurrences and combined claim in Autonomous, Manual, and LeanOJ current/history views. Every member exposes its group-anchor backlink without replacing its independent standalone rank, so the same bundle is downloadable from any member. Group-ranked prompt context is atomic and never presents one member as owning the group tier. No binary-only proof artifacts.
- **Proof runtime config snapshot** (`ProofRuntimeConfigSnapshot`) is persisted via `research_metadata` and may also be supplied directly on manual `POST /api/proofs/check`; required state is `lean4_enabled=True` AND either a stored or request-provided snapshot. The snapshot has an optional `selection` slot (the model that selects proofs; blank = the proof-solving slot). That request may add `proof_model_override` (one proof role replacing only the snapshot's brainstorm/paper proof-solving slots for that run), `selection_model_override` (replacing only its selection slot), `validator_model_override` (replacing only its validator slot), `restart_master_proofs` (default false: the run's first round attempts only the most recent stopped check's unfinished master proofs; true closes them and starts fresh), and, for `loop_with_pruning`, `no_discovery_round_limit` (default 10; 0 = no limit, reported as null on the run), and `max_parallel_candidates` (Concurrent Proof Attempts for that run only; null keeps the saved setting, 0 = no limit).
- **SyntheticLib4 / MOTO proof search** is additive proof-history/corpus navigation. The shared `search_lean_proofs` tool adapter returns bounded retrieved proof context and provenance; it must not bypass MOTO's proof registration, Lean/integrity gates for MOTO-generated artifacts, or existing proof-runtime disablement in hosted generic mode.
- **Proof-search navigation routes** include `POST /api/proof-search/reindex`, metadata-only latest Assistant pack retrieval, and bounded paginated Assistant support lineage. Detail hydration remains corpus-toggle-aware and may use canonical `search_id` plus optional `session_id`/`run_id`.
- **Assistant memory-support role** is an additive workflow/settings surface. It is one shared non-blocking LLM role per workflow surface, not a per-lane submitter clone; validators never receive Assistant context and parent workflows never wait for it. Assistant may provide up to 7 verified proof supports, reuse useful packs for two eligible receiver reads before refresh, and skip true no-external-history targets with `assistant_proof_memory_unavailable` because it only performs proof-memory retrieval for now. Durable cooldown is keyed to stable run scope, grouping transient task IDs/roles while keeping real source/session IDs separate; it emits internal `assistant_proof_memory_cooldown` during zero-useful or stagnant backoff and internal `assistant_proof_memory_shutdown` only when repeated zero-useful retrieval disables retrieval for the run scope. Stagnant same-pack retrieval must not shut down. User live activity should not show skip/backoff/shutdown turns; show normal Assistant retrieval summaries and explicit Assistant model-output failures. Session History Memory disabled disables Assistant and prevents stale pack injection. REST/WebSocket/profile schema additions for Assistant require this contract, `/openapi.json`, and `api_contract_version` to update in the same merge.
- **Progressive Solution Path** is one run-scoped advisory artifact for Manual Aggregator→Compiler, Autonomous, or LeanOJ. It exists from run start (no activation event; `acceptance_count` is informational) and is shown empty until a plan is approved. Only semantic validators (plus the 24/7 Director's review decision) originate optional material proposals, including a clear (an approved clear leaves an empty plan at a new revision); Main Submitter 1 review is exact-role-routed, serial, transactional, and non-blocking. `GET /api/workflow/solution-path` exposes fast typed ownership/lifecycle/queue/repair state, and each step's optional `evidence` (`ref`, `kind`, `strength`, `title`, `verified` = machine-checked, `carried` = from an earlier Director episode; filled by code from stored items); authenticated `POST /api/workflow/solution-path/resume` explicitly retries one repair-required proposal using run ID, proposal ID, and lifecycle generation. Compact path events carry run/generation identity and no raw model output. Stop/crash preserves state; generation-serialized Clear/new-run is the only reset.
- **`api_contract_version` bumps** apply the same way to proof additions as to the base contract: any proof REST shape or web-consumed event added or changed after the currently stamped contract revision must bump `api_contract_version` in code and the committed manifest in the same merge.

## Hosting Ownership

Intrafere operates the service providing back-end with Blaxel.
