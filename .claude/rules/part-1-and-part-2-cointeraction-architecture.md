---
description: Unified Aggregator-Compiler interaction model, workflow exclusivity, and shared controls
---

## The Unified Mode Design:

 This describes additional architecture for the synergy between the part 1 database aggregator tool and part 2 aggregator-compiler tool. Both modes operate identically in default and generic deployment — the only difference is provider availability (see `hosted-web-contract.md` for details on generic mode).

 NOTE: This is a continuously-running program that does not stop itself; the user selects one top-level workflow mode to run and turns it off when desired. There is no "solution stop token" as in normal AI solution generation.
 
 
 ## Aggregator start-up workflow
1.) The aggregator runs initially with no compiler running.
2.) The compiler does not begin running until the user starts it manually, and current code enforces that Aggregator, Compiler, Autonomous Research, and LeanOJ Proof Solver are mutually exclusive top-level modes. Aggregator can run on its own without any compilation.

## GUI Design

The user should be able to save any mid-way progress of the aggregation database and the current compilation results separately as the program is still running.

The live-constructing aggregation results should be viewable in one tab and also a save function that allows the user to save the whole current aggregation database to a .txt file. This aggregation database should be viewable in rea-time as the aggregation submittors write it.

The live-constructing compiler-written paper should be viewable in one tab and also a save function that allows the user to save the whole current paper (with its outline) to a .txt file. This paper should be viewable in real-time as the compiler constructs it.

Manual mode prompts are durable run state. Aggregator and Compiler prompts must persist across stop, crash, restart, and repeated continue/start cycles, and must only be cleared by the explicit user clear/reset action for that mode. Empty/default startup state must never overwrite a previously saved prompt.

**Generic mode frontend note**: In generic mode the MOTO sandbox is API-only — the React frontend is served by the Web Team's separate website, not from the sandbox. The frontend calls `GET /api/features` on mount and hides LM Studio UI options when `generic_mode=True`. All other frontend functionality is identical.


## Autonomous Research Mode (Part 3) - User Controls

**Manual Paper Writing Trigger**: During active brainstorm aggregation (Tier 1), the user can manually force transition to paper writing by clicking "Skip AI Autonomy" in the UI. This bypasses the automatic completion review and allows the user to act as a special submitter reviewer, deciding when the brainstorm is sufficient for paper compilation.

**How it works**:
- Button appears in the brainstorm status section only when tier1_aggregation is active
- Requires confirmation before executing (prevents accidental clicks)
- Stops the brainstorm aggregator immediately upon confirmation
- Marks brainstorm as complete
- Transitions to paper compilation workflow (Tier 2) with all selected reference papers
- Does NOT run completion review (bypassed entirely - user decision is final)

**API Endpoint**: `POST /api/auto-research/force-paper-writing`

**Use Case**: User may have domain knowledge that the brainstorm has explored sufficient territory before the automatic 10-acceptance interval, saving time and allowing manual control over the autonomous workflow.

## Hierarchy / Parent Action Precedence

Parent workflow actions override child agents immediately. Manual paper writing, forced Tier 3, LeanOJ forced final solving, and final selection phases must stop or fence off any lower-tier brainstorm/topic/path workers before continuing. Never allow stale child outputs to change phase after a parent action has taken ownership.

## Multi-Submitter Architecture (Aggregator and LeanOJ)

**Distinction**: Multiple submitters are available for the Aggregator (Part 1 and Part 3 brainstorm aggregation) and LeanOJ topic/brainstorm phases. The Compiler (Part 2) uses a fixed single-submitter sequential Markov chain workflow.

### Aggregator Multi-Submitter (Part 1 & Part 3)
- Configurable 1-10 parallel submitters (default: 3)
- Each submitter can have its own model, context window, and max output tokens
- Enables multi-model exploration of different solution basins simultaneously
- Ordinary Aggregator submissions are domain-general and pursue the strongest credible, genuinely novel solution to the exact objective. Validators apply claim-type and domain-appropriate rigor; mathematics and formal proof remain first-class when relevant but are not a universal output form.
- Each role sends its own temperature (none by default, so the model's default applies); only extra copies of the same model among submitters are spread from it (Per-Role Temperature in `api-key-controls.md`).
- Developer-enabled Creativity Emphasis Boost adds an optional creativity prompt block every fifth valid submission slot per Aggregator submitter, including Autonomous topic/title mini-aggregators and Tier 1 brainstorm aggregators; it does not alter validators or scheduling, and it is skipped for that slot if the extra block would overflow the configured context budget.
- If all submitters and the validator are configured with the same LM Studio model ID, the Aggregator uses single-model sequential mode; a shared model on any other provider keeps the parallel workflow. Exception: when LM Studio reports multiple loaded same-base numeric `:#` instances for that model, submitters may run in parallel and `lm_studio_client` routes each independent call to an idle sibling instance, else the least-loaded one, while the validator remains ordered.
- Single validator maintains coherent Markov chain evolution for database alignment
- UI labels: "Submitter 1 (Main Submitter)", "Submitter 2", "Submitter 3", etc.
- "Copy Main to All" button for quick configuration

### LeanOJ Topic/Brainstorm Multi-Submitter
- Configurable 1-10 parallel submitters generate initial topics and brainstorm ideas
- One validator batch-validates up to 3 completed topics or submissions at a time; initial topics must be broad locked foundation questions for the whole LeanOJ solution route, not narrow lemma/tactic/repair targets
- Topic/brainstorm submitters that are extra copies of the same model are spread from its temperature like Aggregator submitters; every other LeanOJ role sends its own temperature (none by default).
- Developer-enabled Creativity Emphasis Boost adds the same optional creativity prompt block every fifth valid queued initial-topic or brainstorm submission per LeanOJ submitter; accepted/rejected activity carries `creativity_emphasized`, and overflow falls back to the normal prompt for that slot.
- No round-robin/serial submitter awaiting; a hung submitter must not block other submitters or validation

### Compiler Single-Submitter (Part 2)
- Fixed sequential architecture (NOT multi-submitter configurable):
  - **Writing Submitter**: Handles domain-general outline creation/update, construction, and review directed at the exact objective with domain- and claim-type-appropriate rigor. During construction, may invoke the Wolfram Alpha tool up to 20 times per submission when `system_config.wolfram_alpha_enabled=true` (other roles: `api-key-controls.md` Wolfram Alpha tool).
  - **Rigor & Proofs Submitter** (legacy `high_param_*` fields): Handles all proof-solving submitter work, compiler rigor mode, Lean formalization, theorem placement, and post-body critique/self-review generation. Rigor is the **Lean-4-verified-theorem flow**: impact-first prompt-relevant discovery → up to 5 Lean attempts → independent novelty judgment without private history → silent cross-run canonical duplicate overlay → placement. Existing-paper claims may attempt inline placement; extension-derived theorems are appendix-only and inline failures fall back there. Every verified occurrence is stored; only independently prompt-novel non-duplicate tiers enter highest-priority injection, while `duplicate_novel` remains searchable.
- Ordinary post-body critique and semantic validation follow the same domain-general exact-objective standard. Mathematics, theorems, proofs, and LaTeX are first-class when relevant rather than mandatory for every paper; dedicated theorem discovery/formalization, Lean placement/checks, structural markers, and Wolfram behavior are unchanged.
- Sequential Markov chain workflow (only one submission at a time)
- Each compiler role has its own model, context, and max token settings (separate from aggregator)
- UI shows Validator, Writing Submitter, Rigor & Proofs Submitter, and Assistant settings; standalone Critique Submitter settings are deprecated aliases of Rigor & Proofs.

**Why Single Validator?**: Multiple validators would cause divergent evolution of the database, breaking the coherent Markov chain required for solution alignment. The single validator ensures all submissions are evaluated against the same evolving database state.

## Assistant Proof-Retrieval Role

Aggregator, Compiler, Autonomous Research, and LeanOJ expose one shared `Assistant` LLM model role per workflow surface for non-blocking verified Lean proof-history retrieval. Assistant is not a submitter, validator, proof checker, workflow phase, or per-lane clone. Eligible main roles may consume the latest up-to-7 verified proof pack opportunistically, and useful packs are refreshed only after two eligible receiver reads; validators and dedicated critique phases never receive Assistant context. The configured Assistant LLM owns live pack selection, parent workflows never wait on it, and no-history targets are skipped because Assistant only performs proof-memory retrieval for now. Durable cooldown is run-scoped across transient task IDs/roles while preserving real source/session separation; zero-useful retrieval can shut down for the current run, while stagnant same-pack retrieval only backs off. Live activity should show normal Assistant retrieval result summaries and explicit Assistant model-output failures, not skip/backoff/shutdown turns. Retrieved supports are advisory: receivers must judge relevance, ignore unrelated supports, and never let Assistant packs redirect or mathematically reinterpret an unrelated goal, broaden candidate eligibility, replace targets, or alter phase decisions. Returning no proof support is valid. The WorkflowPanel Assistant Memory Bank may display the latest metadata-only support pack as novelty-colored clickable proof-history tiles. Built-in/default profiles copy Assistant settings from the primary Validator; if Session History Memory is disabled, Assistant is greyed out and does not run.

Assistant candidate fusion excludes occurrences carrying the persisted standalone exact-duplicate-emphasis purpose, while ordinary `duplicate_novel` occurrences remain eligible. Group-scoped novelty anchors are excluded before final support selection until complete-group atomic hydration is available, so they cannot consume pack capacity or deduplication slots. Cached/latest/stale/OAuth-cooldown packs are policy-versioned and re-filtered per occurrence, preserving a mixed fused support when any eligible occurrence remains. The fused pool is capped at at most 64 before deterministic reduction to 21; the normal configured-provider path makes at most one non-Supercharged Assistant selection call for up to 7 supports, while unavailable/no-history/no-candidate/cooldown paths may make none. Live activity must not imply exactly 64 candidates were reviewed.

## Additional Traits Shared Between Aggregator-Submitters and Compiler-Submitters

- The JSON of aggregator-subbmiters and compiler-submitters should include a "reasoning:" request below its "submission:" line. (This forces the submitter to explain the thoughts behind there reasoning and can also reveal deception for additional context for the validator.)
- MOTO conversational retries must preserve useful failed-output context, but never raw provider/model transcript text. Any assistant replay or reusable feedback/memory excerpt must be sanitized to remove known private thought/channel/control transport scaffolding first while preserving visible mathematical/Lean syntax such as `<|` and literal marker text inside JSON/string content. Parser error strings sent back to models must not include raw output excerpts. Exact tool-call assistant/tool protocol turns are the only exception.
- Rolling model-visible feedback is a newest-first-preserving projection of durable
history: include at most five whole chronological entries, remove only the oldest one
at a time after rebuilding and counting the complete prompt, and stop through the
existing context-overflow lifecycle if the newest entry still cannot fit.

## API Call Output Notes (User-Configurable)
- **All `max_tokens` limits are user-configurable via GUI settings** (like context window sizes). Users can adjust these per model role based on their specific models' capabilities.
- **OpenRouter GUI auto-fill**: When an OpenRouter model is selected, the UI auto-fills context window from the model-level `context_length`. Max output tokens use `min(20% of model context_length, endpoint max_completion_tokens)`: auto provider mode filters weak/low-cap endpoints and uses the smallest remaining capable endpoint cap, while an explicit host selection uses that host's largest exposed endpoint cap.
- Context windows and max output tokens must come from explicit user/provider settings for every role; runtime code must not inject hidden 131K/25K fallbacks.
- GUI copy may recommend large values for reasoning models, but recommendations must not override user settings.
- Settings are passed through API routes and stored in `rag_config` (aggregator) and `system_config` (compiler)
- **CRITICAL**: `system_config.compiler_*` settings (context windows, max output tokens) are the single source of truth for all compiler modules. ANY code that creates a `CompilerCoordinator` MUST write its context/token settings to `system_config` BEFORE init. The manual `/api/compiler/start` route does this; autonomous mode (`autonomous_coordinator.py`) must do it explicitly before each `CompilerCoordinator()` creation.
- Reasoning models (e.g., those with `<think>` tags or separate `reasoning` fields) may use significant tokens on internal reasoning before generating JSON output

## Other Notes

IMPORTANT: When a submitter's JSON does not work, reject the submission and send the content and the JSON-failure reason to that submitter's local failure feedback memory. When the validator's own output breaks its contract, that is operational: bounded retry, then re-validate or requeue the same submission with operational activity, never a rejection or submitter feedback.