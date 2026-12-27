---
description: Compiler architecture, paper construction phases, validation, RAG, and Lean rigor flow
---

Main Architecture layout/design of the distillation/compiler portion of the two-part aggregation-distillation LLM workflow.

## Workflow Compiler Note
Compiler runs independently from aggregator (manual start via API only). Strict Markov-chain: one active compiler role submits at a time, waits for validation/result handling before resuming. Only 1 submission in queue at a time.

## Progressive Solution Path

Compiler continues the one durable manual-run Progressive Solution Path owned by Aggregator; compiler paper acceptances never create a second owner. The path is shown from run start, as empty until a Main Submitter 1-approved revision exists; the bounded canonical plan is optional advisory direct context for relevant solving and semantic-validator prompts and may be ignored for a better route. Only existing Compiler semantic LLM validators may optionally propose material route/goal/evidence/meaningful-step updates, or clearing the path, in their normal JSON; this extension is parsed separately and cannot invalidate or change the paper decision. Exact-string checks, marker repair, Lean/tool/integrity results, submitters, and other deterministic checks never originate proposals. Dedicated exact-Main-Submitter-1 review is asynchronous, serial, and transactional; Stop/Start preserves state, while manual Clear deletes/resets the active path separately from proof-run archival.

After backend restart, manual Compiler reconstructs that persisted manager from the durable Aggregator prompt/run identity and the latest available Main Submitter 1 configuration. A manual clear deletes only the active manual run's solution-path state.

## Compile/Distillation Tool Outline

Reads aggregator database + user prompt, distills into a single coherent paper. Runtime roles are Writing Submitter, Rigor & Proofs Submitter (legacy `high_param_*` fields), Validator, and optional Assistant. Main construction/rigor remains sequential; post-body critique generation is performed by Rigor & Proofs while critique validation/cleanup remain Validator-owned.

Aggregator/brainstorm database material is high-priority optional source context, not a mandatory checklist. Compiler submitters may selectively use, synthesize beyond, or depart from database material when that better serves the user's prompt and remains rigorous. Validator must not reject solely for selective non-use of database material.

Ordinary outline, construction, review, post-body critique, and semantic-validation work is domain-general, attacks the user's exact objective, and applies rigor appropriate to the domain and claim type. Mathematics, theorem discovery, proofs, and LaTeX remain first-class when relevant, not universal admission requirements; dedicated theorem discovery/formalization, Lean placement/checks, marker handling, and Wolfram behavior remain unchanged.
Compiler outlines and sections should use the normal paper/report length appropriate to the subject and avoid redundant rigor, repeated caveats, or standalone verification/governance sections unless they carry a distinct necessary part of the answer.

**Context Anchors**:
- **Paper Anchor**: `[HARD CODED END-OF-PAPER MARK -- ALL CONTENT SHOULD BE ABOVE THIS LINE]`
- **Outline Anchor** (two lines): `[HARD CODED BRACKETED DESIGNATION THAT SHOWS END-OF-PAPER DESIGNATION MARK]` then `[HARD CODED END-OF-OUTLINE MARK -- ALL OUTLINE CONTENT SHOULD BE ABOVE THIS LINE]`

**Section Placeholders** (paper only):
- `[HARD CODED PLACEHOLDER FOR THE ABSTRACT SECTION - TO BE WRITTEN AFTER THE INTRODUCTION IS COMPLETE]`
- `[HARD CODED PLACEHOLDER FOR INTRODUCTION SECTION - TO BE WRITTEN AFTER THE CONCLUSION SECTION IS COMPLETE]`
- `[HARD CODED PLACEHOLDER FOR THE CONCLUSION SECTION - TO BE WRITTEN AFTER THE BODY SECTION IS COMPLETE]`

Placeholders and theorem appendix brackets are STRUCTURAL MARKERS ONLY. The compiler prompt must show the same marker-bearing paper that validation/apply uses. Models should use editable prose for `old_string` anchors; protected markers must not appear in insert/delete anchors. Replace targets may be trimmed if a protected marker is accidentally included as trailing context. Generated content (`new_string`/`content`) must not include markers — any that appear are stripped before validation.

**Marker Integrity System (Automatic Repair)**:
Before every `_pre_validate_exact_string_match()`, system calls `paper_memory.ensure_markers_intact()` (or `outline_memory.ensure_anchor_intact()` for outline_update). If markers were missing, they are added and document is re-fetched before validation. Mode-aware: paper operations check placeholders + anchor; outline operations check outline anchor only.

**Outline is ALWAYS fully injected (never RAGed)** into all compiler mode prompts.

**Provider Selection**: Each visible compiler role (Validator, Writing, Rigor & Proofs, Assistant) can independently use LM Studio, OpenRouter, or desktop-only cloud providers such as OpenAI Codex OAuth, xAI Grok OAuth, or a Sakana Fugu or Kimi Code API key with optional LM Studio fallback for cloud providers (default mode). Deprecated `critique_submitter_*` request fields are compatibility aliases for Rigor & Proofs. OpenRouter keeps optional host-provider selection. In generic mode, all roles use OpenRouter only; LM Studio/OAuth options are hidden or unavailable. Built-in/default profiles set Assistant equal to the primary Validator unless the user edits it.

**Assistant memory support**: When Session History Memory is enabled, compiler/manual writer uses one shared `compiler_assistant` role, not one per lane. It retrieves verified Lean proof history only; supports are optional and cannot redirect or mathematically reinterpret an unrelated writing goal. It provides up to 7 supports, never blocks progress, and refreshes after two receiver reads; every fresh or cached/latest/stale reuse excludes the requesting stable run/session and an emptied reused pack falls through to retrieval. Durable run-scoped cooldown behavior, failure visibility, and validator/critique exclusion remain unchanged.

**Allowed Outputs**: Single Paper Writer start requests include `allow_mathematical_proofs` and `allow_research_papers`; at least one must be true. Both true preserves today's paper-writing plus optional proof behavior. Mathematical Proofs defaults off for new users only; a saved choice is kept. Its arrow expands the shared proof options (single-shot/master proof kinds and Concurrent Proof Attempts), the same durable proof runtime settings as Autonomous. The Mathematical Proofs checkbox is the user-facing proof-output enable path and must not imply proof work when Lean is unavailable; proofs-only starts should reject clearly if Lean is disabled/unavailable. Papers-only suppresses rigor/save-time proof work for that run. Proofs-only runs proof verification over the current Aggregator database instead of compiling a paper, exposes running/stoppable status while the background proof check is active, and remains separate from developer-mode Creativity Emphasis Boost. Manual writer proof output (rigor proofs, save-time checks, proof-only checks, and "Search For More Mathematical Proofs") stores in the active manual proof database and appears as a flat per-proof list in the Manual Mathematical Proofs tab, not in the autonomous session proof tab/activity/graph. Archived manual runs are grouped by run/prompt in the separate Completed Proof Works history tab; only historical prompt headers are bounded previews, while proof content remains complete. Manual Aggregator/Compiler clear actions archive the active manual proof database into manual proof-run history, reset active proof context to empty, and remove the manual Aggregator proof appendix when needed, so old proofs never seed a new manual run; clears are rejected while manual proof verification is active. Manual proof checks always use standard proof discovery: candidates that directly solve the user prompt first, then novel candidates that build toward solving it, directly or indirectly. Independently queued checks own unique best-effort Windows sleep-inhibitor owners through terminal cleanup without becoming top-level workflows; cancellation must release both sleep and source-reservation ownership. When Session History Memory is enabled, the Assistant role may run in parallel for manual proof checks and live-paper proof checks, but checks continue without waiting for Assistant. Manual Aggregator proof checks (button or proofs-only Single Paper Writer) append any non-duplicate Lean-verified proof to the active Aggregator proof appendix for live display/download and future proof checks in the same active run, regardless of novelty rating; preserving known verified proofs here is intentional RALPH-loop state and exact duplicate avoidance, not a bug. A transient post-Lean novelty-provider failure conservatively stores the verified artifact as `not_novel` rather than losing it. Proof-check source prompts strip existing generated-proof appendices because verified proofs enter through the active manual proof database injection. Manual Aggregator proof checks must recover the persisted manual Aggregator prompt when the live coordinator prompt is unavailable after stop/restart. Manual `Search For More Mathematical Proofs` role resolution must use the active/manual Aggregator or Compiler role settings, including validator and Assistant settings, and must not fall back to autonomous proof runtime snapshots. The manual live paper exposes a read-only "Search For More Mathematical Proofs" check over the current paper plus current Aggregator context; it appends any non-duplicate Lean-verified proof to the live paper proof appendix regardless of novelty rating for the same manual RALPH-loop reason, while save-time proof checks append novel proofs to the saved paper text file.

**Manual proof-check controls**: Every user-triggered Single Paper Writer or Manual Aggregator proof check uses the shared accessible chooser for `one_round` or `loop_with_pruning`. Continuous manual checks are process-local and run rounds automatically until explicit Stop, backend shutdown, hard provider/configuration repair, or ten (per-run `no_discovery_round_limit`; 0 = unlimited) consecutive valid rounds discover no candidates; any discovered candidate resets that streak. Each round emits detailed start, discovery/attempt, completion, and automatic-continuation activity, and empty rounds expose the current streak. Provider retry activity from these checks is route-identified, carries the run's source, and is routed to the owning Aggregator or Compiler feed. They do not expose durable idle, restart-resume, or next-round controls; only an explicit Save & Restart (main rule 1e) queues them again. Current manual proof cards may apply or undo user live-context pruning for the active manual proof-store run; the proof occurrence run identity and proof-set revision remain mutation fences, and archived manual proof runs remain read-only. Compiler rigor remains a separate serial theorem-placement loop and is never converted into the manual pruning loop.

**Supercharge**: Each compiler role has a Supercharge checkbox. Checked roles answer through successive steps in `api_client_manager.generate_completion()`, each accepted or rejected by the Compiler Validator, until the role's Acceptance Depth (default 3) is accepted. If Boost applies, every internal Supercharge call uses the Boost route/model/provider settings first. Tool-call requests bypass Supercharge; this is especially important for the Wolfram-enabled construction loop.

**Export Behavior**: Raw text export available in both modes. PDF export (`POST /api/download/pdf`) is desktop-only — generic mode returns `501` before rendering because the hosted image does not install the Chromium browser runtime. Server-side PDF rendering must treat submitted HTML as untrusted: sanitize/allowlist content and block external network requests from Playwright.

**Paper Display**: Paper viewers default to rendered content and present each embedded
verified proof as an ordered, collapsed, accessible section titled from its theorem.
Visible metrics show only paper-only, proof-only, and combined word counts (no character counts); raw and
downloaded paper content remains complete.

**Aggregator RAG load**: Manual Part 2 loads the Aggregator database into RAG at start; no new submissions can arrive during the run because workflow modes are mutually exclusive, so nothing polls it afterwards; only a proof prune/restore refreshes it. Autonomous/Tier 3 compiler runs do not load it because the parent autonomous tier owns the active brainstorm/reference context.

**Enhanced Rejection Feedback Format** (`compiler_rejection_log.py`):
- Header: "🚫 REJECTED BECAUSE: [Failure Reason]"
- `validation_stage`: pre-validation (exact string check) or LLM validation (placement context)
- Full validator reasoning + 300-char submission preview
- "WHAT TO FIX" with specific instructions per failure type
- Exact-match failures: the validator reasoning quotes the start of the failed `old_string` (and similar text when found); full needle/haystack previews go to the backend log only

Recent compiler rejections are direct-injected into submitter prompts when available. Acceptance history is persisted for diagnostics/model context surfaces but is not currently a guaranteed prompt-injection path.
Model-facing rejection/retry feedback begins with at most the newest five whole
entries and sheds only oldest entries after complete-prompt accounting. The last
accepted outline remains mandatory outline state rather than disposable feedback;
newest-only overflow follows the existing Compiler context-overflow lifecycle.
Outline creation shares one at-most-five-projection recency window across creation
comments and rejection history, preserving each stream's newest entry and the accepted
outline rather than multiplying provider retries across independent streams.

Typed provider failures from Compiler generation or validation must propagate to the
shared provider recovery path; outline and construction loops must not downgrade them
into generic writer retries or semantic rejections.

Compiler Live Activity distinguishes semantic accept/reject/decline outcomes from
pre-validation, parser, provider, context, and internal operational failures. Semantic
outcomes expose bounded safe validator feedback and stable mode/submission/route
identity from the authoritative outline, construction, review, critique, rigor-placement,
and retroactive-operation producer; fatal lifecycle activity is generation-fenced and
reconnect-safe.

---

## Phase-Based Paper Construction

**PHASE ORDER (strictly enforced in autonomous/phase mode):** BODY → POST-BODY CRITIQUE/SELF-REVIEW → CONCLUSION → INTRODUCTION → PRE-ABSTRACT EMPIRICAL RED-TEAM REVIEW → ABSTRACT. Manual compiler construction uses the same prompt/validator pressure but does not run the autonomous `autonomous_section_phase` state machine.

**Explicit completion signals (autonomous/phase mode)**: Submitter sets `section_complete: true` when phase is done. Coordinator advances ONLY on explicit signal AND verifies section header exists via regex. Paper complete when abstract phase receives `section_complete: true`.

**Implementation**:
- Phase-specific prompt functions in `construction_prompts.py`
- Phase tracking via `autonomous_section_phase` in `compiler_coordinator.py`
- `CompilerSubmission` model includes `section_complete` field

`needs_construction=true` requires non-empty `content`/`new_string` — contradictory pattern causes infinite rejection loops.

**Section Placeholder System**:
1. First body section accepted → `paper_memory.initialize_with_placeholders()` sets up all placeholders
2. Each phase completion → `paper_memory.replace_placeholder()` replaces placeholder with validated content
3. AI sees placeholders in CURRENT DOCUMENT PROGRESS = section not yet written

**Placeholder Boundary Invariant**:
```
[ABSTRACT_PLACEHOLDER]
[INTRO_PLACEHOLDER]
II. Body Section 1        <-- Body content goes here
[CONCLUSION_PLACEHOLDER]  <-- HARD BOUNDARY: Body content NEVER crosses this
[PAPER_ANCHOR]
```
Body content is ALWAYS inserted BEFORE CONCLUSION_PLACEHOLDER. `_apply_edit()` auto-corrects: if old_string anchor falls after placeholder, automatically relocates insertion to just before it.

**Paper state is ALWAYS shown** in all construction phases. Empty paper shows "(EMPTY - no content written yet)" so model uses `operation='full_content'`.

| Phase | Paper Shown | Reason |
|-------|-------------|--------|
| BODY (first) | YES (EMPTY) | Must use full_content |
| BODY (continuation) | YES | See existing sections |
| CONCLUSION | YES | Summarize body |
| INTRODUCTION | YES | Preview body+conclusion |
| ABSTRACT | YES | Summarize entire paper |

---

## Submitter-Validator Cycle

**Outline Creation (Phase 1 — Iterative):**
1. Writing submitter generates outline → validator reviews (accept/reject + feedback)
2. If accepted: submitter decides outline_complete=true (lock) or false (refine further)
3. Hard limit: 15 iterations; if no accepted `outline_complete=true` lock happened, the latest generated non-empty outline is force-locked as fallback → fully injected into all future prompts

**Construction Loop (repeating):**
- 4x Writing Submitter construction → validator
- 1x Writing Submitter outline update → validator *(skipped if body complete)*
- 2x Writing Submitter review → validator
- Then, if body is still active, run the Rigor & Proofs Submitter Lean-4 theorem-search rigor loop until the first decline or 5 consecutive rigor cycles, whichever comes first. Each successful rigor cycle lands one verified theorem inline or in the Theorems Appendix; after the cap the compiler returns to construction/review before any later rigor loop.

**Autonomous competition exception**: An explicitly enabled Autonomous-owned compiler may try ordered secondary formalization-only routes after the primary's five full-proof attempts exhaust. Each secondary owns an isolated five-attempt budget; first Lean success ends the chain. Discovery, novelty, serial placement, and primary failure policies remain unchanged. Secondary route interruptions are visible and nonfatal, not proof losses; attempt activity names the proof model, and an integrity-rejected Lean pass is a benchmark loss; Manual compiler and LeanOJ never inherit this scoped option.

**Rigor Mode (Lean 4 verified theorems, 4-stage)**:
The rigor loop no longer rewrites prose. Each rigor cycle:
- Stage 1 (Rigor & Proofs Submitter, unvalidated): impact-first theorem discovery - using the full writing context, decide if a user-prompt-relevant new/novel theorem worth formalizing would solve the user's prompt or plausibly advance a solution path, directly or indirectly, with a reasonable chance of full proof within the 5 Lean attempts (direct solutions first when they have that chance); return `needs_theorem_work=false` to decline and end the rigor loop. `needs_theorem_work` must be a JSON bool in one JSON object; a missing, string, or scalar decision is a contract failure (one bounded retry, then operational regeneration), never a decline. This stage is not a known-knowledge-base builder: non-novel supporting lemmas, routine helpers, standard Mathlib/textbook restatements, program-local firsts, minor reformulations/local formalizations, trivial/easy proofs, and proof-engineering glue should decline before Lean cost, as should conditional targets whose hypotheses lack a credible reason to hold where the problem is open (impossibility results are not conditional, and an unconditional version within reach is preferred). Discovery is explicitly allowed to construct extension theorems from partial paper work, the outline, supporting context, or the user prompt only when the theorem solves or plausibly builds toward solving the user's goal, not merely because it improves the paper locally.
- Stage 1 output includes `theorem_origin` (`existing_paper_claim`, `extension_from_partial_work`, `extension_from_user_prompt`), `placement_preference` (`inline`, `appendix_only`), `expected_novelty_tier`, `prompt_relevance_rationale`, `novelty_rationale`, and `why_not_standard_known_result`. Invalid/missing novelty tiers or rationales decline before Lean cost. Extension-derived theorems MUST be forced to `appendix_only`; existing-paper-claim theorems may be inline or appendix-only.
- Stage 2: `ProofFormalizationAgent.prove_candidate(max_attempts=5)` - up to 5 Lean 4 attempts with error-feedback chaining and complete current-paper source plus available source brainstorm/aggregator context as mandatory paper-writing proof context; focused excerpts are supplemental only. Routine workflow-memory retrieval is owned by the parallel Assistant LLM role when Session History Memory is enabled: Assistant observes the whole user prompt plus current phase/candidate/draft, rejection feedback, and Lean errors when relevant, then maintains a freshness-tagged up-to-7 pack of fully Lean-verified memory supports from local MOTO/manual/LeanOJ history and authorized SyntheticLib4 sources. Formalization receives the latest pack opportunistically and never waits for Assistant; useful packs refresh only after two eligible receiver reads. Direct `search_lean_proofs` prefetch/tool calls are explicit legacy/debug or narrow emergency-repair paths only. If full SyntheticLib4 Lean code is shown to a successful formalization prompt, MOTO records a local `model_visible_context` usage attestation without claiming whole-code dependency use. On 5 failures: record the candidate via `proof_database.record_failed_candidate` so future cycles see it as an open high-impact proof target; end the rigor cycle as a decline.
- Proof-search retrieval is supporting context only: it must not turn rigor into a known-knowledge-base builder, alter the serial rigor loop, or bypass MOTO proof registration and integrity rules.
- Stage 3: hard post-Lean integrity checks reject only fake proof devices such as new `axiom`/`constant`/`opaque`; statement mismatch downshifts storage to the actual Lean-verified theorem. Shared registration judges either the accepted Lean statement alone or an exact finite same-run group with a combined claim, without private proof history, and persists every current-run occurrence. Group ranks remain atomic in model context and exports; a standalone canonical theorem+Lean match from another run may receive the silent `duplicate_novel` overlay, but that overlay never replaces a group-scoped independent judgment. Independent tier/reasoning remain provenance and `not_novel` is unchanged. Rigor discovery sees compact active proof summaries, generated-proof appendices are stripped from source context, and duplicate-novel occurrences remain searchable but outside highest-priority current-run injection.
- Stage 4: placement - if `placement_preference="inline"`, HP model proposes an inline edit that introduces the theorem with an explicit "verified in Lean 4" marker and an appendix cross-reference. Validator uses `rigor_lean_placement` mode which forces `rigor_check=True` (Lean 4 is the source of mathematical truth) and judges placement/narrative only. Up to 2 placement attempts (attempt 2 gets validator rejection feedback).
- Appendix routing: if `placement_preference="appendix_only"`, skip inline placement and append directly to the **Theorems Appendix** with `placement_outcome="appendix_requested"`. If inline placement is attempted but both placement attempts fail, append with `placement_outcome="appendix_fallback"`. Both outcomes count as `rigor_acceptance` because the math is preserved.
- Loop 2 ends on first **decline** (no theorem found OR 5 Lean attempts failed OR Lean 4 disabled) or after 5 consecutive successful rigor cycles. Every verified theorem lands somewhere so there is no "rejection" outcome at the loop level.
- Successful rigor formalization preserves the checker-produced immutable
  compile receipt and exact checked source through novelty and canonical
  registration; placement never changes that evidence.
- Config gate: `system_config.lean4_enabled=false` → every rigor cycle declines immediately.

**Decline Mechanisms:**
- `outline_update`: `needs_update: boolean`
- `construction`: `needs_construction: boolean`
- `review`: `needs_edit: boolean`
- `rigor`: `needs_theorem_work: boolean` (Stage 1 decline) OR all 5 Lean 4 formalization attempts fail (Stage 2 decline)

Declines logged to `compiler_last_10_declines.txt`.

---

## Body-Only Modes

Outline updates and Lean 4 theorem-search rigor cycles run only while the body is still under construction. Once the body is complete, the compiler advances to conclusion / introduction / abstract drafting and skips these body-only loops:
- **Autonomous mode**: `autonomous_section_phase == "body"`
- **Manual mode**: `_is_body_complete()` treats conclusion-equivalent headings such as Conclusion, Summary, Discussion, Final Remarks, or Concluding Remarks as body-complete for skipping body-only outline/rigor work; final validation still enforces required paper structure.

Detection via `_is_body_complete()` in `compiler_coordinator.py`.

---

## Critique Phase (Post-Body, Pre-Conclusion)

**"3 total attempts"** = accepted + rejected + declined (not just accepted).

**Workflow:**
1. Critique aggregation: target 3 total attempts
2. Submitter may critique or decline; validator still validates every critique/decline
3. If accepted critiques exist, append them to the paper as `AI Self-Review and Limitations`
4. If 0 critiques are accepted, proceed without adding the section
5. Transition to conclusion; critique never rewrites paper content

The self-review section is inserted immediately before the paper anchor; because theorem/proof appendix material is also anchor-bounded, self-review becomes the final reader-facing section. Later autonomous proof appends must stay before this self-review section.

**Decline**: Submitter can assess "no critique needed" if body is academically acceptable (no errors, complete, meets rigor). If no critiques are accepted after 3 attempts, no self-review section is appended.

**WebSocket Events:** Critique progress, self-review append, and phase-end events are user-facing workflow notifications. Keep frontend-consumed events stable, but do not encode every internal event name as a rule invariant.

---

## Required Section Structure (MANDATORY)

Final papers must contain these sections. Outlines must include Introduction, Body, and Conclusion; an Abstract heading in the outline is allowed but not required because the abstract is generated last from the completed paper.

| Section | Exact Name | Required | Position |
|---------|-----------|----------|----------|
| Abstract | "Abstract" | YES in final paper; optional in outline | First |
| Introduction | "Introduction" or "I. Introduction" | YES | After Abstract |
| Body | Flexible (II., III., etc.) | YES (at least 1) | Between Intro and Conclusion |
| Conclusion | "Conclusion" or "N. Conclusion" | YES | Last required core section; optional appendix/self-review material may follow |

Writing order: Body → post-body critique/self-review → Conclusion → Introduction → pre-abstract empirical red-team review (up to 2 review passes) → Abstract. Final paper order: Abstract → Introduction → Body → Conclusion → optional appendix/self-review material.

---

## Exact String Matching System

Submission JSON: `operation`, `old_string` (exact, pre-validated), `new_string`.

**Operations:** `replace` (find+replace), `insert_after` (find+insert after), `delete` (find+remove), `full_content` (new section, old_string empty).

**Matching layers (in order):**
1. Exact match
2. Unicode hyphen normalization (en-dash, em-dash variants)
3. Whitespace normalization (2+ spaces → single space)
3b. All-whitespace normalization (collapses newlines/spaces/tabs → single space)
4. Backslash normalization (`\\mathbb` → `\mathbb`)
5. Consecutive fuzzy matching: 85% consecutive chars + last 5% exact tail anchor + unique (≥20 char minimum)

Pre-validation rejects immediately if not found/not unique. LLM validator focuses on placement context, not string verification. Mode-aware: `outline_update` validates against outline; all other modes validate against paper.

**Empty paper**: `full_content` operation is MANDATORY. Pre-validation rejects other operations on empty doc. Auto-correction fallback in `_apply_edit()` converts to `full_content` if needed.

---

## Placeholder Resume Repair (Critical for Crash Recovery)

`paper_memory.ensure_placeholders_exist()` called when `is_resuming_paper=True` in `compiler_coordinator._main_workflow()`. Checks the abstract/introduction/conclusion placeholders and theorem appendix brackets; if any are missing, it extracts body content and reconstructs the paper with correct marker positions, including the paper anchor. A missing anchor alone is repaired by `ensure_markers_intact()` before the next edit.

**Placeholder Preservation Invariant (Bug Fix 2026-01-18):**
Both `ensure_placeholders_exist()` and `ensure_markers_intact()` must keep or add the placeholder of every section without real content. Repair removes a placeholder only when that section's real content is present (a stale duplicate). If `has_*_content = False`, placeholder MUST exist. Failure causes infinite rejection loops in phase transitions.

**Fake Placeholder Detection (Bug Fix 2026-01-22):** `is_section_written()` is the one definition used by marker repair, decline checks, and phase gates (plain, markdown, bold, and LaTeX headings). It measures only the section's own text, up to the next section heading or system marker.
- Section text >300 chars → ALWAYS real
- <300 chars WITH keywords ("will be replaced", "placeholder") → FAKE
- <300 chars, no keywords, >50 chars → real

Prevents models' fake placeholder text (e.g., "XI. Conclusion\n*placeholder*") from being treated as written sections.

---

## Context Allocation

Per-role context windows are explicit user/provider settings for each role:
- Validator, Writing Submitter, Rigor & Proofs Submitter, and Assistant must receive configured context and max-output values; runtime code must not substitute hidden 131K/25K defaults. Deprecated critique settings mirror Rigor & Proofs.
- **Settings flow**: All compiler modules read from `system_config.compiler_*` at runtime. The caller that creates `CompilerCoordinator` MUST write settings to `system_config` before init (manual mode: `/api/compiler/start`; autonomous mode: `autonomous_coordinator.py` before `CompilerCoordinator()` creation). Per-role Supercharge flags must be passed through `ModelConfig`, not `system_config`.
- **OpenRouter auto-fill**: Selecting an OpenRouter model auto-fills context from the model-level `context_length`. Max output tokens use `min(20% of model context_length, endpoint max_completion_tokens)`: auto provider mode filters weak/low-cap endpoints and uses the smallest remaining capable endpoint cap, while an explicit host selection uses that host's largest exposed endpoint cap. Endpoint `context_length` / `max_prompt_tokens` rows are diagnostics, not context shrink limits. If endpoint output caps are incomplete, preserve current values (no guessing).
- Rigor mode dynamically adjusts RAG budget if outline + system prompts exceed available context
- Construction mode sizes RAG to what is left: `rag_budget = max_allowed - outline_tokens - paper_tokens - brainstorm_tokens - 5000_overhead`; when that is not positive, retrieval is skipped. Brainstorm always direct-injected at full fidelity.
- **Wolfram Alpha as a construction tool**: During `WritingSubmitter.submit_construction` (body / conclusion / introduction / abstract), when `system_config.wolfram_alpha_enabled=true`, the writer may invoke the `wolfram_alpha_query` OpenAI-compatible tool up to **20 times per submission** to verify factual / computational claims before writing them. On budget exhaustion, the loop forces finalization with tools disabled. Tool replies remain model-visible, but logs/WebSocket events expose only redacted metadata and lengths; paper credits store counts only. This tool conversation is NOT used in `outline_create`, `outline_update`, or `review`; rigor discovery and formalization use the shared role tool instead (`api-key-controls.md` Wolfram Alpha tool), and rigor placement has none.

**Context rules:** User prompt ALWAYS direct injected. The canonical direct-injection, RAG reserve, offload-order, and source-exclusion policy lives in `rag-design-for-overall-program.md`.

**Prompt Size Validation** (all submitters before LLM call):
- `outline_create`, `outline_update`, `rigor`, `construction`, `review`: raises ValueError if exceeds
- `validator`: mandatory submission validation follows the context-overflow lifecycle; an optional retroactive brainstorm operation that cannot fit is skipped with operational activity

**Rigor Mode context**: outline, current paper, verified-proof summaries, and available source brainstorm/aggregator database context are direct-injected into theorem discovery. Manual/single-paper compiler mode uses the Part 1 aggregator database when available; autonomous/multi-paper mode uses the active source brainstorm, while prior brainstorm papers and references remain high-priority RAG evidence. Formalization attempts receive current paper plus the same complete source context; the Assistant memory pack is optional, freshness-tagged, and last optional/offloadable after mandatory source context. Supplemental RAG evidence excludes both `compiler_outline.txt` and `compiler_paper.txt`; if the mandatory direct prompt is still too large without RAG evidence and with only the newest rejection entry, rigor raises a prompt-size error (context-overflow lifecycle); source context is never shortened. Rigor prompts live in `backend/compiler/prompts/rigor_prompts.py` - the pre-Build-4 `standard_enhancement` / `rewrite_focus` / `wolfram_verification` prompts were replaced by `build_rigor_theorem_discovery_prompt` (Stage 1) and `build_rigor_placement_prompt` (Stage 4).

Source brainstorm/aggregator context uses the owning run's proof-live-context projection. Linked inline Lean-proof submissions pruned from that run are absent from both compiler direct source context and compiler RAG while canonical files remain unchanged.

**RAG source exclusion (anti-duplication)**: All compiler RAG offload/source-exclusion rules are centralized in `rag-design-for-overall-program.md`.

---

## Model Tracking (Manual Mode)

`PaperModelTracker` initialized on compiler start (non-autonomous). Tracks API calls via callback on `api_client_manager`. Saved paper includes: Author Attribution Header → Paper Content → Model Credits Footer (models + API call counts + Wolfram Alpha verifications if any). Format in `paper_model_tracker.py`.

When `lean4_enabled=True`, saving a manual compiler paper may also schedule an asynchronous proof-verification pass over the saved paper via `/api/compiler/save-paper`; this is additive and does not block raw text save output.

---

## Retroactive Brainstorm Correction (Autonomous Mode Only)

During paper compilation in autonomous mode (Part 3), the compiler submitter sees both the paper AND the source brainstorm database as a unified editable workspace. The submitter may optionally propose a brainstorm operation alongside its paper operation each turn.

**Brainstorm operations**: `edit` (correct submission content), `delete` (remove submission), `add` (new insight discovered during synthesis).

**Independent Validation Principle**: Paper and brainstorm operations are validated SEPARATELY. The validator sees ONLY the paper when validating paper edits, ONLY the brainstorm when validating brainstorm operations. Each must stand on its own merits. Neither can depend on the other for correctness.

**Acceptance is independent**: Paper accepted + brainstorm rejected = valid state. Brainstorm accepted + paper rejected = valid state. No combination produces incoherence.

**Brainstorm content**: Passed to construction prompts with full submission numbers. Submitter references entries by `#N` for edit/delete.

**RAG refresh**: After accepted brainstorm modification, RAG is refreshed with updated brainstorm content so subsequent construction turns see corrected context.

**Files**: `brainstorm_memory.py` (edit_submission, remove_submission, add_submission_retroactive), `compiler_validator.py` (validate_brainstorm_operation), `compiler_coordinator.py` (_handle_brainstorm_retroactive_operation), `construction_prompts.py` (brainstorm_operation JSON schema).

**WebSocket events**: Retroactive brainstorm corrections should expose accepted/rejected outcomes when user-visible; exact internal event names are not rule-level invariants unless consumed by the hosted wrapper or frontend contract.

---

## Other Notes

- Submitter JSON failure (construction, outline update, review): reject submission, send reason to submitter's local failure feedback; never a decline. Validator, critique-validator, critique, and rigor-discovery output that still breaks its contract after one bounded retry is operational (`compiler_warning`, reason `model_output_contract_failure`): the same work is re-validated or regenerated, never recorded as a rejection, decline, or provider wait; each warning is a distinct activity item carrying its consecutive `retry_attempt`, and consecutive repeats back off through the stop-aware retry seam (never capped). Rigor discovery/placement normalizations are published only after the reply passes its acceptance checks. Paper critiques (`paper_critic`) get one bounded retry, then the route answers 502 and the automatic critique is skipped with `model_output_contract_failed`.
- User prompt always direct injected first (JSON schema only exception)
- No context carryover between prompts (only system-intended DB/submission transfers)
