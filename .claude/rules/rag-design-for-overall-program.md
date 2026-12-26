---
description: Canonical direct-injection and RAG offload policy for Aggregator, Compiler, and Autonomous modes
paths:
  - "backend/**/*rag*.py"
  - "backend/aggregator/**/*.py"
  - "backend/compiler/**/*.py"
  - "backend/autonomous/**/*.py"
---

## Important Notes When Editing RAG Systems
The RAG system in this program is very advanced, be certain that any changes you make to the RAG system are correct changes.

## Canonical Direct-Injection / RAG Policy

Direct injection comes first for source content. The shared context allocator reserves no RAG space from optional blocks unless something fails to fit (only the user prompt itself is capped, at 85% of the input budget for Aggregator submitter and validator prompts); then, if no retrieval budget would remain, otherwise-fitting optional blocks also move to RAG. LeanOJ's allocator keeps its own reserve of at most 5000 tokens.

Some inputs are **mandatory direct-inject** and must never be RAG'd, summarized, compressed, truncated, excerpted, or replaced by partial views. If mandatory direct-inject context does not fit the configured model context, halt with an explicit context-overflow error and tell the user which mandatory context overflowed.

If an item is direct injected, its RAG counterpart must NOT also be included.

Model-visible rolling rejection/execution feedback uses whole chronological entries:
start with at most the newest five, remove the oldest one at a time while rebuilding
and counting the complete prompt, and retain the newest entry as the minimum. Retained
feedback stays direct and never enters RAG; if newest-only still overflows, use the
mode's existing hard context-overflow path without mutating durable history. Master proof
scaffold/obligation prompts start from the newest 15 entries instead of five, and their
full scaffold is mandatory direct context; the verified proof library block is optional
there and is left out whole before any feedback entry is dropped. Proof-attempt
entries show a bounded, priority-ordered prefix of their Lean output with an omission
note and do not repeat goal lines already shown; durable feedback stays complete.
Provider-context retries preserve already-omitted optional context and re-count the
complete rebuilt prompt; normal and compact full-script/tactic proof calls share this
policy without consuming additional proof attempts. LeanOJ deduplicates overlapping
attempt/event feedback only in prompt projections, preferring richer attempt records;
durable packets, artifact history, and the full master proof remain unchanged.

### Proof Outlines and the Optional-Context Offload Chain

A stored verified proof enters model context (the verified proofs list, Assistant memory, proof-support blocks, `search_lean_proofs` results) as its statement plus an outline (`proof_outline.py`): each declaration's statement and the first layer of its proof, nested parts shown as `sorry  -- hidden` or a hidden-lines note, within a per-proof budget that drops depth before declarations. A master proof's outline is its solved template. A proof the outline would not shorten enough is shown in full. Stored proof code is never shown cut off as if complete: every omission is marked, retrieved excerpts are labeled as excerpts, and hidden code stays offered for expansion. Outlines are display text only: never sent to Lean, hashed, persisted, or carried into a task in place of Lean code (only full code or chosen declarations are). Where expansion is closed, a short note still explains that hidden code is verified. LeanOJ's final solver gets only a metadata-only Assistant listing. The active proof being written or checked, LeanOJ `master_proof.lean`, Lean errors, and source content (brainstorms, papers and their appendices) are not outlined. A conditional proof whose hypotheses are rated `unverified` is labelled conditional in its verified-proofs heading.

**Offload chain (first to give way first):**
1. **Assistant memory** (router-appended, optional; never mandatory direct context): outlines direct → its supports' Lean code moved to retrieval (most relevant excerpts, at most 5000 tokens, beside a listing of the supports) → listing only (statements, code hidden but expandable) → left out. Inside Lean attempt prompts its pack falls back outline → listing → left out, after the focused excerpt is shortened and before attempt feedback is dropped.
2. The mode's own optional sources, in the mode's table order below.
3. The verified proofs list, which most modes count as part of the mandatory user prompt.

When a model asks to view a hidden proof, the isolated review step must show the expanded proof; if it does not fit, Assistant memory, then the proofs list, then papers, then brainstorms are each moved to retrieval in that order (5000-token evidence each), and their excerpts are cut in the same order only if the step still does not fit. Retrieval for both uses a one-off `master_proof_expansion_*` source that only a retrieval naming it can read and that is removed afterwards; it is indexed only when the shared index has clear spare room, so it can never trim real chunks, and otherwise that context is cut or left out. Declarations carried back into the task that do not fit are dropped whole, last first. A tool-call conversation (including a final turn that holds tool turns) cannot expand: each outlined individual proof is shown in full where its message alone still fits within three quarters of the role budget (the rest stays free for later tool turns), the same way on every turn, master proofs stay templates, and offers are closed. Moving Assistant memory to retrieval is reused per pack, serialized, time-limited (waiting included), not retried for a while after it fails, and skipped until the shared index has chosen its embedding model; Assistant memory also leaves a safety margin of the role budget unused.

The active Progressive Solution Path is never RAG-indexed. It is present from run start, shown as empty until a plan is approved; only the bounded Main Submitter 1-approved canonical revision is optional advisory direct context for relevant solving and semantic-validator calls. It is shed before mandatory user/source/candidate/tool context when budget requires (validators drop it together with the update instruction), and pending, rejected, stale, and historical revisions never enter model context. The path is not evidence and may always be ignored for a better route; a step's code-checked evidence labels say where it is backed, not that the cited item proves it.

### Paper-Writing / Research Offload Order

These priorities apply to Aggregator, Compiler, and Autonomous paper-writing workflows. They do **not** describe LeanOJ proof-only memory ordering.

| Mode | Mandatory direct context | Optional direct-first blocks | RAG/offload order |
|---|---|---|---|
| Aggregator submitter | User prompt, role/schema instructions, newest retained rejection-feedback suffix, completion-review feedback (Autonomous brainstorms) | Shared training DB, user uploads | Shared Training DB → User Upload Files |
| Aggregator validator | User prompt, role/schema instructions, submission(s) under review | Shared training DB, user uploads | Shared Training DB → User Upload Files |
| Aggregator cleanup review | User prompt, cleanup schema/instructions | Accepted-submissions DB if it fits, user uploads | Accepted-submissions DB via normal RAG fallback; cleanup never skips solely because DB is large |
| Compiler construction | User prompt, current outline, current paper, brainstorm DB when injected by the caller, retained whole-entry rejection feedback | None | Aggregator database and reference papers are RAG-only evidence within the leftover budget; mandatory overflow stops |
| Compiler review | User prompt, current outline, current paper, retained whole-entry rejection feedback | None | No RAG; mandatory overflow stops |
| Compiler outline update | User prompt, current outline, current paper, retained whole-entry rejection feedback | None | Aggregator database and reference papers are RAG-only evidence, retrieved up to the role's full input budget and never dropped; a prompt that does not fit with that evidence and only the newest rejection entry stops |
| Compiler rigor | User prompt, current outline, current paper, complete source brainstorm/Aggregator context, Lean candidate/attempt context, retained whole-entry rejection feedback | Existing verified-proof summaries and recent failed-proof hints | Reference papers and other indexed evidence are supplemental RAG within the leftover budget, dropped first; mandatory overflow stops |
| Autonomous topic/title/metadata agents | User research prompt, compact metadata/candidate lists | Usually none; metadata is capped direct context | No RAG unless the specific browsing/expansion step calls for full-content fallback |
| Autonomous brainstorm/paper context | User research prompt, topic/title/outline as applicable, brainstorm DB when the compiler caller injects it, current paper | None | Reference and prior-brainstorm papers are indexed as high-priority RAG evidence; oversized direct source blocks fail or use the mode's explicit fallback |
| Autonomous proof verification | User prompt, complete source content, proof candidate/formalization context | Verified proof summaries and failed-proof hints | Proof agents operate outside Chroma RAG; Lean source files are not indexed |
| Autonomous Director review | Original goal, decision instructions, history, feedback | The approved Progressive Solution Path (decision only), whole research of every episode (papers, brainstorms, proof statements; earlier episodes' items read from their retired sessions) when it fits, else an ID map trimmed by whole entries | Opened items direct when they fit, else that item's excerpts; searches retrieve across all papers and every brainstorm, earlier episodes' included (indexed under temporary `director_search_*` sources removed after the search, pruned inline proofs left out) |
| Autonomous direct answer | User prompt, answer instructions | Paper abstracts (papers allowed), verified proof block (proofs allowed), brainstorm DBs with the current topic first | A block that does not fit is left out whole; each brainstorm DB is direct when it fits, else retrieved from that topic's own source (pruned inline proofs left out); topics with too little room left are skipped and recorded |

Autonomous reference papers selected for paper compilation are currently loaded into the compiler RAG context rather than always being direct-injected. Standalone browsing/selection helpers may direct-inject expanded papers when they fit and use RAG when they do not.

### Unified Proof-Search Result Blocks

SyntheticLib4 / MOTO proof-search tool results are capped at 7 combined proofs per call. The retrieved proof block is optional direct-first context, not mandatory context. If prompt budget is tight, every other optional source that is not guaranteed direct-inject must be offloaded before the 7-proof block is offloaded. The 7-proof block is therefore the last rag-able/offloadable item in proof-producing prompt assembly.

The router's Assistant memory block is not this block: it gives way first (see the offload chain above).

Mandatory proof context remains non-negotiable: user prompt, current source content required by the proof workflow, current proof candidate/formalization attempt, Lean errors, LeanOJ `master_proof.lean`, role/schema instructions, and existing highest-priority verified-proof summaries/failure hints that are explicitly direct-injected by MOTO rules must not be displaced by retrieved external proof examples. If the full returned Lean code for all 7 results cannot fit after higher-priority optional sources are offloaded, the proof-search adapter should return fewer hydrated proofs, metadata-only entries, or retrieval guidance rather than crowding out mandatory context.

### LeanOJ Proof-Only Offload Order

These priorities apply only to the LeanOJ proof solver. LeanOJ stores proof artifacts under session-scoped sources such as `leanoj_{session_id}_accepted_ideas` and retrieves with `include_source_prefixes=[f"leanoj_{session_id}_"]`. Do not apply these orders to paper-writing prompts.

**RAG Offload Priority — LeanOJ Final Solver:** Verified proof fragments → accepted notes classified as `active_plan`. Ordinary partial proof scaffolds and failed/refuted attempts are not normal final-solver proof evidence; immediate/current-cycle partials may appear only inside compact execution feedback. Final-solver proof memory must not include historical final-cycle packets, failed-attempt counts, or phase-transition/path vocabulary. It is an edit-only mode. The prompt may separately include the most recent 5 final attempts as compact execution feedback for edit selection only; this is not proof evidence and must not seed `master_proof.lean`.

**RAG Offload Priority — LeanOJ Brainstorm/Proof-Fragment Work:** Current Final-Cycle Failure Packet (always direct if active) → Verified proof fragments → Relevant Partial Proof Scaffolds → Accepted Brainstorm Ideas → Historical Failed Attempts For Related Obstacles

**RAG Offload Priority — LeanOJ Brainstorm After Final-Loop Failure:** Current final-attempt-cycle failure packet (always direct) → Accepted Brainstorm Ideas → Partial Proof Scaffolds → Verified proof fragments → Older Historical Final Failures (RAG only)

**LeanOJ capped feedback rule:** Same-obstacle prior attempt errors and rejection/failure summaries may stay capped as direct feedback. The final solver may receive compact execution feedback from the most recent 5 final attempts after filtering or rewriting path-transition vocabulary and final-cycle attempt-count summaries. Validator feedback rejecting non-progressive `master_proof.lean` shortening edits is allowed as direct final-solver feedback. The cap applies only to direct rejection/execution feedback, not to total persisted LeanOJ memory.

**LeanOJ mandatory direct-inject inputs:** User problem, Lean template, JSON/schema/task instructions, and the canonical `master_proof.lean` during the final proof-editing loop are mandatory direct-inject context. The master proof is the active proof attempt and must be injected in full. It must never be RAG offloaded, summarized, compressed, truncated, chunk-windowed, or replaced by an excerpt. If the full master proof cannot fit with the other mandatory prompt context, LeanOJ must stop with a hard mandatory direct-context overflow error.

## Further RAG Specifications

Cyclic variation of RAG chunk sizes for submitters only. Validator constant at 512 chars.

**Chunk sizes:**
- 256 chars (51 char overlap @ 20%)
- 512 chars (102 char overlap @ 20%)
- 768 chars (154 char overlap @ 20%)
- 1024 chars (205 char overlap @ 20%)
- **Validator constant**: 512 chars (102 overlap)

User-uploaded files and the shared training DB: ALL 4 configurations. Compiler outline and paper: the 512-char config only. Rejection logs are never indexed.

---

# RAG Architecture & Workflow Guide

## System Overview

**Core Principle**: Direct injection first, RAG semantic search only when content doesn't fit.

**Embedding**: Dual-contract routing via `APIClientManager.get_embeddings()`:

| Mode | Primary | Fallback |
|------|---------|----------|
| Default (`generic_mode=False`) | `text-embedding-nomic-embed-text-v1.5` via LM Studio | `openai/text-embedding-3-small` via OpenRouter |
| Generic (`generic_mode=True`) | `FastEmbedProvider` (in-process ONNX, `nomic-ai/nomic-embed-text-v1.5`) | None (fail fast if fastembed missing) |

`get_embeddings()` in generic mode early-returns to `FastEmbedProvider` before the LM Studio → vLLM → OpenRouter fallback chain. A vLLM embedding model the user set up (desktop only) is tried after LM Studio and before OpenRouter, and pins its own `vllm:<model>` space.

**One embedding space per index**: vectors from different embedding models are never mixed (dimensions differ and spaces are not comparable). `rag_manager` pins its index to the `<provider>:<model>` space of its first embedding, records it in Chroma collection metadata (a reopened index re-adopts it), and passes it to `get_embeddings_in_space()`. A pinned LM Studio index retries LM Studio with visible backoff and never falls back to OpenRouter; an OpenRouter-pinned index stays on OpenRouter. The pin resets only with the index (reset/clear/root change).

**Batch query optimization**: `_vector_search()` batches all query embeddings into one `get_embeddings()` call (benefits both modes).

**Key files:**
- `aggregator/core/rag_manager.py` — 4-stage pipeline orchestrator
- `compiler/core/compiler_rag_manager.py` — compiler wrapper
- `shared/rag_lock.py` — global async lock (prevents Aggregator/Compiler collision)
- `aggregator/ingestion/` — chunkers, pipeline, normalizer, metadata
- `shared/config.py` — RAGConfig, SystemConfig

---

## Architecture: Concurrency

- **Global RAG Lock**: Guards ChromaDB work to prevent race conditions. In both modes `rag_manager` computes embeddings before taking it; a caller that already holds the lock for a full rebuild keeps it while embedding.
- **Chroma derived-state lifecycle**: `chroma_db` is derived state. Windows desktop atomically replaces prior-process Chroma state once per runtime root before the first native open and lazily re-indexes durable sources; hosted Linux retains persistent-cache behavior. Interrupted quarantines are recovered without inspecting suspect collections in the application process. A quarantine rename Windows refuses because cache files are still open is retried for about 2 seconds before failing. A new Autonomous run resets the cache before it creates its session folder, so a failed reset leaves no empty session.
- **Transactional native boundary**: Resolve collection handles only after lifecycle initialization while holding the global RAG lock. Native lookup/write/delete sequences and corresponding in-memory chunk/LRU/BM25 commits share one owner-safe transaction; cancellation drains the worker before releasing ownership.
- **Single data-root owner**: One backend process holds the authoritative OS-backed lease for each active data root for its full lifespan. Launcher metadata is advisory and cannot replace this lock.
- **Read retry**: Vector search auto-retries with exponential backoff (0.5s → 1s waits, max 3 attempts) on HNSW index errors during concurrent writes; each wait is published through the shared emit-and-wait retry seam as a non-model storage retry
- **Embedding rate limiting**: Semaphore limits concurrent embedding requests to 2 (default mode only; generic mode uses in-process FastEmbed)
- **FastAPI event-loop safety**: `rag_manager` must not run synchronous ChromaDB calls or CPU-heavy scoring directly on the event loop. Use `asyncio.to_thread()` for ChromaDB `add/query/get/delete`, for large in-memory vector/BM25 scoring, and for Stage C MMR reranking.
- **Retrieval snapshots**: Take a stable chunk snapshot before threaded scoring so concurrent add/remove operations cannot mutate the iterable being scored. Worker-thread BM25/vector scoring should use local snapshot state and must not mutate shared caches such as `self.bm25_index`.
- **GUI responsiveness invariant**: RAG work runs inside long-lived research/proof tasks; it must never starve `/api/health`, `/api/features`, status polling, OpenRouter key-status, or WebSocket handling.

---

## 4-Stage Retrieval Pipeline

**Stage A — Query Rewriting**: Uses lightweight query variants, not an LLM semantic rewrite. Queries under 3 words stay unchanged; longer queries keep the original plus simple dropped-first/dropped-last variants, capped by `query_rewrite_variants`. Rewrites use a 500-entry LRU cache; query embeddings are batched into one `get_embeddings()` call.

**Stage B — Hybrid Recall**: BM25 (exact terms) + ANN Cosine (semantic); top 120 from each, deduped by chunk_id. Optional `include_sources` / `include_source_prefixes` scopes recall to named source files or source-name prefixes before reranking. Recall operates on a chunk snapshot; scoped in-memory vector fallback and BM25 scoring must run off-loop.

**Stage C — Reranking + MMR**: Blend vector (60%) + BM25 (40%); MMR λ=0.8 (80% relevance, 20% diversity); removes near-duplicates (similarity > 0.85); hard cap at context budget. Runs off-loop and converts each embedding once, comparing each candidate with each selected chunk once (running minimum) rather than re-scoring every pair per step.

**Stage D — Packing**: Assembles reranked/MMR chunks in order with evidence headers until the token budget is reached (no compression — disabled as unreliable). Skips chunks from `exclude_sources` (content already direct-injected in prompt). Returns `ContextPack` with evidence tracking.

**Scoped retrieval**: `rag_manager.retrieve()` may receive `include_sources` and/or `include_source_prefixes` to restrict recall to a namespaced source set before reranking/packing. Use this for mode-specific memory namespaces such as LeanOJ so proof-solver artifacts cannot leak into unrelated paper-writing or compiler retrieval. `exclude_sources` still applies afterward for anti-duplication when a scoped source was direct-injected.

---

## Multi-Configuration Chunk Storage

**User Files (Permanent Cache)**: Pre-generates all 4 configs; NEVER evicted; supports submitter chunk size cycling.

**Dynamic Files (Re-Chunked on Update)**: Shared training DB (all 4 configs), outline and paper (512-char validator config). LRU eviction when > 10000 documents. Per-size chunk cap: oldest non-permanent chunks trimmed when any bucket exceeds 10,000 chunks.

---

## Chunk Size Strategy

**Submitter cyclic pattern**: 256 → 512 → 768 → 1024 → 256 (repeats indefinitely; each submitter has independent cycle state).

**Validator**: Always 512 chars (never cycles).

**Re-Chunking Triggers:**

*Aggregator* (in the background after each acceptance): Acquires global RAG lock → removes the old shared-training sources → re-adds the live-context projection with all 4 configs → releases lock. `max_chunks_per_size = 10,000` enforced per bucket after each add; oldest non-permanent chunks trimmed on overflow.

*Compiler* (once at start): Loads the whole Aggregator database with all 4 configs. No new submissions can arrive during the run because workflow modes are mutually exclusive.

---

## Context Routing: Direct Injection vs RAG

**Always direct injected**: User prompt/goal, JSON output format specs, system prompts.

**Mandatory direct-inject overflow**: Mandatory direct-inject inputs are not eligible for RAG fallback or compression. If they exceed available prompt context, halt with an explicit overflow error. Examples include the LeanOJ final-loop `master_proof.lean`, validator submissions under review, active Lean source/proof attempts, and proof-verification candidate theorem/formalization inputs.

**Token budget formula**: `available_input = context_window - output_reserve - buffer(500)`

When a model is verified to count more tokens than MOTO's estimate (`token_calibration`, see `api-key-controls.md`), `context_window` in this formula is first divided by the measured ratio. The budget is never raised.

**Context allocation algorithm**:
1. Calculate mandatory tokens: user_prompt + json_schema + system_prompt + submission (validator) + assembly overhead
2. `remaining_tokens = available_tokens - mandatory_tokens`
3. For each content item in priority order: direct inject if `tokens <= remaining_tokens`, else RAG
4. If anything went to RAG: `rag_max_tokens = max(0, available_tokens - mandatory_tokens - direct_content_tokens - 500 - RAG wrapper tokens)`; when that is 0, move the remaining direct optional blocks to RAG too

When the content item is the SyntheticLib4 / MOTO unified proof-search result block, treat it as the final optional rag-able block: offload all other rag-able optional sources first, then downgrade proof-search results only if the role still cannot fit the prompt with the configured output reserve.

**Key Invariant**: Context allocator returns content parts only. Prompt builder adds template parts (system prompt, JSON, user prompt). Both must be counted to avoid overflow.

**Overflow handling**: User prompt always direct injected; if exceeds `context_window - minimum_RAG_allocation`: HALT with error. Mandatory direct-inject content that does not fit: HALT with explicit context-overflow error. Non-mandatory content too large: offload to RAG. If RAG returns no usable evidence, metadata/browsing helpers may fall back to bounded summaries or abstracts; proof/formalization and other mandatory-source paths must fail visibly instead.

**Source Exclusion (anti-duplication)**: `rag_manager.retrieve(exclude_sources=[...])` filters chunks from named sources during Stage D packing. Callers pass source names of content already direct-injected so RAG budget goes entirely to non-duplicated content.

**Source Scoping (anti-leakage)**: `rag_manager.retrieve(include_sources=[...], include_source_prefixes=[...])` restricts recall to explicit sources before reranking/packing. Use this whenever a mode stores specialized memory in the shared Chroma collections and must prevent cross-mode retrieval. LeanOJ uses session-prefixed sources such as `leanoj_{session_id}_accepted_ideas` and retrieves with `include_source_prefixes=[f"leanoj_{session_id}_"]`.

**Proof live-context projection**: Before either direct injection or RAG publication, accepted brainstorm memory excludes linked inline Lean-proof submissions whose `ProofRecord` is pruned for the requesting owning run. Prune/restore replaces all stale shared-training incremental/canonical RAG sources from that same projection. Canonical files and future-run visibility remain unchanged.

| Mode | Excluded Sources | Reason |
|---|---|---|
| Compiler construction | `compiler_outline.txt`, `compiler_paper.txt`, brainstorm/reference source names when direct-injected | Prevents duplication of already-injected outline, paper, brainstorm, or reference text |
| Compiler outline_update | `compiler_outline.txt`, `compiler_paper.txt` | Both direct-injected in outline update prompts |
| Compiler rigor | `compiler_outline.txt`, `compiler_paper.txt` | Outline and current paper are direct-injected by the rigor submitter; RAG is supplemental evidence |
| Aggregator submitter/validator | Direct-injected user file names + direct-injected shared-training sources (current training file + `rag_shared_training_update_*`) | Prevents RAG returning chunks already in direct context when only some content is offloaded |
| Aggregator cleanup review | Same as above, when full submissions DB is direct-injected | Prevents cleanup RAG evidence from repeating already-injected submissions |
| Autonomous reference/brainstorm retrieval | Direct-injected paper or brainstorm source names | Selection helpers exclude already-injected source text; paper compilation references are usually RAG-indexed evidence |
| LeanOJ proof solver | Direct-injected LeanOJ source names, scoped to `leanoj_{session_id}_*` sources | Keeps useful proof memory session-scoped and prevents cross-mode retrieval pollution |

---

## Memory Management

**Cache limits:**
- Query rewrite cache: 500 entries
- BM25/context-pack cache objects are legacy placeholders and are not active TTL-enforced retrieval caches
- Document LRU: removes oldest non-permanent document when > 10000 docs
- Per-size chunk cap: 10,000 chunks per size bucket; oldest non-permanent trimmed on overflow; embeddings nulled before removal

**Training data limits**: No shared DB size limit. Local rejections: max 5 per submitter.

**User files**: NEVER evicted (permanent cache). Embedding arrays explicitly deleted before eviction.

---

## Observability

**Retrieval diagnostics**: `coverage`, `answerability`, and `needs_more_context` are calculated for logging/status. They do not currently block submissions by themselves.

**Contradiction judgment**: Whether a submission contradicts itself or accepted memory is decided by the semantic Validator, never by keyword or phrase matching.

---

## Integration Points

**Aggregator**: Submitters cycle 256→512→768→1024; validator constant 512.

**Compiler**: Aggregator result loaded as an evictable dynamic source (4 configs); outline/paper as dynamic files (512 chars); recent rejections enter prompts as text (not embedded).

**Autonomous (Part 3)**: Per-topic brainstorm databases; paper-compilation references and prior brainstorm papers are loaded as high-priority RAG evidence, while the current brainstorm DB is direct source context for construction/retroactive correction and paper-writing rigor/proof mode when available. Metadata and browsing agents use bounded summaries/abstracts when appropriate; all agents validate prompt size before LLM calls.

**Proof Verification Stage (optional, gated on `lean4_enabled`)**: Proof identification, formalization, and lemma search use mandatory direct source context rather than excerpt-only RAG. Candidate discovery is impact-first. Only independently prompt-novel, non-`duplicate_novel` `ProofRecord` summaries and unresolved active-run `FailedProofCandidate` hints are highest-priority direct injections; `duplicate_novel` and `not_novel` remain searchable/visible but do not enter this block. Compiler proof mode direct-injects active source context; references remain RAG evidence. Optional SyntheticLib4/MOTO search examples cap at 7 and are last-offloaded optional context. Session Lean source files are not indexed into Chroma.

**LeanOJ Proof Solver**: LeanOJ useful proof memory uses the existing RAG pipeline through `backend/leanoj/core/leanoj_context.py`, not a separate/simple retriever. Mandatory prompt inputs (user problem, Lean template, role task, JSON schema) stay direct. Useful artifacts are persisted in full and indexed under session-scoped `leanoj_{session_id}_*` sources when they are eligible for that phase. Final proof editing receives verified subproofs plus accepted `active_plan` notes as proof evidence; ordinary partial scaffolds and failed attempts are excluded except as immediate compact execution feedback. Current final-cycle failure packets are direct context for the next brainstorm/proof-fragment phase; older final-cycle packets remain available through scoped RAG only. Recent rejection/error summaries remain capped direct feedback. During final proof-editing, allocation is narrower: no historical final-cycle packets, no failed-attempt counts, and no phase-transition/path vocabulary; the prompt may still include the most recent 5 final attempts as capped execution feedback so the solver does not repeat stale edits or ignored Lean errors. Validator feedback from rejected non-progressive master-proof shortening edits may be direct feedback because it tells the next final solver what proof progress to restore. The canonical LeanOJ master proof draft (`master_proof.lean`) is file-backed working state, not a RAG artifact: during the final proof-editing loop it is mandatory direct-inject context and must be shown fully or the program must halt with a mandatory direct-context overflow error. Edits always apply to the full persisted proof.

**Embedding provider routing**: See dual-contract table above. Default mode uses LM Studio, then a configured vLLM embedding model, with OpenRouter fallback only before the index has an embedding space. Generic mode uses in-process FastEmbed.

**Training DB files**: `rag_shared_training.txt` and `Summary_Of_Last_5_Validator_Rejections_For_Submitter_{num}.txt` live under the active instance data root (default desktop paths: `backend/data/rag_shared_training.txt` and `backend/data/Summary_Of_Last_5_Validator_Rejections_For_Submitter_{num}.txt`).

---

## Agents Intentionally Without RAG

These agents use ONLY direct injection for their compact metadata decision steps. If a listed agent has a later full-content expansion step, that expansion may use the normal direct-first/RAG fallback documented in its module docstring.

| Agent | Inputs | Why No RAG |
|---|---|---|
| Topic selector | Brainstorm metadata, paper titles/abstracts | Strategic "what to work on" decision — bounded metadata summaries suffice |
| Topic validator | Same as topic selector | Validates strategic decision, same compact metadata |
| Paper title selector | Brainstorm summary, existing paper titles/abstracts | Title selection needs topic overview, not full content |
| Paper redundancy checker | Paper titles/abstracts | Redundancy detected at abstract level, not full-content comparison |
| Answer format selector | Certainty assessment, paper summaries | Short-form vs long-form is a structural decision, not content-deep |
| Volume organizer | Paper summaries, certainty assessment, volume state | Chapter ordering uses paper-level metadata, not full content |
| Compiler review mode | Outline + paper only | Evaluates paper on its own merits without external source bias |
| Brainstorm continuation | Brainstorm summary, prior paper titles/abstracts | "Write another or move on" uses summary, not full DB |
| Proof identification / formalization / lemma search | Complete source content, candidate theorem text, focused excerpt, Lean error output, targeted Mathlib lemma metadata | Operates outside Chroma RAG; full source is mandatory for proof attempts while focused excerpts and structured hints keep prompts usable |

**Certainty assessor overflow handling**: Certainty assessor Step 1 remains abstract/outline-only. Step 2 uses RAG fallback for requested expanded papers when full direct injection does not fit.

---

## Critical Invariants

1. User prompt and JSON context NEVER RAG'd — always direct injected (Parts 1, 2, 3)
2. Validator always uses 512-char chunks
3. User files pre-generate 4 configs — no re-chunking during session
4. Dynamic files re-chunked on update — shared training DB at all 4 configs, outline/paper at 512 only
5. Submitter cycling is independent — each maintains own cycle state
6. No silent truncation of mandatory source context — mandatory direct-inject context fails cleanly; non-mandatory oversized content uses RAG, mode-approved compression, or explicitly documented bounded metadata fallback
7. Evidence tracking mandatory — all facts map to source spans
8. User files protected from eviction — permanent cache
9. Contradictions are judged semantically by the Validator, never by keyword matching
10. Autonomous mode prompt validation before all LLM calls
11. Read operations retry on HNSW index errors (3 attempts, 0.5s → 1s backoff)
12. Document count tracks unique source names — repeated `add_text`/`add_document` with same source name does not inflate count
13. Per-size chunk cap (`max_chunks_per_size`) enforced after every add — prevents unbounded in-memory embedding growth
14. Agents that use only metadata summaries (topic selector, title selector, redundancy checker, etc.) intentionally skip RAG — see "Agents Intentionally Without RAG" table above
15. If content is already direct-injected, it must NOT also appear in RAG retrieval results — no duplication
16. Shared Chroma retrieval must use source scoping for mode/session-specific memory such as LeanOJ proof artifacts — no cross-mode memory leakage
17. LeanOJ `master_proof.lean` is mandatory full direct-inject context during the final proof-editing loop. Never RAG, summarize, compress, truncate, or window it. If it does not fit, halt with a mandatory direct-context overflow error.
18. Synchronous ChromaDB operations and heavy RAG scoring must be offloaded from the FastAPI event loop.
19. Threaded RAG scoring must use local snapshots and must not mutate shared retrieval indexes/caches.
20. One RAG index holds vectors from exactly one embedding space; no cross-model embedding fallback after the index is pinned.
