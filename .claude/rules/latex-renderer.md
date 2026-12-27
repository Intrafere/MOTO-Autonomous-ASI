---
description: LaTeX renderer security, KaTeX parsing, and large-document rendering requirements
paths:
  - "frontend/src/components/Latex*"
---

# LaTeX Renderer System

## 🔒 CRITICAL SECURITY REQUIREMENTS

**DOMPurify sanitization MUST be active in LatexRenderer.jsx.** Processes untrusted LLM output — XSS risk without it.
Auto Top-p Translate output is equally untrusted: translated documents render through this path with language-suffixed `documentId`s, and short translated proof fields render only as React-escaped plain text, never as raw HTML.

**Required implementation:**
- `import DOMPurify from 'dompurify';` in LatexRenderer.jsx
- `DOMPURIFY_CONFIG` constant defined (see below)
- All asynchronously converted chunks call `DOMPurify.sanitize()` on the main thread AFTER conversion, before screen insertion or PDF payload assembly
- `dangerouslySetInnerHTML` receives ONLY sanitized HTML

### DOMPurify Configuration (REQUIRED)

```javascript
const DOMPURIFY_CONFIG = {
  ALLOWED_TAGS: [
    'div', 'span', 'p', 'br', 'hr', 'pre', 'code', 'strong', 'b', 'em', 'i', 'u', 's', 'sub', 'sup', 'small',
    'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'ul', 'ol', 'li', 'dl', 'dt', 'dd',
    'table', 'thead', 'tbody', 'tr', 'th', 'td',
    'math', 'semantics', 'mrow', 'mi', 'mo', 'mn', 'msup', 'msub', 'mfrac', 'mroot', 
    'msqrt', 'mtext', 'mspace', 'mtable', 'mtr', 'mtd', 'annotation', 'annotation-xml',
    'svg', 'path', 'line', 'rect', 'circle', 'g', 'use', 'defs', 'clippath',
  ],
  ALLOWED_ATTR: [
    'class', 'id', 'title', 'style',
    'mathvariant', 'encoding', 'xmlns', 'displaystyle', 'scriptlevel',
    'columnalign', 'rowalign', 'columnspacing', 'rowspacing', 'stretchy',
    'symmetric', 'fence', 'separator', 'lspace', 'rspace', 'accent',
    'accentunder', 'movablelimits', 'minsize', 'maxsize', 'width', 'height',
    'd', 'viewBox', 'preserveAspectRatio', 'fill', 'stroke', 'stroke-width',
    'transform', 'x', 'y', 'dx', 'dy', 'x1', 'y1', 'x2', 'y2', 'r', 'cx', 'cy',
    'href', 'xlink:href', 'clip-path',
  ],
  ALLOW_DATA_ATTR: false,
  ALLOW_ARIA_ATTR: false,
  FORBID_TAGS: ['script', 'iframe', 'object', 'embed', 'form', 'input', 'button', 'textarea', 'select', 'option', 'link', 'style', 'base', 'meta'],
  FORBID_ATTR: ['onerror', 'onclick', 'onload', 'onmouseover', 'onfocus', 'onblur', 'onchange', 'onsubmit', 'onkeydown', 'onkeyup', 'onmousedown', 'onmouseup'],
  SANITIZE_DOM: true,
};
```

### Sanitization Point (REQUIRED)

Both single- and multi-chunk screen rendering and PDF preparation sanitize converted HTML on the main thread before use. Worker output is untrusted; raw-source fallback is rendered as React text, never inserted as HTML.

---

## Overview

Dual rendering: **Rendered LaTeX View** (KaTeX math, dark theme on screen, white for PDFs) and **Raw Text View** (plain text, dark theme). All rendering flows through `LatexRenderer.jsx` (`frontend/src/components/LatexRenderer.jsx`). CSS in `LatexRenderer.css`. PDF generation via `downloadHelpers.js`.

**Performance Architecture**: Paper views and the Autonomous brainstorm viewer default to rendered mode, including large documents; the brainstorm checkbox stays adjacent to its label. Math-aware chunks preserve complete source and protected constructs. A bounded cancellable dedicated worker handles conversion, with main-thread sanitization before publication. Viewport windowing and offscreen HTML eviction limit retained rendered content; live snapshots have bounded latency and document-identity fences. Oversized or failed atomic blocks expose complete raw source and explicit recovery rather than synchronous unbounded conversion. Responsiveness claims require measured browser tests, not character-count guarantees.

### Props API

```javascript
<LatexRenderer
  content={string}       // Raw content to render
  documentId={string}    // Stable document identity, separate from content revision
  className={string}     // Optional CSS class
  showToggle={boolean}   // Show Rendered/Raw toggle (default: true)
  defaultRaw={boolean}   // Start in raw mode (default: false)
  showLatex={boolean}    // External view mode control (optional)
/>
```

---

## Rendering Pipeline (CRITICAL ORDER)

The raw conversion inside `renderLatexToHtml()` may include targeted preprocessing repairs between these anchors. Preserve these order constraints rather than treating every intermediate fix as a rule-level invariant:

1. **`decodeHtmlEntities()`** — FIRST
2. Apply renderer-specific text/LaTeX repairs and auto-wrap unwrapped math before theorem/section/text formatting
3. **`processTheoremEnvironments()`** — TikZ handling happens before KaTeX (all three patterns: `\[...\]`, `$$...$$`, standalone)
4. **KaTeX rendering** via `renderKatexSafely()` — `maxExpand: 5000`, skips HTML placeholder content
5. **Line breaks/horizontal rules** (`\\` → `<br/>`, `\hrule` → `<hr/>`) — AFTER KaTeX

DOMPurify sanitization remains outside the conversion function and mandatory before every screen HTML sink and PDF payload publication.

**Critical:** `\\` line break conversion MUST be after KaTeX (valid syntax in `aligned`, `matrix`, etc.)

### Chunked Rendering Architecture

**Chunking**: Split only outside protected math, environment, brace, and code boundaries; concatenated chunks must reproduce the original source. Macro-definition-bearing sources remain atomic to preserve ordered same-document definitions without cross-document worker leakage. Large atomic constructs require explicit safe handling, never blind character splitting.

**Virtualization**: Nearby chunks render on demand; measured-height placeholders preserve scroll geometry outside the viewport window. Live-paper toolbar checkboxes keep fixed unpadded native geometry across focus changes so mouse presses cannot move adjacent download targets. Focused/selected content is protected during interaction. Complete source remains available in raw view and exports; rendered browser search/selection and direct-print limitations must be visible.

**Live updates**: Bounded-latency snapshots avoid trailing-debounce starvation. Stable block identity is separate from content revision, and stale document/worker results cannot replace current content.

**Viewer lifecycle requirements**: Background refreshes and unrelated parent renders must retain the mounted reader. Polling/live-event demand must not indefinitely invalidate successful in-flight reads. All content/outline publishers must be fenced to current document/session and clear/unmount ownership; exports must use matching content and identity. Enabled auto-follow must track asynchronous rendered layout changes; disabled auto-follow must preserve the reading position.

**Audit status**: The brainstorm API-wrapper remount fix is implemented. Slow-request starvation in brainstorm/live Tier 2/Tier 3 readers, stale publication in PaperLibrary/manual LivePaper, and auto-follow timing remain identified implementation gaps—not completed guarantees. Verify fixes with delayed/out-of-order/clear regressions and real-browser scroll checks; mocked DOM retention alone does not establish scroll stability.

**Chunk size**: Every document uses the same progressive chunk rendering (about 3,000-character target, `LATEX_CHUNK_TARGET`) while preserving the caller's selected/default view.

**Invariant**: Each chunk independently runs `renderLatexToHtml()` and then `DOMPurify.sanitize()`. Chunked and single-document paths must share the same conversion helpers and ordering anchors.

---

## Download System (`frontend/src/utils/downloadHelpers.js`)

**`downloadPDFViaBackend()`**: Frontend asynchronously converts all source chunks through the shared worker and sanitizes each result with event-loop yields, then POSTs complete ordered HTML to `POST /api/download/pdf`. Limits or rendering failures produce explicit errors, never partial exports or synchronous whole-document fallbacks. Worker assets must resolve under the frontend base path and be permitted by CSP; hosted frontend policy and deployment verification belong to the Web Team. The backend (`backend/api/routes/download.py`) wraps it in a complete HTML document with KaTeX CSS (read from `frontend/node_modules/katex/dist/katex.min.css`) + LatexRenderer.css (both inlined — no CDN dependency), then uses **Playwright (headless Chromium)** to print to PDF via `asyncio.get_running_loop().run_in_executor` (non-blocking). Returns a `Response` with the PDF bytes. Frontend triggers browser download when response arrives. Button shows "Preparing PDF..." while work is in flight. Conversion is off-thread, but sanitization, DOM insertion, and request assembly still require measured responsiveness checks.

**`downloadRawText()`**: Combine outline + content → Blob (UTF-8) → browser download.

**`sanitizeFilename()`**: Remove special chars, underscores for whitespace, truncate to 100 chars.

**Backend PDF route**: `POST /api/download/pdf` — default/desktop mode accepts `{html_body, title, word_count, date, models, outline, filename}`. Builds a standalone HTML document (KaTeX + LatexRenderer CSS both inlined from local filesystem + PDF print overrides that convert dark theme to light). `wait_until="load"` (no external requests). Runs `sync_playwright()` in `asyncio.get_running_loop().run_in_executor`. Returns `Response(content=pdf_bytes, media_type="application/pdf")`. Generic mode returns `501`; current clients surface that backend unavailability and raw export remains available.

**Playwright install**: `python -m playwright install chromium` — runs automatically in both launcher scripts after `pip install -r requirements.txt`. One-time ~150MB download of bundled Chromium (no system Chrome/Chromium required). Failure is non-fatal (warning shown, startup continues).

**Required dependency**: `playwright>=1.40.0` in `requirements.txt`.

---

## Component Integration

| Component | Location | PDF | Toggle | Disclaimer | Notes |
|-----------|----------|-----|--------|------------|-------|
| LivePaper.jsx | compiler/ | ✅ | ✅ | paper | Real-time paper viewing; defaults to rendered |
| PaperLibrary.jsx | autonomous/ | ✅ | ✅ | baked-in | Paper library cards (backend embeds disclaimer at save) |
| FinalAnswerView.jsx | autonomous/ | ✅ | ✅ | baked-in | Tier 3 final answer; defaults to rendered |
| FinalAnswerLibrary.jsx | autonomous/ | ✅ | ✅ | paper | Final answer library (all sessions) |
| LivePaperProgress.jsx | autonomous/ | ✅ | ✅ | paper | Live Tier 2 paper in progress |
| LiveTier3Progress.jsx | autonomous/ | ✅ | ✅ | paper | Live Tier 3 paper in progress |
| LiveResults.jsx | aggregator/ | ❌ | ✅ | brainstorm | Aggregator submissions (defaults to raw) |
| BrainstormList.jsx | autonomous/ | ❌ | ✅ | brainstorm | Brainstorm content viewer |

### PDF Download Usage

```javascript
// Pass raw text — helper converts/sanitizes asynchronously; backend prints the HTML
// disclaimerType ('paper'|'brainstorm'|null) auto-prepends disclaimer if content lacks one
await downloadPDFViaBackend(rawContent, metadata, sanitizeFilename(title), outline, onStart, onComplete, onError, 'paper');
```

---

## Disclaimer Injection (`frontend/src/utils/disclaimerHelper.js`)

**Purpose:** Hallucination/AI-generated-content disclaimers are shown on every brainstorm and paper view and included in every download — but NEVER injected into the model's context window.

**Approach:** Frontend-only. `prependDisclaimer(content, type)` prepends a disclaimer block unless one already exists (detects both the backend-embedded `AUTONOMOUS AI SOLUTION` header on completed papers and the frontend `DISCLAIMER` header).

**Two variants:** `PAPER_DISCLAIMER` (for papers) and `BRAINSTORM_DISCLAIMER` (for brainstorm/aggregator databases).

**Completed papers** (`PaperLibrary`, `FinalAnswerView`) already carry a richer backend-embedded disclaimer with model attribution; the `hasDisclaimer()` check prevents double-prepending.

**Download helpers** (`downloadRawText`, `downloadPDFViaBackend`) accept an optional `disclaimerType` param that triggers the same `prependDisclaimer` logic before writing.

**Critical invariant:** Backend brainstorm files and in-progress paper files remain disclaimer-free so models never waste context tokens on disclaimer text.

---

## Paper Critique Modal (`PaperCritiqueModal.jsx`)

Ratings: Novelty, Correctness, Impact (1-10 scale). Up to 10 history entries. Regeneration with custom prompt.

**Integration localStorage keys:**
- `autonomous_critique_custom_prompt` — PaperLibrary + FinalAnswerView
- `compiler_critique_custom_prompt` — LivePaper

When a frontend storage prefix is active for multi-instance shared-origin use, these keys are automatically namespaced by the runtime layer rather than stored as one global browser-wide bucket.

---

## System Invariants

1. ALL model output MUST be sanitized — no exceptions
2. DOMPurify MUST block scripts — never relax FORBID_TAGS
3. Sanitization MUST occur AFTER LaTeX conversion (in both single-doc and per-chunk paths)
4. HTML entities MUST be decoded before LaTeX processing (first step)
5. TikZ environments MUST be pre-processed — KaTeX cannot render them; remove surrounding math delimiters (all three patterns)
6. KaTeX maxExpand MUST be 5000
7. Line break conversion MUST happen AFTER KaTeX — prevents SVG corruption
8. Rendering pipeline ordering anchors MUST be preserved (same helpers/order in each chunk)
9. Raw text view never processes HTML — plain text only
10. PDF generation captures sanitized content
11. Chunks MUST split only outside math, environments, braces, and code (at a newline, else whitespace) — never mid-math-environment
12. IntersectionObserver root margin MUST be ≥600px — prevents visible pop-in
13. Debounce delay applies ONLY to rendered mode — raw mode updates instantly
14. Chunk identity must remain separate from content revision; stable identities preserve measured heights, while cancellation/revision fences prevent stale HTML publication
15. Disclaimer MUST appear on all brainstorm/paper display and download paths — injected at frontend layer only, never stored in backend files consumed by models
