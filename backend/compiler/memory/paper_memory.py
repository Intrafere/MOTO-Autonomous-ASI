"""
Paper memory manager for compiler.
Handles paper file I/O, real-time updates, and word count tracking.
"""
import aiofiles
import asyncio
from typing import Optional, Callable
from pathlib import Path
import logging
import re

from backend.shared.config import system_config
from backend.shared.atomic_json import atomic_write_text

logger = logging.getLogger(__name__)

# Hardcoded paper anchor - serves as non-chronological stop token
PAPER_ANCHOR = "[HARD CODED END-OF-PAPER MARK -- ALL CONTENT SHOULD BE ABOVE THIS LINE]"

# Section placeholders - replaced when validated content is written
# These make it crystal clear to the AI where sections go and that they don't exist yet
ABSTRACT_PLACEHOLDER = "[HARD CODED PLACEHOLDER FOR THE ABSTRACT SECTION - TO BE WRITTEN AFTER THE INTRODUCTION IS COMPLETE]"
INTRO_PLACEHOLDER = "[HARD CODED PLACEHOLDER FOR INTRODUCTION SECTION - TO BE WRITTEN AFTER THE CONCLUSION SECTION IS COMPLETE]"
CONCLUSION_PLACEHOLDER = "[HARD CODED PLACEHOLDER FOR THE CONCLUSION SECTION - TO BE WRITTEN AFTER THE BODY SECTION IS COMPLETE]"

# Theorems appendix bracket markers - wrap the Lean-4-verified theorems appendix.
# System-managed; the body is free-form and may be empty (default placeholder line)
# or contain theorem entries appended by the rigor flow.
THEOREMS_APPENDIX_START = "[HARD CODED THEOREMS APPENDIX START -- LEAN 4 VERIFIED THEOREMS BELOW]"
THEOREMS_APPENDIX_END = "[HARD CODED THEOREMS APPENDIX END -- ALL APPENDIX CONTENT SHOULD BE ABOVE THIS LINE]"
APPENDIX_EMPTY_PLACEHOLDER = "[Theorems appendix - verified Lean 4 theorems not placed inline will appear here]"
AI_SELF_REVIEW_SECTION_TITLE = "AI Self-Review and Limitations"
AI_SELF_REVIEW_SECTION_HEADER = f"## {AI_SELF_REVIEW_SECTION_TITLE}"


_FAKE_PLACEHOLDER_INDICATORS = ("will be replaced", "to be written", "placeholder")
_SECTION_NAMES = {
    "abstract": "Abstract",
    "introduction": "Introduction",
    "conclusion": "Conclusions?",
}
_SECTION_PLACEHOLDERS = {
    "abstract": ABSTRACT_PLACEHOLDER,
    "introduction": INTRO_PLACEHOLDER,
    "conclusion": CONCLUSION_PLACEHOLDER,
}
_CONCLUSION_EQUIVALENTS = r"Conclusions?|Summary|Discussion|Final[ \t]+Remarks|Concluding[ \t]+Remarks"
_ROMAN_NUMERALS = (
    "I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI XVII XVIII XIX XX "
    "XXI XXII XXIII XXIV XXV XXVI XXVII XXVIII XXIX XXX"
).split()
# Where a section's own text ends whatever its heading style: a system marker, or
# the next heading that is certainly a section of the paper.
_SECTION_END_PATTERN = re.compile(
    r"^[ \t]*(?:"
    r"\[HARD CODED "
    r"|\\(?:section|chapter)\*?\{"
    r"|\\end\{abstract\}"
    r"|" + re.escape(AI_SELF_REVIEW_SECTION_HEADER) +
    r"|(?:##[ \t]+)?(?:(?:I|1)\.?[ \t]+)?(?:Abstract|Introduction|Conclusion)[ \t]*$"
    r")",
    re.MULTILINE,
)
_MARKDOWN_HEADING_PATTERN = re.compile(r"^[ \t]*#{1,6}[ \t]+\S", re.MULTILINE)


def _section_heading_pattern(section: str, *, any_title: bool) -> re.Pattern:
    """Heading line of one required section, in plain, markdown, bold, or LaTeX form.

    ``any_title`` also accepts longer titles, deeper markdown levels, bold labels,
    and the conclusion equivalents (Summary, Discussion, ...). Body text uses those
    too, so they only count once the section's own placeholder is gone.
    """
    name = _SECTION_NAMES[section]
    if any_title and section == "conclusion":
        name = _CONCLUSION_EQUIVALENTS
    number = {"abstract": "", "introduction": "(?:I|1)", "conclusion": r"(?:[IVXLCDM]+|\d+)"}[section]
    numbering = rf"(?:(?P<number>{number})\.?[ \t]+)?" if number else ""
    tex_numbering = rf"(?:(?P<tex_number>{number})\.?[ \t]*)?" if number else ""
    unmistakable = ""
    if section == "abstract":
        # An abstract may start on its heading's own line.
        ending = r"(?:\*{1,2}|\*{0,2}[ \t]*(?:$|[.:\u2014\u2013]|--))"
        tex_ending = r"[ \t]*"
    elif any_title:
        ending = r"\b(?:\*{0,2}[.:]?\*{0,2}|[^\n]{0,79}[^\n.,;])[ \t]*$"
        tex_ending = r"[^}\n]*"
    else:
        # "**Conclusion.**" and "3. Conclusion: ..." are also labels inside proofs.
        ending = r"\*{0,2}(?:[ \t]*(?:and\b|&)[^\n]{0,79}[^\n.,;])?[ \t]*$"
        tex_ending = r"(?:[ \t]*(?:and\b|\\?&|:)[^}\n]*)?"
        unmistakable = rf"(?=#|\*{{0,2}}{number}\.?[ \t]|(?:{name})[ \t]*$)"
    markdown = "#{1,6}" if any_title else "#{1,2}"
    return re.compile(
        rf"^[ \t]*(?:{unmistakable}(?:{markdown}[ \t]*)?\*{{0,2}}{numbering}\*{{0,2}}(?:{name}){ending}"
        rf"|\\(?:section|chapter)\*?\{{[ \t]*{tex_numbering}(?:{name}){tex_ending}\}}(?:[ \t]*\\label\{{[^}}\n]*\}})?"
        + (r"|\\begin\{abstract\}" if section == "abstract" else "")
        + r")",
        re.IGNORECASE | re.MULTILINE,
    )


def _next_numbered_heading(section: str, number: str | None, text: str) -> int | None:
    """Offset of the section numbered right after this one.

    Only the next number in sequence counts, so prose opening with initials
    ("V. Arnold proved ...") and lists that start at 1 stay part of the section.
    """
    if number and number.isdigit():
        current = int(number)
    elif number and number.upper() in _ROMAN_NUMERALS:
        current = _ROMAN_NUMERALS.index(number.upper()) + 1
    elif section == "conclusion":
        return None
    else:
        current = 1
    labels = [str(current + 1)]
    if current < len(_ROMAN_NUMERALS):
        labels.append(_ROMAN_NUMERALS[current])
    heading = re.search(
        rf"^[ \t]*(?:#{{1,2}}[ \t]+)?\*{{0,2}}(?:{'|'.join(labels)})\.[ \t]+[^\n]{{0,99}}[^\n.,;][ \t]*$",
        text,
        re.MULTILINE,
    )
    if heading is None or re.search(r"^[ \t]*(?:1|I|i)[.)][ \t]", text[:heading.start()], re.MULTILINE):
        return None
    return heading.start()


def _is_stand_in(text: str) -> bool:
    lowered = text.lower()
    return len(text) <= 300 and any(phrase in lowered for phrase in _FAKE_PLACEHOLDER_INDICATORS)


def is_section_written(section: str, paper_text: str) -> bool:
    """Whether the abstract, introduction, or conclusion holds real text.

    The one definition used by marker repair and by the coordinator's phase
    checks: when they disagree, a written section gets its placeholder back and
    the paper can never complete.

    Only the section's own text counts, so the rest of the paper and the system
    markers after a stand-in never make it look written: over 300 characters is
    real, shorter text with placeholder wording is not, and other short text
    needs more than 50 characters.
    """
    placeholder_present = _SECTION_PLACEHOLDERS[section] in paper_text
    pattern = _section_heading_pattern(section, any_title=not placeholder_present)
    for match in pattern.finditer(paper_text):
        rest = paper_text[match.end():]
        ends = []
        fixed_end = _SECTION_END_PATTERN.search(rest)
        if fixed_end:
            ends.append(fixed_end.start())
        groups = match.groupdict()
        numbered_end = _next_numbered_heading(
            section, groups.get("number") or groups.get("tex_number"), rest
        )
        if numbered_end is not None:
            ends.append(numbered_end)
        section_text = (rest[:min(ends)] if ends else rest).strip()
        # A markdown heading may open a subsection as well as the next section,
        # so it only ends the section when what came before it is a stand-in.
        subheading = _MARKDOWN_HEADING_PATTERN.search(section_text)
        if subheading and _is_stand_in(section_text[:subheading.start()].strip()):
            continue
        if len(section_text) > 50 and not _is_stand_in(section_text):
            return True
    return False


def remove_section_placeholder(paper_text: str, placeholder: str) -> str:
    """Drop one section placeholder, with its blank lines, once that section is written elsewhere."""
    return re.sub(
        r"\n*" + re.escape(placeholder) + r"[ \t]*\n*", "\n\n", paper_text, count=1
    ).lstrip("\n")


def format_live_paper_display(outline: str, paper: str) -> str:
    """The Live Paper text the compiler paper route shows: the outline, when there is one, above the paper."""
    if outline:
        return f"OUTLINE:\n{'='*80}\n\n{outline}\n\n{'='*80}\n\nPAPER:\n{'='*80}\n\n{paper}"
    return paper


class PaperMemory:
    """
    Manages the current paper state.
    - File I/O to compiler_paper.txt
    - Real-time updates for GUI
    - Word count tracking
    - Thread-safe operations
    - Version tracking
    """
    
    def __init__(self):
        self.version = 0
        self.rechunk_callback: Optional[Callable] = None
        self._lock = asyncio.Lock()
        self._initialized = False
        self._root_generation = system_config.runtime_root_generation
        self._file_path_override: Optional[Path] = None

    @property
    def file_path(self) -> Path:
        if self._file_path_override is not None:
            return self._file_path_override
        return Path(system_config.compiler_paper_file)

    @file_path.setter
    def file_path(self, value: str | Path) -> None:
        path = Path(value)
        default_path = Path(system_config.compiler_paper_file)
        self._file_path_override = (
            None
            if path.resolve(strict=False) == default_path.resolve(strict=False)
            else path
        )

    def _refresh_root(self) -> None:
        if self._root_generation != system_config.runtime_root_generation:
            self.version = 0
            self._initialized = False
            self._file_path_override = None
            self._root_generation = system_config.runtime_root_generation
    
    async def initialize(self) -> None:
        """Initialize paper memory."""
        async with self._lock:
            self._refresh_root()
            if self._initialized:
                return
            
            # Create file if doesn't exist
            self.file_path.parent.mkdir(parents=True, exist_ok=True)
            if not self.file_path.exists():
                await asyncio.to_thread(atomic_write_text, self.file_path, "")
            
            self._initialized = True
            logger.info("Paper memory initialized")
    
    async def _get_paper_unlocked(self) -> str:
        """Get current paper content (internal, assumes lock already held)."""
        if not self.file_path.exists():
            return ""
        
        async with aiofiles.open(self.file_path, 'r', encoding='utf-8') as f:
            content = await f.read()
        
        return content
    
    async def get_paper(self) -> str:
        """Get current paper content."""
        async with self._lock:
            return await self._get_paper_unlocked()
    
    def _strip_duplicate_anchors(self, content: str) -> str:
        """
        Remove all anchor occurrences from content.
        
        Args:
            content: Content to clean
        
        Returns:
            Content with anchors removed
        """
        return content.replace(PAPER_ANCHOR, "").strip()
    
    def _ensure_anchor(self, content: str) -> str:
        """
        Ensure paper ends with anchor marker.
        
        Args:
            content: Paper content
        
        Returns:
            Content with anchor appended at end
        """
        if not content.strip():
            return ""
        
        # Add anchor if not already at end
        content_stripped = content.rstrip()
        if not content_stripped.endswith(PAPER_ANCHOR):
            return content_stripped + "\n\n" + PAPER_ANCHOR
        return content_stripped
    
    async def _update_paper_unlocked(self, new_paper: str) -> str:
        """
        Update paper file (internal, assumes lock already held).
        Does NOT trigger re-chunking callback - caller must handle that.
        
        Args:
            new_paper: New paper content
            
        Returns:
            The final content that was written (for rechunk callback)
        """
        # Strip any duplicate anchors from input
        cleaned = self._strip_duplicate_anchors(new_paper)
        
        # Ensure single anchor at end
        final_content = self._ensure_anchor(cleaned)
        
        # Write to file
        await asyncio.to_thread(atomic_write_text, self.file_path, final_content)
        
        # Increment version
        self.version += 1
        
        logger.info(f"Paper updated (version {self.version}, {self.get_word_count_sync(final_content)} words)")
        
        return final_content
    
    async def update_paper(self, new_paper: str) -> None:
        """
        Update paper and trigger re-chunking.
        Automatically strips duplicate anchors and ensures single anchor at end.
        
        Args:
            new_paper: New paper content
        """
        async with self._lock:
            final_content = await self._update_paper_unlocked(new_paper)
        
        # Trigger re-chunking callback OUTSIDE the lock to avoid deadlock
        if self.rechunk_callback:
            try:
                await self.rechunk_callback(final_content)
            except Exception as e:
                logger.error(f"Re-chunking callback failed: {e}")
    
    async def get_word_count(self) -> int:
        """Get current paper word count."""
        content = await self.get_paper()
        return self.get_word_count_sync(content)
    
    def get_word_count_sync(self, text: str) -> int:
        """Get word count from text (synchronous)."""
        if not text:
            return 0
        return len(text.split())
    
    async def is_empty(self) -> bool:
        """Check if paper is empty."""
        content = await self.get_paper()
        return len(content.strip()) == 0
    
    def set_rechunk_callback(self, callback: Callable) -> None:
        """Set callback to trigger re-chunking when paper updated."""
        self.rechunk_callback = callback
    
    def get_version(self) -> int:
        """Get current paper version."""
        return self.version
    
    async def initialize_with_placeholders(self, first_body_content: str) -> None:
        """
        Initialize paper with first body content and all section placeholders.
        Called when the first body section is accepted.
        
        Args:
            first_body_content: The first body section content (already validated)
        """
        # Build paper with placeholders framing the body content.
        # Appendix block sits between the conclusion placeholder and the paper anchor;
        # its body starts as the empty-placeholder line and is later replaced /
        # appended to by append_to_theorems_appendix.
        paper = (
            f"{ABSTRACT_PLACEHOLDER}\n\n"
            f"{INTRO_PLACEHOLDER}\n\n"
            f"{first_body_content}\n\n"
            f"{CONCLUSION_PLACEHOLDER}\n\n"
            f"{THEOREMS_APPENDIX_START}\n"
            f"{APPENDIX_EMPTY_PLACEHOLDER}\n"
            f"{THEOREMS_APPENDIX_END}\n\n"
            f"{PAPER_ANCHOR}"
        )
        
        async with self._lock:
            await asyncio.to_thread(atomic_write_text, self.file_path, paper)
            
            self.version += 1
            logger.info(f"Paper initialized with placeholders (version {self.version})")
        
        # Trigger re-chunking callback
        if self.rechunk_callback:
            try:
                await self.rechunk_callback(paper)
            except Exception as e:
                logger.error(f"Re-chunking callback failed: {e}")
    
    async def replace_placeholder(self, placeholder: str, content: str) -> bool:
        """
        Replace a placeholder with validated content.
        Each placeholder is replaced exactly once.
        
        Args:
            placeholder: The placeholder constant to replace
            content: The validated section content
        
        Returns:
            True if placeholder was found and replaced, False otherwise
        """
        async with self._lock:
            if not self.file_path.exists():
                logger.warning("Cannot replace placeholder: paper file does not exist")
                return False
            
            async with aiofiles.open(self.file_path, 'r', encoding='utf-8') as f:
                paper = await f.read()
            
            if placeholder not in paper:
                logger.warning(f"Placeholder not found in paper: {placeholder[:50]}...")
                return False
            
            # Replace the placeholder with the content (only once)
            new_paper = paper.replace(placeholder, content, 1)
            
            await asyncio.to_thread(atomic_write_text, self.file_path, new_paper)
            
            self.version += 1
            logger.info(f"Placeholder replaced (version {self.version})")
        
        # Trigger re-chunking callback OUTSIDE the lock
        if self.rechunk_callback:
            try:
                await self.rechunk_callback(new_paper)
            except Exception as e:
                logger.error(f"Re-chunking callback failed: {e}")
        
        return True
    
    def has_placeholder(self, placeholder: str, paper_content: str) -> bool:
        """
        Check if a placeholder exists in the paper content.
        
        Args:
            placeholder: The placeholder constant to check
            paper_content: The current paper content
        
        Returns:
            True if placeholder is present, False otherwise
        """
        return placeholder in paper_content
    
    async def clear_body_section(self) -> None:
        """
        Clear body section but preserve placeholders.
        Removes all content between the first body content and CONCLUSION_PLACEHOLDER.
        Keeps Abstract, Introduction, and Conclusion placeholders intact.
        """
        final_content = None
        
        async with self._lock:
            # Use unlocked version since we already hold the lock
            current_paper = await self._get_paper_unlocked()
            
            if not current_paper:
                logger.warning("Cannot clear body - paper is empty")
                return
            
            # Find where body content starts (after Abstract and Introduction placeholders)
            lines = current_paper.split('\n')
            body_start_idx = None
            body_end_idx = None
            
            # Find first non-placeholder, non-anchor line (this is body content)
            for i, line in enumerate(lines):
                if (line.strip() and 
                    ABSTRACT_PLACEHOLDER not in line and
                    INTRO_PLACEHOLDER not in line and
                    CONCLUSION_PLACEHOLDER not in line and
                    THEOREMS_APPENDIX_START not in line and
                    THEOREMS_APPENDIX_END not in line and
                    PAPER_ANCHOR not in line):
                    body_start_idx = i
                    break
            
            # Find where body ends (at CONCLUSION_PLACEHOLDER, THEOREMS_APPENDIX_START, or PAPER_ANCHOR)
            for i, line in enumerate(lines):
                if (CONCLUSION_PLACEHOLDER in line
                        or THEOREMS_APPENDIX_START in line
                        or PAPER_ANCHOR in line):
                    body_end_idx = i
                    break
            
            if body_start_idx is None:
                logger.info("No body content found to clear")
                return
            
            # Reconstruct paper with body section removed
            new_lines = []
            
            # Keep placeholders before body
            new_lines.extend(lines[:body_start_idx])
            
            # Skip body content, add everything from conclusion placeholder onward
            if body_end_idx is not None:
                new_lines.extend(lines[body_end_idx:])
            
            new_paper = '\n'.join(new_lines)
            
            # Save using unlocked version since we already hold the lock
            final_content = await self._update_paper_unlocked(new_paper)
            
            logger.info(f"Cleared body section (lines {body_start_idx} to {body_end_idx})")
        
        # Trigger re-chunking callback OUTSIDE the lock to avoid deadlock
        if final_content and self.rechunk_callback:
            try:
                await self.rechunk_callback(final_content)
            except Exception as e:
                logger.error(f"Re-chunking callback failed after clearing body: {e}")
    
    async def get_previous_versions(self) -> list:
        """
        Compatibility endpoint for older clients.

        Rewrites are no longer performed, so there are no previous body
        versions to expose.
        """
        return []
    
    def _extract_document_regions(self, paper: str) -> tuple[str, str, str]:
        """
        Split a paper into main body, appendix body, and post-appendix content.
        
        The "body" is all non-marker content that sits OUTSIDE the
        THEOREMS_APPENDIX_START / THEOREMS_APPENDIX_END brackets. The
        "appendix body" is everything BETWEEN those two markers (preserved
        verbatim so repair operations never lose verified-theorem entries).
        
        Marker lines themselves (placeholders + anchor + appendix brackets)
        are stripped from the body half; they get re-emitted by the repair
        logic.
        
        Args:
            paper: Raw paper content
        
        Returns:
            (body_text, appendix_body_text, post_appendix_text), each stripped.
        """
        lines = paper.split('\n')
        body_lines: list[str] = []
        appendix_lines: list[str] = []
        post_appendix_lines: list[str] = []
        in_appendix = False
        appendix_finished = False
        
        for line in lines:
            if THEOREMS_APPENDIX_START in line:
                in_appendix = True
                continue
            if THEOREMS_APPENDIX_END in line:
                in_appendix = False
                appendix_finished = True
                continue
            
            if in_appendix:
                appendix_lines.append(line)
                continue

            if appendix_finished:
                if PAPER_ANCHOR not in line:
                    post_appendix_lines.append(line)
                continue
            
            # Outside the appendix: skip structural markers
            if (ABSTRACT_PLACEHOLDER in line
                    or INTRO_PLACEHOLDER in line
                    or CONCLUSION_PLACEHOLDER in line
                    or PAPER_ANCHOR in line):
                continue
            
            body_lines.append(line)
        
        return (
            '\n'.join(body_lines).strip(),
            '\n'.join(appendix_lines).strip(),
            '\n'.join(post_appendix_lines).strip(),
        )
    
    def _build_appendix_block(self, appendix_body: str) -> str:
        """
        Produce the fully-bracketed appendix block as it should appear in
        the paper file. When the caller has no entries yet, the empty
        placeholder line is used so the LLM-facing rendering stays readable.
        """
        body = (appendix_body or "").strip()
        if not body:
            body = APPENDIX_EMPTY_PLACEHOLDER
        return (
            f"{THEOREMS_APPENDIX_START}\n"
            f"{body}\n"
            f"{THEOREMS_APPENDIX_END}"
        )
    
    async def append_to_theorems_appendix(self, theorem_entry: str) -> bool:
        """
        Atomically append a verified-theorem entry to the Theorems Appendix.
        
        - Locates the THEOREMS_APPENDIX_END marker and inserts the new entry
          immediately above it.
        - If the appendix is still carrying the default APPENDIX_EMPTY_PLACEHOLDER
          line, that line is replaced wholesale by the new entry (first entry).
        - If neither marker exists yet, the paper is left untouched and False
          is returned (caller should trigger ensure_markers_intact first).
        - Triggers the re-chunking callback outside the lock so RAG sees the
          new theorem text.
        
        Args:
            theorem_entry: Preformatted entry (statement + Lean code + trailing
                separator). Caller controls formatting.
        
        Returns:
            True on success, False when the paper is missing or markers aren't
            present yet.
        """
        entry = (theorem_entry or "").strip()
        if not entry:
            logger.warning("append_to_theorems_appendix called with empty entry")
            return False
        
        final_content: Optional[str] = None
        
        async with self._lock:
            if not self.file_path.exists():
                logger.warning("Cannot append to appendix: paper file does not exist")
                return False
            
            async with aiofiles.open(self.file_path, 'r', encoding='utf-8') as f:
                paper = await f.read()
            
            if THEOREMS_APPENDIX_START not in paper or THEOREMS_APPENDIX_END not in paper:
                logger.warning(
                    "Appendix markers missing - cannot append theorem entry. "
                    "Caller should call ensure_markers_intact() first."
                )
                return False
            
            _, appendix_body, _ = self._extract_document_regions(paper)
            proof_id_match = re.search(r"(?m)^\s*Proof ID:\s*(\S+)\s*$", entry)
            if proof_id_match and re.search(
                rf"(?m)^\s*Proof ID:\s*{re.escape(proof_id_match.group(1))}\s*$",
                appendix_body,
            ):
                logger.info(
                    "Skipping duplicate theorem appendix entry for proof id %s",
                    proof_id_match.group(1),
                )
                return True
            
            # First real entry replaces the empty placeholder
            if not appendix_body or appendix_body.strip() == APPENDIX_EMPTY_PLACEHOLDER:
                new_appendix_body = entry
            else:
                new_appendix_body = f"{appendix_body}\n\n{entry}"
            
            # Reconstruct paper using the bracketed appendix block in the same
            # slot it currently occupies. Simplest correct approach: locate
            # the original bracket span and swap it out.
            start_idx = paper.find(THEOREMS_APPENDIX_START)
            end_idx = paper.find(THEOREMS_APPENDIX_END, start_idx)
            if start_idx < 0 or end_idx < 0:
                # Defensive: should not happen given the earlier guard.
                logger.error("Appendix markers disappeared between checks")
                return False
            end_idx += len(THEOREMS_APPENDIX_END)
            
            new_block = self._build_appendix_block(new_appendix_body)
            new_paper = paper[:start_idx] + new_block + paper[end_idx:]
            
            await asyncio.to_thread(atomic_write_text, self.file_path, new_paper)
            
            self.version += 1
            final_content = new_paper
            logger.info(
                f"Appended theorem to appendix (version {self.version}, "
                f"appendix now {len(new_appendix_body)} chars)"
            )
        
        # Trigger re-chunking callback OUTSIDE the lock to avoid deadlock
        if final_content and self.rechunk_callback:
            try:
                await self.rechunk_callback(final_content)
            except Exception as e:
                logger.error(f"Re-chunking callback failed after appendix append: {e}")
        
        return True

    def _remove_self_review_section(self, content: str) -> str:
        """Remove an existing AI self-review section before replacing it."""
        if not content:
            return ""

        title_pattern = re.escape(AI_SELF_REVIEW_SECTION_TITLE)
        header_pattern = (
            rf"(?:^|\n)\s*(?:#+\s*)?{title_pattern}\s*\n"
        )
        match = re.search(header_pattern, content, re.IGNORECASE)
        if not match:
            return content

        start = match.start()
        if start > 0 and content[start] == "\n":
            start += 1

        tail = content[match.end():]
        boundaries = [
            boundary.start()
            for pattern in (
                re.escape(THEOREMS_APPENDIX_START),
                re.escape(PAPER_ANCHOR),
            )
            if (boundary := re.search(pattern, tail))
        ]
        end = match.end() + min(boundaries) if boundaries else len(content)

        return (content[:start].rstrip() + "\n\n" + content[end:].lstrip()).strip()

    def _build_self_review_section(self, critique_feedback: str) -> str:
        """Build the final transparent self-review section from accepted critiques."""
        return (
            f"{AI_SELF_REVIEW_SECTION_HEADER}\n\n"
            "The following self-review notes were generated during the AI critique phase "
            "and accepted by the validator as substantive concerns, limitations, or "
            "improvement points. They are preserved transparently rather than being used "
            "to rewrite the paper.\n\n"
            f"{critique_feedback.strip()}"
        ).strip()

    async def append_self_review_section(self, critique_feedback: str) -> bool:
        """
        Append accepted critique feedback as the final AI self-review section.

        The section is placed after the Theorems Appendix when those markers
        exist, otherwise before the paper anchor. Existing self-review content
        is replaced so retries do not duplicate the section.
        """
        if not critique_feedback or not critique_feedback.strip():
            logger.info("No critique feedback supplied; skipping self-review append")
            return False

        final_content = None
        async with self._lock:
            paper = await self._get_paper_unlocked()
            if not paper.strip():
                logger.warning("Cannot append self-review section: paper is empty")
                return False

            cleaned = self._remove_self_review_section(paper)
            section = self._build_self_review_section(critique_feedback)

            anchor_idx = cleaned.find(PAPER_ANCHOR)
            if anchor_idx >= 0:
                before_anchor = cleaned[:anchor_idx].rstrip()
                anchor_and_after = cleaned[anchor_idx:].lstrip()
                new_paper = f"{before_anchor}\n\n{section}\n\n{anchor_and_after}"
            else:
                new_paper = f"{cleaned.rstrip()}\n\n{section}"

            final_content = await self._update_paper_unlocked(new_paper)
            logger.info("AI self-review section appended to paper")

        if final_content and self.rechunk_callback:
            try:
                await self.rechunk_callback(final_content)
            except Exception as e:
                logger.error(f"Re-chunking callback failed after self-review append: {e}")

        return True
    
    async def ensure_placeholders_exist(self) -> bool:
        """
        Ensure placeholders exist in the paper when resuming from an existing file.
        
        Papers created before the placeholder system or from older code versions
        may not have placeholders. This causes "old_string not found" failures
        when the model tries to use placeholder text as old_string.
        
        This method:
        1. Checks if ABSTRACT_PLACEHOLDER, INTRO_PLACEHOLDER, CONCLUSION_PLACEHOLDER exist
        2. If any are missing, attempts to reconstruct the paper with placeholders
        3. Only adds MISSING placeholders - doesn't duplicate existing ones
        
        Returns:
            True if placeholders were added, False if they already existed
        """
        async with self._lock:
            if not self.file_path.exists():
                logger.warning("Cannot ensure placeholders: paper file does not exist")
                return False
            
            async with aiofiles.open(self.file_path, 'r', encoding='utf-8') as f:
                paper = await f.read()
            
            if not paper.strip():
                logger.info("Paper is empty - no placeholders needed")
                return False
            
            # Check which placeholders are missing
            has_abstract_placeholder = ABSTRACT_PLACEHOLDER in paper
            has_intro_placeholder = INTRO_PLACEHOLDER in paper
            has_conclusion_placeholder = CONCLUSION_PLACEHOLDER in paper
            has_appendix_start = THEOREMS_APPENDIX_START in paper
            has_appendix_end = THEOREMS_APPENDIX_END in paper
            
            # Check for actual section content (not placeholders)
            # Use flexible patterns to detect if sections have been written
            # CRITICAL: Must distinguish between real content and fake placeholders inserted by model
            has_abstract_content = is_section_written("abstract", paper)
            has_intro_content = is_section_written("introduction", paper)
            has_conclusion_content = is_section_written("conclusion", paper)
            
            # Real section content supersedes its placeholder. If both are
            # present, rebuild below to strip the stale placeholder.
            if (((has_abstract_placeholder or has_abstract_content) and not (has_abstract_placeholder and has_abstract_content)) and
                    ((has_intro_placeholder or has_intro_content) and not (has_intro_placeholder and has_intro_content)) and
                    ((has_conclusion_placeholder or has_conclusion_content) and not (has_conclusion_placeholder and has_conclusion_content)) and
                    has_appendix_start and has_appendix_end):
                logger.info("Placeholders check: all sections present and appendix intact")
                return False
            
            logger.info(
                f"Placeholder check - abstract: {has_abstract_placeholder}/{has_abstract_content}, "
                f"intro: {has_intro_placeholder}/{has_intro_content}, "
                f"conclusion: {has_conclusion_placeholder}/{has_conclusion_content}, "
                f"appendix: {has_appendix_start}/{has_appendix_end}"
            )
            
            # Need to add missing placeholders. Preserve any existing appendix
            # body content while we rebuild the skeleton.
            body_content, appendix_body, post_appendix_content = (
                self._extract_document_regions(paper)
            )
            
            if not body_content:
                logger.warning("No body content found - cannot add placeholders to empty paper")
                return False
            
            # Reconstruct paper with placeholders for missing sections
            # Add placeholder for ANY section that hasn't been written yet (actual content doesn't exist)
            # This preserves placeholders during repair, even when repairing for other missing markers
            new_paper_parts = []
            
            # Abstract at top (if section not written yet - need placeholder)
            if not has_abstract_content:
                new_paper_parts.append(ABSTRACT_PLACEHOLDER)
                new_paper_parts.append("")
            
            # Introduction after abstract (if section not written yet - need placeholder)
            if not has_intro_content:
                new_paper_parts.append(INTRO_PLACEHOLDER)
                new_paper_parts.append("")
            
            # Body content
            new_paper_parts.append(body_content)
            new_paper_parts.append("")
            
            # Conclusion before anchor (if section not written yet - need placeholder)
            if not has_conclusion_content:
                new_paper_parts.append(CONCLUSION_PLACEHOLDER)
                new_paper_parts.append("")
            
            # Theorems Appendix (preserve existing entries if any, otherwise
            # insert the empty placeholder line inside the bracket pair)
            new_paper_parts.append(self._build_appendix_block(appendix_body))
            new_paper_parts.append("")

            if post_appendix_content:
                new_paper_parts.append(post_appendix_content)
                new_paper_parts.append("")
            
            # Anchor at end
            new_paper_parts.append(PAPER_ANCHOR)
            
            new_paper = '\n'.join(new_paper_parts)
            
            # Write updated paper
            await asyncio.to_thread(atomic_write_text, self.file_path, new_paper)
            
            self.version += 1
            logger.info(f"Added missing placeholders to paper (version {self.version})")
            
            return True
    
    async def ensure_markers_intact(self) -> bool:
        """
        Lightweight check to ensure all required markers exist in the paper.
        
        Called BEFORE every old_string match operation to prevent failures
        caused by missing markers during normal operation.
        
        This is simpler than ensure_placeholders_exist() - it just checks
        for marker presence and adds them if missing, without complex
        resume logic.
        
        Returns:
            True if markers were repaired, False if they were already intact
        """
        async with self._lock:
            if not self.file_path.exists():
                return False
            
            async with aiofiles.open(self.file_path, 'r', encoding='utf-8') as f:
                paper = await f.read()
            
            if not paper.strip():
                return False
            
            # Quick check: if all markers exist, no repair needed
            has_abstract_placeholder = ABSTRACT_PLACEHOLDER in paper
            has_intro_placeholder = INTRO_PLACEHOLDER in paper
            has_conclusion_placeholder = CONCLUSION_PLACEHOLDER in paper
            has_anchor = PAPER_ANCHOR in paper
            has_appendix_start = THEOREMS_APPENDIX_START in paper
            has_appendix_end = THEOREMS_APPENDIX_END in paper
            
            # Check for actual section content (not placeholders)
            # CRITICAL: Must distinguish between real content and fake placeholders inserted by model
            has_abstract_content = is_section_written("abstract", paper)
            has_intro_content = is_section_written("introduction", paper)
            has_conclusion_content = is_section_written("conclusion", paper)
            
            # Real section content supersedes its placeholder. If both are
            # present, rebuild below to strip the stale placeholder.
            if ((has_abstract_placeholder or has_abstract_content) and not (has_abstract_placeholder and has_abstract_content)) and \
               ((has_intro_placeholder or has_intro_content) and not (has_intro_placeholder and has_intro_content)) and \
               ((has_conclusion_placeholder or has_conclusion_content) and not (has_conclusion_placeholder and has_conclusion_content)) and \
               has_anchor and has_appendix_start and has_appendix_end:
                return False
            
            # Need to repair - preserve body + appendix body across the rebuild
            body_content, appendix_body, post_appendix_content = (
                self._extract_document_regions(paper)
            )
            
            if not body_content:
                # Empty paper - just ensure anchor exists
                if not has_anchor:
                    await asyncio.to_thread(atomic_write_text, self.file_path, PAPER_ANCHOR)
                    self.version += 1
                    return True
                return False
            
            # Reconstruct paper with missing markers
            new_paper_parts = []
            
            # Abstract at top (if section not written yet - need placeholder)
            if not has_abstract_content:
                new_paper_parts.append(ABSTRACT_PLACEHOLDER)
                new_paper_parts.append("")
            
            # Introduction (if section not written yet - need placeholder)
            if not has_intro_content:
                new_paper_parts.append(INTRO_PLACEHOLDER)
                new_paper_parts.append("")
            
            # Body content
            new_paper_parts.append(body_content)
            new_paper_parts.append("")
            
            # Conclusion (if section not written yet - need placeholder)
            if not has_conclusion_content:
                new_paper_parts.append(CONCLUSION_PLACEHOLDER)
                new_paper_parts.append("")
            
            # Theorems Appendix (preserve existing entries, default otherwise)
            new_paper_parts.append(self._build_appendix_block(appendix_body))
            new_paper_parts.append("")

            if post_appendix_content:
                new_paper_parts.append(post_appendix_content)
                new_paper_parts.append("")
            
            # Anchor at end
            new_paper_parts.append(PAPER_ANCHOR)
            
            new_paper = '\n'.join(new_paper_parts)
            
            # Write repaired paper
            await asyncio.to_thread(atomic_write_text, self.file_path, new_paper)
            
            self.version += 1
            logger.info(f"Repaired missing markers in paper (version {self.version})")
            
            return True


# Global paper memory instance
paper_memory = PaperMemory()

