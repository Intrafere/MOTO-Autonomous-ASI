"""Tier 3 triggering, completion, and model credits across fresh, forced, and resumed runs."""
from __future__ import annotations

import inspect
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from backend.aggregator.memory.shared_training import SharedTrainingMemory
from backend.autonomous.core.autonomous_coordinator import AutonomousCoordinator
from backend.autonomous.memory.final_answer_memory import FinalAnswerMemory
from backend.compiler.core import compiler_coordinator as compiler_module

module = import_module("backend.autonomous.core.autonomous_coordinator")


def _coordinator() -> AutonomousCoordinator:
    coordinator = AutonomousCoordinator()
    coordinator._broadcast = AsyncMock()
    coordinator._save_workflow_state = AsyncMock()
    return coordinator


@pytest.mark.asyncio
@pytest.mark.parametrize("due, completed", [(False, False), (True, False), (True, True)])
async def test_cycle_check_stops_research_only_for_a_complete_answer(due, completed):
    coordinator = _coordinator()
    coordinator._should_trigger_tier3 = AsyncMock(return_value=due)
    coordinator._tier3_final_answer_workflow = AsyncMock(return_value=completed)
    coordinator._record_tier3_completion = AsyncMock()

    assert await coordinator._run_tier3_check_after_brainstorm_cycle() is completed

    assert coordinator._tier3_final_answer_workflow.await_count == int(due)
    assert coordinator._record_tier3_completion.await_count == int(completed)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["topic_exploration", "tier2_paper_writing", "tier1_aggregation"])
async def test_every_resumed_cycle_reaches_the_tier3_check(phase, monkeypatch, tmp_path):
    coordinator = _coordinator()
    coordinator._running = True
    coordinator._allow_research_papers = True
    coordinator._allow_mathematical_proofs = False
    database = tmp_path / "brainstorm.txt"
    database.write_text("content", encoding="utf-8")

    async def compile_paper(*_args, **_kwargs):
        # Three papers end the cycle without a continuation decision.
        coordinator._brainstorm_paper_count = 3
        return True

    metadata = SimpleNamespace(status="in_progress", papers_generated=[], topic_prompt="topic")
    monkeypatch.setattr(module.brainstorm_memory, "get_metadata", AsyncMock(return_value=metadata))
    monkeypatch.setattr(module.brainstorm_memory, "get_database_path", Mock(return_value=str(database)))
    for name, value in {
        "_topic_exploration_phase": "candidates",
        "_topic_selection_loop": "new_topic",
        "_select_brainstorm_references": None,
        "_brainstorm_aggregation_loop": True,
        "_recover_brainstorm_acceptance_count": 0,
        "_record_brainstorm_paper_done": None,
        "_is_paper_saved": False,
    }.items():
        monkeypatch.setattr(coordinator, name, AsyncMock(return_value=value), raising=False)
    coordinator._paper_compilation_workflow = compile_paper
    check = AsyncMock(return_value=True)
    coordinator._run_tier3_check_after_brainstorm_cycle = check

    state = {
        "current_tier": "tier1_aggregation" if phase == "topic_exploration" else phase,
        "paper_phase": phase if phase == "topic_exploration" else None,
        "current_topic_id": None if phase == "topic_exploration" else "topic_001",
        "current_paper_id": "paper_001" if phase == "tier2_paper_writing" else None,
    }
    await _run_loop(coordinator, state)

    check.assert_awaited_once()


async def _run_loop(coordinator, state):
    import asyncio

    loop = coordinator._run_research_loop
    names = list(inspect.signature(loop).parameters)
    kwargs = {names[0]: state}
    if "fallback_role_id" in names:
        kwargs["fallback_role_id"] = "autonomous_topic_selector"
    await asyncio.wait_for(loop(**kwargs), timeout=20)


@pytest.mark.asyncio
@pytest.mark.parametrize("accepted, armed_before", [(True, False), (False, False), (False, True)])
async def test_refused_complete_current_force_does_not_arm_tier3(accepted, armed_before):
    coordinator = _coordinator()
    coordinator._running = True
    coordinator._state.current_tier = "tier1_aggregation"
    coordinator._force_tier3_after_paper = armed_before
    coordinator.force_paper_writing = AsyncMock(return_value=accepted)
    with patch.object(module.paper_library, "get_all_papers", AsyncMock(return_value=[{"paper_id": "p"}])):
        result = await coordinator.force_tier3_final_answer(mode="complete_current")
    assert result["success"] is accepted
    assert coordinator._force_tier3_after_paper is (accepted or armed_before)


@pytest.mark.asyncio
@pytest.mark.parametrize("topic_id", [None, "topic_007"])
async def test_short_form_answer_is_saved_without_a_brainstorm(topic_id, monkeypatch):
    coordinator = _coordinator()
    coordinator._current_topic_id = topic_id
    coordinator._current_paper_tracker = object()  # left by an interrupted paper
    coordinator._allow_mathematical_proofs = False
    coordinator._schedule_auto_paper_critique_if_missing = AsyncMock()
    save = AsyncMock(return_value=SimpleNamespace(word_count=3, source_brainstorm_ids=[]))
    reference = AsyncMock()
    monkeypatch.setattr(module.paper_library, "save_paper", save)
    monkeypatch.setattr(module.research_metadata, "register_paper", AsyncMock())
    monkeypatch.setattr(module.brainstorm_memory, "add_paper_reference", reference)

    await coordinator._handle_paper_completion(
        "FINAL_ANSWER_1", "Answer", "Abstract\n\nAn answer.", "outline", [], is_final_answer=True
    )

    saved = save.await_args.kwargs
    assert saved["source_brainstorm_ids"] == []
    assert saved["source_brainstorm_content"] == ""
    assert saved["content"] == "Abstract\n\nAn answer."
    reference.assert_not_awaited()


@pytest.mark.asyncio
async def test_resumed_tier3_keeps_the_calls_already_counted():
    memory = FinalAnswerMemory()
    memory._save_state = AsyncMock()
    await memory.initialize_model_tracking("prompt")
    await memory.track_model_call("model-a")

    await memory.ensure_model_tracking("prompt")
    await memory.track_model_call("model-a")
    assert memory._state.model_usage.total_api_calls == 2

    memory._state.model_usage = None
    await memory.ensure_model_tracking("prompt")
    assert memory._state.model_usage.total_api_calls == 0


def test_each_accepted_candidate_is_one_entry():
    rule = "=" * 80
    text = "\n\n".join(
        f"{rule}\nSUBMISSION #{n} | Accepted: 2026-01-0{n}\n{rule}\n\nQuestion {n}\n\nSecond paragraph {n}\n"
        for n in (1, 2, 4)
    )
    assert SharedTrainingMemory().parse_submission_contents(text) == [
        f"Question {n}\n\nSecond paragraph {n}" for n in (1, 2, 4)
    ]


def _submitter(submitter_id: int, summary: str):
    entries = ({"validator_summary": summary, "submission_preview": f"idea {submitter_id}"},)
    return SimpleNamespace(
        submitter_id=submitter_id,
        local_memory=SimpleNamespace(get_rejection_entries=AsyncMock(return_value=entries)),
    )


@pytest.mark.asyncio
async def test_exhaustion_signals_trigger_one_early_review():
    coordinator = _coordinator()
    coordinator._brainstorm_aggregator = SimpleNamespace(
        submitters=[_submitter(1, "Topic exhausted"), _submitter(2, "A gap in step 2")]
    )
    assert await coordinator._check_early_completion_triggers() is False

    coordinator._brainstorm_aggregator.submitters[1] = _submitter(2, "No new insights here")
    assert await coordinator._check_early_completion_triggers() is True
    # The same rejections never ask for another review.
    assert await coordinator._check_early_completion_triggers() is False


@pytest.mark.asyncio
async def test_a_submitter_dropping_out_does_not_reuse_the_other_signals():
    coordinator = _coordinator()
    submitters = [_submitter(n, "Topic exhausted") for n in (1, 2, 3)]
    coordinator._brainstorm_aggregator = SimpleNamespace(submitters=submitters)
    assert await coordinator._check_early_completion_triggers() is True
    submitters[2] = _submitter(3, "A gap in step 2")
    assert await coordinator._check_early_completion_triggers() is False


@pytest.mark.asyncio
async def test_disabled_tier3_is_not_left_marked_active_on_resume(monkeypatch):
    coordinator = _coordinator()
    coordinator._running = True
    coordinator._tier3_enabled = False
    coordinator._tier3_forced = False
    coordinator._tier3_active = True

    async def explore(*_args, **_kwargs):
        coordinator._stop_event.set()
        coordinator._running = False
        return ""

    coordinator._topic_exploration_phase = explore
    monkeypatch.setattr(
        module.final_answer_memory, "get_state", Mock(return_value=SimpleNamespace(status="assessing"))
    )
    set_active = AsyncMock()
    monkeypatch.setattr(module.final_answer_memory, "set_active", set_active)
    await _run_loop(coordinator, {"current_tier": "tier3_final_answer"})
    set_active.assert_awaited_once_with(False)
    assert coordinator._tier3_active is False


@pytest.mark.asyncio
async def test_a_paper_resumed_after_a_restart_gets_its_own_credits(monkeypatch):
    coordinator = _coordinator()
    coordinator._user_research_prompt = "prompt"
    installed = []
    monkeypatch.setattr(module.api_client_manager, "set_model_tracking_callback", installed.append)
    monkeypatch.setattr(module.rag_manager, "clear_all_documents_async", AsyncMock())

    class _Compiler:
        def __init__(self):
            self.autonomous_mode = False

        async def initialize(self, **_kwargs):
            await installed[-1]("model-a")
            raise RuntimeError("stop here")

        async def stop(self):
            pass

        def __getattr__(self, _name):
            return AsyncMock()

    monkeypatch.setattr(module, "CompilerCoordinator", _Compiler)
    try:
        await coordinator._compile_paper("paper_001", "Title", [], is_resume=True, resume_phase="body")
    except RuntimeError:
        pass
    assert coordinator._current_paper_tracker.get_models_dict() == {"model-a": 1}


@pytest.mark.asyncio
async def test_paper_calls_are_credited_to_the_current_paper(monkeypatch):
    installed = []
    monkeypatch.setattr(module.api_client_manager, "set_model_tracking_callback", installed.append)
    coordinator = _coordinator()
    coordinator._current_paper_tracker = SimpleNamespace(track_call=Mock())
    coordinator._enable_paper_model_tracking()
    await installed[0]("model-a")
    coordinator._current_paper_tracker.track_call.assert_called_once_with("model-a")


@pytest.mark.asyncio
@pytest.mark.parametrize("section, real", [
    ("XI. Conclusion\n*placeholder*", False),
    ("XI. Conclusion\nThis will be replaced once the body is done, as a later step.", False),
    ("XI. Conclusion\n", False),
    ("XI. Conclusion\nThe bound holds for every graph, and it is sharp for complete graphs.", True),
    ("XI. Conclusion\n" + "The placeholder variable is bound by the outer sum. " * 8, True),
])
async def test_only_the_sections_own_text_decides_whether_it_is_written(section, real):
    from backend.compiler.memory import paper_memory as pm

    paper = (
        f"{pm.ABSTRACT_PLACEHOLDER}\n\n{pm.INTRO_PLACEHOLDER}\n\nII. Body\n\n{'Body text. ' * 60}\n\n"
        f"{section}\n\n{pm.THEOREMS_APPENDIX_START}\n{pm.APPENDIX_EMPTY_PLACEHOLDER}\n"
        f"{pm.THEOREMS_APPENDIX_END}\n\n{pm.PAPER_ANCHOR}"
    )
    assert pm.is_section_written("conclusion", paper) is real
    # A stand-in before the body is not saved by the body that follows it.
    early = f"Abstract\n*placeholder*\n\nI. Introduction\n{'Real text. ' * 60}\n\nII. Body\nText"
    assert pm.is_section_written("abstract", early) is False
    assert pm.is_section_written("introduction", early) is True


@pytest.mark.parametrize("paper, real", [
    ("## I. Introduction\n*to be written*\n\n## II. Prelim\n" + "Body text. " * 90, False),
    ("## Introduction\n*to be written*\n\n## Prelim\n" + "Body text. " * 90, False),
    ("Introduction\n*to be written*\n\n2. Prelim\n" + "Body text. " * 90, False),
    ("\\section{Introduction}\n*to be written*\n\n\\section{Prelim}\n" + "Body text. " * 90, False),
    # A section's own subsections and lists stay part of it.
    ("## I. Introduction\n### Motivation\n" + "Why it matters. " * 30, True),
    ("Introduction\n\n1. We bound the chromatic number of every such graph from above.\n\n2. We show it is sharp.", True),
    ("Introduction\nWe prove:\n\n1. The upper bound\n\n2. The lower bound\n\n" + "Both use counting. " * 20, True),
])
def test_section_text_ends_at_the_next_section_in_every_heading_style(paper, real):
    from backend.compiler.memory import paper_memory as pm

    assert pm.is_section_written("introduction", paper) is real


@pytest.mark.parametrize("opening", ["L. Euler asked", "V. Arnold proved", "C. elegans is", "I. Newton wrote", "X. Li et al. show"])
@pytest.mark.parametrize("heading, section", [
    ("Abstract", "abstract"), ("I. Introduction", "introduction"), ("VI. Conclusion", "conclusion"),
])
def test_a_section_opening_with_initials_is_written(opening, heading, section):
    from backend.compiler.memory import paper_memory as pm

    text = f"{heading}\n\n{opening} something\nabout this problem. " + "We study it in detail. " * 20
    assert pm.is_section_written(section, text) is True


STYLES = {
    "roman": ("Abstract", "I. Introduction", "II. Methods", "III. Conclusion"),
    "markdown": ("# Abstract", "## I. Introduction", "## II. Methods", "## Conclusion"),
    "bold": ("**Abstract.**", "**I. Introduction**", "II. Methods", "**III. Conclusions**"),
    "latex": ("\\begin{abstract}", "\\section{Introduction}\\label{sec:i}", "\\section{Methods}", "\\section{Conclusion}"),
    "arabic": ("Abstract", "1. Introduction", "II. Methods", "3. Conclusion"),
    "run_in": ("**Abstract**\u2014We begin here.", "Introduction.", "II. Methods", "III. Conclusion."),
    "bold_run_in": ("**Abstract** We begin here.", "**Introduction**", "II. Methods", "**Conclusion:**"),
    "dash": ("Abstract\u2014We begin here.", "## I. Introduction\n\n## 1.1 Background", "II. Methods", "# Conclusion\n\n# Findings"),
    "titled": ("Abstract", "I. Introduction to the Problem", "II. Methods", "III. Discussion"),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("style", STYLES)
async def test_a_paper_in_any_heading_style_can_complete(style, monkeypatch, tmp_path):
    """Repair and the phase gates agree, so a written section never gets its placeholder back."""
    from backend.compiler.memory import paper_memory as pm

    monkeypatch.setattr(pm.system_config, "compiler_paper_file", str(tmp_path / "paper.txt"))
    memory = pm.PaperMemory()
    await memory.initialize()
    monkeypatch.setattr(compiler_module, "paper_memory", memory)
    compiler = compiler_module.CompilerCoordinator()
    compiler._broadcast = AsyncMock()
    compiler._run_pre_abstract_red_team_review = AsyncMock()
    abstract, introduction, body, conclusion = STYLES[style]
    prose = "\n" + "This sentence carries real content. " * 20
    await memory.update_paper(f"{body}{prose}")
    await memory.ensure_markers_intact()

    compiler.autonomous_mode = True
    for phase, heading, placeholder in (
        ("conclusion", conclusion, pm.CONCLUSION_PLACEHOLDER),
        ("introduction", introduction, pm.INTRO_PLACEHOLDER),
        ("abstract", abstract, pm.ABSTRACT_PLACEHOLDER),
    ):
        compiler.autonomous_section_phase = phase
        assert placeholder in await memory.get_paper()
        assert await memory.replace_placeholder(placeholder, f"{heading}{prose}")
        await memory.ensure_markers_intact()
        await memory.ensure_placeholders_exist()
        assert placeholder not in await memory.get_paper()
        done = await compiler._check_phase_transition(section_complete=True)
    assert done is True
    assert compiler.autonomous_paper_complete is True


@pytest.mark.asyncio
async def test_a_body_discussion_does_not_pass_the_conclusion_phase(monkeypatch):
    from backend.compiler.memory import paper_memory as pm

    paper = "IV. Discussion of Failure Modes\n" + "Body text. " * 60 + f"\n\n{pm.CONCLUSION_PLACEHOLDER}"
    monkeypatch.setattr(compiler_module, "paper_memory", SimpleNamespace(
        get_paper=AsyncMock(return_value=paper), get_word_count=AsyncMock(return_value=100)
    ))
    compiler = compiler_module.CompilerCoordinator()
    compiler._broadcast = AsyncMock()
    compiler.autonomous_mode = True
    compiler.autonomous_section_phase = "conclusion"
    assert await compiler._check_phase_transition(section_complete=True) is False
    assert compiler.autonomous_section_phase == "conclusion"


@pytest.mark.parametrize("heading", ["II. Discussion", "**Conclusion.**", "**Conclusion**", "Conclusion:", "### Conclusion of the proof",
    "3. Conclusion: combining the two steps, we obtain", "3. **Conclusion:** combining the steps, we obtain", "**3. Conclusion.**",
])
def test_a_body_label_never_removes_the_conclusion_boundary(heading):
    from backend.compiler.memory import paper_memory as pm

    paper = f"{heading}\n" + "Body text. " * 60 + f"\n\n{pm.CONCLUSION_PLACEHOLDER}"
    assert pm.is_section_written("conclusion", paper) is False


@pytest.mark.asyncio
async def test_retroactive_edit_reindexes_the_model_context_projection(monkeypatch):
    from backend.aggregator.core.rag_manager import rag_manager
    from backend.autonomous.memory.brainstorm_memory import brainstorm_memory

    order = []
    monkeypatch.setattr(brainstorm_memory, "get_model_context_content", AsyncMock(return_value="projected"))
    monkeypatch.setattr(brainstorm_memory, "edit_submission", AsyncMock(return_value=True))
    monkeypatch.setattr(rag_manager, "add_document", AsyncMock(side_effect=AssertionError("raw file indexed")))

    async def remove(source):
        order.append(("remove", source))

    async def add(text, source, **_kwargs):
        order.append(("add", source, text))

    monkeypatch.setattr(rag_manager, "remove_document", remove)
    monkeypatch.setattr(rag_manager, "add_text", add)
    compiler = compiler_module.CompilerCoordinator()
    compiler._current_topic_id = "topic_001"
    compiler.proof_context_requesting_run_id = "run_1"
    compiler._broadcast = AsyncMock()
    compiler._get_lean_proof_retroactive_denial_reason = Mock(return_value="")
    compiler._validate_until_decided = AsyncMock(
        return_value=SimpleNamespace(decision="accept", reasoning="ok", summary="ok")
    )
    await compiler._handle_brainstorm_retroactive_operation(
        SimpleNamespace(action="edit", submission_number=1, new_content="new", reasoning="fix")
    )
    assert order == [
        ("remove", "brainstorm_topic_001.txt"),
        ("add", "brainstorm_topic_001.txt", "projected"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["review", "outline_update"])
async def test_unusable_writer_reply_is_a_rejection_not_a_decline(mode, monkeypatch):
    log = SimpleNamespace(add_rejection=AsyncMock(), add_decline=AsyncMock())
    monkeypatch.setattr(compiler_module, "compiler_rejection_log", log)
    compiler = compiler_module.CompilerCoordinator()
    compiler._broadcast = AsyncMock()
    error = compiler_module.ModelOutputContractError("The response was not valid JSON", stage="syntax")
    compiler.writer_submitter = SimpleNamespace(
        submit_review=AsyncMock(side_effect=error),
        submit_outline_update=AsyncMock(side_effect=error),
    )
    if mode == "review":
        assert await compiler._submit_and_validate_review() is False
    else:
        assert not await compiler._submit_and_validate_outline_update()
    log.add_rejection.assert_awaited_once()
    log.add_decline.assert_not_awaited()
    assert compiler._broadcast.await_args.args[0] == "compiler_rejection"


@pytest.mark.parametrize("heading", ["III. Concluding Remarks", "### III. Conclusion", "III. Summary"])
def test_a_section_written_by_an_edit_drops_its_placeholder(heading):
    from backend.compiler.memory import paper_memory as pm

    written = f"{heading}\n" + "The bound holds for every graph and is sharp. " * 8
    paper = (
        f"{pm.ABSTRACT_PLACEHOLDER}\n\n{pm.INTRO_PLACEHOLDER}\n\nII. Body\n\n{'Body text. ' * 60}\n\n"
        f"{written}\n\n{pm.CONCLUSION_PLACEHOLDER}\n\n{pm.PAPER_ANCHOR}"
    )
    # While its placeholder stays, only a plain heading counts as the section.
    assert pm.is_section_written("conclusion", paper) is False
    assert pm.is_section_written("conclusion", written) is True

    repaired = pm.remove_section_placeholder(paper, pm.CONCLUSION_PLACEHOLDER)
    assert pm.CONCLUSION_PLACEHOLDER not in repaired
    assert pm.is_section_written("conclusion", repaired) is True
    assert repaired.endswith(f"\n\n{pm.PAPER_ANCHOR}") and "\n\n\n" not in repaired
    assert pm.remove_section_placeholder(paper, pm.ABSTRACT_PLACEHOLDER).startswith(pm.INTRO_PLACEHOLDER)
