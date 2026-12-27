"""24/7 Director: strict reply contracts, the solved bar, route changes, and episode lifecycle."""

from __future__ import annotations

import asyncio
import json
import re
from types import SimpleNamespace

import pytest

from backend.autonomous.agents.director_agent import (
    AdversarialReview,
    DirectorBrowseRequest,
    DirectorDecision,
    GoalRequirement,
    GoalVerification,
    evaluate_solved_bar,
    parse_adversarial_review,
    parse_director_reply,
    parse_goal_verification,
)
from backend.autonomous.core import autonomous_director as director_module
from backend.autonomous.core.autonomous_director import (
    NEW_EPISODE_STOP_REASON,
    SOLVED_STOP_REASON,
    STATUS_RUNNING,
    STATUS_SOLVED,
    STATUS_STOPPED,
    AutonomousDirector,
    apply_route_changes,
    lower_reasoning_effort,
)
from backend.autonomous.prompts.director_prompts import build_episode_prompt
from backend.shared.config import system_config
from backend.shared.model_output_contract import ModelOutputContractError


ROLE = "autonomous_director"


def _decide(**overrides):
    payload = {
        "action": "decide",
        "decision": "continue_session",
        "next_prompt": "",
        "carry_forward": "",
        "route_changes": [],
        "progress_assessment": "Real progress on the main mechanism.",
        "reasoning": "The current focus is right.",
    }
    payload.update(overrides)
    return payload


# -- contracts -----------------------------------------------------------------------


def test_decide_reply_parses_and_clears_focus_for_continue() -> None:
    decision = parse_director_reply(
        _decide(next_prompt="ignored", carry_forward="ignored"), role=ROLE, browse_allowed=True
    )
    assert isinstance(decision, DirectorDecision)
    assert decision.decision == "continue_session"
    assert decision.next_prompt == "" and decision.carry_forward == ""


def test_browse_reply_needs_an_item_and_browse_rounds() -> None:
    reply = parse_director_reply(
        {"action": "browse", "expand_items": ["P:paper_1"], "reasoning": "Need the proof."},
        role=ROLE,
        browse_allowed=True,
    )
    assert isinstance(reply, DirectorBrowseRequest)
    with pytest.raises(ModelOutputContractError):
        parse_director_reply({"action": "browse", "reasoning": "x"}, role=ROLE, browse_allowed=True)
    with pytest.raises(ModelOutputContractError):
        parse_director_reply(
            {"action": "browse", "expand_items": ["P:p"], "reasoning": "x"}, role=ROLE, browse_allowed=False
        )


def test_rescope_needs_focus_and_digest_within_the_word_limit() -> None:
    with pytest.raises(ModelOutputContractError):
        parse_director_reply(_decide(decision="rescope_prompt"), role=ROLE, browse_allowed=False)
    with pytest.raises(ModelOutputContractError):
        parse_director_reply(
            _decide(decision="new_session", next_prompt="Focus", carry_forward="word " * 20),
            role=ROLE,
            browse_allowed=False,
            carry_forward_max_words=10,
        )
    decision = parse_director_reply(
        _decide(decision="new_session", next_prompt="Focus", carry_forward="short digest"),
        role=ROLE,
        browse_allowed=False,
        carry_forward_max_words=10,
    )
    assert decision.next_prompt == "Focus"


def test_unknown_route_change_is_a_contract_failure() -> None:
    with pytest.raises(ModelOutputContractError):
        parse_director_reply(_decide(route_changes=["delete_everything"]), role=ROLE, browse_allowed=False)


def test_verifier_and_adversary_contracts() -> None:
    verification = parse_goal_verification(
        {
            "requirements": [{"requirement": "R1", "status": "met", "evidence": "E", "lean_proof_ids": ["f1"]}],
            "goal_is_mathematical": True,
            "verdict": "solved",
            "reasoning": "ok",
        },
        role="v",
    )
    assert verification.requirements[0].lean_proof_ids == ["f1"]
    with pytest.raises(ModelOutputContractError):
        parse_adversarial_review({"refuted": True, "flaws": [], "reasoning": "x"}, role="a")


# -- the solved bar ---------------------------------------------------------------------


def _verification(status="met", proofs=None, mathematical=False, verdict="solved"):
    return GoalVerification(
        requirements=[GoalRequirement("R1", status, "evidence", list(proofs or []))],
        goal_is_mathematical=mathematical,
        verdict=verdict,
        reasoning="r",
    )


def test_solved_bar_passes_only_with_all_three_parts() -> None:
    clean = AdversarialReview(refuted=False, flaws=[], reasoning="none found")
    assert evaluate_solved_bar(_verification(), clean, proofs_allowed=False, known_proofs=set()) == (True, [])
    passed, reasons = evaluate_solved_bar(_verification(status="partially_met"), clean, proofs_allowed=False, known_proofs=set())
    assert not passed and reasons
    passed, _ = evaluate_solved_bar(_verification(verdict="not_solved"), clean, proofs_allowed=False, known_proofs=set())
    assert not passed
    refuted = AdversarialReview(refuted=True, flaws=[{"flaw": "gap", "location": "", "severity": "fatal"}], reasoning="r")
    passed, _ = evaluate_solved_bar(_verification(), refuted, proofs_allowed=False, known_proofs=set())
    assert not passed
    assert evaluate_solved_bar(_verification(), None, proofs_allowed=False, known_proofs=set())[0] is False


def test_mathematical_goal_needs_real_lean_proofs_when_proofs_are_allowed() -> None:
    clean = AdversarialReview(refuted=False, flaws=[], reasoning="none")
    math_goal = _verification(mathematical=True, proofs=["f9"])
    assert not evaluate_solved_bar(math_goal, clean, proofs_allowed=True, known_proofs={"f1"})[0]
    assert evaluate_solved_bar(math_goal, clean, proofs_allowed=True, known_proofs={"f9"})[0]
    # With proofs off, a mathematical goal is judged without Lean citations.
    assert evaluate_solved_bar(_verification(mathematical=True), clean, proofs_allowed=False, known_proofs=set())[0]


# -- route changes and episode prompts ---------------------------------------------------


def test_route_changes_are_whitelisted_and_conservative() -> None:
    assert lower_reasoning_effort("auto") == "high"
    assert lower_reasoning_effort("low") == "low"
    request = {
        "submitter_configs": [{"openrouter_reasoning_effort": "auto"}],
        "validator_openrouter_reasoning_effort": "high",
        "writer_openrouter_reasoning_effort": "medium",
        "high_param_openrouter_reasoning_effort": "xhigh",
        "allow_mathematical_proofs": True,
        "allow_research_papers": False,
    }
    changed = apply_route_changes(
        request,
        ["lower_reasoning_effort:all", "proofs_off_next_episode"],
        user_allowed_proofs=True,
    )
    assert changed["submitter_configs"][0]["openrouter_reasoning_effort"] == "high"
    assert changed["validator_openrouter_reasoning_effort"] == "medium"
    assert changed["writer_openrouter_reasoning_effort"] == "low"
    assert changed["high_param_openrouter_reasoning_effort"] == "high"
    # Proofs stay on when papers are off: at least one output must remain.
    assert changed["allow_mathematical_proofs"] is True
    assert request["validator_openrouter_reasoning_effort"] == "high"  # the original is untouched
    off = apply_route_changes({"allow_mathematical_proofs": False}, ["proofs_on_next_episode"], user_allowed_proofs=False)
    assert off["allow_mathematical_proofs"] is False


def test_first_episode_uses_the_goal_verbatim_and_later_ones_keep_it_first() -> None:
    assert build_episode_prompt("Solve X.") == "Solve X."
    later = build_episode_prompt("Solve X.", sub_goal="Bound Y.", carry_forward="Known: Z.", episode=3)
    assert later.index("Solve X.") < later.index("Bound Y.") < later.index("Known: Z.")


# -- lifecycle -------------------------------------------------------------------------


class _Harness:
    def __init__(self, director: AutonomousDirector) -> None:
        self.director = director
        self.sleeps: list[float] = []
        self.starts: list[dict] = []
        self.events: list[tuple[str, dict]] = []
        director._sleep = self._sleep
        director._start_request = self._start
        director._broadcast = self._broadcast
        director._hold_sleep = lambda: None

    async def _sleep(self, delay: float) -> None:
        self.sleeps.append(delay)

    async def _start(self, request: dict):
        self.starts.append(request)
        token = director_module._DIRECTOR_START.set(True)
        try:
            self.director.note_episode_started(request)
        finally:
            director_module._DIRECTOR_START.reset(token)
        return {"success": True}

    async def _broadcast(self, event: str, data: dict) -> None:
        self.events.append((event, data))


@pytest.fixture
def harness(tmp_path, monkeypatch):
    from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator

    monkeypatch.setattr(system_config, "generic_mode", False)
    monkeypatch.setattr(system_config, "data_dir", str(tmp_path))
    monkeypatch.setattr(autonomous_coordinator, "director_boundary_callback", None)
    return _Harness(AutonomousDirector())


def _user_request(**overrides):
    body = {
        "user_research_prompt": "Solve the goal.",
        "autonomous_director_enabled": True,
        "allow_mathematical_proofs": False,
        "allow_research_papers": True,
        "director_no_progress_seconds": 7200,
        "openrouter_api_key": "must-not-be-saved",
    }
    body.update(overrides)
    return body


@pytest.mark.asyncio
async def test_user_start_begins_direction_without_saving_credentials(harness, tmp_path) -> None:
    from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator

    harness.director.note_episode_started(_user_request())
    await asyncio.sleep(0)
    state = json.loads((tmp_path / "autonomous_director" / "director_state.json").read_text(encoding="utf-8"))
    assert state["status"] == STATUS_RUNNING and state["episode"] == 1
    assert state["goal"] == "Solve the goal."
    assert "must-not-be-saved" not in json.dumps(state)
    assert autonomous_coordinator.director_boundary_callback == harness.director.at_cycle_boundary
    payload = harness.director.status_payload()
    assert payload["no_progress_seconds"] == 7200 and "review_interval_seconds" not in payload


@pytest.mark.asyncio
async def test_new_episode_end_starts_the_next_episode_with_the_new_focus(harness, monkeypatch) -> None:
    director = harness.director
    director.note_episode_started(_user_request())

    async def fake_retire(*, sub_goal, carry_forward):
        state = director._ensure_loaded()
        state["episode"] += 1
        state["sub_goal"] = sub_goal
        state["carry_forward"] = carry_forward
        director._save()

    monkeypatch.setattr(director, "_begin_new_episode", fake_retire)
    await director._begin_new_episode(sub_goal="Bound Y.", carry_forward="Known: Z.")
    assert director.note_terminal(SimpleNamespace(reason=NEW_EPISODE_STOP_REASON)) is True
    await director._task
    assert len(harness.starts) == 1
    started = harness.starts[0]
    assert started["autonomous_director_enabled"] is True
    assert started["user_research_prompt"].index("Solve the goal.") < started["user_research_prompt"].index("Bound Y.")
    assert "Bound Y." in started["user_research_prompt"]
    assert "must-not-be-saved" not in json.dumps(started)
    assert director.status == STATUS_RUNNING and director._ensure_loaded()["episode"] == 2


@pytest.mark.asyncio
async def test_error_endings_resume_with_growing_waits(harness) -> None:
    director = harness.director
    director.note_episode_started(_user_request())
    director.note_terminal(SimpleNamespace(reason="internal_error", notification_kind=None, message="boom"))
    await director._task
    director.note_terminal(SimpleNamespace(reason="internal_error", notification_kind=None, message="boom"))
    await director._task
    assert harness.sleeps[:2] == [30.0, 60.0]
    assert len(harness.starts) == 2


@pytest.mark.asyncio
async def test_an_error_ending_resumes_the_same_episode_and_says_so(harness) -> None:
    director = harness.director
    director.note_episode_started(_user_request())
    await asyncio.sleep(0)
    started_at = director._ensure_loaded()["episode_started_at"]
    director.note_terminal(SimpleNamespace(reason="internal_error", notification_kind=None, message="boom"))
    await director._task
    await asyncio.sleep(0)
    state = director._ensure_loaded()
    assert state["episode"] == 1 and state["episode_started_at"] == started_at
    waits = [data for event, data in harness.events if event == "director_waiting"]
    assert waits and waits[-1]["new_episode"] is False
    starts = [data for event, data in harness.events if event == "director_episode_started"]
    assert [data["resumed"] for data in starts] == [False, True]


@pytest.mark.asyncio
async def test_a_new_episode_wait_is_announced_as_a_new_episode(harness, monkeypatch) -> None:
    director = harness.director
    director.note_episode_started(_user_request())

    async def fake_retire(*, sub_goal, carry_forward):
        state = director._ensure_loaded()
        state["episode"] += 1
        state["sub_goal"] = sub_goal
        director._save()

    monkeypatch.setattr(director, "_begin_new_episode", fake_retire)
    await director._begin_new_episode(sub_goal="Bound Y.", carry_forward="")
    director.note_terminal(SimpleNamespace(reason=NEW_EPISODE_STOP_REASON))
    await director._task
    await asyncio.sleep(0)
    waits = [data for event, data in harness.events if event == "director_waiting"]
    assert waits[-1]["new_episode"] is True and waits[-1]["episode"] == 2
    starts = [data for event, data in harness.events if event == "director_episode_started"]
    assert starts[-1]["resumed"] is False and starts[-1]["episode"] == 2


@pytest.mark.asyncio
async def test_solved_and_user_stop_end_direction(harness) -> None:
    director = harness.director
    director.note_episode_started(_user_request())
    assert director.note_terminal(SimpleNamespace(reason=SOLVED_STOP_REASON)) is True
    assert director.status == STATUS_SOLVED
    assert director.owns_run is False
    # A later plain run is not the Director's.
    assert director.note_terminal(SimpleNamespace(reason="internal_error")) is False

    director.note_episode_started(_user_request())
    director.note_user_stopped()
    assert director.status == STATUS_STOPPED
    assert director.note_terminal(SimpleNamespace(reason="internal_error")) is False


@pytest.mark.asyncio
async def test_another_workflow_stops_direction(harness) -> None:
    director = harness.director
    director.note_episode_started(_user_request())
    director.note_workflow_committed("autonomous")
    assert director.owns_run
    director.note_workflow_committed("leanoj")
    assert not director.owns_run


@pytest.mark.asyncio
async def test_boundary_consults_only_when_due_and_maps_outcomes(harness, monkeypatch) -> None:
    director = harness.director
    director.note_episode_started(_user_request())
    calls: list[str] = []

    async def no_due():
        return None

    monkeypatch.setattr(director, "_consultation_due", no_due)
    assert await director.at_cycle_boundary() is None

    async def due():
        return "no_progress"

    async def consult(kind, *, in_run, detail=None):
        calls.append(kind)
        return {"action": "new_episode"}

    monkeypatch.setattr(director, "_consultation_due", due)
    monkeypatch.setattr(director, "_consult", consult)
    action = await director.at_cycle_boundary()
    assert action["reason"] == NEW_EPISODE_STOP_REASON and calls == ["no_progress"]

    director.control("stop_after_episode")
    action = await director.at_cycle_boundary()
    assert action["reason"] == director_module.STOPPED_AFTER_EPISODE_REASON

    async def broken(kind, *, in_run, detail=None):
        raise RuntimeError("model failed")

    monkeypatch.setattr(director, "_consult", broken)
    # A failed review never stops the research.
    assert await director.at_cycle_boundary() is None


@pytest.mark.asyncio
async def test_user_review_request_and_no_progress_are_due(harness, monkeypatch) -> None:
    director = harness.director
    director.note_episode_started(_user_request())

    async def marker():
        return {"accepted_ideas": 1, "papers": 0, "proofs": 0}

    monkeypatch.setattr(director, "_progress_marker", marker)
    assert await director._consultation_due() is None
    director.control("review_now")
    assert await director._consultation_due() == "user_requested"
    state = director._ensure_loaded()
    state["last_progress_at"] = "2000-01-01T00:00:00+00:00"
    state["last_review_at"] = "2000-01-01T00:00:00+00:00"
    assert await director._consultation_due() == "no_progress"


def test_generic_mode_has_no_director(harness, monkeypatch) -> None:
    monkeypatch.setattr(system_config, "generic_mode", True)
    assert harness.director.available is False
    assert harness.director.status_payload() is None


@pytest.mark.asyncio
async def test_coordinator_boundary_hook_ends_the_run_with_the_directors_reason(tmp_path, monkeypatch) -> None:
    from backend.autonomous.core.autonomous_coordinator import AutonomousCoordinator

    monkeypatch.setattr(system_config, "data_dir", str(tmp_path))
    coordinator = AutonomousCoordinator()
    coordinator._running = True
    coordinator._proof_framing_gate_pending = False
    calls: list[int] = []

    async def boundary():
        calls.append(1)
        return {"reason": NEW_EPISODE_STOP_REASON, "message": "next episode", "payload": {"title": "New episode"}}

    coordinator.director_boundary_callback = boundary
    await coordinator._run_research_loop(None)
    assert calls == [1]
    assert coordinator._terminal_event.reason == NEW_EPISODE_STOP_REASON
    assert coordinator._terminal_event.title == "New episode"


@pytest.mark.asyncio
async def test_an_earlier_goals_solution_is_never_shown_for_a_new_goal(harness, tmp_path) -> None:
    director = harness.director
    director.note_episode_started(_user_request(user_research_prompt="Old goal."))
    solution_file = tmp_path / "autonomous_director" / "solution.json"
    solution_file.write_text(json.dumps({"solved_at": "t1", "goal": "Old goal.", "solution": "S"}), encoding="utf-8")
    director._ensure_loaded()["solution"] = {"solved_at": "t1", "episode": 1}
    assert director.solution_payload()["solution"] == "S"

    director.note_episode_started(_user_request(user_research_prompt="New goal."))
    assert director.solution_payload() is None
    # A solved state whose file write failed never shows another solve's file.
    director._ensure_loaded()["solution"] = {"solved_at": "t2", "episode": 1}
    assert director.solution_payload() is None


@pytest.mark.asyncio
async def test_backend_shutdown_leaves_a_director_run_to_the_director(harness, monkeypatch) -> None:
    from backend.api.autonomous_auto_resume import AutonomousAutoResume
    from backend.autonomous.core import autonomous_director as module

    monkeypatch.setattr(module, "autonomous_director", harness.director)
    auto_resume = AutonomousAutoResume()
    harness.director.note_episode_started(_user_request(director_resume_on_restart=True))
    auto_resume.note_cleared()
    auto_resume.note_backend_shutdown(autonomous_active=True)
    assert auto_resume.read_state().get("state") != "resume"
    assert harness.director.resume_at_boot() is not None
    await harness.director.shutdown()


@pytest.mark.asyncio
async def test_a_restart_leaves_the_run_stopped_unless_the_user_opted_in(harness, tmp_path) -> None:
    from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator

    harness.director.note_episode_started(_user_request())
    assert harness.director.status_payload()["resume_on_restart"] is False
    harness.director.note_backend_shutdown()

    # A fresh process reads the saved state: off by default, so nothing starts.
    fresh = _Harness(AutonomousDirector())
    assert fresh.director.resume_at_boot() is None
    await asyncio.sleep(0)
    assert fresh.starts == []
    assert not fresh.director.owns_run
    state = json.loads((tmp_path / "autonomous_director" / "director_state.json").read_text(encoding="utf-8"))
    assert state["status"] == "stopped" and state["stopped_reason"] == "backend_restart"
    assert autonomous_coordinator.director_boundary_callback is None


@pytest.mark.asyncio
async def test_resume_on_restart_can_be_changed_while_directing(harness) -> None:
    harness.director.note_episode_started(_user_request())
    payload = harness.director.set_options(no_progress_seconds=None, resume_on_restart=True)
    assert payload["resume_on_restart"] is True and payload["no_progress_seconds"] == 7200
    harness.director.note_backend_shutdown()

    fresh = _Harness(AutonomousDirector())
    task = fresh.director.resume_at_boot()
    assert task is not None
    await task
    assert len(fresh.starts) == 1
    await fresh.director.shutdown()


@pytest.mark.asyncio
async def test_a_save_and_restart_continues_the_run_even_without_the_restart_option(harness) -> None:
    harness.director.note_episode_started(_user_request())
    assert harness.director.status_payload()["resume_on_restart"] is False
    harness.director.note_backend_shutdown()

    fresh = _Harness(AutonomousDirector())
    task = fresh.director.resume_at_boot(force=True)
    assert task is not None
    await task
    assert fresh.sleeps[0] == director_module.SAVE_RESTART_DELAY_SECONDS
    assert len(fresh.starts) == 1
    waiting = [data for event, data in fresh.events if event == "director_waiting"]
    assert waiting and waiting[0]["reason"] == "save_restart"
    await fresh.director.shutdown()


@pytest.mark.asyncio
async def test_a_saved_legacy_repair_hold_loads_as_a_stop_for_repair(harness) -> None:
    # Earlier builds held for repair with the Director still enabled.
    harness.director.note_episode_started(_user_request())
    harness.director._set_status(
        director_module.LEGACY_STATUS_REPAIR_WAIT, waiting_until=None, waiting_reason="cut_off_proofs"
    )
    harness.director.note_backend_shutdown()

    fresh = _Harness(AutonomousDirector())
    assert not fresh.director.owns_run
    payload = fresh.director.status_payload()
    assert payload["status"] == director_module.STATUS_STOPPED and payload["enabled"] is False
    assert payload["stopped_reason"] == director_module.REPAIR_STOP_REASON
    assert payload["repair_reason"] == "cut_off_proofs"
    assert fresh.director.resume_at_boot(force=True) is None
    await asyncio.sleep(0)
    assert fresh.starts == [] and fresh.sleeps == []
    # A Start on the same goal still continues that episode.
    fresh.director.note_episode_started(_user_request())
    assert fresh.director.status == STATUS_RUNNING and fresh.director.owns_run
    await fresh.director.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status", [director_module.STATUS_WAITING, director_module.LEGACY_STATUS_REPAIR_WAIT]
)
async def test_a_save_and_restart_keeps_the_time_left_of_a_scheduled_wait(harness, status) -> None:
    from datetime import datetime, timedelta, timezone

    harness.director.note_episode_started(_user_request())
    until = (datetime.now(timezone.utc) + timedelta(seconds=600)).isoformat()
    harness.director._set_status(status, waiting_until=until, waiting_reason="provider_repair")
    harness.director.note_backend_shutdown()

    fresh = _Harness(AutonomousDirector())
    task = fresh.director.resume_at_boot(force=True)
    assert task is not None
    await task
    assert 590 <= fresh.sleeps[0] <= 600
    waiting = [data for event, data in fresh.events if event == "director_waiting"]
    assert waiting[0]["reason"] == "provider_repair"
    assert "repair" not in waiting[0]
    assert len(fresh.starts) == 1
    await fresh.director.shutdown()


@pytest.mark.asyncio
async def test_a_save_and_restart_after_an_elapsed_wait_starts_soon(harness) -> None:
    from datetime import datetime, timedelta, timezone

    harness.director.note_episode_started(_user_request())
    until = (datetime.now(timezone.utc) - timedelta(seconds=60)).isoformat()
    harness.director._set_status(director_module.STATUS_WAITING, waiting_until=until, waiting_reason="episode_ended")
    harness.director.note_backend_shutdown()

    fresh = _Harness(AutonomousDirector())
    task = fresh.director.resume_at_boot(force=True)
    await task
    assert fresh.sleeps[0] == director_module.SAVE_RESTART_DELAY_SECONDS
    waiting = [data for event, data in fresh.events if event == "director_waiting"]
    assert waiting[0]["reason"] == "episode_ended"
    await fresh.director.shutdown()


@pytest.mark.asyncio
async def test_a_forced_resume_does_nothing_when_no_run_is_directed(harness) -> None:
    assert harness.director.resume_at_boot(force=True) is None
    await asyncio.sleep(0)
    assert harness.starts == []


# -- lifecycle: stop races, shutdown, sleep ownership ---------------------------------


@pytest.mark.asyncio
async def test_a_decision_that_arrives_after_stop_is_ignored(harness, monkeypatch) -> None:
    from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator

    director = harness.director
    director.note_episode_started(_user_request())
    retired: list[str] = []

    class _Agent:
        should_stop = None

        async def decide(self, **_kwargs):
            # The user presses Stop while the Director's model is answering.
            director.note_user_stopped()
            return DirectorDecision(
                decision="rescope_prompt", next_prompt="Other focus.", carry_forward="",
                route_changes=[], progress_assessment="x", reasoning="y",
            )

    async def fake_retire(**_kwargs):
        retired.append("retired")

    monkeypatch.setattr(autonomous_coordinator, "director_role_configs", lambda: {"director": object()})
    monkeypatch.setattr(autonomous_coordinator, "director_run_context", lambda: {})
    monkeypatch.setattr(director, "_agent", lambda _configs: _Agent())
    monkeypatch.setattr(director, "_begin_new_episode", fake_retire)
    assert await director._consult("user_requested", in_run=False) is None
    assert retired == []
    assert director.status == STATUS_STOPPED
    assert director.history_payload() == []


@pytest.mark.asyncio
async def test_shutdown_waits_for_the_cancelled_pending_task(harness) -> None:
    director = harness.director
    director.note_episode_started(_user_request())
    finished: list[str] = []

    async def pending():
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            finished.append("cleaned up")

    director._task_replace(pending())
    await asyncio.sleep(0)
    await director.shutdown()
    assert finished == ["cleaned up"]


@pytest.mark.asyncio
async def test_the_pc_stays_awake_from_an_episode_end_until_the_next_start(harness, monkeypatch) -> None:
    director = harness.director
    held: list[str] = []
    monkeypatch.setattr(director_module.sleep_inhibitor, "acquire", lambda owner: held.append("acquire"))
    monkeypatch.setattr(director_module.sleep_inhibitor, "release", lambda owner: held.append("release"))
    director._hold_sleep = AutonomousDirector._hold_sleep.__get__(director)
    director.note_episode_started(_user_request())
    assert director.note_terminal(SimpleNamespace(reason=NEW_EPISODE_STOP_REASON)) is True
    assert held == ["acquire"]
    await director._task
    assert held == ["acquire", "release"]
    assert director.status == STATUS_RUNNING


# -- model calls, context and the solved bar ----------------------------------------------


def _reply(payload: dict) -> dict:
    return {"choices": [{"message": {"content": json.dumps(payload)}}]}


@pytest.mark.asyncio
async def test_browsed_material_gives_way_in_whole_labelled_blocks(monkeypatch) -> None:
    from backend.autonomous.agents import director_agent as agent_module

    prompts: list[str] = []

    async def fake_generate(**kwargs):
        prompts.append(kwargs["messages"][1]["content"])
        if len(prompts) <= 2:
            return _reply({"action": "browse", "expand_items": ["P:p1"], "reasoning": "r"})
        return _reply(_decide())

    rounds = [0]

    async def fake_open(self, request, snapshot, goal, budget):
        rounds[0] += 1
        paragraph = ("word " * 200).strip()
        block = f"[P:p1] FULL PAPER ROUND{rounds[0]}:\n" + "\n\n".join([paragraph] * max(1, budget // 260))
        return [block], ["P:p1"]

    async def builder(_budget):
        return agent_module.ResearchSnapshot(
            text="map", full=False, paper_ids=["p1"], topic_ids=[], proof_ids=[], counts={}
        )

    monkeypatch.setattr(agent_module.api_client_manager, "generate_completion", fake_generate)
    monkeypatch.setattr(agent_module.DirectorAgent, "_open_items", fake_open)
    route = agent_module.RoleRoute(ROLE, "m", 20000, 2000)
    agent = agent_module.DirectorAgent(route, route, route)
    decision = await agent.decide(
        goal="g", consultation_reason="c", episode_summary="e", history="", feedback=[],
        snapshot_builder=builder, carry_forward_max_words=900,
    )
    assert isinstance(decision, DirectorDecision)
    browsed = prompts[-1].split("ITEMS YOU OPENED AND SEARCH RESULTS (AI-generated):\n", 1)[1]
    # The older round left whole; what remains starts with a block label, never a fragment.
    assert browsed.startswith("[P:p1] FULL PAPER ROUND2:")
    assert "ROUND1" not in browsed


@pytest.mark.asyncio
async def test_opened_items_retrieve_only_from_their_own_sources(monkeypatch) -> None:
    from backend.autonomous.agents import director_agent as agent_module

    calls: list[tuple[str, dict]] = []

    async def papers_context(paper_ids, **kwargs):
        calls.append(("papers", {"paper_ids": list(paper_ids), **kwargs}))
        return "excerpt text", True

    async def brainstorm_context(topic_id, max_tokens, **kwargs):
        calls.append(("brainstorm", {"topic_id": topic_id, **kwargs}))
        return "brainstorm text", True

    async def paper_content(_paper_id, strip_proofs=False):
        return "x " * 50000  # too large to open in full

    monkeypatch.setattr(agent_module.autonomous_rag_manager, "get_reference_papers_context", papers_context)
    monkeypatch.setattr(agent_module.autonomous_rag_manager, "get_brainstorm_context", brainstorm_context)
    monkeypatch.setattr(agent_module.paper_library, "get_paper_content", paper_content)
    route = agent_module.RoleRoute(ROLE, "m", 20000, 2000)
    agent = agent_module.DirectorAgent(route, route, route)
    snapshot = agent_module.ResearchSnapshot(
        text="map", full=False, paper_ids=["p1", "p2"], topic_ids=["t1"], proof_ids=[], counts={}
    )
    blocks, opened = await agent._open_items(
        DirectorBrowseRequest(expand_items=["P:p1", "B:t1"], retrieval_queries=["q"], reasoning="r"),
        snapshot,
        "goal",
        8000,
    )
    assert opened == ["P:p1", "B:t1", "search:q"]
    assert isinstance(blocks, list) and blocks[0].startswith("[P:p1] EXCERPTS")
    paper_calls = [kwargs for kind, kwargs in calls if kind == "papers"]
    assert paper_calls[0]["include_sources"] == ["reference_paper_p1"]
    assert paper_calls[1]["include_sources"] == ["reference_paper_p1", "reference_paper_p2"]
    assert all(kwargs["include_outlines"] is False for kwargs in paper_calls)
    assert all(
        kwargs["include_sources"] == ["brainstorm_t1"] for kind, kwargs in calls if kind == "brainstorm"
    )


@pytest.mark.asyncio
async def test_a_search_that_does_not_fit_is_reported_not_silently_dropped(monkeypatch) -> None:
    from backend.autonomous.agents import director_agent as agent_module

    async def papers_context(paper_ids, **kwargs):
        return "word " * 20000, False  # more than the room it was given

    monkeypatch.setattr(agent_module.autonomous_rag_manager, "get_reference_papers_context", papers_context)
    route = agent_module.RoleRoute(ROLE, "m", 20000, 2000)
    agent = agent_module.DirectorAgent(route, route, route)
    snapshot = agent_module.ResearchSnapshot(
        text="map", full=False, paper_ids=["p1"], topic_ids=[], proof_ids=[], counts={}
    )
    blocks, _opened = await agent._open_items(
        DirectorBrowseRequest(expand_items=[], retrieval_queries=["q"], reasoning="r"), snapshot, "goal", 4000
    )
    assert blocks == ['Search "q": the results did not fit this round.']


@pytest.mark.asyncio
async def test_a_failed_consultation_after_a_context_overflow_still_starts_a_fresh_session(
    harness, monkeypatch
) -> None:
    from backend.shared.provider_errors import ProviderContextLengthError, ProviderRouteIdentity

    director = harness.director
    director.note_episode_started(_user_request())
    retired: list[str] = []

    async def overflowing_consult(kind, *, in_run, detail=None):
        raise ProviderContextLengthError("too large", route=ProviderRouteIdentity(provider="p", model="m"))

    async def fake_retire(*, sub_goal, carry_forward):
        retired.append(sub_goal)
        state = director._ensure_loaded()
        state["episode"] += 1
        director._save()

    monkeypatch.setattr(director, "_consult", overflowing_consult)
    monkeypatch.setattr(director, "_begin_new_episode", fake_retire)
    director.note_terminal(SimpleNamespace(reason="context_overflow", notification_kind=None, message="overflow"))
    await director._task
    assert retired == [""]  # a fresh session, not a resume of the overflowing one
    assert harness.sleeps == [director_module.EPISODE_START_DELAY_SECONDS]
    assert any(event == "director_review_failed" for event, _ in harness.events)
    assert director._ensure_loaded()["episode"] == 2


class _SolvedCheckAgent:
    def __init__(self, *, stop_after_verify: bool = False) -> None:
        route = SimpleNamespace(max_input=100000)
        self.verifier = route
        self.adversary = route
        self._stopped = False
        self._stop_after_verify = stop_after_verify

    def should_stop(self) -> bool:
        return self._stopped

    async def write_candidate_solution(self, **_kwargs):
        return "The solution."

    async def verify_goal(self, *, goal, solution, proofs_block):
        if self._stop_after_verify:
            self._stopped = True
            return None
        return GoalVerification(
            requirements=[GoalRequirement("R1", "met", "evidence", [])],
            goal_is_mathematical=True,
            verdict="solved",
            reasoning="r",
        )

    async def adversarial_check(self, *, goal, solution, proofs_block):
        if self._stopped:
            return None
        return AdversarialReview(refuted=False, flaws=[], reasoning="r")


@pytest.mark.asyncio
async def test_turning_proofs_off_does_not_waive_the_lean_requirement(harness, monkeypatch) -> None:
    from backend.autonomous.agents import director_agent as agent_module

    director = harness.director
    director.note_episode_started(_user_request(allow_mathematical_proofs=True))

    async def no_proofs():
        return []

    monkeypatch.setattr(agent_module.proof_database, "get_all_proofs", no_proofs)
    # This episode runs with proofs off (a Director route change), but the user allowed them.
    solved, reasons = await director._check_solved(
        _SolvedCheckAgent(), {"allow_mathematical_proofs": False, "run_id": "r1"}, "assessment", "user_requested"
    )
    assert solved is False
    assert any("Lean 4 verified proof" in reason for reason in reasons)


@pytest.mark.asyncio
async def test_a_stop_during_verification_is_not_recorded_as_a_failed_claim(harness) -> None:
    director = harness.director
    director.note_episode_started(_user_request())
    solved, reasons = await director._check_solved(
        _SolvedCheckAgent(stop_after_verify=True),
        {"allow_mathematical_proofs": False, "run_id": "r1"},
        "assessment",
        "user_requested",
    )
    assert (solved, reasons) == (False, [])
    assert not any(event == "director_verification_failed" for event, _ in harness.events)


@pytest.mark.asyncio
async def test_proofs_pruned_by_another_run_stay_visible_to_this_run(monkeypatch) -> None:
    from backend.autonomous.agents import director_agent as agent_module

    records = [
        SimpleNamespace(proof_id="a", run_id="", live_context_status="pruned", live_context_owner_run_id="old"),
        SimpleNamespace(proof_id="b", run_id="r1", live_context_status="pruned", live_context_owner_run_id="r1"),
        SimpleNamespace(proof_id="c", run_id="r1", live_context_status="active", live_context_owner_run_id=""),
    ]

    async def all_proofs():
        return records

    monkeypatch.setattr(agent_module.proof_database, "get_all_proofs", all_proofs)
    assert await agent_module.known_proof_ids(True, "r1") == {"a", "c"}


class _StoppedWhileWritingAgent(_SolvedCheckAgent):
    async def write_candidate_solution(self, **_kwargs):
        self._stopped = True
        return ""


@pytest.mark.asyncio
async def test_a_stop_while_writing_the_solution_is_not_recorded_as_a_failed_claim(harness) -> None:
    director = harness.director
    director.note_episode_started(_user_request())
    solved, reasons = await director._check_solved(
        _StoppedWhileWritingAgent(),
        {"allow_mathematical_proofs": False, "run_id": "r1"},
        "assessment",
        "user_requested",
    )
    assert (solved, reasons) == (False, [])


@pytest.mark.asyncio
async def test_a_mid_run_new_episode_retires_the_session_only_after_the_run_ends(harness, monkeypatch) -> None:
    director = harness.director
    director.note_episode_started(_user_request())
    retired: list[tuple] = []

    async def fake_begin(*, sub_goal, carry_forward):
        retired.append((sub_goal, carry_forward))
        state = director._ensure_loaded()
        state["episode"] += 1
        state["sub_goal"] = sub_goal
        state["next_episode"] = None
        director._save()

    monkeypatch.setattr(director, "_begin_new_episode", fake_begin)
    # A decision made inside the run only records the next episode.
    director._ensure_loaded()["next_episode"] = {"sub_goal": "Bound Y.", "carry_forward": "Known: Z."}
    assert retired == []
    director.note_terminal(SimpleNamespace(reason=NEW_EPISODE_STOP_REASON))
    await director._task
    assert retired == [("Bound Y.", "Known: Z.")]
    assert "Bound Y." in harness.starts[0]["user_research_prompt"]


@pytest.mark.asyncio
async def test_stop_after_episode_set_after_the_decision_still_stops(harness) -> None:
    director = harness.director
    director.note_episode_started(_user_request())
    director._ensure_loaded()["next_episode"] = {"sub_goal": "F", "carry_forward": "C"}
    director.control("stop_after_episode")
    director.note_terminal(SimpleNamespace(reason=NEW_EPISODE_STOP_REASON))
    await director._task
    assert harness.starts == []
    assert director.status == STATUS_STOPPED


@pytest.mark.asyncio
async def test_route_changes_stay_in_effect_for_later_starts(harness) -> None:
    director = harness.director
    director.note_episode_started(_user_request(validator_openrouter_reasoning_effort="high"))
    await director._apply_route_changes_now(["lower_reasoning_effort:validator"])
    for _ in range(2):  # the episode start, then a resume after an error
        director.note_terminal(SimpleNamespace(reason="internal_error", notification_kind=None, message="x"))
        await director._task
    assert [start["validator_openrouter_reasoning_effort"] for start in harness.starts] == ["medium", "medium"]
    assert director._ensure_loaded()["pending_route_changes"] == []


@pytest.mark.asyncio
async def test_start_conflict_from_our_own_finishing_run_is_retried(harness, monkeypatch) -> None:
    from fastapi import HTTPException

    director = harness.director
    director.note_episode_started(_user_request())
    attempts = {"n": 0}

    async def busy_then_ok(request):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise HTTPException(status_code=400, detail="Autonomous research is already running")
        return await harness._start(request)

    director._start_request = busy_then_ok
    monkeypatch.setattr(AutonomousDirector, "_own_run_still_active", staticmethod(lambda: True))
    director.note_terminal(SimpleNamespace(reason="internal_error", notification_kind=None, message="x"))
    await director._task
    assert attempts["n"] == 2 and director.status == STATUS_RUNNING


@pytest.mark.asyncio
async def test_a_solution_too_long_to_check_is_a_failed_claim(harness, monkeypatch) -> None:
    from backend.shared.provider_errors import ProviderContextLengthError

    director = harness.director
    director.note_episode_started(_user_request())

    async def too_long(*args, **kwargs):
        from backend.shared.provider_errors import ProviderRouteIdentity

        raise ProviderContextLengthError("too long", route=ProviderRouteIdentity(provider="p", model="m", role_id="r"))

    monkeypatch.setattr(director, "_run_checks", too_long)

    class _Agent:
        async def write_candidate_solution(self, **_):
            return "A very long solution"

        def should_stop(self):
            return False

    passed, reasons = await director._check_solved(
        _Agent(), {"allow_mathematical_proofs": False, "run_id": "r"}, "assessment", "no_progress"
    )
    assert passed is False and "too long" in reasons[0]


@pytest.mark.asyncio
async def test_a_new_goal_and_clear_forget_the_earlier_solution(harness, tmp_path) -> None:
    director = harness.director
    solution = tmp_path / "autonomous_director" / "solution.json"
    director.note_episode_started(_user_request())
    solution.write_text("{}", encoding="utf-8")
    director.note_episode_started(_user_request(user_research_prompt="Another goal."))
    assert not solution.exists()
    solution.write_text("{}", encoding="utf-8")
    director.note_cleared()
    assert not solution.exists()


# -- research map, earlier episodes' proofs, and the follow-up fixes --------------------


def _proof(proof_id, statement, run_id="r1", tier="novel"):
    return SimpleNamespace(
        proof_id=proof_id,
        run_id=run_id,
        theorem_statement=statement,
        novelty_tier=tier,
        live_context_status="active",
        live_context_owner_run_id="",
    )


def _patch_research(monkeypatch, *, papers=(), topics=(), proofs=(), paper_text="", topic_text=""):
    from backend.autonomous.agents import director_agent as agent_module

    async def all_papers():
        return list(papers)

    async def paper_content(_paper_id, strip_proofs=False):
        return paper_text

    async def all_topics():
        return list(topics)

    async def topic_content(_topic_id, **_kwargs):
        return topic_text

    async def all_proofs():
        return list(proofs)

    monkeypatch.setattr(agent_module.paper_library, "get_all_papers", all_papers)
    monkeypatch.setattr(agent_module.paper_library, "get_paper_content", paper_content)
    monkeypatch.setattr(agent_module.brainstorm_memory, "get_all_brainstorms", all_topics)
    monkeypatch.setattr(agent_module.brainstorm_memory, "get_model_context_content", topic_content)
    monkeypatch.setattr(agent_module.proof_database, "get_all_proofs", all_proofs)
    return agent_module


def _papers(count):
    return [
        SimpleNamespace(
            paper_id=f"p{index}", title=f"Paper {index}", total_word_count=1000,
            abstract=f"Abstract {index} " + "detail " * 150,
        )
        for index in range(count)
    ]


def _topics(count):
    return [
        SimpleNamespace(
            topic_id=f"t{index}", status="complete", submission_count=12,
            topic_prompt=f"Topic {index} " + "question " * 60, papers_generated=[],
        )
        for index in range(count)
    ]


def _section(text: str, title: str) -> str:
    start = text.index(title)
    rest = text[start:]
    end = rest.find("\n\n")
    return rest if end < 0 else rest[:end]


def _omitted(section: str) -> int:
    match = re.search(r"\((\d+) older \w+ not listed here", section)
    return int(match.group(1)) if match else 0


@pytest.mark.asyncio
async def test_an_oversized_map_lists_fewer_whole_entries_with_exact_omitted_counts(monkeypatch) -> None:
    # get_all_papers and get_all_brainstorms return newest first: p0 and t0 are the newest.
    agent_module = _patch_research(
        monkeypatch, papers=_papers(30), topics=_topics(10), paper_text="body " * 20000, topic_text="idea " * 5000
    )
    budget = 2500
    snapshot = await agent_module.build_research_snapshot(
        budget_tokens=budget, allow_proofs=False, run_id="r1", current_topic_id="t5"
    )
    assert snapshot.full is False
    assert await agent_module._tokens(snapshot.text) <= budget

    papers_section = _section(snapshot.text, "PAPERS (oldest first):")
    listed_papers = re.findall(r"^\[P:(p\d+)\]", papers_section, flags=re.MULTILINE)
    # Every listed paper keeps its abstract line: entries are never split.
    assert len(re.findall(r"^\[P:p\d+\] .*\n    Abstract: ", papers_section, flags=re.MULTILINE)) == len(listed_papers)
    omitted_papers = _omitted(papers_section)
    assert listed_papers and omitted_papers and len(listed_papers) + omitted_papers == 30
    assert f"({omitted_papers} older papers not listed here; search to find them)" in papers_section
    # Listed oldest first, and trimming dropped the oldest: the newest remain, newest last.
    assert listed_papers == [f"p{index}" for index in reversed(range(len(listed_papers)))]
    assert listed_papers[-1] == "p0"

    topics_section = _section(snapshot.text, "BRAINSTORM TOPICS")
    listed_topics = re.findall(r"^\[B:(t\d+)\]", topics_section, flags=re.MULTILINE)
    # The current topic stays first; the rest are oldest first with the oldest trimmed away.
    assert listed_topics[0] == "t5"
    others = listed_topics[1:]
    expected_order = [f"t{index}" for index in reversed(range(10)) if index != 5]
    assert others == expected_order[len(expected_order) - len(others):]
    omitted_topics = _omitted(topics_section)
    assert len(listed_topics) + omitted_topics == 10
    if omitted_topics:
        assert f"({omitted_topics} older topics not listed here; search to find them)" in topics_section
    # Every item stays openable even when it is not listed.
    assert snapshot.paper_ids == [f"p{index}" for index in range(30)]
    assert set(snapshot.topic_ids) == {f"t{index}" for index in range(10)}


@pytest.mark.asyncio
async def test_an_oversized_map_trims_the_oldest_proofs_first(monkeypatch) -> None:
    current = [_proof(f"proof_{index:03d}", f"Current statement {index} " + "x " * 120) for index in range(1, 21)]
    earlier = [
        {"proof_id": f"ep1_proof_{index:03d}", "source_proof_id": f"proof_{index:03d}", "run_id": "r0",
         "statement": f"Earlier statement {index} " + "y " * 120, "episode": 1, "novelty_tier": "novel"}
        for index in range(1, 21)
    ]
    agent_module = _patch_research(monkeypatch, proofs=current)
    snapshot = await agent_module.build_research_snapshot(
        budget_tokens=1500, allow_proofs=True, run_id="r1", current_topic_id=None, earlier_proofs=earlier
    )
    assert snapshot.full is False
    section = _section(snapshot.text, "LEAN 4 VERIFIED PROOFS")
    listed = re.findall(r"^\[F:(\w+)\]", section, flags=re.MULTILINE)
    omitted = _omitted(section)
    assert listed and omitted and len(listed) + omitted == 40
    assert f"({omitted} older proofs not listed here)" in section
    # Earlier episodes' proofs come first, then this session's; the oldest are dropped,
    # so the newest tail of that order stays.
    full_order = [item["proof_id"] for item in earlier] + [record.proof_id for record in current]
    assert listed == full_order[-len(listed):]


@pytest.mark.asyncio
async def test_a_map_that_cannot_fit_at_all_still_returns_counts_instead_of_failing(monkeypatch) -> None:
    agent_module = _patch_research(
        monkeypatch, papers=_papers(4), topics=_topics(3), paper_text="body " * 20000, topic_text="idea " * 5000
    )
    snapshot = await agent_module.build_research_snapshot(
        budget_tokens=5, allow_proofs=False, run_id="r1", current_topic_id="t1"
    )
    assert snapshot.full is False
    assert "[P:" not in snapshot.text and "[B:" not in snapshot.text
    assert _omitted(_section(snapshot.text, "PAPERS (oldest first):")) == 4
    assert _omitted(_section(snapshot.text, "BRAINSTORM TOPICS")) == 3


@pytest.mark.asyncio
async def test_earlier_episodes_proofs_are_listed_known_and_shown_to_the_checkers(monkeypatch) -> None:
    agent_module = _patch_research(monkeypatch, proofs=[_proof("proof_001", "Current statement")])
    earlier = [
        {"proof_id": "ep1_proof_001", "source_proof_id": "proof_001", "run_id": "r0",
         "statement": "Earlier statement", "episode": 1, "novelty_tier": "novel"},
    ]
    snapshot = await agent_module.build_research_snapshot(
        budget_tokens=10000, allow_proofs=True, run_id="r1", current_topic_id=None, earlier_proofs=earlier
    )
    assert snapshot.full is True
    # The same session-local number in two episodes never collides: both are listed.
    assert "[F:proof_001] LEAN 4 VERIFIED PROOF (novel): Current statement" in snapshot.text
    assert "[F:ep1_proof_001] LEAN 4 VERIFIED PROOF FROM EPISODE 1 (novel): Earlier statement" in snapshot.text
    assert list(snapshot.earlier_proofs) == ["ep1_proof_001"]
    assert snapshot.counts["proofs"] == 2 and snapshot.run_id == "r1"

    assert await agent_module.known_proof_ids(True, "r1", earlier) == {"proof_001", "ep1_proof_001"}
    assert await agent_module.known_proof_ids(False, "r1", earlier) == set()
    block = await agent_module.verified_proofs_block(True, "r1", 10000, earlier)
    # Earlier episodes' proofs are listed before this episode's.
    assert block.index("[ep1_proof_001] Earlier statement") < block.index("[proof_001] Current statement")

    hidden = await agent_module.build_research_snapshot(
        budget_tokens=10000, allow_proofs=False, run_id="r1", current_topic_id=None, earlier_proofs=earlier
    )
    assert hidden.earlier_proofs == {} and "[F:ep1_proof_001]" not in hidden.text


def _browse_agent():
    from backend.autonomous.agents import director_agent as agent_module

    route = agent_module.RoleRoute(ROLE, "m", 20000, 2000)
    return agent_module, agent_module.DirectorAgent(route, route, route)


def _browse_snapshot(agent_module, **overrides):
    fields = {
        "text": "map", "full": False, "paper_ids": [], "topic_ids": [], "proof_ids": [], "counts": {},
        "run_id": "r1", "earlier_proofs": {},
    }
    fields.update(overrides)
    return agent_module.ResearchSnapshot(**fields)


@pytest.mark.asyncio
async def test_an_earlier_proof_can_be_opened_and_searches_reach_every_brainstorm(monkeypatch) -> None:
    agent_module, agent = _browse_agent()
    searches: list[tuple] = []
    opened_topics: list[dict] = []

    async def search(topic_ids, queries, max_tokens, requesting_run_id=""):
        searches.append((list(topic_ids), list(queries), max_tokens, requesting_run_id))
        return {query: f"matching idea for {query}" for query in queries}

    async def brainstorm_context(topic_id, max_tokens, **kwargs):
        opened_topics.append({"topic_id": topic_id, **kwargs})
        return "brainstorm text", False

    monkeypatch.setattr(agent_module.autonomous_rag_manager, "search_brainstorms", search)
    monkeypatch.setattr(agent_module.autonomous_rag_manager, "get_brainstorm_context", brainstorm_context)
    snapshot = _browse_snapshot(
        agent_module,
        topic_ids=["t1", "t2"],
        earlier_proofs={
            "ep2_proof_001": {"proof_id": "ep2_proof_001", "statement": "Earlier statement", "episode": 2,
                              "novelty_tier": "novel"},
        },
    )
    budget = 8000
    blocks, opened = await agent._open_items(
        DirectorBrowseRequest(expand_items=["F:ep2_proof_001", "B:t2"], retrieval_queries=["q1", "q2"], reasoning="r"),
        snapshot,
        "goal",
        budget,
    )
    assert opened == ["F:ep2_proof_001", "B:t2", "search:q1", "search:q2"]
    assert blocks[0].startswith("[F:ep2_proof_001] LEAN 4 VERIFIED PROOF FROM EPISODE 2 (novel): Earlier statement")
    assert "earlier episode" in blocks[0]
    assert opened_topics[0]["requesting_run_id"] == "r1"
    assert opened_topics[0]["include_sources"] == ["brainstorm_t2"]
    # Both queries of the round share one brainstorm search.
    assert len(searches) == 1
    topic_ids, queries, max_tokens, run_id = searches[0]
    assert topic_ids == ["t1", "t2"] and queries == ["q1", "q2"] and run_id == "r1"
    assert 0 < max_tokens < budget // 2
    assert "BRAINSTORM EXCERPTS:\nmatching idea for q1" in blocks[-2]
    assert "BRAINSTORM EXCERPTS:\nmatching idea for q2" in blocks[-1]


@pytest.mark.asyncio
async def test_the_brainstorm_search_share_is_split_per_query_and_halved_with_papers(monkeypatch) -> None:
    agent_module, agent = _browse_agent()
    shares: list[int] = []

    async def search(topic_ids, queries, max_tokens, requesting_run_id=""):
        shares.append(max_tokens)
        return {}

    async def papers_context(paper_ids, **_kwargs):
        return "", False

    monkeypatch.setattr(agent_module.autonomous_rag_manager, "search_brainstorms", search)
    monkeypatch.setattr(agent_module.autonomous_rag_manager, "get_reference_papers_context", papers_context)
    request = DirectorBrowseRequest(expand_items=[], retrieval_queries=["a", "b"], reasoning="r")
    budget = 8000
    await agent._open_items(request, _browse_snapshot(agent_module, topic_ids=["t1"]), "goal", budget)
    await agent._open_items(
        request, _browse_snapshot(agent_module, topic_ids=["t1"], paper_ids=["p1"]), "goal", budget
    )
    per_query = (budget - 50) // 2
    assert shares == [per_query, per_query // 2]


@pytest.mark.asyncio
async def test_an_earlier_proof_that_does_not_fit_is_not_recorded_as_opened() -> None:
    agent_module, agent = _browse_agent()
    snapshot = _browse_snapshot(
        agent_module,
        earlier_proofs={
            "ep1_proof_001": {"proof_id": "ep1_proof_001", "statement": "word " * 500, "episode": 1,
                              "novelty_tier": "novel"},
        },
    )
    blocks, opened = await agent._open_items(
        DirectorBrowseRequest(expand_items=["F:ep1_proof_001"], retrieval_queries=[], reasoning="r"),
        snapshot,
        "goal",
        20,
    )
    assert opened == []
    assert blocks == ["[F:ep1_proof_001] not opened: no room left this round."]


def _saved_director_state() -> dict:
    from pathlib import Path

    path = Path(system_config.data_dir) / "autonomous_director" / director_module.STATE_FILE_NAME
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.asyncio
async def test_retiring_a_session_carries_its_proofs_once(harness, monkeypatch) -> None:
    from backend.autonomous.agents import director_agent as agent_module
    from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator
    from backend.autonomous.memory.research_metadata import research_metadata

    director = harness.director
    director.note_episode_started(_user_request(allow_mathematical_proofs=True))
    director._ensure_loaded()["earlier_proofs"] = [
        {"proof_id": "ep1_a", "source_proof_id": "a", "run_id": "r9", "statement": "A", "novelty_tier": "novel",
         "episode": 1}
    ]
    calls: list[tuple] = []
    saved_before_retire: list[list[str]] = []

    async def records(allow_proofs, run_id):
        calls.append((allow_proofs, run_id))
        return [_proof("a", "A again", run_id="r9"), _proof("b", "B", run_id="r9", tier="major")]

    async def clear_workflow_state():
        # The carried proofs are already saved when the session is retired.
        saved_before_retire.append([item["proof_id"] for item in _saved_director_state()["earlier_proofs"]])

    monkeypatch.setattr(agent_module, "_proof_records", records)
    monkeypatch.setattr(autonomous_coordinator, "director_run_context", lambda: {"run_id": "r9"})
    monkeypatch.setattr(research_metadata, "clear_workflow_state", clear_workflow_state)
    await director._begin_new_episode(sub_goal="S", carry_forward="C")
    state = director._ensure_loaded()
    assert calls == [(True, "r9")]
    assert saved_before_retire == [["ep1_a", "ep1_b"]]
    assert [item["proof_id"] for item in state["earlier_proofs"]] == ["ep1_a", "ep1_b"]
    assert state["earlier_proofs"][0]["statement"] == "A"
    assert state["earlier_proofs"][1] == {
        "proof_id": "ep1_b", "source_proof_id": "b", "run_id": "r9", "session_id": "",
        "statement": "B", "novelty_tier": "major", "episode": 1,
    }
    assert state["episode"] == 2

    # The newest proofs are kept when the list is full.
    monkeypatch.setattr(director_module, "EARLIER_PROOFS_LIMIT", 2)

    async def more(allow_proofs, run_id):
        return [_proof("c", "C")]

    monkeypatch.setattr(agent_module, "_proof_records", more)
    await director._carry_session_proofs()
    assert [item["proof_id"] for item in director._ensure_loaded()["earlier_proofs"]] == ["ep1_b", "ep2_c"]


@pytest.mark.asyncio
async def test_two_episodes_with_the_same_session_proof_number_keep_both_proofs(harness, monkeypatch) -> None:
    from backend.autonomous.agents import director_agent as agent_module
    from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator
    from backend.autonomous.memory.research_metadata import research_metadata

    director = harness.director
    director.note_episode_started(_user_request(allow_mathematical_proofs=True))
    session = {"records": [_proof("proof_001", "Theorem A", run_id="run-1")], "run_id": "run-1"}

    async def no_clear():
        return None

    async def all_proofs():
        return list(session["records"])

    _patch_research(monkeypatch)
    monkeypatch.setattr(agent_module.proof_database, "get_all_proofs", all_proofs)
    monkeypatch.setattr(research_metadata, "clear_workflow_state", no_clear)
    monkeypatch.setattr(autonomous_coordinator, "director_run_context", lambda: {"run_id": session["run_id"]})

    # Episode 1 retires and carries its proof_001.
    await director._begin_new_episode(sub_goal="S", carry_forward="C")
    assert [item["proof_id"] for item in director._ensure_loaded()["earlier_proofs"]] == ["ep1_proof_001"]

    # Episode 2's own session numbers its first proof proof_001 again.
    session["records"] = [_proof("proof_001", "Theorem B", run_id="run-2")]
    session["run_id"] = "run-2"
    earlier = director._ensure_loaded()["earlier_proofs"]
    snapshot = await agent_module.build_research_snapshot(
        budget_tokens=10000, allow_proofs=True, run_id="run-2", current_topic_id=None, earlier_proofs=earlier
    )
    assert "[F:proof_001] LEAN 4 VERIFIED PROOF (novel): Theorem B" in snapshot.text
    assert "[F:ep1_proof_001] LEAN 4 VERIFIED PROOF FROM EPISODE 1 (novel): Theorem A" in snapshot.text
    assert await agent_module.known_proof_ids(True, "run-2", earlier) == {"proof_001", "ep1_proof_001"}
    block = await agent_module.verified_proofs_block(True, "run-2", 10000, earlier)
    assert "[ep1_proof_001] Theorem A" in block and "[proof_001] Theorem B" in block

    # Episode 2 retires: both episodes' proof_001 are carried under distinct IDs.
    await director._begin_new_episode(sub_goal="S2", carry_forward="C2")
    carried = director._ensure_loaded()["earlier_proofs"]
    assert [item["proof_id"] for item in carried] == ["ep1_proof_001", "ep2_proof_001"]
    assert [item["statement"] for item in carried] == ["Theorem A", "Theorem B"]
    assert [item["source_proof_id"] for item in carried] == ["proof_001", "proof_001"]
    assert [item["run_id"] for item in carried] == ["run-1", "run-2"]


@pytest.mark.asyncio
async def test_proofs_are_not_carried_when_the_user_did_not_allow_them(harness, monkeypatch) -> None:
    from backend.autonomous.agents import director_agent as agent_module

    director = harness.director
    director.note_episode_started(_user_request(allow_mathematical_proofs=False))

    async def records(*_args):
        raise AssertionError("proofs must not be read")

    monkeypatch.setattr(agent_module, "_proof_records", records)
    await director._carry_session_proofs()
    assert director._ensure_loaded()["earlier_proofs"] == []


class _CitesEarlierProofAgent(_SolvedCheckAgent):
    def __init__(self) -> None:
        super().__init__()
        self.blocks: list[str] = []

    async def verify_goal(self, *, goal, solution, proofs_block):
        self.blocks.append(proofs_block)
        return GoalVerification(
            requirements=[GoalRequirement("R1", "met", "evidence", ["e1"])],
            goal_is_mathematical=True,
            verdict="solved",
            reasoning="r",
        )

    async def adversarial_check(self, *, goal, solution, proofs_block):
        self.blocks.append(proofs_block)
        return AdversarialReview(refuted=False, flaws=[], reasoning="r")


@pytest.mark.asyncio
async def test_an_earlier_episodes_proof_satisfies_the_lean_requirement(harness, monkeypatch) -> None:
    from backend.autonomous.agents import director_agent as agent_module

    director = harness.director
    director.note_episode_started(_user_request(allow_mathematical_proofs=True))
    director._ensure_loaded()["earlier_proofs"] = [
        {"proof_id": "e1", "statement": "Earlier statement", "novelty_tier": "novel", "episode": 1}
    ]

    async def no_proofs():
        return []

    monkeypatch.setattr(agent_module.proof_database, "get_all_proofs", no_proofs)
    agent = _CitesEarlierProofAgent()
    solved, reasons = await director._check_solved(
        agent, {"allow_mathematical_proofs": True, "run_id": "r2"}, "assessment", "user_requested"
    )
    assert (solved, reasons) == (True, [])
    assert len(agent.blocks) == 2 and all("[e1] Earlier statement" in block for block in agent.blocks)


@pytest.mark.asyncio
async def test_a_second_terminal_report_does_not_start_twice(harness) -> None:
    director = harness.director
    director.note_episode_started(_user_request())
    event = SimpleNamespace(reason="internal_error", notification_kind=None, message="x")
    assert director.note_terminal(event) is True
    task = director._task
    assert director.note_terminal(event) is True
    assert director._task is task
    await task
    assert len(harness.starts) == 1 and harness.sleeps == [director_module.FIRST_RETRY_SECONDS]


def _tier3_status(monkeypatch, status):
    from backend.autonomous.memory.final_answer_memory import final_answer_memory

    monkeypatch.setattr(final_answer_memory, "get_state", lambda: SimpleNamespace(status=status))


def test_a_missing_terminal_event_is_tier3_only_when_its_answer_is_complete(monkeypatch) -> None:
    from backend.autonomous.memory.final_answer_memory import final_answer_memory

    _tier3_status(monkeypatch, "complete")
    assert AutonomousDirector._consult_kind_for(None, "") == "final_answer_complete"
    _tier3_status(monkeypatch, "writing")
    assert AutonomousDirector._consult_kind_for(None, "") is None

    def broken():
        raise RuntimeError("unreadable")

    monkeypatch.setattr(final_answer_memory, "get_state", broken)
    assert AutonomousDirector._consult_kind_for(None, "") is None


@pytest.mark.asyncio
async def test_a_run_ending_without_a_terminal_event_resumes_unless_tier3_finished(harness, monkeypatch) -> None:
    director = harness.director
    director.note_episode_started(_user_request())
    consulted: list[str] = []
    retired: list[str] = []

    async def consult(kind, *, in_run, detail=None):
        consulted.append(kind)
        return None

    async def fake_retire(*, sub_goal, carry_forward):
        retired.append(sub_goal)

    monkeypatch.setattr(director, "_consult", consult)
    monkeypatch.setattr(director, "_begin_new_episode", fake_retire)

    _tier3_status(monkeypatch, "in_progress")
    assert director.note_terminal(None) is True
    await director._task
    assert consulted == [] and retired == []
    assert harness.sleeps == [director_module.FIRST_RETRY_SECONDS] and len(harness.starts) == 1

    _tier3_status(monkeypatch, "complete")
    assert director.note_terminal(None) is True
    await director._task
    assert consulted == ["final_answer_complete"] and retired == [""]
    assert harness.sleeps[-1] == director_module.EPISODE_START_DELAY_SECONDS and len(harness.starts) == 2


def _proof_route_request(**overrides):
    body = {
        "allow_mathematical_proofs": True,
        "allow_research_papers": True,
        "high_param_openrouter_reasoning_effort": "high",
    }
    body.update(overrides)
    return _user_request(**body)


def test_cut_off_proofs_lower_effort_then_turn_proofs_off_then_change_nothing(harness) -> None:
    director = harness.director
    director.note_episode_started(_proof_route_request(high_param_openrouter_reasoning_effort="medium"))
    state = director._ensure_loaded()

    director._ensure_proof_route_change()
    assert state["pending_route_changes"] == ["lower_reasoning_effort:rigor_proofs"]
    # Already pending: not queued twice.
    director._ensure_proof_route_change()
    assert state["pending_route_changes"] == ["lower_reasoning_effort:rigor_proofs"]

    # Effort is now "low" and cannot go lower: proofs go off (papers stay on).
    state["applied_route_changes"] = list(state["pending_route_changes"])
    state["pending_route_changes"] = []
    director._ensure_proof_route_change()
    assert state["pending_route_changes"] == ["proofs_off_next_episode"]

    # Proofs already off: nothing more to change.
    state["applied_route_changes"] = state["applied_route_changes"] + state["pending_route_changes"]
    state["pending_route_changes"] = []
    director._ensure_proof_route_change()
    assert state["pending_route_changes"] == []


def test_cut_off_proofs_never_turn_off_the_only_allowed_output(harness) -> None:
    director = harness.director
    director.note_episode_started(
        _proof_route_request(allow_research_papers=False, high_param_openrouter_reasoning_effort="low")
    )
    director._ensure_proof_route_change()
    assert director._ensure_loaded()["pending_route_changes"] == []


@pytest.mark.parametrize("existing", ["lower_reasoning_effort:all", "proofs_off_next_episode"])
def test_a_pending_proof_route_change_is_not_duplicated(harness, existing) -> None:
    director = harness.director
    director.note_episode_started(_proof_route_request())
    director._ensure_loaded()["pending_route_changes"] = [existing]
    director._ensure_proof_route_change()
    assert director._ensure_loaded()["pending_route_changes"] == [existing]


@pytest.mark.asyncio
async def test_a_proof_truncation_ending_resumes_on_a_changed_proof_route(harness, monkeypatch) -> None:
    director = harness.director
    director.note_episode_started(_proof_route_request())

    async def consult(kind, *, in_run, detail=None):
        assert kind == "proof_truncation"
        return {"action": "continue"}

    monkeypatch.setattr(director, "_consult", consult)
    director.note_terminal(
        SimpleNamespace(reason=director_module.PROOF_TRUNCATION_REASON, notification_kind=None, message="cut off")
    )
    await director._task
    assert harness.starts[0]["high_param_openrouter_reasoning_effort"] == "medium"


@pytest.mark.asyncio
async def test_a_proof_truncation_the_director_turned_into_a_new_episode_adds_no_change(harness, monkeypatch) -> None:
    director = harness.director
    director.note_episode_started(_proof_route_request())

    async def consult(kind, *, in_run, detail=None):
        return {"action": "new_episode"}

    monkeypatch.setattr(director, "_consult", consult)
    director.note_terminal(
        SimpleNamespace(reason=director_module.PROOF_TRUNCATION_REASON, notification_kind=None, message="cut off")
    )
    await director._task
    assert harness.starts[0]["high_param_openrouter_reasoning_effort"] == "high"
    assert director._ensure_loaded()["applied_route_changes"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", [{"action": "continue"}, {"action": "wait_for_repair"}, None])
async def test_a_proof_truncation_with_a_possible_change_restarts_with_normal_backoff(
    harness, monkeypatch, outcome
) -> None:
    director = harness.director
    director.note_episode_started(_proof_route_request())

    async def consult(kind, *, in_run, detail=None):
        return outcome

    monkeypatch.setattr(director, "_consult", consult)
    director.note_terminal(
        SimpleNamespace(reason=director_module.PROOF_TRUNCATION_REASON, notification_kind=None, message="cut off")
    )
    await director._task
    assert harness.sleeps == [director_module.FIRST_RETRY_SECONDS]
    assert len(harness.starts) == 1
    assert harness.starts[0]["high_param_openrouter_reasoning_effort"] == "medium"
    assert not any(event == "director_stopped" for event, _ in harness.events)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", [{"action": "continue"}, {"action": "wait_for_repair"}, None])
async def test_a_proof_truncation_with_no_possible_change_stops_for_the_user(harness, monkeypatch, outcome) -> None:
    director = harness.director
    # Proofs-only with effort already at the floor: nothing can be lowered or turned off.
    director.note_episode_started(
        _proof_route_request(allow_research_papers=False, high_param_openrouter_reasoning_effort="low")
    )

    async def consult(kind, *, in_run, detail=None):
        return outcome

    monkeypatch.setattr(director, "_consult", consult)
    director.note_terminal(
        SimpleNamespace(reason=director_module.PROOF_TRUNCATION_REASON, notification_kind=None, message="cut off")
    )
    await director._task
    _assert_stopped_for_repair(harness, director_module.PROOF_TRUNCATION_REASON)
    assert director._ensure_loaded()["pending_route_changes"] == []


def test_ensure_proof_route_change_reports_whether_a_change_is_queued(harness) -> None:
    director = harness.director
    director.note_episode_started(_proof_route_request(high_param_openrouter_reasoning_effort="medium"))
    assert director._ensure_proof_route_change() is True
    assert director._ensure_proof_route_change() is True  # already pending
    director.note_episode_started(
        _proof_route_request(allow_research_papers=False, high_param_openrouter_reasoning_effort="low")
    )
    director._ensure_loaded()["pending_route_changes"] = []
    assert director._ensure_proof_route_change() is False


@pytest.mark.asyncio
async def test_a_candidate_solution_prompt_that_does_not_fit_raises_a_context_error(monkeypatch) -> None:
    from backend.autonomous.agents import director_agent as agent_module
    from backend.shared.provider_errors import ProviderContextLengthError

    async def never_called(**_kwargs):
        raise AssertionError("an oversized prompt must not be sent")

    async def huge_results(budget):
        return "word " * (budget * 3)

    monkeypatch.setattr(agent_module.api_client_manager, "generate_completion", never_called)
    route = agent_module.RoleRoute(ROLE, "m", 20000, 2000)
    agent = agent_module.DirectorAgent(route, route, route)
    with pytest.raises(ProviderContextLengthError):
        await agent.write_candidate_solution(goal="g", director_assessment="a", results_builder=huge_results)


@pytest.mark.asyncio
async def test_a_candidate_solution_overflow_is_a_failed_claim_with_feedback(harness, monkeypatch) -> None:
    from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator
    from backend.shared.provider_errors import ProviderContextLengthError, ProviderRouteIdentity

    director = harness.director
    director.note_episode_started(_user_request())

    class _Agent:
        def should_stop(self):
            return False

        async def decide(self, **_kwargs):
            return DirectorDecision(
                decision="candidate_solved", next_prompt="", carry_forward="",
                route_changes=[], progress_assessment="Looks solved.", reasoning="r",
            )

        async def write_candidate_solution(self, **_kwargs):
            raise ProviderContextLengthError("too large", route=ProviderRouteIdentity(provider="p", model="m"))

    monkeypatch.setattr(autonomous_coordinator, "director_role_configs", lambda: {"director": object()})
    monkeypatch.setattr(autonomous_coordinator, "director_run_context", lambda: {"run_id": "r1"})
    monkeypatch.setattr(director, "_agent", lambda _configs: _Agent())
    outcome = await director._consult("user_requested", in_run=False)
    assert outcome == {"action": "continue"}
    state = director._ensure_loaded()
    assert state["feedback"] and state["feedback"][-1].startswith("Solved claim rejected:")
    assert "too large to write the candidate solution" in state["feedback"][-1]
    assert state["history"][-1]["outcome"] == "verification failed"
    assert director.status != STATUS_SOLVED


@pytest.mark.asyncio
async def test_a_path_proposal_after_an_episode_ended_waits_for_the_next_run(harness, monkeypatch) -> None:
    from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator

    director = harness.director
    director.note_episode_started(_user_request())
    update = {"main_route": "Reduce to the compact case", "route": {"steps": [{"title": "Prove it"}]}}

    class _Agent:
        async def decide(self, **_kwargs):
            return DirectorDecision(
                decision="continue_session", next_prompt="", carry_forward="",
                route_changes=[], progress_assessment="Going well.", reasoning="r",
                solution_path_update=update,
            )

    class _StoppedManager:
        async def propose(self, *_args, **_kwargs):
            raise AssertionError("the ended run's path manager is already stopped")

    monkeypatch.setattr(autonomous_coordinator, "director_role_configs", lambda: {"director": object()})
    monkeypatch.setattr(autonomous_coordinator, "director_run_context", lambda: {"run_id": "r1"})
    monkeypatch.setattr(autonomous_coordinator, "solution_path_manager", _StoppedManager())
    monkeypatch.setattr(director, "_agent", lambda _configs: _Agent())
    assert await director._consult("proof_truncation", in_run=False) == {"action": "continue"}
    assert director._ensure_loaded()["pending_solution_path_update"] == update


@pytest.mark.asyncio
async def test_no_scheduled_review_while_the_research_progresses(harness, monkeypatch) -> None:
    director = harness.director
    director.note_episode_started(_user_request())
    state = director._ensure_loaded()
    long_ago = "2000-01-01T00:00:00+00:00"
    state["last_review_at"] = long_ago
    marker = {"n": 0}

    async def growing():
        marker["n"] += 1
        return {"accepted_ideas": 0, "papers": 0, "proofs": marker["n"]}

    monkeypatch.setattr(director, "_progress_marker", growing)
    assert await director._consultation_due() is None  # first look sets the baseline
    state["last_progress_at"] = long_ago
    assert await director._consultation_due() is None  # a new verified proof: never consulted
    state["last_progress_at"] = long_ago

    async def stalled():
        return {"accepted_ideas": 0, "papers": 0, "proofs": marker["n"]}

    monkeypatch.setattr(director, "_progress_marker", stalled)
    assert await director._consultation_due() == "no_progress"


@pytest.mark.asyncio
async def test_only_new_proofs_or_papers_reset_the_no_progress_clock(harness, monkeypatch) -> None:
    director = harness.director
    director.note_episode_started(_user_request())
    state = director._ensure_loaded()
    long_ago = "2000-01-01T00:00:00+00:00"
    state["last_review_at"] = long_ago
    counts = {"accepted_ideas": 5, "papers": 2, "proofs": 3}

    async def marker():
        return dict(counts)

    monkeypatch.setattr(director, "_progress_marker", marker)
    assert await director._consultation_due() is None  # baseline
    state["last_progress_at"] = long_ago

    # Accepted brainstorm ideas are activity, not progress: the run is still stalled.
    counts["accepted_ideas"] = 40
    assert await director._consultation_due() == "no_progress"
    state["last_review_at"] = long_ago

    # A pruned paper lowers the count; neither the drop nor its return counts.
    counts["papers"] = 1
    assert await director._consultation_due() == "no_progress"
    state["last_review_at"] = long_ago
    counts["papers"] = 2
    assert await director._consultation_due() == "no_progress"
    assert state["progress_marker"]["papers"] == 2
    state["last_review_at"] = long_ago

    # A new paper beyond the highest count seen is progress.
    counts["papers"] = 3
    assert await director._consultation_due() is None
    assert state["last_progress_at"] != long_ago


def _director_started(director) -> None:
    from backend.autonomous.core.autonomous_director import _DIRECTOR_START

    token = _DIRECTOR_START.set(True)
    try:
        director.note_episode_started(_user_request())
    finally:
        _DIRECTOR_START.reset(token)


def test_status_counts_the_new_prompts_the_director_started(harness) -> None:
    director = harness.director
    director.note_episode_started(_user_request())
    state = director._ensure_loaded()
    assert director.status_payload()["prompts_started"] == 0

    # A fresh session that reruns the unchanged goal is not a new prompt.
    state["episode"] = 2
    _director_started(director)
    assert director.status_payload()["prompts_started"] == 0

    # An episode run from a Director-written prompt counts once, however often it resumes.
    state["episode"] = 3
    state["sub_goal"] = "Prove the bounded case"
    _director_started(director)
    _director_started(director)
    assert director.status_payload()["prompts_started"] == 1

    state["episode"] = 4
    state["sub_goal"] = ""
    state["carry_forward"] = "The pair method caps at 6/5."
    _director_started(director)
    assert director.status_payload()["prompts_started"] == 2

    # A new user goal starts the count again.
    director.note_episode_started(_user_request())
    assert director.status_payload()["prompts_started"] == 0


def test_a_resume_of_the_same_episode_keeps_the_no_progress_clock(harness) -> None:
    director = harness.director
    director.note_episode_started(_user_request())
    state = director._ensure_loaded()
    long_ago = "2000-01-01T00:00:00+00:00"
    state["last_progress_at"] = long_ago
    state["progress_marker"] = {"accepted_ideas": 0, "papers": 1, "proofs": 2}
    _director_started(director)
    assert state["last_progress_at"] == long_ago
    assert state["progress_marker"]["proofs"] == 2
    state["episode"] = 2
    _director_started(director)
    assert state["last_progress_at"] != long_ago and state["progress_marker"] is None


def test_a_saved_request_from_before_scheduled_reviews_still_starts(harness) -> None:
    from backend.shared.models import AutonomousResearchStartRequest

    director = harness.director
    director.note_episode_started(_user_request())
    director._ensure_loaded()["base_request"]["director_review_interval_seconds"] = 21600
    request = director._build_episode_request()
    assert "director_review_interval_seconds" not in request
    with pytest.raises(Exception):
        AutonomousResearchStartRequest(user_research_prompt="x", director_review_interval_seconds=1)


# -- stopping for the user's repair of a failing model ---------------------------------


def _forbid_consultation(director, monkeypatch) -> list:
    calls: list = []

    async def consult(kind, *, in_run, detail=None):
        calls.append(kind)
        return {"action": "continue"}

    monkeypatch.setattr(director, "_consult", consult)
    return calls


def _assert_stopped_for_repair(harness, reason: str) -> None:
    """Direction ended: nothing scheduled, nothing running, the PC free to sleep."""
    director = harness.director
    assert director.status == director_module.STATUS_STOPPED
    assert not director.owns_run
    payload = director.status_payload()
    assert payload["enabled"] is False
    assert payload["stopped_reason"] == director_module.REPAIR_STOP_REASON
    assert payload["repair_reason"] == reason
    assert payload["waiting_until"] is None
    assert harness.starts == [] and harness.sleeps == []
    assert director._task is None or director._task.done()
    assert director._sleep_held is False
    assert not any(event == "director_waiting" for event, _ in harness.events)
    stops = [data for event, data in harness.events if event == "director_stopped"]
    assert len(stops) == 1
    assert stops[0]["reason"] == director_module.REPAIR_STOP_REASON
    assert stops[0]["repair_reason"] == reason


@pytest.mark.asyncio
@pytest.mark.parametrize("notification_kind", ["model_error", None])
async def test_a_provider_repair_ending_stops_the_director_without_consulting(
    harness, monkeypatch, notification_kind
) -> None:
    director = harness.director
    director.note_episode_started(_user_request())
    calls = _forbid_consultation(director, monkeypatch)

    director.note_terminal(SimpleNamespace(
        reason=director_module.PROVIDER_REPAIR_STOP_REASON,
        notification_kind=notification_kind,
        message="OpenRouter cannot serve the Validator.",
    ))
    await director._task
    await asyncio.sleep(0)

    assert calls == []
    _assert_stopped_for_repair(harness, director_module.PROVIDER_REPAIR_STOP_REASON)


@pytest.mark.asyncio
async def test_any_model_error_ending_stops_but_a_missing_local_model_resumes(harness, monkeypatch) -> None:
    director = harness.director
    director.note_episode_started(_user_request())
    calls = _forbid_consultation(director, monkeypatch)
    director.note_terminal(SimpleNamespace(
        reason="spending_limit_reached", notification_kind="model_error", message="limit"
    ))
    await director._task
    assert calls == []
    _assert_stopped_for_repair(harness, "spending_limit_reached")

    director.note_episode_started(_user_request(user_research_prompt="Another goal."))
    director.note_terminal(SimpleNamespace(
        reason="local_model_unavailable", notification_kind="model_error", message="LM Studio is off"
    ))
    await director._task
    assert calls == []
    assert harness.sleeps == [director_module.FIRST_RETRY_SECONDS]
    assert len(harness.starts) == 1


@pytest.mark.asyncio
async def test_a_lean_workspace_stop_resumes_with_waits_instead_of_stopping(harness, monkeypatch) -> None:
    # Lean out of memory or a broken cache can clear on its own; the Director must
    # not wait for a person (auto-resume stands aside while it runs).
    director = harness.director
    director.note_episode_started(_user_request())
    calls = _forbid_consultation(director, monkeypatch)
    director.note_terminal(SimpleNamespace(
        reason=director_module.LEAN_WORKSPACE_REPAIR_REASON,
        notification_kind="model_error",
        message="Lean ran out of memory",
    ))
    await director._task
    assert calls == []
    assert director.owns_run
    assert not any(event == "director_stopped" for event, _ in harness.events)
    assert harness.sleeps == [director_module.FIRST_RETRY_SECONDS]
    assert len(harness.starts) == 1


@pytest.mark.asyncio
async def test_a_consultation_asking_to_wait_for_repair_stops_instead_of_restarting(
    harness, monkeypatch
) -> None:
    director = harness.director
    director.note_episode_started(_user_request())
    # The only consultation that can ask this today follows a finished Tier 3 answer.
    monkeypatch.setattr(AutonomousDirector, "_tier3_answer_complete", staticmethod(lambda: True))
    calls: list = []

    async def consult(kind, *, in_run, detail=None):
        calls.append(kind)
        return {"action": "wait_for_repair"}

    monkeypatch.setattr(director, "_consult", consult)
    director.note_terminal(None)
    await director._task
    await asyncio.sleep(0)
    assert calls == ["final_answer_complete"]
    _assert_stopped_for_repair(harness, "")


async def _director_stopped_for_repair(harness, monkeypatch):
    director = harness.director
    director.note_episode_started(_user_request())
    _forbid_consultation(director, monkeypatch)
    state = director._ensure_loaded()
    state["episode"] = 3
    state["sub_goal"] = "Bound Y."
    state["carry_forward"] = "Known: Z."
    state["history"] = [{"decision": "rescope_prompt", "episode": 2}]
    state["episode_sessions"] = [{"episode": 1, "session_id": "s1"}, {"episode": 2, "session_id": "s2"}]
    state["last_review_at"] = "2000-01-01T00:00:00+00:00"
    state["last_progress_at"] = "2000-01-01T00:00:00+00:00"
    director._consecutive_restarts = 4
    director._save()
    director.note_terminal(SimpleNamespace(
        reason=director_module.PROVIDER_REPAIR_STOP_REASON, notification_kind="model_error", message="m"
    ))
    await director._task
    assert director.status == director_module.STATUS_STOPPED and not director.owns_run
    return director


@pytest.mark.asyncio
async def test_a_user_start_on_the_same_goal_after_a_repair_stop_continues_the_direction(harness, monkeypatch) -> None:
    director = await _director_stopped_for_repair(harness, monkeypatch)
    repaired = _user_request(validator_model="vendor/working-model", director_no_progress_seconds=3600)

    director.note_episode_started(repaired)
    await asyncio.sleep(0)

    state = director._ensure_loaded()
    assert state["status"] == STATUS_RUNNING
    assert director.owns_run
    assert "stopped_reason" not in state and "repair_reason" not in state
    assert state["episode"] == 3
    assert state["sub_goal"] == "Bound Y." and state["carry_forward"] == "Known: Z."
    assert state["history"] == [{"decision": "rescope_prompt", "episode": 2}]
    assert [item["session_id"] for item in state["episode_sessions"]] == ["s1", "s2"]
    assert state["base_request"]["validator_model"] == "vendor/working-model"
    assert "must-not-be-saved" not in json.dumps(state)
    assert state["no_progress_seconds"] == 3600
    assert not state["last_review_at"].startswith("2000-")
    assert not state["last_progress_at"].startswith("2000-")
    assert director._consecutive_restarts == 0


@pytest.mark.asyncio
async def test_a_user_start_with_the_current_episode_prompt_after_a_repair_stop_continues(harness, monkeypatch) -> None:
    # An empty composer is filled with the session's saved prompt, which from a later
    # episode on is the episode prompt, not the goal as typed.
    director = await _director_stopped_for_repair(harness, monkeypatch)
    episode_prompt = director._build_episode_request()["user_research_prompt"]
    assert episode_prompt.strip() != director._ensure_loaded()["goal"].strip()

    director.note_episode_started(_user_request(user_research_prompt=episode_prompt))

    state = director._ensure_loaded()
    assert state["episode"] == 3
    assert state["goal"] != episode_prompt
    assert [item["session_id"] for item in state["episode_sessions"]] == ["s1", "s2"]
    assert director._build_episode_request()["user_research_prompt"] == episode_prompt


@pytest.mark.asyncio
async def test_a_user_start_on_a_different_goal_after_a_repair_stop_begins_a_new_direction(harness, monkeypatch) -> None:
    director = await _director_stopped_for_repair(harness, monkeypatch)

    director.note_episode_started(_user_request(user_research_prompt="A different goal."))

    state = director._ensure_loaded()
    assert state["goal"] == "A different goal."
    assert state["episode"] == 1
    assert state["history"] == [] and state["episode_sessions"] == []
    assert state["sub_goal"] == ""


@pytest.mark.asyncio
@pytest.mark.asyncio
async def test_a_plain_start_after_a_repair_stop_leaves_the_director_stopped(harness, monkeypatch) -> None:
    director = await _director_stopped_for_repair(harness, monkeypatch)
    director.note_plain_start()
    assert director.status == director_module.STATUS_STOPPED and not director.owns_run
    assert harness.starts == []
    # Direction ended for good: the card no longer offers to continue, and a later
    # Director Start on the same goal begins afresh.
    assert director.status_payload()["stopped_reason"] == "plain_start"
    director.note_episode_started(_user_request())
    assert director._ensure_loaded()["episode"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["user_stop", "other_workflow"])
async def test_a_stop_or_another_workflow_after_a_repair_stop_ends_the_direction(
    harness, monkeypatch, end
) -> None:
    director = await _director_stopped_for_repair(harness, monkeypatch)
    if end == "user_stop":
        director.note_user_stopped()
    else:
        director.note_workflow_committed("leanoj")
    assert director.status_payload()["stopped_reason"] != director_module.REPAIR_STOP_REASON
    director.note_episode_started(_user_request())
    assert director._ensure_loaded()["episode"] == 1


@pytest.mark.asyncio
async def test_continuing_after_a_repair_stop_drops_the_directors_old_route_changes(
    harness, monkeypatch
) -> None:
    director = await _director_stopped_for_repair(harness, monkeypatch)
    state = director._ensure_loaded()
    state["applied_route_changes"] = ["lower_reasoning_effort:rigor_proofs"]
    state["pending_route_changes"] = ["proofs_off_next_episode"]
    state["stop_after_episode"] = True
    director._save()
    repaired = _proof_route_request(high_param_openrouter_reasoning_effort="high")

    director.note_episode_started(repaired)

    state = director._ensure_loaded()
    assert state["episode"] == 3
    assert state["applied_route_changes"] == [] and state["pending_route_changes"] == []
    assert state["stop_after_episode"] is False
    request = director._build_episode_request()
    assert request["high_param_openrouter_reasoning_effort"] == "high"
    assert request["allow_mathematical_proofs"] is True


@pytest.mark.asyncio
async def test_a_user_start_after_a_user_stop_begins_a_new_direction(harness) -> None:
    director = harness.director
    director.note_episode_started(_user_request())
    director._ensure_loaded()["episode"] = 3
    director.note_user_stopped()
    director.note_episode_started(_user_request())
    assert director._ensure_loaded()["episode"] == 1


@pytest.mark.asyncio
async def test_a_user_start_when_not_stopped_for_repair_still_begins_a_new_direction(harness) -> None:
    director = harness.director
    director.note_episode_started(_user_request())
    state = director._ensure_loaded()
    state["episode"] = 3
    state["history"] = [{"decision": "rescope_prompt", "episode": 2}]
    state["episode_sessions"] = [{"episode": 1, "session_id": "s1"}]
    director._save()
    # Waiting on a timed restart is not a stop for the user's repair.
    director.note_terminal(SimpleNamespace(reason="internal_error", notification_kind=None, message="boom"))
    await director._task

    director.note_episode_started(_user_request())

    state = director._ensure_loaded()
    assert state["episode"] == 1
    assert state["history"] == [] and state["episode_sessions"] == []


def test_the_director_snapshot_block_shows_the_solution_path_or_that_it_is_empty(monkeypatch) -> None:
    from types import SimpleNamespace

    from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator
    from backend.autonomous.core.autonomous_director import AutonomousDirector
    from backend.shared.solution_path.models import RouteStep, SolutionPlan, SolutionRoute

    plan = SolutionPlan(
        run_id="run",
        main_route="Reduce to the compact case",
        route=SolutionRoute(steps=[RouteStep(title="Prove the reduction")]),
    )

    def manager(*, with_plan: bool):
        return SimpleNamespace(state=SimpleNamespace(plan=plan if with_plan else None))

    monkeypatch.setattr(autonomous_coordinator, "solution_path_manager", None)
    assert AutonomousDirector._solution_path_block() == ""
    monkeypatch.setattr(autonomous_coordinator, "solution_path_manager", manager(with_plan=False))
    assert "currently empty" in AutonomousDirector._solution_path_block()
    monkeypatch.setattr(autonomous_coordinator, "solution_path_manager", manager(with_plan=True))
    block = AutonomousDirector._solution_path_block()
    assert block.startswith("[ADVISORY PROGRESSIVE SOLUTION PATH]")
    assert "Reduce to the compact case" in block and "Prove the reduction" in block


@pytest.mark.asyncio
async def test_a_new_episode_carries_the_newest_earlier_non_empty_solution_path(tmp_path, monkeypatch) -> None:
    from backend.autonomous.core.autonomous_director import AutonomousDirector
    from backend.shared.config import system_config
    from backend.shared.solution_path.models import (
        DurableSolutionPathState,
        RouteStep,
        SolutionPlan,
        SolutionRoute,
    )

    with monkeypatch.context() as patch:
        patch.setattr(system_config, "data_dir", str(tmp_path))

        def save(session_id: str, plan) -> None:
            folder = tmp_path / "solution_paths" / session_id
            folder.mkdir(parents=True)
            state = DurableSolutionPathState(run_id=session_id, plan=plan)
            (folder / "solution_path_state.json").write_text(state.model_dump_json(), encoding="utf-8")

        save("ep1", SolutionPlan(run_id="ep1", main_route="Older", route=SolutionRoute(steps=[RouteStep(title="a")])))
        save("ep2", SolutionPlan(run_id="ep2", main_route="Newer", route=SolutionRoute(steps=[RouteStep(title="b")])))
        save("ep3", SolutionPlan(run_id="ep3", revision=2, route=SolutionRoute()))

        director = AutonomousDirector()
        sessions = [{"episode": n, "session_id": f"ep{n}"} for n in (1, 2, 3)]
        patch.setattr(AutonomousDirector, "earlier_episode_sessions", lambda self: list(sessions))
        patch.setattr(AutonomousDirector, "owns_run", property(lambda self: True))
        carried = await director.carry_over_solution_plan()
        assert carried.main_route == "Newer"

        patch.setattr(AutonomousDirector, "owns_run", property(lambda self: False))
        assert await director.carry_over_solution_plan() is None


def test_a_decision_keeps_an_optional_solution_path_proposal_apart() -> None:
    update = {"main_route": "Reduce to the compact case", "route": {"steps": [{"title": "Prove it"}]}}
    decision = parse_director_reply(_decide(solution_path_update=update), role=ROLE, browse_allowed=False)
    assert decision.solution_path_update == update
    assert "solution_path_update" not in decision.to_payload()
    # A malformed proposal never invalidates the decision.
    malformed = parse_director_reply(_decide(solution_path_update="clear it"), role=ROLE, browse_allowed=False)
    assert malformed.decision == "continue_session" and malformed.solution_path_update is None


@pytest.mark.asyncio
async def test_the_director_path_proposal_is_queued_for_review_now_or_in_the_next_episode(monkeypatch) -> None:
    from types import SimpleNamespace

    from backend.autonomous.core.autonomous_coordinator import autonomous_coordinator
    from backend.autonomous.core.autonomous_director import AutonomousDirector

    proposals = []

    class Manager:
        state = SimpleNamespace(plan=None, lifecycle_generation=1)

        async def propose(self, route, **kwargs):
            proposals.append((route, kwargs))
            return "queued"

    update = {"main_route": "Reduce to the compact case", "route": {"steps": [{"title": "Prove it"}]}}
    state: dict = {}
    director = AutonomousDirector()
    monkeypatch.setattr(AutonomousDirector, "_ensure_loaded", lambda self: state)
    monkeypatch.setattr(AutonomousDirector, "_save", lambda self: None)
    monkeypatch.setattr(AutonomousDirector, "owns_run", property(lambda self: True))
    monkeypatch.setattr(autonomous_coordinator, "solution_path_manager", Manager())

    await director._propose_solution_path(update, defer=False)
    assert len(proposals) == 1
    route, kwargs = proposals[0]
    assert route.steps[0].title == "Prove it"
    assert kwargs["proposer_role"] == "director" and kwargs["clear"] is False
    assert "pending_solution_path_update" not in state

    await director._propose_solution_path(update, defer=True)
    assert len(proposals) == 1 and state["pending_solution_path_update"] == update
    assert director.take_pending_solution_path_update() == update
    assert director.take_pending_solution_path_update() is None
