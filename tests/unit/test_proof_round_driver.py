import unittest
from types import SimpleNamespace

from backend.autonomous.core.proof_round_driver import (
    AutomaticMultiRoundPolicy,
    ContinuousPruningPolicy,
    OneRoundPolicy,
    ProofRoundDriver,
    normalize_round_memory,
    round_memory_entry,
    summarize_round_result,
)


class ProofRoundPolicyTests(unittest.TestCase):
    def test_policies_expose_explicit_round_and_reservation_semantics(self):
        one_round = OneRoundPolicy()
        automatic = AutomaticMultiRoundPolicy(max_rounds=4)
        continuous = ContinuousPruningPolicy()

        self.assertEqual(one_round.max_rounds, 1)
        self.assertFalse(one_round.holds_source_reservation)
        self.assertFalse(one_round.continues_after_empty_round)
        self.assertTrue(automatic.continues_after_empty_round)
        self.assertFalse(continuous.continues_after_empty_round)
        self.assertEqual(one_round.trigger_for_round("retry", 2), "retry")
        self.assertEqual(automatic.max_rounds, 4)
        self.assertTrue(automatic.holds_source_reservation)
        self.assertEqual(
            [automatic.trigger_for_round("automatic", index) for index in range(1, 4)],
            ["automatic", "automatic_round_2", "automatic_round_3"],
        )
        self.assertIsNone(continuous.max_rounds)
        self.assertTrue(continuous.holds_source_reservation)

    def test_round_summary_lists_every_attempt_with_result_and_novelty(self):
        results = [
            SimpleNamespace(
                success=True,
                novelty_tier="not_novel",
                novel=False,
                theorem_statement="C(M-D,k)/C(M,k) <=\n (1-D/M)^k",
            ),
            SimpleNamespace(
                success=True,
                novelty_tier="novel_formulation",
                novel=True,
                theorem_statement="Theorem B",
            ),
            SimpleNamespace(success=False, theorem_statement="Theorem C"),
        ] + [
            SimpleNamespace(success=False, theorem_statement=f"Extra {index}")
            for index in range(5)
        ]
        summary = summarize_round_result(
            2,
            SimpleNamespace(
                verified_count=2,
                total_candidates=8,
                novel_count=1,
                results=results,
            ),
        )

        self.assertIn("Round 2: 2/8 candidates verified, 1 novel.", summary)
        self.assertIn(
            "- Verified in Lean 4, novelty rating not_novel: C(M-D,k)/C(M,k) <= (1-D/M)^k",
            summary,
        )
        self.assertIn(
            "- Verified in Lean 4, novelty rating novel_formulation: Theorem B",
            summary,
        )
        self.assertIn("- Failed to get a Lean 4 proof verified: Theorem C", summary)
        self.assertIn("Extra 4", summary)
        self.assertEqual(summary.count("\n- "), 8)

    def test_round_memory_skips_rounds_without_attempts_and_reads_legacy_text(self):
        empty = SimpleNamespace(
            verified_count=0, total_candidates=0, novel_count=0, results=[]
        )
        self.assertEqual(round_memory_entry(3, empty), "")
        self.assertEqual(round_memory_entry(3, None), "")
        self.assertEqual(normalize_round_memory("Round 1: legacy"), ("Round 1: legacy",))
        self.assertEqual(normalize_round_memory(["", " a ", None]), ("a",))
        self.assertEqual(normalize_round_memory(None), ())


class ProofRoundDriverTests(unittest.IsolatedAsyncioTestCase):
    async def test_multi_round_holds_one_reservation_and_runs_every_round(self):
        calls = []
        reserves = []
        releases = []
        totals = [1, 1, 0, 1]

        async def reserve(source_type, source_id):
            reserves.append((source_type, source_id))
            return "owner-token"

        async def release(source_type, source_id, token):
            releases.append((source_type, source_id, token))

        async def execute(index, trigger, prior_results, token):
            calls.append((index, trigger, prior_results, token))
            total = totals[index - 1]
            return "completed", SimpleNamespace(
                verified_count=total,
                total_candidates=total,
                novel_count=0,
                results=[
                    SimpleNamespace(
                        success=True,
                        novelty_tier="not_novel",
                        theorem_statement=f"Theorem {index}",
                    )
                ]
                if total
                else [],
                had_error=False,
            )

        driver = ProofRoundDriver(
            policy=AutomaticMultiRoundPolicy(max_rounds=4),
            source_type="paper",
            source_id="paper-1",
            base_trigger="automatic",
            execute_round=execute,
            should_stop=lambda: False,
            reserve_source=reserve,
            release_source=release,
        )

        self.assertEqual(await driver.run(), "complete")
        self.assertEqual(len(calls), 4)
        self.assertEqual(reserves, [("paper", "paper-1")])
        self.assertEqual(releases, [("paper", "paper-1", "owner-token")])
        self.assertTrue(all(call[3] == "owner-token" for call in calls))
        self.assertEqual(calls[3][1], "automatic_round_4")
        self.assertEqual(calls[0][2], ())
        self.assertEqual(len(calls[1][2]), 1)
        self.assertIn("novelty rating not_novel: Theorem 1", calls[1][2][0])
        # The empty third round adds no memory entry.
        self.assertEqual(
            [entry.splitlines()[0][:8] for entry in calls[3][2]],
            ["Round 1:", "Round 2:"],
        )

    async def test_one_round_does_not_reserve(self):
        calls = []

        async def execute(index, trigger, prior_results, token):
            calls.append((index, trigger, prior_results, token))
            return "completed", SimpleNamespace(
                verified_count=1,
                total_candidates=1,
                novel_count=0,
                results=[],
                had_error=False,
            )

        async def unexpected(*_args):
            self.fail("one-round policy must not reserve or release")

        driver = ProofRoundDriver(
            policy=OneRoundPolicy(),
            source_type="paper",
            source_id="paper-1",
            base_trigger="retry",
            execute_round=execute,
            should_stop=lambda: False,
            reserve_source=unexpected,
            release_source=unexpected,
        )

        self.assertEqual(await driver.run(), "complete")
        self.assertEqual(calls, [(1, "retry", (), "")])

    async def test_automatic_policy_continues_past_completed_empty_checkpoints(self):
        calls = []

        async def reserve(*_args):
            return "owner-token"

        async def release(*_args):
            return None

        async def execute(index, trigger, prior_results, token):
            calls.append(index)
            return "no_candidates_skipped", None

        driver = ProofRoundDriver(
            policy=AutomaticMultiRoundPolicy(max_rounds=4),
            source_type="brainstorm",
            source_id="topic-1",
            base_trigger="automatic",
            execute_round=execute,
            should_stop=lambda: False,
            reserve_source=reserve,
            release_source=release,
        )

        self.assertEqual(await driver.run(), "complete")
        self.assertEqual(calls, [1, 2, 3, 4])

    async def test_continuous_policy_completes_on_terminal_empty_round(self):
        calls = []

        async def reserve(*_args):
            return "owner-token"

        async def release(*_args):
            return None

        async def execute(index, _trigger, _prior_results, _token):
            calls.append(index)
            return "completed", SimpleNamespace(
                verified_count=0,
                total_candidates=0,
                novel_count=0,
                results=[],
                had_error=False,
            )

        driver = ProofRoundDriver(
            policy=ContinuousPruningPolicy(),
            source_type="paper",
            source_id="paper-1",
            base_trigger="manual",
            execute_round=execute,
            should_stop=lambda: False,
            reserve_source=reserve,
            release_source=release,
        )

        self.assertEqual(await driver.run(), "complete")
        self.assertEqual(calls, [1])

    async def test_fatal_stop_outcome_is_preserved_for_run_lifecycle(self):
        async def reserve(*_args):
            return "owner-token"

        async def release(*_args):
            return None

        async def execute(*_args):
            return "fatal_stop", None

        driver = ProofRoundDriver(
            policy=OneRoundPolicy(),
            source_type="paper",
            source_id="paper-1",
            base_trigger="manual",
            execute_round=execute,
            should_stop=lambda: False,
            reserve_source=reserve,
            release_source=release,
        )

        self.assertEqual(await driver.run(), "fatal_stop")

    async def test_continuous_empty_round_continues_with_memory_kept(self):
        calls = []

        async def reserve(*_args):
            return "manager-owned-token"

        async def release(*_args):
            return None

        async def execute(index, trigger, prior_results, token):
            calls.append((index, trigger, prior_results, token))
            if index == 1:
                return "completed", SimpleNamespace(
                    verified_count=1,
                    total_candidates=1,
                    novel_count=0,
                    results=[
                        SimpleNamespace(
                            success=True,
                            novelty_tier="not_novel",
                            theorem_statement="Hypergeometric bound",
                        )
                    ],
                    had_error=False,
                )
            if index == 2:
                return "continue_empty", None
            return "stopped", None

        driver = ProofRoundDriver(
            policy=ContinuousPruningPolicy(),
            source_type="paper",
            source_id="paper-1",
            base_trigger="manual",
            execute_round=execute,
            should_stop=lambda: False,
            reserve_source=reserve,
            release_source=release,
        )

        self.assertEqual(await driver.run(), "stopped")
        self.assertEqual([call[0] for call in calls], [1, 2, 3])
        self.assertEqual(calls[1][2], calls[2][2])
        self.assertIn("not_novel: Hypergeometric bound", calls[2][2][0])

    async def test_memory_keeps_newest_five_rounds_and_honours_seed(self):
        calls = []

        async def reserve(*_args):
            return "owner-token"

        async def release(*_args):
            return None

        async def execute(index, _trigger, prior_results, _token):
            calls.append((index, prior_results))
            if index == 8:
                return "stopped", None
            return "completed", SimpleNamespace(
                verified_count=0,
                total_candidates=1,
                novel_count=0,
                results=[
                    SimpleNamespace(success=False, theorem_statement=f"Target {index}")
                ],
                had_error=False,
            )

        driver = ProofRoundDriver(
            policy=ContinuousPruningPolicy(),
            source_type="brainstorm",
            source_id="topic-1",
            base_trigger="manual",
            execute_round=execute,
            should_stop=lambda: False,
            reserve_source=reserve,
            release_source=release,
            initial_round_memory=["Round 0: restored"],
        )

        self.assertEqual(await driver.run(), "stopped")
        self.assertEqual(calls[0][1], ("Round 0: restored",))
        self.assertEqual(len(calls[-1][1]), 5)
        self.assertEqual(
            [entry.splitlines()[0][:8] for entry in calls[-1][1]],
            ["Round 3:", "Round 4:", "Round 5:", "Round 6:", "Round 7:"],
        )

    async def test_round_memory_observer_sees_each_change(self):
        observed = []

        async def reserve(*_args):
            return "owner-token"

        async def release(*_args):
            return None

        async def execute(index, _trigger, _prior_results, _token):
            if index == 3:
                return "stopped", None
            return "completed", SimpleNamespace(
                verified_count=0,
                total_candidates=1,
                novel_count=0,
                results=[
                    SimpleNamespace(success=False, theorem_statement=f"Target {index}")
                ],
                had_error=False,
            )

        driver = ProofRoundDriver(
            policy=ContinuousPruningPolicy(),
            source_type="brainstorm",
            source_id="topic-1",
            base_trigger="manual",
            execute_round=execute,
            should_stop=lambda: False,
            reserve_source=reserve,
            release_source=release,
            initial_round_memory=["Round 0: restored"],
            round_memory_observer=observed.append,
        )

        self.assertEqual(await driver.run(), "stopped")
        self.assertEqual(len(observed), 2)
        self.assertEqual(observed[0][0], "Round 0: restored")
        self.assertTrue(observed[0][1].startswith("Round 1:"))
        self.assertEqual(len(observed[1]), 3)
        self.assertTrue(observed[1][2].startswith("Round 2:"))
        self.assertTrue(all(isinstance(entry, tuple) for entry in observed))

if __name__ == "__main__":
    unittest.main()
