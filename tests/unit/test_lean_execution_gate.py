import asyncio
import unittest

from backend.shared.lean_execution_gate import (
    LEAN_PRIORITY_MANUAL,
    LEAN_PRIORITY_WORKFLOW,
    LeanExecutionGate,
    current_lean_check_priority,
    lean_check_priority,
)


class LeanExecutionGateTests(unittest.IsolatedAsyncioTestCase):
    async def _hold(self, gate, order, name, release, **kwargs):
        async with gate.slot(**kwargs):
            order.append(name)
            await release.wait()

    async def test_waiting_workflow_checks_go_before_earlier_manual_checks(self) -> None:
        gate = LeanExecutionGate()
        order: list[str] = []
        first_release = asyncio.Event()
        rest_release = asyncio.Event()
        rest_release.set()
        holder = asyncio.create_task(self._hold(gate, order, "holder", first_release))
        await asyncio.sleep(0)
        manual = asyncio.create_task(
            self._hold(gate, order, "manual", rest_release, priority=LEAN_PRIORITY_MANUAL)
        )
        await asyncio.sleep(0)
        workflow = asyncio.create_task(
            self._hold(gate, order, "workflow", rest_release, priority=LEAN_PRIORITY_WORKFLOW)
        )
        await asyncio.sleep(0)
        first_release.set()
        await asyncio.gather(holder, manual, workflow)
        self.assertEqual(order, ["holder", "workflow", "manual"])

    async def test_second_check_runs_beside_the_first_only_when_memory_allows(self) -> None:
        memory = {"ok": False}
        gate = LeanExecutionGate(max_parallel=lambda: 3, memory_allows_another=lambda pending: memory["ok"], recheck_seconds=0.5)
        release = asyncio.Event()
        order: list[str] = []
        first = asyncio.create_task(self._hold(gate, order, "a", release))
        await asyncio.sleep(0)
        second = asyncio.create_task(self._hold(gate, order, "b", release))
        await asyncio.sleep(0.05)
        self.assertEqual(order, ["a"])  # no memory: the second waits
        memory["ok"] = True
        await asyncio.sleep(2.0)  # the periodic recheck admits it without any release
        self.assertEqual(order, ["a", "b"])
        self.assertEqual(gate.active_count, 2)
        release.set()
        await asyncio.gather(first, second)
        self.assertFalse(gate.busy())

    async def test_capacity_caps_parallel_checks(self) -> None:
        gate = LeanExecutionGate(max_parallel=lambda: 2)
        release = asyncio.Event()
        order: list[str] = []
        tasks = [asyncio.create_task(self._hold(gate, order, str(i), release)) for i in range(3)]
        await asyncio.sleep(0.01)
        self.assertEqual(len(order), 2)
        release.set()
        await asyncio.gather(*tasks)
        self.assertEqual(len(order), 3)

    async def test_exclusive_holder_runs_alone(self) -> None:
        gate = LeanExecutionGate(max_parallel=lambda: 3)
        shared_release = asyncio.Event()
        order: list[str] = []
        shared = asyncio.create_task(self._hold(gate, order, "shared", shared_release))
        await asyncio.sleep(0)
        exclusive_release = asyncio.Event()
        exclusive = asyncio.create_task(
            self._hold(gate, order, "repair", exclusive_release, exclusive=True)
        )
        await asyncio.sleep(0)
        later_release = asyncio.Event()
        later_release.set()
        later = asyncio.create_task(self._hold(gate, order, "later", later_release))
        await asyncio.sleep(0.01)
        self.assertEqual(order, ["shared"])  # repair waits; later queues behind repair
        shared_release.set()
        await asyncio.sleep(0.01)
        self.assertEqual(order, ["shared", "repair"])
        exclusive_release.set()
        await asyncio.gather(shared, exclusive, later)
        self.assertEqual(order, ["shared", "repair", "later"])

    async def test_cancelled_waiter_leaves_the_queue_and_frees_nothing_it_never_held(self) -> None:
        gate = LeanExecutionGate()
        release = asyncio.Event()
        order: list[str] = []
        holder = asyncio.create_task(self._hold(gate, order, "holder", release))
        await asyncio.sleep(0)
        waiter = asyncio.create_task(self._hold(gate, order, "waiter", release))
        await asyncio.sleep(0)
        waiter.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiter
        self.assertFalse(gate.has_waiters())
        self.assertEqual(gate.active_count, 1)
        release.set()
        await holder
        self.assertFalse(gate.busy())

    async def test_can_admit_now_requires_memory_even_for_an_idle_gate(self) -> None:
        gate = LeanExecutionGate(memory_allows_another=lambda pending: False)
        self.assertFalse(gate.can_admit_now(require_memory=True))
        self.assertTrue(gate.can_admit_now(require_memory=False))

    async def test_priority_context_is_inherited_by_tasks_created_inside_it(self) -> None:
        async def read() -> int:
            return current_lean_check_priority()

        with lean_check_priority(LEAN_PRIORITY_MANUAL):
            task = asyncio.create_task(read())
        self.assertEqual(await task, LEAN_PRIORITY_MANUAL)
        self.assertEqual(current_lean_check_priority(), LEAN_PRIORITY_WORKFLOW)


    async def test_checks_still_loading_count_against_free_memory(self) -> None:
        seen: list[int] = []

        def memory(pending: int) -> bool:
            seen.append(pending)
            return pending < 1  # room for one more load beyond those already loading

        gate = LeanExecutionGate(max_parallel=lambda: 3, memory_allows_another=memory)
        release = asyncio.Event()
        order: list[str] = []
        tasks = [asyncio.create_task(self._hold(gate, order, str(i), release)) for i in range(3)]
        await asyncio.sleep(0.01)
        self.assertEqual(len(order), 1)  # the first loads; a second must wait for it
        self.assertIn(1, seen)
        release.set()
        await asyncio.gather(*tasks)

    async def test_resident_lean_process_counts_as_a_running_check(self) -> None:
        gate = LeanExecutionGate(max_parallel=lambda: 1)
        self.assertTrue(gate.try_acquire_resident())
        self.assertFalse(gate.can_admit_now(require_memory=False))
        self.assertFalse(gate.try_acquire_resident())  # no second resident beyond capacity
        gate.release_resident()
        gate.release_resident()  # an extra release never frees a slot it does not hold
        self.assertEqual(gate.active_count, 0)
        self.assertTrue(gate.can_admit_now(require_memory=False))

    async def test_resident_slot_is_not_taken_ahead_of_queued_work(self) -> None:
        gate = LeanExecutionGate(max_parallel=lambda: 3, memory_allows_another=lambda pending: False)
        release = asyncio.Event()
        order: list[str] = []
        first = asyncio.create_task(self._hold(gate, order, "first", release))
        await asyncio.sleep(0)
        queued = asyncio.create_task(self._hold(gate, order, "queued", release))
        await asyncio.sleep(0)
        self.assertFalse(gate.try_acquire_resident())
        release.set()
        await asyncio.gather(first, queued)

    async def test_a_new_waiter_that_can_run_is_admitted_at_once(self) -> None:
        memory = {"ok": False}
        gate = LeanExecutionGate(max_parallel=lambda: 3, memory_allows_another=lambda pending: memory["ok"])
        release = asyncio.Event()
        order: list[str] = []
        first = asyncio.create_task(self._hold(gate, order, "first", release))
        await asyncio.sleep(0)
        manual = asyncio.create_task(self._hold(gate, order, "manual", release, priority=LEAN_PRIORITY_MANUAL))
        await asyncio.sleep(0)
        memory["ok"] = True
        workflow = asyncio.create_task(self._hold(gate, order, "workflow", release, priority=LEAN_PRIORITY_WORKFLOW))
        await asyncio.sleep(0.01)
        # The new head could run, so it started without a release or recheck.
        self.assertEqual(order[:2], ["first", "workflow"])
        release.set()
        await asyncio.gather(first, manual, workflow)

    async def test_manual_workspace_repair_is_not_passed_by_later_workflow_checks(self) -> None:
        gate = LeanExecutionGate(max_parallel=lambda: 3)
        shared_release = asyncio.Event()
        order: list[str] = []
        shared = asyncio.create_task(self._hold(gate, order, "shared", shared_release))
        await asyncio.sleep(0)
        go = asyncio.Event()
        go.set()
        repair = asyncio.create_task(
            self._hold(gate, order, "repair", go, exclusive=True, priority=LEAN_PRIORITY_MANUAL)
        )
        await asyncio.sleep(0)
        workflow = asyncio.create_task(self._hold(gate, order, "workflow", go, priority=LEAN_PRIORITY_WORKFLOW))
        await asyncio.sleep(0.01)
        self.assertEqual(order, ["shared"])
        shared_release.set()
        await asyncio.gather(shared, repair, workflow)
        self.assertEqual(order, ["shared", "repair", "workflow"])

    async def test_repair_waits_for_the_resident_process_and_asks_to_stop_it(self) -> None:
        gate = LeanExecutionGate()
        calls: list[str] = []
        gate.set_resident_release_hook(lambda: calls.append("stop"))
        self.assertTrue(gate.try_acquire_resident())
        order: list[str] = []
        go = asyncio.Event()
        go.set()
        repair = asyncio.create_task(self._hold(gate, order, "repair", go, exclusive=True))
        await asyncio.sleep(0.01)
        self.assertEqual(order, [])
        self.assertIn("stop", calls)
        gate.release_resident()
        await repair
        self.assertEqual(order, ["repair"])

    async def test_resident_process_loading_mathlib_counts_as_a_pending_load(self) -> None:
        seen: list[int] = []
        gate = LeanExecutionGate(max_parallel=lambda: 3, memory_allows_another=lambda pending: seen.append(pending) or True)
        self.assertTrue(gate.try_acquire_resident())
        self.assertTrue(gate.can_admit_now(require_memory=True))
        self.assertEqual(seen[-1], 0)  # started, but no Mathlib load yet
        gate.note_resident_load()
        self.assertTrue(gate.can_admit_now(require_memory=True))
        self.assertEqual(seen[-1], 1)  # counted once while it loads Mathlib

if __name__ == "__main__":
    unittest.main()
