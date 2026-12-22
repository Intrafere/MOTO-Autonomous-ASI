"""LSP timeouts fail only that check, and LSP comes back after a failure wait."""
import asyncio
import tempfile
import unittest
from unittest import mock

from backend.shared import lean4_client
from backend.shared.lean4_client import Lean4Client, Lean4LspClient, Lean4Result
from backend.shared.lean_execution_gate import LEAN_PRIORITY_MANUAL, lean_check_priority

PROOF = "theorem t : 1 = 1 := rfl"
OVERFLOW_CHECK = Lean4LspClient._should_overflow_to_subprocess


class LeanLspRecoveryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        Lean4Client._lean_execution_gate = None
        self.addCleanup(setattr, Lean4Client, "_lean_execution_gate", None)
        self._tmp = tempfile.TemporaryDirectory()
        self.client = Lean4LspClient(lean_path="", workspace_dir=self._tmp.name, idle_timeout=0)
        self.client.ensure_workspace = mock.AsyncMock(return_value=True)  # type: ignore[method-assign]
        self.fallback = mock.AsyncMock(return_value=Lean4Result(success=False, error_output="subprocess"))
        self.client._subprocess_fallback.check_proof = self.fallback  # type: ignore[method-assign]
        async def fake_shutdown(*, mark_unhealthy: bool) -> None:
            if mark_unhealthy:
                self.client._lsp_healthy = False
            self.client._server_process = None
            self.client._reader_task = None
            if self.client._server_slot_held:
                self.client._server_slot_held = False
                Lean4Client.lean_execution_gate().release_resident()

        self.client._shutdown_server = mock.AsyncMock(side_effect=fake_shutdown)  # type: ignore[method-assign]
        self.client._subprocess_fallback._workspace_ready = True
        patcher = mock.patch.multiple(
            lean4_client.system_config, lean4_enabled=True, lean4_lsp_enabled=True
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self._tmp.cleanup)
        # Keep overflow out of these tests unless one asks for it.
        overflow = mock.patch.object(
            Lean4LspClient, "_should_overflow_to_subprocess", return_value=False
        )
        overflow.start()
        self.addCleanup(overflow.stop)

    async def _live_server(self) -> asyncio.Task:
        reader = asyncio.create_task(asyncio.sleep(3600))
        self.addCleanup(reader.cancel)
        self.client._server_process = mock.Mock(returncode=None)
        self.client._reader_task = reader
        return reader

    def _hold_server_slot(self) -> None:
        self.assertTrue(Lean4Client.lean_execution_gate().try_acquire_resident())
        self.client._server_slot_held = True

    async def test_timeout_fails_only_that_check_and_keeps_lsp_enabled(self) -> None:
        await self._live_server()
        self.client._check_via_lsp = mock.AsyncMock(side_effect=asyncio.TimeoutError())  # type: ignore[method-assign]
        result = await self.client.check_proof(PROOF, timeout=7)
        self.assertFalse(result.success)
        self.assertIn("timed out after 7 seconds", result.error_output)
        self.fallback.assert_not_awaited()  # the same proof is not run again
        self.assertTrue(self.client._lsp_healthy)
        self.client._shutdown_server.assert_awaited_with(mark_unhealthy=False)

    async def test_server_error_falls_back_then_lsp_is_retried_after_the_wait(self) -> None:
        self.client._check_via_lsp = mock.AsyncMock(side_effect=BrokenPipeError("pipe closed"))  # type: ignore[method-assign]
        with self.assertLogs(lean4_client.logger, "WARNING") as logs:
            result = await self.client.check_proof(PROOF)
        self.assertEqual(result.error_output, "subprocess")
        self.assertIn("BrokenPipeError", "\n".join(logs.output))
        self.assertFalse(self.client._lsp_healthy)
        self.assertEqual(self.client._lsp_failure_backoff, 60.0)

        # Inside the wait, checks use subprocess without touching LSP.
        self.client._check_via_lsp.reset_mock()
        await self.client.check_proof(PROOF)
        self.client._check_via_lsp.assert_not_awaited()

        # Once the wait passes, LSP is used again and a success resets the wait.
        self.client._lsp_retry_at = 1.0
        self.client._check_via_lsp = mock.AsyncMock(return_value=Lean4Result(success=False, error_output="lean error"))  # type: ignore[method-assign]
        result = await self.client.check_proof(PROOF)
        self.assertEqual(result.error_output, "lean error")
        self.assertTrue(self.client._lsp_healthy)
        self.assertEqual(self.client._lsp_failure_backoff, 0.0)

    async def test_failure_wait_doubles_up_to_its_limit(self) -> None:
        for _ in range(8):
            await self.client._mark_unhealthy("boom")
        self.assertEqual(self.client._lsp_failure_backoff, 1800.0)

    async def test_waiters_after_a_failed_startup_do_not_extend_the_wait(self) -> None:
        await self.client._mark_unhealthy("startup failed")
        self.client._lsp_healthy = True  # a waiter already past the health check
        self.client._ensure_server_started = mock.AsyncMock(return_value=False)  # type: ignore[method-assign]
        result = await self.client.check_proof(PROOF)
        self.assertEqual(result.error_output, "subprocess")
        self.assertEqual(self.client._lsp_failure_backoff, 60.0)

    async def test_busy_server_overflows_to_subprocess_when_memory_allows(self) -> None:
        real_overflow = OVERFLOW_CHECK.__get__(self.client)
        self.client._should_overflow_to_subprocess = real_overflow  # type: ignore[method-assign]
        with mock.patch.object(lean4_client, "_memory_allows_another_lean_check", return_value=True):
            release = asyncio.Event()

            async def slow_lsp(*args, **kwargs):
                await release.wait()
                return Lean4Result(success=False, error_output="lsp")

            self.client._check_via_lsp = slow_lsp  # type: ignore[method-assign]
            first = asyncio.create_task(self.client.check_proof(PROOF))
            await asyncio.sleep(0.01)
            second = await self.client.check_proof(PROOF)
            self.assertEqual(second.error_output, "subprocess")
            release.set()
            self.assertEqual((await first).error_output, "lsp")


    async def test_timeout_after_the_server_died_reruns_on_subprocess(self) -> None:
        self.client._check_via_lsp = mock.AsyncMock(side_effect=asyncio.TimeoutError())  # type: ignore[method-assign]
        result = await self.client.check_proof(PROOF, timeout=7)  # no live server or reader
        self.assertEqual(result.error_output, "subprocess")
        self.assertFalse(self.client._lsp_healthy)

    async def test_lsp_is_not_used_while_a_workspace_repair_is_due(self) -> None:
        gate = Lean4Client.lean_execution_gate()
        self.client._check_via_lsp = mock.AsyncMock()  # type: ignore[method-assign]
        async with gate.slot(exclusive=True):
            result = await self.client.check_proof(PROOF)
        self.assertEqual(result.error_output, "subprocess")
        self.client._check_via_lsp.assert_not_awaited()

    async def test_manual_check_does_not_overflow_ahead_of_a_waiting_workflow_check(self) -> None:
        self.client._should_overflow_to_subprocess = OVERFLOW_CHECK.__get__(self.client)  # type: ignore[method-assign]
        with mock.patch.object(lean4_client, "_memory_allows_another_lean_check", return_value=True):
            await self.client._operation_gate.acquire()
            waiting = asyncio.create_task(self.client._operation_gate.acquire())
            await asyncio.sleep(0)
            with lean_check_priority(LEAN_PRIORITY_MANUAL):
                self.assertFalse(self.client._should_overflow_to_subprocess())
            self.assertTrue(self.client._should_overflow_to_subprocess())
            self.client._operation_gate.release()
            await waiting
            self.client._operation_gate.release()


    async def test_lsp_is_not_used_after_a_failed_workspace_repair(self) -> None:
        self.client._subprocess_fallback._workspace_ready = False
        self.client._check_via_lsp = mock.AsyncMock()  # type: ignore[method-assign]
        result = await self.client.check_proof(PROOF)
        self.assertEqual(result.error_output, "subprocess")
        self.client._check_via_lsp.assert_not_awaited()

    async def _audit_like(self, gate) -> None:
        async with gate.slot():
            pass

    async def test_idle_server_is_stopped_when_queued_work_needs_its_memory(self) -> None:
        gate = Lean4Client.lean_execution_gate()
        await self._live_server()
        self._hold_server_slot()
        with mock.patch.object(lean4_client, "_memory_allows_another_lean_check", return_value=False):
            waiting = asyncio.create_task(self._audit_like(gate))
            await asyncio.sleep(0.05)
            self.assertTrue(waiting.done())  # the idle server was stopped and the work ran
            self.client._shutdown_server.assert_awaited()
        await waiting

    async def test_a_busy_server_takes_no_new_work_while_queued_work_waits_for_memory(self) -> None:
        gate = Lean4Client.lean_execution_gate()
        await self._live_server()
        self._hold_server_slot()
        await self.client._operation_gate.acquire()  # the server is busy with a check
        with mock.patch.object(lean4_client, "_memory_allows_another_lean_check", return_value=False):
            waiting = asyncio.create_task(self._audit_like(gate))
            await asyncio.sleep(0.01)
            self.assertFalse(waiting.done())
            self.assertFalse(self.client._lsp_usable())
            self.client._shutdown_server.assert_not_awaited()
            self.client._release_server()  # the check ends; the idle server is stopped
            await asyncio.sleep(0.05)
            self.assertTrue(waiting.done())
        await waiting


    async def test_server_does_not_start_while_a_repair_holds_the_workspace(self) -> None:
        gate = Lean4Client.lean_execution_gate()
        self.client._check_via_lsp = Lean4LspClient._check_via_lsp.__get__(self.client)  # type: ignore[method-assign]
        async with gate.slot(exclusive=True):
            self.assertFalse(await self.client._ensure_server_started())
        self.assertFalse(self.client._server_slot_held)
        self.assertTrue(self.client._lsp_healthy)  # no room is not a server failure

    async def test_closed_client_never_starts_a_server(self) -> None:
        self.client._closed = True
        self.assertFalse(self.client._lsp_usable())
        self.assertFalse(await self.client._ensure_server_started())



class LeanWorkspaceRepairOnceTests(unittest.IsolatedAsyncioTestCase):
    async def test_checks_that_failed_together_repair_the_workspace_once(self) -> None:
        Lean4Client._lean_execution_gate = None
        self.addCleanup(setattr, Lean4Client, "_lean_execution_gate", None)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(lean4_client.system_config, "lean4_enabled", True), \
                mock.patch.object(lean4_client.system_config, "lean4_max_parallel_checks", 3), \
                mock.patch.object(lean4_client, "_memory_allows_another_lean_check", return_value=True):
            client = Lean4Client(lean_path="", workspace_dir=tmp)
            client.ensure_workspace = mock.AsyncMock(return_value=True)  # type: ignore[method-assign]
            both_ran = asyncio.Event()
            runs = {"n": 0}

            async def fake_run(*, temp_filename, prepared_code, timeout):
                runs["n"] += 1
                if runs["n"] <= 2:
                    if runs["n"] == 2:
                        both_ran.set()
                    await both_ran.wait()  # both first runs overlap on the broken workspace
                    return 1, "BROKEN", ""
                return 1, "error: proof failed", ""

            client._run_lean_file_once = fake_run  # type: ignore[method-assign]
            client._is_workspace_infrastructure_error = lambda output: "BROKEN" in (output or "")  # type: ignore[method-assign]
            client._repair_workspace_after_infrastructure_error = mock.AsyncMock(return_value=True)  # type: ignore[method-assign]
            first, second = await asyncio.gather(client.check_proof(PROOF), client.check_proof(PROOF))

        client._repair_workspace_after_infrastructure_error.assert_awaited_once()
        self.assertEqual(runs["n"], 4)  # each check ran again after the single repair
        self.assertFalse(first.success)
        self.assertFalse(second.success)

    async def test_checks_behind_a_failed_repair_do_not_run_lean_again(self) -> None:
        Lean4Client._lean_execution_gate = None
        self.addCleanup(setattr, Lean4Client, "_lean_execution_gate", None)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(lean4_client.system_config, "lean4_enabled", True), \
                mock.patch.object(lean4_client.system_config, "lean4_max_parallel_checks", 3), \
                mock.patch.object(lean4_client, "_memory_allows_another_lean_check", return_value=True):
            client = Lean4Client(lean_path="", workspace_dir=tmp)
            client.ensure_workspace = mock.AsyncMock(return_value=True)  # type: ignore[method-assign]
            both_ran = asyncio.Event()
            runs = {"n": 0}

            async def fake_run(*, temp_filename, prepared_code, timeout):
                runs["n"] += 1
                if runs["n"] == 2:
                    both_ran.set()
                await both_ran.wait()
                return 1, "BROKEN", ""

            client._run_lean_file_once = fake_run  # type: ignore[method-assign]
            client._is_workspace_infrastructure_error = lambda output: "BROKEN" in (output or "")  # type: ignore[method-assign]
            client._repair_workspace_after_infrastructure_error = mock.AsyncMock(return_value=False)  # type: ignore[method-assign]
            results = await asyncio.gather(client.check_proof(PROOF), client.check_proof(PROOF))

        client._repair_workspace_after_infrastructure_error.assert_awaited_once()
        self.assertEqual(runs["n"], 2)  # no Lean run on the workspace the failed repair left
        self.assertTrue(all(not result.success for result in results))



class _FakeServerProcess:
    """A stand-in for `lake serve` whose exit can be delayed."""

    def __init__(self, exit_delay: float = 0.0) -> None:
        self.returncode = None
        self.stdin = None
        self.stdout = asyncio.StreamReader()
        self.stderr = asyncio.StreamReader()
        self._exit_delay = exit_delay
        self.killed = False

    def terminate(self) -> None:
        pass

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        if self.returncode is None:
            await asyncio.sleep(self._exit_delay)
            self.returncode = 0
        return self.returncode


class LeanLspServerSlotTests(unittest.IsolatedAsyncioTestCase):
    """The real server start and shutdown give the gate slot back exactly once."""

    def setUp(self) -> None:
        Lean4Client._lean_execution_gate = None
        self.addCleanup(setattr, Lean4Client, "_lean_execution_gate", None)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.client = Lean4LspClient(lean_path="", workspace_dir=self._tmp.name, idle_timeout=0)
        self.gate = Lean4Client.lean_execution_gate()

    async def _start_with(self, process: _FakeServerProcess, *, initialize=None) -> bool:
        async def fake_request(method, params, timeout):
            if initialize is not None:
                return await initialize()
            return {}

        self.client._send_request = fake_request  # type: ignore[method-assign]
        self.client._send_notification = mock.AsyncMock()  # type: ignore[method-assign]
        with mock.patch.object(asyncio, "create_subprocess_exec", mock.AsyncMock(return_value=process)):
            return await self.client._ensure_server_started()

    async def test_started_server_holds_one_slot_and_shutdown_gives_it_back(self) -> None:
        self.assertTrue(await self._start_with(_FakeServerProcess()))
        self.assertEqual(self.gate.active_count, 1)
        await self.client._shutdown_server(mark_unhealthy=False)
        self.assertEqual(self.gate.active_count, 0)
        await self.client._shutdown_server(mark_unhealthy=False)  # a second shutdown frees nothing more
        self.assertEqual(self.gate.active_count, 0)

    async def test_failed_startup_gives_the_slot_back(self) -> None:
        async def broken():
            raise BrokenPipeError("no reply")

        self.assertFalse(await self._start_with(_FakeServerProcess(), initialize=broken))
        self.assertEqual(self.gate.active_count, 0)
        self.assertFalse(self.client._lsp_healthy)

    async def test_startup_cancelled_midway_gives_the_slot_back(self) -> None:
        async def hang():
            await asyncio.sleep(3600)

        process = _FakeServerProcess()
        task = asyncio.create_task(self._start_with(process, initialize=hang))
        await asyncio.sleep(0.01)
        self.assertEqual(self.gate.active_count, 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.01)
        self.assertEqual(self.gate.active_count, 0)
        self.assertIsNotNone(process.returncode)

    async def test_shutdown_cancelled_midway_still_frees_the_slot_and_the_process(self) -> None:
        process = _FakeServerProcess(exit_delay=3600)
        self.assertTrue(await self._start_with(process))
        task = asyncio.create_task(self.client._shutdown_server(mark_unhealthy=False))
        await asyncio.sleep(0.01)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.gate.active_count, 0)
        self.assertTrue(process.killed)

    async def test_server_started_while_the_client_closed_is_stopped(self) -> None:
        async def close_during_initialize():
            self.client._closed = True
            return {}

        self.assertFalse(await self._start_with(_FakeServerProcess(), initialize=close_during_initialize))
        self.assertEqual(self.gate.active_count, 0)
        self.assertIsNone(self.client._server_process)


if __name__ == "__main__":
    unittest.main()
