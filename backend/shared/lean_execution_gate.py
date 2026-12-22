"""Priority-ordered, memory-aware admission for Lean checks.

Every Lean process loads Mathlib (several GB), so MOTO admits Lean checks
through one gate. The first check is always admitted. A further check runs
beside it only when the gate's capacity allows and the computer has the free
memory a second Mathlib load needs. A resident Lean process (the persistent
LSP server) holds a slot of its own for as long as it runs. Checks admitted in the
last ``load_seconds`` have not finished loading Mathlib, so the memory test
is told how many such loads are still coming. Waiting checks are admitted strictly by
priority, then arrival: workflow checks (Autonomous, Director, Compiler,
LeanOJ) before user-started manual proof checks. Exclusive holders (workspace
repair) run alone.
"""
from __future__ import annotations

import asyncio
import heapq
import itertools
import time
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import AsyncIterator, Callable, Iterator, Optional

LEAN_PRIORITY_WORKFLOW = 0
LEAN_PRIORITY_MANUAL = 1

_lean_check_priority: ContextVar[int] = ContextVar(
    "moto_lean_check_priority", default=LEAN_PRIORITY_WORKFLOW
)


def current_lean_check_priority() -> int:
    return _lean_check_priority.get()


@contextmanager
def lean_check_priority(level: int) -> Iterator[None]:
    """Run Lean checks started in this context (and tasks created in it) at ``level``."""
    token = _lean_check_priority.set(int(level))
    try:
        yield
    finally:
        _lean_check_priority.reset(token)


@dataclass(order=True)
class _Waiter:
    priority: int
    seq: int
    exclusive: bool = field(compare=False)
    future: asyncio.Future = field(compare=False)


class LeanExecutionGate:
    """Admits Lean checks by priority, capacity, and free memory."""

    def __init__(
        self,
        *,
        max_parallel: Callable[[], int] = lambda: 1,
        memory_allows_another: Callable[[int], bool] = lambda pending_loads: True,
        recheck_seconds: float = 15.0,
        load_seconds: float = 90.0,
    ) -> None:
        self._max_parallel = max_parallel
        self._memory_allows_another = memory_allows_another
        self._recheck_seconds = max(float(recheck_seconds), 0.5)
        self._load_seconds = max(float(load_seconds), 0.0)
        self._admitted_at: list[float] = []
        self._resident = 0
        self._resident_release_hook: Optional[Callable[[], None]] = None
        self._active = 0
        self._exclusive = False
        self._waiters: list[_Waiter] = []
        self._seq = itertools.count()
        self._recheck_handle: Optional[asyncio.TimerHandle] = None

    @property
    def active_count(self) -> int:
        return self._active + (1 if self._exclusive else 0)

    def busy(self) -> bool:
        return self._active > 0 or self._exclusive

    def has_waiters(self, *, max_priority: Optional[int] = None) -> bool:
        return any(
            not waiter.future.done()
            and (max_priority is None or waiter.priority <= max_priority)
            for waiter in self._waiters
        )

    def exclusive_held_or_waiting(self) -> bool:
        return self._exclusive or any(
            waiter.exclusive and not waiter.future.done() for waiter in self._waiters
        )

    def try_acquire_resident(self) -> bool:
        """Take a slot for a resident process if one is free now, never jumping the queue."""
        if self.has_waiters() or not self._admissible(False):
            return False
        self._grant(False)
        # The server loads Mathlib only when it opens its first file, which
        # note_resident_load records; starting it is not a load by itself.
        self._admitted_at.pop()
        self._resident += 1
        return True

    def release_resident(self) -> None:
        """Give back a resident process's slot once the process has exited."""
        if self._resident <= 0:
            return
        self._resident -= 1
        self._release(False)

    def note_resident_load(self) -> None:
        """The resident process has just started loading Mathlib."""
        if self._resident:
            self._admitted_at.append(time.monotonic())

    def set_resident_release_hook(self, hook: Optional[Callable[[], None]]) -> None:
        """Called when queued work is held back while a resident process runs,
        so its owner can stop that process once it is idle."""
        self._resident_release_hook = hook

    def resident_blocking(self) -> bool:
        """True when queued work cannot start while a resident process runs."""
        if not self._resident:
            return False
        head = self._live_head()
        return head is not None and not self._admissible(head.exclusive)

    def poke(self) -> None:
        """Look at the queue again (for example after the resident process went idle)."""
        self._dispatch()

    def _live_head(self) -> Optional[_Waiter]:
        while self._waiters and self._waiters[0].future.done():
            heapq.heappop(self._waiters)
        return self._waiters[0] if self._waiters else None

    def _capacity(self) -> int:
        try:
            return max(int(self._max_parallel()), 1)
        except Exception:
            return 1

    def _pending_loads(self) -> int:
        cutoff = time.monotonic() - self._load_seconds
        self._admitted_at = [stamp for stamp in self._admitted_at if stamp >= cutoff]
        return min(len(self._admitted_at), self._active)

    def _memory_ok(self) -> bool:
        try:
            return bool(self._memory_allows_another(self._pending_loads()))
        except Exception:
            return False

    def _admissible(self, exclusive: bool, *, require_memory: bool = False) -> bool:
        if self._exclusive:
            return False
        if exclusive:
            # Repair rewrites .lake, so nothing else may hold Mathlib open.
            return self._active == 0
        running = self._active
        if running == 0:
            return not require_memory or self._memory_ok()
        if running >= self._capacity():
            return False
        return self._memory_ok()

    def can_admit_now(self, *, require_memory: bool = True) -> bool:
        """True when a shared check would start at once (no queue, room, memory)."""
        return not self.has_waiters() and self._admissible(False, require_memory=require_memory)

    def _grant(self, exclusive: bool) -> None:
        if exclusive:
            self._exclusive = True
        else:
            self._active += 1
            self._admitted_at.append(time.monotonic())

    def _release(self, exclusive: bool) -> None:
        if exclusive:
            self._exclusive = False
        else:
            self._active = max(self._active - 1, 0)
        self._dispatch()

    def _dispatch(self) -> None:
        while self._waiters:
            head = self._waiters[0]
            if head.future.done():
                heapq.heappop(self._waiters)
                continue
            if not self._admissible(head.exclusive):
                break
            heapq.heappop(self._waiters)
            self._grant(head.exclusive)
            head.future.set_result(True)
        if self._resident_release_hook is not None and self.resident_blocking():
            try:
                self._resident_release_hook()
            except Exception:
                pass
        self._schedule_recheck()

    def _schedule_recheck(self) -> None:
        # Free memory can grow without any gate event (another program exits),
        # so a queue held back only by memory is looked at again periodically.
        if self._recheck_handle is not None or not self.has_waiters():
            return
        if not self.busy():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        def _recheck() -> None:
            self._recheck_handle = None
            self._dispatch()

        self._recheck_handle = loop.call_later(self._recheck_seconds, _recheck)

    async def _acquire(self, exclusive: bool, priority: int) -> None:
        if exclusive:
            # Workspace repair serves every check, so it is never passed by
            # later workflow checks.
            priority = min(int(priority), LEAN_PRIORITY_WORKFLOW)
        if not self.has_waiters() and self._admissible(exclusive):
            self._grant(exclusive)
            return
        future = asyncio.get_running_loop().create_future()
        heapq.heappush(self._waiters, _Waiter(int(priority), next(self._seq), exclusive, future))
        self._dispatch()
        try:
            await future
        except asyncio.CancelledError:
            if future.done() and not future.cancelled():
                self._release(exclusive)
            else:
                future.cancel()
                self._dispatch()
            raise

    async def acquire(self, *, exclusive: bool = False, priority: Optional[int] = None) -> None:
        level = current_lean_check_priority() if priority is None else int(priority)
        await self._acquire(exclusive, level)

    def release(self, *, exclusive: bool = False) -> None:
        self._release(exclusive)

    @asynccontextmanager
    async def slot(
        self, *, exclusive: bool = False, priority: Optional[int] = None
    ) -> AsyncIterator[None]:
        level = current_lean_check_priority() if priority is None else int(priority)
        await self._acquire(exclusive, level)
        try:
            yield
        finally:
            self._release(exclusive)
