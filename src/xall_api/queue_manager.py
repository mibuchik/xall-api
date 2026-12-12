"""Single-GPU fair priority queue with strict concurrency cap and 429 backpressure."""

from __future__ import annotations

import asyncio
import heapq
import itertools
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field


class QueueOverloadedError(Exception):
    def __init__(self, message: str, retry_after: int = 5) -> None:
        super().__init__(message)
        self.message = message
        self.retry_after = max(1, int(retry_after))


@dataclass(order=True)
class _Waiter:
    priority: int
    seq: int
    future: asyncio.Future[None] = field(compare=False)
    granted: bool = field(default=False, compare=False)


class SlotLease:
    """Explicit single-GPU slot lease safe for both standard responses and SSE streams."""

    def __init__(self, queue: SingleGPUQueue) -> None:
        self._queue: SingleGPUQueue | None = queue

    def release(self) -> None:
        if self._queue is not None:
            q = self._queue
            self._queue = None
            q._release_slot()


class SingleGPUQueue:
    """Bounds active GPU inference slots while queueing bursts fairly by priority."""

    def __init__(
        self,
        *,
        max_concurrent: int = 1,
        max_queue: int = 16,
        queue_timeout_s: float = 180.0,
    ) -> None:
        self.max_concurrent = max(1, max_concurrent)
        self.max_queue = max(1, max_queue)
        self.queue_timeout_s = max(0.1, queue_timeout_s)
        self._active = 0
        self._waiters: list[_Waiter] = []
        self._seq = itertools.count()
        self.total_served = 0
        self.total_rejected = 0

    def snapshot(self) -> dict[str, int]:
        self._prune_dead_waiters()
        return {
            "active": self._active,
            "max_concurrent": self.max_concurrent,
            "queued": len(self._waiters),
            "max_queue": self.max_queue,
            "total_served": self.total_served,
            "total_rejected": self.total_rejected,
        }

    def _prune_dead_waiters(self) -> None:
        """Drop cancelled/resolved heap entries so dead waiters cannot bloat memory or counts."""
        if not self._waiters:
            return
        while self._waiters and self._waiters[0].future.done():
            heapq.heappop(self._waiters)
        if any(w.future.done() for w in self._waiters):
            self._waiters = [w for w in self._waiters if not w.future.done()]
            heapq.heapify(self._waiters)

    def _live_queued_count(self) -> int:
        self._prune_dead_waiters()
        return len(self._waiters)

    def _release_slot(self) -> None:
        self._prune_dead_waiters()
        while self._waiters:
            waiter = heapq.heappop(self._waiters)
            if not waiter.future.done():
                waiter.granted = True
                waiter.future.set_result(None)
                return
        self._active = max(0, self._active - 1)

    async def acquire_lease(self, priority: int = 10) -> SlotLease:
        """Acquire a GPU slot lease before sending HTTP 200 streaming headers."""
        if self._active < self.max_concurrent and self._live_queued_count() == 0:
            self._active += 1
        else:
            if self._live_queued_count() >= self.max_queue:
                self.total_rejected += 1
                raise QueueOverloadedError(
                    f"Single-GPU queue is full ({self.max_queue} waiting). Please retry shortly.",
                    retry_after=5,
                )
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[None] = loop.create_future()
            waiter = _Waiter(priority=priority, seq=next(self._seq), future=fut)
            heapq.heappush(self._waiters, waiter)
            try:
                await asyncio.wait_for(fut, timeout=self.queue_timeout_s)
            except TimeoutError as exc:
                if waiter.granted:
                    self._release_slot()
                else:
                    if not fut.done():
                        fut.cancel()
                    self._prune_dead_waiters()
                self.total_rejected += 1
                raise QueueOverloadedError(
                    f"Timed out after {self.queue_timeout_s:.1f}s waiting for GPU slot.",
                    retry_after=10,
                ) from exc
            except asyncio.CancelledError:
                if waiter.granted:
                    self._release_slot()
                else:
                    if not fut.done():
                        fut.cancel()
                    self._prune_dead_waiters()
                raise
        self.total_served += 1
        return SlotLease(self)

    @asynccontextmanager
    async def acquire(self, priority: int = 10) -> AsyncIterator[None]:
        """Acquire a GPU inference slot or wait fairly in priority order."""
        lease = await self.acquire_lease(priority=priority)
        try:
            yield
        finally:
            lease.release()
