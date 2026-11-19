"""Tests for SingleGPUQueue concurrency=1, priority ordering, overflow, and cancellation safety."""

from __future__ import annotations

import asyncio

import pytest

from xall_api.queue_manager import QueueOverloadedError, SingleGPUQueue


@pytest.mark.asyncio
async def test_single_gpu_concurrency_and_priority_order() -> None:
    q = SingleGPUQueue(max_concurrent=1, max_queue=4, queue_timeout_s=5.0)
    order: list[str] = []
    active_peak = 0
    current_active = 0
    gate = asyncio.Event()

    async def worker(label: str, priority: int, hold: bool = False) -> None:
        nonlocal active_peak, current_active
        async with q.acquire(priority=priority):
            current_active += 1
            active_peak = max(active_peak, current_active)
            order.append(label)
            if hold:
                await gate.wait()
            await asyncio.sleep(0.01)
            current_active -= 1

    t0 = asyncio.create_task(worker("first", priority=10, hold=True))
    await asyncio.sleep(0.02)
    t_low = asyncio.create_task(worker("bg", priority=50))
    t_high = asyncio.create_task(worker("interactive", priority=1))
    await asyncio.sleep(0.02)
    assert q.snapshot()["active"] == 1
    assert q.snapshot()["queued"] == 2

    gate.set()
    await asyncio.gather(t0, t_low, t_high)
    assert active_peak == 1
    assert order == ["first", "interactive", "bg"]
    assert q.snapshot()["active"] == 0
    assert q.snapshot()["queued"] == 0


@pytest.mark.asyncio
async def test_queue_overflow_and_cancellation_safety() -> None:
    q = SingleGPUQueue(max_concurrent=1, max_queue=1, queue_timeout_s=5.0)
    lease0 = await q.acquire_lease(priority=10)

    # Second task occupies the single queue slot
    waiter = asyncio.create_task(q.acquire_lease(priority=10))
    await asyncio.sleep(0.02)

    # Third request must fail fast with QueueOverloadedError
    with pytest.raises(QueueOverloadedError):
        await q.acquire_lease(priority=10)
    assert q.snapshot()["total_rejected"] == 1

    # Cancel queued waiter, release lease0, and confirm slot is cleanly reusable (zero leak)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    lease0.release()

    assert q.snapshot()["active"] == 0
    lease_next = await q.acquire_lease(priority=10)
    assert q.snapshot()["active"] == 1
    lease_next.release()
    assert q.snapshot()["active"] == 0
