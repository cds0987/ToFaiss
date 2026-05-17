"""
test_async_performance.py — async vs sync throughput and event-loop responsiveness.

These tests measure real timing and assert that concurrent async_search is
faster than sequential sync search under load, and that async_search keeps
the event loop free while sync search blocks it.
"""
import asyncio
import time

import numpy as np
import pytest

from libs.ivflat import IndexIVFFlat

BENCH_DIM = 128
BENCH_N_TRAIN = 10_000
BENCH_N_ADD = 50_000
BENCH_N_CONCURRENT = 30


@pytest.fixture(scope="module")
def bench_index():
    rng = np.random.default_rng(99)
    train_vecs = rng.random((BENCH_N_TRAIN, BENCH_DIM)).astype("float32")
    add_vecs = rng.random((BENCH_N_ADD, BENCH_DIM)).astype("float32")
    add_ids = np.arange(BENCH_N_ADD, dtype="int64")

    idx = IndexIVFFlat(dimension=BENCH_DIM, nprobe=64, metric="l2", vectornormalize=False)
    idx.train(train_vecs)
    idx.add(add_ids, add_vecs)
    return idx


@pytest.fixture(scope="module")
def bench_query():
    return np.random.default_rng(100).random((1, BENCH_DIM)).astype("float32")


# ── throughput ────────────────────────────────────────────────────────────────

class TestThroughput:

    def test_single_search_baseline(self, bench_index, bench_query):
        """Warm-up + one timed search — prints baseline latency."""
        bench_index.search(bench_query, top_k=10)
        t0 = time.perf_counter()
        bench_index.search(bench_query, top_k=10)
        ms = (time.perf_counter() - t0) * 1000
        print(f"\n  single sync search: {ms:.2f} ms")

    def test_sequential_sync_timing(self, bench_index, bench_query):
        bench_index.search(bench_query, top_k=10)
        t0 = time.perf_counter()
        for _ in range(BENCH_N_CONCURRENT):
            bench_index.search(bench_query, top_k=10)
        total_ms = (time.perf_counter() - t0) * 1000
        print(
            f"\n  sequential sync x{BENCH_N_CONCURRENT} → "
            f"total {total_ms:.1f} ms | avg {total_ms / BENCH_N_CONCURRENT:.2f} ms/req"
        )

    @pytest.mark.asyncio
    async def test_concurrent_async_timing(self, bench_index, bench_query):
        await bench_index.async_search(bench_query, top_k=10)
        t0 = time.perf_counter()
        await asyncio.gather(*[
            bench_index.async_search(bench_query, top_k=10)
            for _ in range(BENCH_N_CONCURRENT)
        ])
        total_ms = (time.perf_counter() - t0) * 1000
        print(
            f"\n  concurrent async  x{BENCH_N_CONCURRENT} → "
            f"total {total_ms:.1f} ms | avg {total_ms / BENCH_N_CONCURRENT:.2f} ms/req"
        )

    @pytest.mark.asyncio
    async def test_async_faster_than_sync_under_load(self, bench_index, bench_query):
        """Concurrent async must complete faster than sequential sync."""
        bench_index.search(bench_query, top_k=10)
        await bench_index.async_search(bench_query, top_k=10)

        t0 = time.perf_counter()
        for _ in range(BENCH_N_CONCURRENT):
            bench_index.search(bench_query, top_k=10)
        sync_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        await asyncio.gather(*[
            bench_index.async_search(bench_query, top_k=10)
            for _ in range(BENCH_N_CONCURRENT)
        ])
        async_ms = (time.perf_counter() - t0) * 1000

        print(
            f"\n  sync {sync_ms:.1f} ms vs async {async_ms:.1f} ms "
            f"→ {sync_ms / async_ms:.1f}x speedup"
        )
        assert async_ms < sync_ms, (
            f"async ({async_ms:.1f} ms) should be faster than sync ({sync_ms:.1f} ms)"
        )


# ── event-loop responsiveness ─────────────────────────────────────────────────

class TestEventLoopResponsiveness:

    @pytest.mark.asyncio
    async def test_sync_search_blocks_event_loop(self, bench_index, bench_query):
        """Direct sync search inside a coroutine freezes the event loop."""
        ticks = 0

        async def heartbeat():
            nonlocal ticks
            while True:
                ticks += 1
                await asyncio.sleep(0)

        task = asyncio.create_task(heartbeat())
        await asyncio.sleep(0)
        before = ticks

        for _ in range(BENCH_N_CONCURRENT):
            bench_index.search(bench_query, top_k=10)

        after = ticks
        task.cancel()

        print(f"\n  heartbeat ticks during sync x{BENCH_N_CONCURRENT}: {after - before}")
        assert after - before == 0, "Sync search should block the event loop completely"

    @pytest.mark.asyncio
    async def test_async_search_frees_event_loop(self, bench_index, bench_query):
        """async_search offloads to thread pool — event loop stays responsive."""
        ticks = 0

        async def heartbeat():
            nonlocal ticks
            while True:
                ticks += 1
                await asyncio.sleep(0)

        task = asyncio.create_task(heartbeat())
        await asyncio.sleep(0)
        before = ticks

        await asyncio.gather(*[
            bench_index.async_search(bench_query, top_k=10)
            for _ in range(BENCH_N_CONCURRENT)
        ])

        after = ticks
        task.cancel()

        print(f"\n  heartbeat ticks during async x{BENCH_N_CONCURRENT}: {after - before}")
        assert after - before > 0, "async_search should leave the event loop free"
