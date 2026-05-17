"""
test_stress.py — large-scale add/search and repeated-operation correctness.

These tests use significantly more data than unit tests to surface issues
that only appear at scale: memory, ntotal drift, latency degradation.
"""
import time

import numpy as np
import pytest

from libs.Iflat import IndexFlat
from libs.ivflat import IndexIVFFlat

DIM = 64
LARGE_N = 50_000
LARGE_N_TRAIN = 10_000


@pytest.fixture(scope="module")
def large_train_vecs():
    return np.random.default_rng(0).random((LARGE_N_TRAIN, DIM)).astype("float32")


@pytest.fixture(scope="module")
def large_add_vecs():
    return np.random.default_rng(1).random((LARGE_N, DIM)).astype("float32")


@pytest.fixture(scope="module")
def large_add_ids(large_add_vecs):
    return np.arange(len(large_add_vecs), dtype="int64")


@pytest.fixture(scope="module")
def large_query_vecs():
    return np.random.default_rng(2).random((100, DIM)).astype("float32")


# ── large-scale add ───────────────────────────────────────────────────────────

class TestLargeScaleAdd:

    def test_ivfflat_ntotal_correct_after_bulk_add(
        self, large_train_vecs, large_add_vecs, large_add_ids
    ):
        idx = IndexIVFFlat(dimension=DIM, metric="l2", vectornormalize=False)
        idx.train(large_train_vecs)
        idx.add(large_add_ids, large_add_vecs)
        assert idx.ntotal() == LARGE_N

    def test_ivfflat_search_correct_shape_at_scale(
        self, large_train_vecs, large_add_vecs, large_add_ids, large_query_vecs
    ):
        idx = IndexIVFFlat(dimension=DIM, metric="l2", vectornormalize=False)
        idx.train(large_train_vecs)
        idx.add(large_add_ids, large_add_vecs)
        I, D = idx.search(large_query_vecs, top_k=10)
        assert I.shape == (len(large_query_vecs), 10)
        assert D.shape == (len(large_query_vecs), 10)

    def test_flat_exact_nn_at_scale(self, large_add_vecs, large_add_ids):
        """Exact search: top-1 for a stored vector must be itself."""
        idx = IndexFlat(dimension=DIM, metric="l2", vectornormalize=False)
        idx.add(large_add_ids, large_add_vecs)

        probe = 12_345
        q = large_add_vecs[probe:probe + 1].copy()
        I, D = idx.search(q, top_k=1)
        assert I[0, 0] == probe
        assert D[0, 0] == pytest.approx(0.0, abs=1e-4)

    def test_all_returned_ids_are_valid(
        self, large_train_vecs, large_add_vecs, large_add_ids, large_query_vecs
    ):
        """All IDs returned by search must be in the set of added IDs."""
        idx = IndexIVFFlat(dimension=DIM, metric="l2", vectornormalize=False)
        idx.train(large_train_vecs)
        idx.add(large_add_ids, large_add_vecs)
        I, _ = idx.search(large_query_vecs, top_k=10)
        valid_ids = set(large_add_ids.tolist())
        for row in I:
            for id_ in row:
                assert int(id_) in valid_ids


# ── chunked add ───────────────────────────────────────────────────────────────

class TestChunkedAdd:

    def test_chunked_add_same_ntotal_as_bulk(
        self, large_train_vecs, large_add_vecs, large_add_ids
    ):
        """Adding in 10 equal chunks must give the same ntotal as one bulk add."""
        idx_bulk = IndexIVFFlat(dimension=DIM, metric="l2", vectornormalize=False)
        idx_bulk.train(large_train_vecs.copy())
        idx_bulk.add(large_add_ids, large_add_vecs.copy())

        idx_chunked = IndexIVFFlat(dimension=DIM, metric="l2", vectornormalize=False)
        idx_chunked.train(large_train_vecs.copy())
        chunk = LARGE_N // 10
        for i in range(10):
            s, e = i * chunk, (i + 1) * chunk
            idx_chunked.add(large_add_ids[s:e], large_add_vecs[s:e].copy())

        assert idx_chunked.ntotal() == idx_bulk.ntotal()


# ── repeated add/delete cycles ────────────────────────────────────────────────

class TestRepeatedDeleteAdd:

    def test_ntotal_stable_across_cycles(self, large_add_vecs):
        """Repeated add → delete → add must not drift ntotal."""
        n = 1_000
        vecs = large_add_vecs[:n].copy()
        ids = np.arange(n, dtype="int64")
        idx = IndexFlat(dimension=DIM, metric="l2", vectornormalize=False)

        for cycle in range(5):
            idx.add(ids, vecs)
            assert idx.ntotal() == n, f"ntotal wrong after add in cycle {cycle}"
            idx.delete(ids)
            assert idx.ntotal() == 0, f"ntotal wrong after delete in cycle {cycle}"

    def test_search_correct_after_partial_delete(self, large_add_vecs, large_add_ids):
        """After deleting half the IDs, search must not return deleted IDs."""
        n = 1_000
        vecs = large_add_vecs[:n].copy()
        ids = large_add_ids[:n].copy()

        idx = IndexFlat(dimension=DIM, metric="l2", vectornormalize=False)
        idx.add(ids, vecs)

        delete_ids = ids[:n // 2]
        idx.delete(delete_ids)

        deleted_set = set(delete_ids.tolist())
        q = vecs[n // 2:n // 2 + 10].copy()
        I, _ = idx.search(q, top_k=min(10, idx.ntotal()))
        for row in I:
            for id_ in row:
                assert int(id_) not in deleted_set


# ── latency consistency ───────────────────────────────────────────────────────

class TestSearchLatencyConsistency:

    def test_p99_within_10x_of_p50(
        self, large_train_vecs, large_add_vecs, large_add_ids, large_query_vecs
    ):
        """p99 latency must be within 10× of p50 — no catastrophic degradation."""
        idx = IndexIVFFlat(dimension=DIM, nprobe=16, metric="l2", vectornormalize=False)
        idx.train(large_train_vecs)
        idx.add(large_add_ids, large_add_vecs)

        q = large_query_vecs[:1].copy()

        for _ in range(10):
            idx.search(q, top_k=10)

        times_ms = []
        for _ in range(200):
            t0 = time.perf_counter()
            idx.search(q, top_k=10)
            times_ms.append((time.perf_counter() - t0) * 1000)

        times_ms = np.array(times_ms)
        p50 = float(np.percentile(times_ms, 50))
        p99 = float(np.percentile(times_ms, 99))
        print(f"\n  search latency p50={p50:.2f} ms  p99={p99:.2f} ms")
        assert p99 < p50 * 10, (
            f"p99 ({p99:.2f} ms) is more than 10× p50 ({p50:.2f} ms) — "
            "possible latency spike or GIL contention"
        )

    def test_batch_vs_single_query_consistency(
        self, large_train_vecs, large_add_vecs, large_add_ids, large_query_vecs
    ):
        """Searching 100 queries as a batch vs one by one must give identical results."""
        idx = IndexIVFFlat(dimension=DIM, nprobe=8, metric="l2", vectornormalize=False)
        idx.train(large_train_vecs)
        idx.add(large_add_ids, large_add_vecs)

        q = large_query_vecs[:10].copy()

        I_batch, D_batch = idx.search(q, top_k=5)

        I_single = np.vstack([idx.search(q[i:i + 1], top_k=5)[0] for i in range(len(q))])
        D_single = np.vstack([idx.search(q[i:i + 1], top_k=5)[1] for i in range(len(q))])

        np.testing.assert_array_equal(I_batch, I_single)
        np.testing.assert_allclose(D_batch, D_single, rtol=1e-5)
