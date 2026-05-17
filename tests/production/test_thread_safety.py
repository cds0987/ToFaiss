"""
test_thread_safety.py — concurrent read/write correctness.

Verifies the write-preference RW lock in _RWLock and the atomic swap in
IndexManager protect against data corruption when operations run in parallel.

Tests here are inherently probabilistic — they are designed to create real
contention. They use enough threads and iterations to surface races reliably
on a multi-core machine.
"""
import threading

import numpy as np
import pytest

from libs.Iflat import IndexFlat
from libs.ivflat import IndexIVFFlat
from libs.IndexManager import IndexManager
from libs.store import FaissStore

DIM = 16
N_READER_THREADS = 20
N_SEARCH_OPS = 100


@pytest.fixture()
def flat_loaded(add_ids, add_vecs):
    idx = IndexFlat(dimension=DIM, metric="l2", vectornormalize=False)
    idx.add(add_ids, add_vecs.copy())
    return idx


# ── concurrent reads ──────────────────────────────────────────────────────────

class TestConcurrentReads:

    def test_all_threads_return_identical_results(self, flat_loaded, query_vecs):
        """N_READER_THREADS simultaneous searches must all return the same result."""
        results = [None] * N_READER_THREADS
        errors = []

        def worker(i):
            try:
                I, D = flat_loaded.search(query_vecs.copy(), top_k=3)
                results[i] = (I, D)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,))
                   for i in range(N_READER_THREADS)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Exceptions in search threads: {errors}"
        I_ref, D_ref = results[0]
        for I, D in results[1:]:
            np.testing.assert_array_equal(I, I_ref)
            np.testing.assert_allclose(D, D_ref)

    def test_high_volume_concurrent_searches_no_crash(self, flat_loaded, query_vecs):
        """High-volume concurrent searches must not crash or deadlock."""
        errors = []

        def worker():
            for _ in range(N_SEARCH_OPS):
                try:
                    flat_loaded.search(query_vecs.copy(), top_k=3)
                except Exception as exc:
                    errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Exceptions during high-volume search: {errors}"


# ── concurrent read + write ───────────────────────────────────────────────────

class TestConcurrentReadWrite:

    def test_search_during_add_no_corruption(self, train_vecs, add_vecs, add_ids, query_vecs):
        """Searches running while add() is in progress must not corrupt results."""
        idx = IndexIVFFlat(dimension=DIM, metric="l2", vectornormalize=False)
        idx.train(train_vecs.copy())
        seed_n = 20
        idx.add(add_ids[:seed_n], add_vecs[:seed_n].copy())

        search_errors = []
        add_errors = []

        def search_worker():
            for _ in range(N_SEARCH_OPS):
                try:
                    n = idx.ntotal()
                    if n > 0:
                        I, D = idx.search(query_vecs.copy(), top_k=min(3, n))
                        assert I.ndim == 2
                        assert D.ndim == 2
                except Exception as exc:
                    search_errors.append(exc)

        def add_worker():
            step = 5
            for start in range(seed_n, len(add_vecs), step):
                end = min(start + step, len(add_vecs))
                try:
                    idx.add(add_ids[start:end], add_vecs[start:end].copy())
                except Exception as exc:
                    add_errors.append(exc)

        searchers = [threading.Thread(target=search_worker) for _ in range(5)]
        adder = threading.Thread(target=add_worker)

        for t in searchers:
            t.start()
        adder.start()
        for t in searchers:
            t.join()
        adder.join()

        assert not search_errors, f"Search errors: {search_errors}"
        assert not add_errors, f"Add errors: {add_errors}"

    def test_ntotal_correct_after_concurrent_adds(self, train_vecs):
        """Multiple threads adding disjoint batches → ntotal == total vectors added."""
        idx = IndexIVFFlat(dimension=DIM, metric="l2", vectornormalize=False)
        idx.train(train_vecs.copy())

        rng = np.random.default_rng(42)
        n_threads = 5
        batch_size = 10
        batches = [rng.random((batch_size, DIM)).astype("float32")
                   for _ in range(n_threads)]
        id_batches = [
            np.arange(i * batch_size, (i + 1) * batch_size, dtype="int64")
            for i in range(n_threads)
        ]
        errors = []

        def add_worker(vecs, ids):
            try:
                idx.add(ids, vecs)
            except Exception as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=add_worker, args=(batches[i], id_batches[i]))
            for i in range(n_threads)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        assert idx.ntotal() == n_threads * batch_size

    def test_writer_not_starved_under_constant_reads(self, flat_loaded, add_ids, add_vecs, query_vecs):
        """The write-preference lock must let add() complete even with constant readers."""
        write_completed = threading.Event()
        errors = []

        def search_worker():
            while not write_completed.is_set():
                try:
                    flat_loaded.search(query_vecs.copy(), top_k=3)
                except Exception as exc:
                    errors.append(exc)
                    break

        def add_worker():
            try:
                extra_ids = add_ids + 1000
                flat_loaded.add(extra_ids, add_vecs.copy())
            except Exception as exc:
                errors.append(exc)
            finally:
                write_completed.set()

        readers = [threading.Thread(target=search_worker) for _ in range(8)]
        writer = threading.Thread(target=add_worker)

        for t in readers:
            t.start()
        writer.start()

        completed = write_completed.wait(timeout=10)
        writer.join(timeout=5)
        write_completed.set()
        for t in readers:
            t.join(timeout=5)

        assert completed, "add() was starved — write_completed never set within 10 s"
        assert not errors, f"Errors: {errors}"


# ── IndexManager hot-swap under load ─────────────────────────────────────────

class TestIndexManagerConcurrentSwap:

    def test_swap_while_searching_does_not_crash(self, add_vecs, add_ids, query_vecs):
        """Atomic hot-swap while in-flight searches are active must not crash."""
        idx_a = IndexFlat(dimension=DIM, metric="l2", vectornormalize=False)
        idx_a.add(add_ids, add_vecs.copy())
        idx_b = IndexFlat(dimension=DIM, metric="l2", vectornormalize=False)
        idx_b.add(add_ids, add_vecs.copy())

        mgr = IndexManager(idx_a)
        errors = []
        stop = threading.Event()

        def search_worker():
            while not stop.is_set():
                try:
                    I, D = mgr.search(query_vecs.copy(), top_k=3)
                    assert I.shape[1] == 3
                except Exception as exc:
                    errors.append(exc)

        def swap_worker():
            for i in range(20):
                mgr.swap(idx_b if i % 2 == 0 else idx_a)

        searchers = [threading.Thread(target=search_worker) for _ in range(5)]
        swapper = threading.Thread(target=swap_worker)

        for t in searchers:
            t.start()
        swapper.start()
        swapper.join()
        stop.set()
        for t in searchers:
            t.join()

        assert not errors, f"Errors during concurrent swap: {errors}"


class TestFaissStoreConcurrentMutation:

    def test_store_assigns_unique_ids_under_concurrent_adds(self):
        store = FaissStore.create(dimension=DIM, mode="exact", vectornormalize=False, metric="l2")
        rng = np.random.default_rng(123)
        batches = [rng.random((10, DIM)).astype("float32") for _ in range(5)]
        assigned = []
        errors = []
        assigned_lock = threading.Lock()

        def add_worker(batch):
            try:
                ids = store.add(batch)
                with assigned_lock:
                    assigned.append(ids)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=add_worker, args=(batch,)) for batch in batches]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Errors during concurrent store.add(): {errors}"
        all_ids = np.concatenate(assigned)
        assert len(all_ids) == len(set(all_ids.tolist()))
        assert store.size == 50
