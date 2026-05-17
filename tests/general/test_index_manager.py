"""
test_index_manager.py — correctness tests for IndexManager.

Covers: empty state, search pass-through, ntotal delegation,
hot-swap, from_config factory, and async pass-through.
"""
import numpy as np
import pytest

from libs.IndexManager import IndexManager
from libs.Iflat import IndexFlat
from libs.hnsw import IndexHNSW
from libs.ivflat import IndexIVFFlat

DIM = 16
TOP_K = 3


@pytest.fixture()
def ready_flat(add_ids, add_vecs):
    idx = IndexFlat(dimension=DIM, metric="l2", vectornormalize=False)
    idx.add(add_ids, add_vecs.copy())
    return idx


@pytest.fixture()
def ready_flat_b(add_ids, add_vecs):
    """A second independent flat index with the same data for swap tests."""
    idx = IndexFlat(dimension=DIM, metric="l2", vectornormalize=False)
    idx.add(add_ids, add_vecs.copy())
    return idx


@pytest.fixture()
def ready_ivf(train_vecs, add_ids, add_vecs):
    idx = IndexIVFFlat(dimension=DIM, metric="l2", vectornormalize=False)
    idx.train(train_vecs.copy())
    idx.add(add_ids, add_vecs.copy())
    return idx


# ── empty manager ─────────────────────────────────────────────────────────────

class TestIndexManagerEmpty:

    def test_ntotal_is_zero(self):
        assert IndexManager().ntotal() == 0

    def test_search_raises_runtime_error(self, query_vecs):
        with pytest.raises(RuntimeError, match="no index"):
            IndexManager().search(query_vecs, top_k=TOP_K)

    def test_repr_contains_empty(self):
        assert "empty" in repr(IndexManager())


# ── basic operation pass-through ──────────────────────────────────────────────

class TestIndexManagerSearch:

    def test_search_returns_correct_shape(self, ready_flat, query_vecs):
        mgr = IndexManager(ready_flat)
        I, D = mgr.search(query_vecs, top_k=TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)
        assert D.shape == (len(query_vecs), TOP_K)

    def test_ntotal_delegates(self, ready_flat, add_vecs):
        mgr = IndexManager(ready_flat)
        assert mgr.ntotal() == len(add_vecs)

    def test_results_match_direct_index(self, ready_flat, query_vecs):
        mgr = IndexManager(ready_flat)
        I_mgr, D_mgr = mgr.search(query_vecs, top_k=TOP_K)
        I_direct, D_direct = ready_flat.search(query_vecs, top_k=TOP_K)
        np.testing.assert_array_equal(I_mgr, I_direct)
        np.testing.assert_allclose(D_mgr, D_direct)

    def test_repr_shows_class_and_ntotal(self, ready_flat, add_vecs):
        mgr = IndexManager(ready_flat)
        r = repr(mgr)
        assert "IndexFlat" in r
        assert str(len(add_vecs)) in r


# ── hot-swap ──────────────────────────────────────────────────────────────────

class TestIndexManagerSwap:

    def test_swap_returns_old_index(self, ready_flat, ready_flat_b):
        mgr = IndexManager(ready_flat)
        old = mgr.swap(ready_flat_b)
        assert old is ready_flat

    def test_swap_activates_new_index(self, ready_flat, ready_ivf, add_vecs):
        mgr = IndexManager(ready_flat)
        mgr.swap(ready_ivf)
        assert mgr.ntotal() == ready_ivf.ntotal()

    def test_swap_from_none_returns_none(self, ready_flat):
        mgr = IndexManager()
        old = mgr.swap(ready_flat)
        assert old is None

    def test_search_uses_new_index_after_swap(self, ready_flat, ready_flat_b, query_vecs):
        mgr = IndexManager(ready_flat)
        mgr.swap(ready_flat_b)
        I, D = mgr.search(query_vecs, top_k=TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)

    def test_search_after_swap_to_none_raises(self, ready_flat, query_vecs):
        mgr = IndexManager(ready_flat)
        mgr.swap(None)
        with pytest.raises(RuntimeError):
            mgr.search(query_vecs, top_k=TOP_K)


# ── from_config factory ───────────────────────────────────────────────────────

class TestIndexManagerFromConfig:

    def test_from_config_dict_creates_manager(self):
        cfg = {"index_type": "IndexFlat", "dimension": DIM,
               "metric": "l2", "vectornormalize": False}
        mgr = IndexManager.from_config(cfg)
        assert mgr.index is not None

    def test_from_config_builds_correct_type(self):
        cfg = {"index_type": "IndexHNSW", "dimension": DIM, "vectornormalize": False}
        mgr = IndexManager.from_config(cfg)
        assert isinstance(mgr.index, IndexHNSW)

    def test_from_config_index_is_usable(self, add_ids, add_vecs, query_vecs):
        cfg = {"index_type": "IndexFlat", "dimension": DIM,
               "metric": "l2", "vectornormalize": False}
        mgr = IndexManager.from_config(cfg)
        mgr.index.add(add_ids, add_vecs.copy())
        I, D = mgr.search(query_vecs, top_k=TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)


# ── async pass-through ────────────────────────────────────────────────────────

class TestIndexManagerAsync:

    @pytest.mark.asyncio
    async def test_async_search_returns_correct_shape(self, ready_flat, query_vecs):
        mgr = IndexManager(ready_flat)
        I, D = await mgr.async_search(query_vecs, top_k=TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)

    @pytest.mark.asyncio
    async def test_async_matches_sync(self, ready_flat, query_vecs):
        mgr = IndexManager(ready_flat)
        I_sync, D_sync = mgr.search(query_vecs, top_k=TOP_K)
        I_async, D_async = await mgr.async_search(query_vecs, top_k=TOP_K)
        np.testing.assert_array_equal(I_sync, I_async)
        np.testing.assert_allclose(D_sync, D_async)
