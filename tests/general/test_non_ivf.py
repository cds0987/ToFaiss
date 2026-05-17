"""
test_non_ivf.py — tests for IndexFlat and IndexHNSW.

Both indexes are ready to use after __init__ (no explicit train() call
required). They wrap their internal FAISS index in IndexIDMap2, so
add_with_ids and remove_ids are always available.
"""
import numpy as np
import pytest

from libs.Iflat import IndexFlat
from libs.hnsw import IndexHNSW

DIM = 16
TOP_K = 3


# ---------------------------------------------------------------
# IndexFlat
# ---------------------------------------------------------------
class TestIndexFlat:

    def test_ip_with_normalize(self, add_ids, add_vecs, query_vecs):
        idx = IndexFlat(dimension=DIM, vectornormalize=True, metric="ip")
        idx.add(add_ids, add_vecs.copy())
        assert idx.ntotal() == len(add_vecs)
        I, D = idx.search(query_vecs.copy(), TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)
        assert D.shape == (len(query_vecs), TOP_K)

    def test_l2_no_normalize(self, add_ids, add_vecs, query_vecs):
        idx = IndexFlat(dimension=DIM, vectornormalize=False, metric="l2")
        idx.add(add_ids, add_vecs.copy())
        I, D = idx.search(query_vecs.copy(), TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)

    def test_invalid_config_raises(self):
        """IP metric requires vectornormalize=True."""
        with pytest.raises(ValueError):
            IndexFlat(dimension=DIM, vectornormalize=False, metric="ip")

    def test_invalid_metric_raises(self):
        with pytest.raises(ValueError):
            IndexFlat(dimension=DIM, metric="cosine")

    def test_delete_reduces_ntotal(self, add_ids, add_vecs):
        idx = IndexFlat(dimension=DIM, vectornormalize=False, metric="l2")
        idx.add(add_ids, add_vecs.copy())
        n_before = idx.ntotal()
        idx.delete(add_ids[:5])
        assert idx.ntotal() == n_before - 5

    def test_delete_all(self, add_ids, add_vecs):
        idx = IndexFlat(dimension=DIM, vectornormalize=False, metric="l2")
        idx.add(add_ids, add_vecs.copy())
        idx.delete(add_ids)
        assert idx.ntotal() == 0

    def test_1d_query_auto_reshaped(self, add_ids, add_vecs):
        """search() must accept a 1-D query and reshape it to (1, DIM)."""
        idx = IndexFlat(dimension=DIM, vectornormalize=False, metric="l2")
        idx.add(add_ids, add_vecs.copy())
        q = add_vecs[0].copy()          # shape (DIM,)
        I, D = idx.search(q, 1)
        assert I.shape == (1, 1)

    def test_exact_nn_l2(self, add_ids, add_vecs):
        """Top-1 result for a query that equals a stored vector should be that vector."""
        idx = IndexFlat(dimension=DIM, vectornormalize=False, metric="l2")
        idx.add(add_ids, add_vecs.copy())
        q = add_vecs[0].copy()
        I, D = idx.search(q, 1)
        assert I[0, 0] == add_ids[0]
        assert D[0, 0] == pytest.approx(0.0, abs=1e-5)

    def test_save_local(self, add_ids, add_vecs, tmp_path):
        idx = IndexFlat(dimension=DIM, vectornormalize=False, metric="l2")
        idx.add(add_ids, add_vecs.copy())
        idx.save(directory=str(tmp_path), filename="flat_test", local=True)
        assert (tmp_path / "flat_test.faiss").exists()


# ---------------------------------------------------------------
# IndexHNSW
# ---------------------------------------------------------------
class TestIndexHNSW:

    def test_ip_with_normalize(self, add_ids, add_vecs, query_vecs):
        idx = IndexHNSW(dimension=DIM, M=16, efConstruction=64, vectornormalize=True)
        idx.add(add_ids, add_vecs.copy())
        assert idx.ntotal() == len(add_vecs)
        I, D = idx.search(query_vecs.copy(), TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)
        assert D.shape == (len(query_vecs), TOP_K)

    def test_l2_no_normalize(self, add_ids, add_vecs, query_vecs):
        idx = IndexHNSW(dimension=DIM, M=16, efConstruction=64, vectornormalize=False)
        idx.add(add_ids, add_vecs.copy())
        I, D = idx.search(query_vecs.copy(), TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)

    @pytest.mark.xfail(
        reason="HNSW does not support remove_ids — known FAISS limitation",
        raises=RuntimeError,
        strict=True,
    )
    def test_delete_not_supported(self, add_ids, add_vecs):
        idx = IndexHNSW(dimension=DIM, M=16, efConstruction=64, vectornormalize=False)
        idx.add(add_ids, add_vecs.copy())
        idx.delete(add_ids[:3])

    def test_1d_query_auto_reshaped(self, add_ids, add_vecs):
        idx = IndexHNSW(dimension=DIM, M=16, efConstruction=64, vectornormalize=False)
        idx.add(add_ids, add_vecs.copy())
        q = add_vecs[0].copy()
        I, D = idx.search(q, 1)
        assert I.shape == (1, 1)

    def test_exact_nn(self, add_ids, add_vecs):
        """HNSW top-1 for an exact stored vector should return that vector's ID."""
        idx = IndexHNSW(dimension=DIM, M=16, efConstruction=64, vectornormalize=False)
        idx.add(add_ids, add_vecs.copy())
        q = add_vecs[2].copy()
        I, _ = idx.search(q, 1)
        assert I[0, 0] == add_ids[2]

    def test_save_local(self, add_ids, add_vecs, tmp_path):
        idx = IndexHNSW(dimension=DIM, M=16, efConstruction=64, vectornormalize=False)
        idx.add(add_ids, add_vecs.copy())
        idx.save(directory=str(tmp_path), filename="hnsw_test", local=True)
        assert (tmp_path / "hnsw_test.faiss").exists()
