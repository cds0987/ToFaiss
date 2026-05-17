"""
test_pq_sq_lsh.py — tests for IndexPQ, IndexSQ, IndexLSH.

All three files now use relative imports (from .base import FaissIndex)
so no sys.modules hacks are needed here.
"""
import numpy as np
import pytest

from libs.exceptions import IndexNotTrainedError
from libs.pq  import IndexPQ
from libs.xsq import IndexSQ
from libs.xlsh import IndexLSH

DIM = 16
TOP_K = 3


# ─────────────────────────────────────────────────────────────────────────────
# IndexPQ  (Product Quantization — requires training)
# ─────────────────────────────────────────────────────────────────────────────
class TestIndexPQ:

    def test_basic_l2(self, add_ids, add_vecs, query_vecs):
        idx = IndexPQ(dimension=DIM, m=8, nbits=4, vectornormalize=False)
        idx.train(add_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        assert idx.ntotal() == len(add_vecs)
        I, D = idx.search(query_vecs.copy(), TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)
        assert D.shape == (len(query_vecs), TOP_K)

    def test_ip_with_normalize(self, add_ids, add_vecs, query_vecs):
        idx = IndexPQ(dimension=DIM, m=8, nbits=4, vectornormalize=True)
        idx.train(add_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        I, D = idx.search(query_vecs.copy(), TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)

    def test_delete_reduces_ntotal(self, add_ids, add_vecs):
        idx = IndexPQ(dimension=DIM, m=8, nbits=4, vectornormalize=False)
        idx.train(add_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        n_before = idx.ntotal()
        idx.delete(add_ids[:5])
        assert idx.ntotal() == n_before - 5

    def test_1d_query_reshaped(self, add_ids, add_vecs):
        idx = IndexPQ(dimension=DIM, m=8, nbits=4, vectornormalize=False)
        idx.train(add_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        I, D = idx.search(add_vecs[0].copy(), 1)   # 1-D input
        assert I.shape == (1, 1)

    def test_add_before_train_raises(self):
        """IndexPQ creates index in __init__ but is_trained=False → IndexNotTrainedError."""
        idx = IndexPQ(dimension=DIM, m=8, nbits=4, vectornormalize=False)
        rng = np.random.default_rng(99)
        vecs = rng.random((5, DIM)).astype("float32")
        ids  = np.arange(5, dtype="int64")
        with pytest.raises(IndexNotTrainedError, match="trained"):
            idx.add(ids, vecs)


# ─────────────────────────────────────────────────────────────────────────────
# IndexSQ  (Scalar Quantization — requires training)
# ─────────────────────────────────────────────────────────────────────────────
class TestIndexSQ:

    def test_basic_l2(self, add_ids, add_vecs, query_vecs):
        idx = IndexSQ(dimension=DIM, vectornormalize=False)
        idx.train(add_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        assert idx.ntotal() == len(add_vecs)
        I, D = idx.search(query_vecs.copy(), TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)
        assert D.shape == (len(query_vecs), TOP_K)

    def test_ip_with_normalize(self, add_ids, add_vecs, query_vecs):
        idx = IndexSQ(dimension=DIM, vectornormalize=True)
        idx.train(add_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        I, D = idx.search(query_vecs.copy(), TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)

    def test_delete_reduces_ntotal(self, add_ids, add_vecs):
        idx = IndexSQ(dimension=DIM, vectornormalize=False)
        idx.train(add_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        n_before = idx.ntotal()
        idx.delete(add_ids[:4])
        assert idx.ntotal() == n_before - 4

    def test_add_before_train_raises(self):
        """IndexSQ creates index in __init__ but is_trained=False → IndexNotTrainedError."""
        idx = IndexSQ(dimension=DIM, vectornormalize=False)
        rng = np.random.default_rng(99)
        vecs = rng.random((5, DIM)).astype("float32")
        ids  = np.arange(5, dtype="int64")
        with pytest.raises(IndexNotTrainedError, match="trained"):
            idx.add(ids, vecs)


# ─────────────────────────────────────────────────────────────────────────────
# IndexLSH  (binary hashing — always trained, no train() needed)
# ─────────────────────────────────────────────────────────────────────────────
class TestIndexLSH:

    def test_basic(self, add_ids, add_vecs, query_vecs):
        idx = IndexLSH(dimension=DIM, nbits=64, vectornormalize=False)
        idx.add(add_ids, add_vecs.copy())
        assert idx.ntotal() == len(add_vecs)
        I, D = idx.search(query_vecs.copy(), TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)
        assert D.shape == (len(query_vecs), TOP_K)

    def test_delete_reduces_ntotal(self, add_ids, add_vecs):
        idx = IndexLSH(dimension=DIM, nbits=64, vectornormalize=False)
        idx.add(add_ids, add_vecs.copy())
        n_before = idx.ntotal()
        idx.delete(add_ids[:6])
        assert idx.ntotal() == n_before - 6

    def test_1d_query_reshaped(self, add_ids, add_vecs):
        idx = IndexLSH(dimension=DIM, nbits=64, vectornormalize=False)
        idx.add(add_ids, add_vecs.copy())
        I, D = idx.search(add_vecs[0].copy(), 1)
        assert I.shape == (1, 1)

    def test_custom_ids_preserved(self, add_ids, add_vecs):
        """IDs passed to add() must appear in search results."""
        offset_ids = add_ids + 1000
        idx = IndexLSH(dimension=DIM, nbits=64, vectornormalize=False)
        idx.add(offset_ids, add_vecs.copy())
        I, _ = idx.search(add_vecs[:1].copy(), len(add_ids))
        assert 1000 in I[0]
