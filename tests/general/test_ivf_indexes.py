"""
test_ivf_indexes.py — tests for all 7 IVF-based index classes.

Each class exercises: train → add → ntotal → search → nprobe.
Vectors are small (DIM=16, N=200/40) so tests run fast.
"""
import numpy as np
import pytest

from libs.exceptions import IndexNotInitializedError
from libs.ivflat import IndexIVFFlat
from libs.ivfpq import IndexIVFPQ
from libs.ivfsq import IndexIVFSQ
from libs.ivfpqr import IndexIVFPQR
from libs.ivfResidualQuantizer import IndexIVFResidualQuantizer
from libs.ivfLocalSearchQuantizer import IndexIVFLocalSearchQuantizer
from libs.ivfhnsq import IndexIVF_HNSW

DIM = 16
TOP_K = 3


# ---------------------------------------------------------------
# shared helper
# ---------------------------------------------------------------
def _flow(idx, train_vecs, add_ids, add_vecs, query_vecs, top_k=TOP_K):
    """Train → add → search pipeline. Returns (indices, distances)."""
    idx.train(train_vecs.copy())
    idx.add(add_ids, add_vecs.copy())
    assert idx.ntotal() == len(add_vecs)
    I, D = idx.search(query_vecs.copy(), top_k)
    assert I.shape == (len(query_vecs), top_k)
    assert D.shape == (len(query_vecs), top_k)
    return I, D


# ---------------------------------------------------------------
# IndexIVFFlat
# ---------------------------------------------------------------
class TestIndexIVFFlat:

    def test_l2(self, train_vecs, add_ids, add_vecs, query_vecs):
        idx = IndexIVFFlat(dimension=DIM, metric="l2", vectornormalize=False)
        _flow(idx, train_vecs, add_ids, add_vecs, query_vecs)

    def test_ip_with_normalize(self, train_vecs, add_ids, add_vecs, query_vecs):
        idx = IndexIVFFlat(dimension=DIM, metric="ip", vectornormalize=True)
        _flow(idx, train_vecs, add_ids, add_vecs, query_vecs)

    def test_fixed_nlist(self, train_vecs, add_ids, add_vecs, query_vecs):
        idx = IndexIVFFlat(dimension=DIM, nlist=5, metric="l2", vectornormalize=False)
        _flow(idx, train_vecs, add_ids, add_vecs, query_vecs)

    def test_nprobe_via_constructor(self, train_vecs, add_ids, add_vecs, query_vecs):
        idx = IndexIVFFlat(dimension=DIM, nprobe=3, metric="l2", vectornormalize=False)
        idx.train(train_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        I, D = idx.search(query_vecs.copy(), TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)

    def test_set_nprobe_directly(self, train_vecs, add_ids, add_vecs, query_vecs):
        idx = IndexIVFFlat(dimension=DIM, metric="l2", vectornormalize=False)
        idx.train(train_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        idx.set_nprobe(4)
        I, D = idx.search(query_vecs.copy(), TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)

    def test_1d_query_reshaped(self, train_vecs, add_ids, add_vecs):
        idx = IndexIVFFlat(dimension=DIM, metric="l2", vectornormalize=False)
        idx.train(train_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        q = add_vecs[0].copy()          # shape (DIM,) — 1-D
        I, D = idx.search(q, 1)
        assert I.shape == (1, 1)

    def test_save_local(self, train_vecs, add_ids, add_vecs, tmp_path):
        idx = IndexIVFFlat(dimension=DIM, metric="l2", vectornormalize=False)
        idx.train(train_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        idx.save(directory=str(tmp_path), filename="ivfflat_test", local=True)
        assert (tmp_path / "ivfflat_test.faiss").exists()


# ---------------------------------------------------------------
# IndexIVFPQ
# ---------------------------------------------------------------
class TestIndexIVFPQ:
    # nbits=4 → k=16 codewords per subspace; works with the small N_TRAIN fixture.
    # nbits=8 → k=256 would require ≥256 samples per IVF cluster which the
    # small test fixture cannot guarantee.

    def test_l2(self, train_vecs, add_ids, add_vecs, query_vecs):
        idx = IndexIVFPQ(dimension=DIM, m=8, nbits=4, metric="l2", vectornormalize=False)
        _flow(idx, train_vecs, add_ids, add_vecs, query_vecs)

    def test_ip_with_normalize(self, train_vecs, add_ids, add_vecs, query_vecs):
        idx = IndexIVFPQ(dimension=DIM, m=8, nbits=4, metric="ip", vectornormalize=True)
        _flow(idx, train_vecs, add_ids, add_vecs, query_vecs)

    def test_nprobe(self, train_vecs, add_ids, add_vecs, query_vecs):
        idx = IndexIVFPQ(dimension=DIM, m=8, nbits=4, nprobe=5, metric="l2", vectornormalize=False)
        idx.train(train_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        I, D = idx.search(query_vecs.copy(), TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)


# ---------------------------------------------------------------
# IndexIVFSQ
# ---------------------------------------------------------------
class TestIndexIVFSQ:

    def test_l2(self, train_vecs, add_ids, add_vecs, query_vecs):
        idx = IndexIVFSQ(dimension=DIM, metric="l2", vectornormalize=False)
        _flow(idx, train_vecs, add_ids, add_vecs, query_vecs)

    def test_ip_with_normalize(self, train_vecs, add_ids, add_vecs, query_vecs):
        idx = IndexIVFSQ(dimension=DIM, metric="ip", vectornormalize=True)
        _flow(idx, train_vecs, add_ids, add_vecs, query_vecs)


# ---------------------------------------------------------------
# IndexIVFPQR
# ---------------------------------------------------------------
class TestIndexIVFPQR:
    # Use nbits=4 for same reason as TestIndexIVFPQ.

    def test_basic(self, train_vecs, add_ids, add_vecs, query_vecs):
        idx = IndexIVFPQR(
            dimension=DIM,
            m=8, nbits=4,
            m_refine=8, nbits_refine=4,
            metric="l2", vectornormalize=False,
        )
        _flow(idx, train_vecs, add_ids, add_vecs, query_vecs)

    def test_nprobe(self, train_vecs, add_ids, add_vecs, query_vecs):
        idx = IndexIVFPQR(
            dimension=DIM,
            m=8, nbits=4,
            m_refine=8, nbits_refine=4,
            nprobe=3, metric="l2", vectornormalize=False,
        )
        idx.train(train_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        I, D = idx.search(query_vecs.copy(), TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)


# ---------------------------------------------------------------
# IndexIVFResidualQuantizer
# ---------------------------------------------------------------
class TestIndexIVFResidualQuantizer:

    def test_basic(self, train_vecs, add_ids, add_vecs, query_vecs):
        # M=2, nbits=4 → fast training
        idx = IndexIVFResidualQuantizer(
            dimension=DIM, M=2, nbits=4, metric="l2", vectornormalize=False
        )
        _flow(idx, train_vecs, add_ids, add_vecs, query_vecs)

    def test_ip(self, train_vecs, add_ids, add_vecs, query_vecs):
        idx = IndexIVFResidualQuantizer(
            dimension=DIM, M=2, nbits=4, metric="ip", vectornormalize=True
        )
        _flow(idx, train_vecs, add_ids, add_vecs, query_vecs)


# ---------------------------------------------------------------
# IndexIVFLocalSearchQuantizer
# ---------------------------------------------------------------
class TestIndexIVFLocalSearchQuantizer:

    def test_basic(self, train_vecs, add_ids, add_vecs, query_vecs):
        idx = IndexIVFLocalSearchQuantizer(
            dimension=DIM, M=2, nbits=4, metric="l2", vectornormalize=False
        )
        _flow(idx, train_vecs, add_ids, add_vecs, query_vecs)

    def test_ip(self, train_vecs, add_ids, add_vecs, query_vecs):
        idx = IndexIVFLocalSearchQuantizer(
            dimension=DIM, M=2, nbits=4, metric="ip", vectornormalize=True
        )
        _flow(idx, train_vecs, add_ids, add_vecs, query_vecs)


# ---------------------------------------------------------------
# IndexIVF_HNSW
# ---------------------------------------------------------------
class TestIndexIVF_HNSW:

    def test_basic_l2(self, train_vecs, add_ids, add_vecs, query_vecs):
        idx = IndexIVF_HNSW(
            dimension=DIM, M=16, efConstruction=64,
            metric="l2", vectornormalize=False,
        )
        _flow(idx, train_vecs, add_ids, add_vecs, query_vecs)

    def test_ip_with_normalize(self, train_vecs, add_ids, add_vecs, query_vecs):
        idx = IndexIVF_HNSW(
            dimension=DIM, M=16, efConstruction=64,
            metric="ip", vectornormalize=True,
        )
        _flow(idx, train_vecs, add_ids, add_vecs, query_vecs)

    def test_nprobe(self, train_vecs, add_ids, add_vecs, query_vecs):
        idx = IndexIVF_HNSW(
            dimension=DIM, M=16, efConstruction=64,
            nprobe=3, metric="l2", vectornormalize=False,
        )
        idx.train(train_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        I, D = idx.search(query_vecs.copy(), TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)


# ---------------------------------------------------------------
# Cross-class: untrained index raises before add
# ---------------------------------------------------------------
class TestUntrainedGuard:

    def test_add_before_train_raises(self):
        # IVF defers _create_index() to train(), so self.index is None
        # before training → add() raises ValueError("not initialized").
        idx = IndexIVFFlat(dimension=DIM, nlist=5, metric="l2", vectornormalize=False)
        rng = np.random.default_rng(0)
        vecs = rng.random((10, DIM)).astype("float32")
        ids = np.arange(10, dtype="int64")
        with pytest.raises(IndexNotInitializedError, match="not initialized"):
            idx.add(ids, vecs)
