"""
test_save_load_roundtrip.py — save → load integrity.

For each index type: verify that after save_local() + load_faiss_index()
the loaded wrapper has correct ntotal, produces the same search results,
and has all constructor parameters restored in metadata.
"""
import numpy as np
import pytest
import faiss

from libs.load import load_faiss_index
from libs.Iflat import IndexFlat
from libs.hnsw import IndexHNSW
from libs.pq import IndexPQ
from libs.xsq import IndexSQ
from libs.xlsh import IndexLSH
from libs.ivflat import IndexIVFFlat
from libs.ivfpq import IndexIVFPQ
from libs.ivfsq import IndexIVFSQ
from libs.ivfpqr import IndexIVFPQR
from libs.ivfhnsq import IndexIVF_HNSW
from libs.ivfLocalSearchQuantizer import IndexIVFLocalSearchQuantizer
from libs.ivfResidualQuantizer import IndexIVFResidualQuantizer

DIM = 16
TOP_K = 3


def _roundtrip(idx, tmp_path, name):
    """Save idx locally then load and return the reconstructed wrapper."""
    idx.save_local(str(tmp_path), name)
    return load_faiss_index(
        directoryidx=str(tmp_path), fileidx=name,
        directorymeta=str(tmp_path), filemeta=name,
    )


# ── IndexFlat ─────────────────────────────────────────────────────────────────

class TestFlatRoundTrip:

    def test_ntotal_preserved(self, add_ids, add_vecs, tmp_path):
        idx = IndexFlat(dimension=DIM, metric="l2", vectornormalize=False)
        idx.add(add_ids, add_vecs.copy())
        loaded = _roundtrip(idx, tmp_path, "flat")
        assert loaded.ntotal() == idx.ntotal()

    def test_class_restored(self, add_ids, add_vecs, tmp_path):
        idx = IndexFlat(dimension=DIM, metric="l2", vectornormalize=False)
        idx.add(add_ids, add_vecs.copy())
        loaded = _roundtrip(idx, tmp_path, "flat_cls")
        assert isinstance(loaded, IndexFlat)

    def test_search_results_match(self, add_ids, add_vecs, query_vecs, tmp_path):
        idx = IndexFlat(dimension=DIM, metric="l2", vectornormalize=False)
        idx.add(add_ids, add_vecs.copy())
        I_orig, D_orig = idx.search(query_vecs.copy(), TOP_K)
        loaded = _roundtrip(idx, tmp_path, "flat_sr")
        I_load, D_load = loaded.search(query_vecs.copy(), TOP_K)
        np.testing.assert_array_equal(I_orig, I_load)
        np.testing.assert_allclose(D_orig, D_load, rtol=1e-5)

    def test_dimension_and_metric_restored(self, add_ids, add_vecs, tmp_path):
        idx = IndexFlat(dimension=DIM, metric="l2", vectornormalize=False)
        idx.add(add_ids, add_vecs.copy())
        loaded = _roundtrip(idx, tmp_path, "flat_meta")
        assert loaded.dimension == DIM
        assert loaded.metric == "l2"
        assert loaded.vectornormalize is False


# ── IndexHNSW ─────────────────────────────────────────────────────────────────

class TestHNSWRoundTrip:

    def test_M_and_efConstruction_restored(self, add_ids, add_vecs, tmp_path):
        idx = IndexHNSW(dimension=DIM, M=24, efConstruction=100, vectornormalize=False)
        idx.add(add_ids, add_vecs.copy())
        loaded = _roundtrip(idx, tmp_path, "hnsw")
        assert loaded.M == 24
        assert loaded.efConstruction == 100

    def test_search_results_match(self, add_ids, add_vecs, query_vecs, tmp_path):
        idx = IndexHNSW(dimension=DIM, M=16, efConstruction=64, vectornormalize=False)
        idx.add(add_ids, add_vecs.copy())
        I_orig, _ = idx.search(query_vecs.copy(), TOP_K)
        loaded = _roundtrip(idx, tmp_path, "hnsw_sr")
        I_load, _ = loaded.search(query_vecs.copy(), TOP_K)
        np.testing.assert_array_equal(I_orig, I_load)


# ── IndexPQ ───────────────────────────────────────────────────────────────────

class TestPQRoundTrip:

    def test_params_restored(self, add_ids, add_vecs, tmp_path):
        idx = IndexPQ(dimension=DIM, m=8, nbits=4, vectornormalize=False)
        idx.train(add_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        loaded = _roundtrip(idx, tmp_path, "pq")
        assert loaded.m == 8
        assert loaded.nbits == 4

    def test_ntotal_preserved(self, add_ids, add_vecs, tmp_path):
        idx = IndexPQ(dimension=DIM, m=8, nbits=4, vectornormalize=False)
        idx.train(add_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        loaded = _roundtrip(idx, tmp_path, "pq_n")
        assert loaded.ntotal() == idx.ntotal()


# ── IndexSQ ───────────────────────────────────────────────────────────────────

class TestSQRoundTrip:

    def test_qtype_restored(self, add_ids, add_vecs, tmp_path):
        idx = IndexSQ(dimension=DIM, qtype=faiss.ScalarQuantizer.QT_8bit,
                      vectornormalize=False)
        idx.train(add_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        loaded = _roundtrip(idx, tmp_path, "sq")
        assert loaded.qtype == faiss.ScalarQuantizer.QT_8bit

    def test_search_results_match(self, add_ids, add_vecs, query_vecs, tmp_path):
        idx = IndexSQ(dimension=DIM, vectornormalize=False)
        idx.train(add_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        I_orig, _ = idx.search(query_vecs.copy(), TOP_K)
        loaded = _roundtrip(idx, tmp_path, "sq_sr")
        I_load, _ = loaded.search(query_vecs.copy(), TOP_K)
        np.testing.assert_array_equal(I_orig, I_load)


# ── IndexLSH ──────────────────────────────────────────────────────────────────

class TestLSHRoundTrip:

    def test_nbits_restored(self, add_ids, add_vecs, tmp_path):
        idx = IndexLSH(dimension=DIM, nbits=64, vectornormalize=False)
        idx.add(add_ids, add_vecs.copy())
        loaded = _roundtrip(idx, tmp_path, "lsh")
        assert loaded.nbits == 64

    def test_ntotal_preserved(self, add_ids, add_vecs, tmp_path):
        idx = IndexLSH(dimension=DIM, nbits=64, vectornormalize=False)
        idx.add(add_ids, add_vecs.copy())
        loaded = _roundtrip(idx, tmp_path, "lsh_n")
        assert loaded.ntotal() == idx.ntotal()


# ── IndexIVFFlat ──────────────────────────────────────────────────────────────

class TestIVFFlatRoundTrip:

    def test_nprobe_restored(self, train_vecs, add_ids, add_vecs, tmp_path):
        idx = IndexIVFFlat(dimension=DIM, nprobe=4, metric="l2", vectornormalize=False)
        idx.train(train_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        loaded = _roundtrip(idx, tmp_path, "ivfflat")
        assert loaded.nprobe == 4

    def test_search_results_match(self, train_vecs, add_ids, add_vecs, query_vecs, tmp_path):
        idx = IndexIVFFlat(dimension=DIM, nprobe=2, metric="l2", vectornormalize=False)
        idx.train(train_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        I_orig, D_orig = idx.search(query_vecs.copy(), TOP_K)
        loaded = _roundtrip(idx, tmp_path, "ivfflat_sr")
        I_load, D_load = loaded.search(query_vecs.copy(), TOP_K)
        np.testing.assert_array_equal(I_orig, I_load)
        np.testing.assert_allclose(D_orig, D_load, rtol=1e-5)

    def test_nlist_and_metric_restored(self, train_vecs, add_ids, add_vecs, tmp_path):
        idx = IndexIVFFlat(dimension=DIM, nlist=5, metric="l2", vectornormalize=False)
        idx.train(train_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        loaded = _roundtrip(idx, tmp_path, "ivfflat_meta")
        assert loaded.nlist == 5
        assert loaded.metric == "l2"


# ── IndexIVFPQ ────────────────────────────────────────────────────────────────

class TestIVFPQRoundTrip:

    def test_m_nbits_restored(self, train_vecs, add_ids, add_vecs, tmp_path):
        idx = IndexIVFPQ(dimension=DIM, m=8, nbits=4, metric="l2", vectornormalize=False)
        idx.train(train_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        loaded = _roundtrip(idx, tmp_path, "ivfpq")
        assert loaded.m == 8
        assert loaded.nbits == 4

    def test_search_works_after_load(self, train_vecs, add_ids, add_vecs, query_vecs, tmp_path):
        idx = IndexIVFPQ(dimension=DIM, m=8, nbits=4, metric="l2", vectornormalize=False)
        idx.train(train_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        loaded = _roundtrip(idx, tmp_path, "ivfpq_sr")
        I, D = loaded.search(query_vecs.copy(), TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)


# ── IndexIVFSQ ────────────────────────────────────────────────────────────────

class TestIVFSQRoundTrip:

    def test_qtype_restored(self, train_vecs, add_ids, add_vecs, tmp_path):
        idx = IndexIVFSQ(dimension=DIM, qtype=faiss.ScalarQuantizer.QT_8bit,
                         metric="l2", vectornormalize=False)
        idx.train(train_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        loaded = _roundtrip(idx, tmp_path, "ivfsq")
        assert loaded.qtype == faiss.ScalarQuantizer.QT_8bit


# ── IndexIVFPQR ───────────────────────────────────────────────────────────────

class TestIVFPQRRoundTrip:

    def test_refine_params_restored(self, train_vecs, add_ids, add_vecs, tmp_path):
        idx = IndexIVFPQR(dimension=DIM, m=8, nbits=4, m_refine=8, nbits_refine=4,
                          metric="l2", vectornormalize=False)
        idx.train(train_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        loaded = _roundtrip(idx, tmp_path, "ivfpqr")
        assert loaded.m_refine == 8
        assert loaded.nbits_refine == 4


# ── IndexIVF_HNSW ─────────────────────────────────────────────────────────────

class TestIVFHNSWRoundTrip:

    def test_M_efConstruction_restored(self, train_vecs, add_ids, add_vecs, tmp_path):
        idx = IndexIVF_HNSW(dimension=DIM, M=16, efConstruction=64,
                            metric="l2", vectornormalize=False)
        idx.train(train_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        loaded = _roundtrip(idx, tmp_path, "ivfhnsw")
        assert loaded.M == 16
        assert loaded.efConstruction == 64

    def test_search_works_after_load(self, train_vecs, add_ids, add_vecs, query_vecs, tmp_path):
        idx = IndexIVF_HNSW(dimension=DIM, M=16, efConstruction=64,
                            metric="l2", vectornormalize=False)
        idx.train(train_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        loaded = _roundtrip(idx, tmp_path, "ivfhnsw_sr")
        I, D = loaded.search(query_vecs.copy(), TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)


# ── IndexIVFLocalSearchQuantizer ──────────────────────────────────────────────

class TestIVFLSQRoundTrip:

    def test_M_nbits_restored(self, train_vecs, add_ids, add_vecs, tmp_path):
        idx = IndexIVFLocalSearchQuantizer(dimension=DIM, M=2, nbits=4,
                                           metric="l2", vectornormalize=False)
        idx.train(train_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        loaded = _roundtrip(idx, tmp_path, "ivflsq")
        assert loaded.M == 2
        assert loaded.nbits == 4


# ── IndexIVFResidualQuantizer ─────────────────────────────────────────────────

class TestIVFRQRoundTrip:

    def test_M_nbits_restored(self, train_vecs, add_ids, add_vecs, tmp_path):
        idx = IndexIVFResidualQuantizer(dimension=DIM, M=2, nbits=4,
                                        metric="l2", vectornormalize=False)
        idx.train(train_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        loaded = _roundtrip(idx, tmp_path, "ivfrq")
        assert loaded.M == 2
        assert loaded.nbits == 4
