"""
test_validation.py — input validation and error-path correctness.

Covers: DimensionMismatchError, empty-index search, mismatched ids/vectors,
empty vectors, wrong ndim, top_k clamping, top_k < 1.
"""
import numpy as np
import pytest

from libs.Iflat import IndexFlat
from libs.ivflat import IndexIVFFlat
from libs.exceptions import (
    DimensionMismatchError,
    FaissIndexError,
    IndexNotInitializedError,
)

DIM = 16


@pytest.fixture()
def flat_empty():
    return IndexFlat(dimension=DIM, metric="l2", vectornormalize=False)


@pytest.fixture()
def flat_loaded(add_ids, add_vecs):
    idx = IndexFlat(dimension=DIM, metric="l2", vectornormalize=False)
    idx.add(add_ids, add_vecs.copy())
    return idx


# ── dimension mismatch ────────────────────────────────────────────────────────

class TestDimensionMismatch:

    def test_add_wrong_dim_raises(self, flat_empty):
        wrong_vecs = np.random.rand(5, DIM + 1).astype("float32")
        ids = np.arange(5, dtype="int64")
        with pytest.raises(DimensionMismatchError):
            flat_empty.add(ids, wrong_vecs)

    def test_search_wrong_dim_raises(self, flat_loaded):
        wrong_query = np.random.rand(1, DIM + 1).astype("float32")
        with pytest.raises(DimensionMismatchError):
            flat_loaded.search(wrong_query, top_k=3)

    def test_train_wrong_dim_raises(self):
        idx = IndexIVFFlat(dimension=DIM, metric="l2", vectornormalize=False)
        with pytest.raises(DimensionMismatchError):
            idx.train(np.random.rand(100, DIM + 5).astype("float32"))

    def test_dimension_mismatch_is_subclass_of_faiss_error(self):
        from libs.exceptions import FaissError
        assert issubclass(DimensionMismatchError, FaissError)


# ── empty index ───────────────────────────────────────────────────────────────

class TestEmptyIndex:

    def test_search_raises_faiss_index_error(self, flat_empty):
        q = np.random.rand(1, DIM).astype("float32")
        with pytest.raises(FaissIndexError, match="empty"):
            flat_empty.search(q, top_k=3)

    def test_ntotal_is_zero(self, flat_empty):
        assert flat_empty.ntotal() == 0

    def test_delete_on_empty_does_not_raise(self, flat_empty):
        ids = np.array([999], dtype="int64")
        flat_empty.delete(ids)


# ── add validation ────────────────────────────────────────────────────────────

class TestAddValidation:

    def test_mismatched_ids_vectors_raises(self, flat_empty):
        vecs = np.random.rand(5, DIM).astype("float32")
        ids = np.arange(3, dtype="int64")
        with pytest.raises(ValueError, match="ids length"):
            flat_empty.add(ids, vecs)

    def test_empty_vectors_array_raises(self, flat_empty):
        vecs = np.empty((0, DIM), dtype="float32")
        ids = np.empty(0, dtype="int64")
        with pytest.raises(ValueError, match="empty"):
            flat_empty.add(ids, vecs)

    def test_1d_vectors_raises(self, flat_empty):
        vecs = np.random.rand(DIM).astype("float32")
        ids = np.array([0], dtype="int64")
        with pytest.raises(ValueError, match="2-D"):
            flat_empty.add(ids, vecs)


# ── train validation ──────────────────────────────────────────────────────────

class TestTrainValidation:

    def test_1d_array_raises(self):
        idx = IndexIVFFlat(dimension=DIM, metric="l2", vectornormalize=False)
        with pytest.raises(ValueError, match="2-D"):
            idx.train(np.random.rand(DIM).astype("float32"))

    def test_empty_array_raises(self):
        idx = IndexIVFFlat(dimension=DIM, metric="l2", vectornormalize=False)
        with pytest.raises(ValueError, match="empty"):
            idx.train(np.empty((0, DIM), dtype="float32"))


# ── search validation ─────────────────────────────────────────────────────────

class TestSearchValidation:

    def test_top_k_zero_raises(self, flat_loaded):
        q = np.random.rand(1, DIM).astype("float32")
        with pytest.raises(ValueError, match="top_k"):
            flat_loaded.search(q, top_k=0)

    def test_top_k_negative_raises(self, flat_loaded):
        q = np.random.rand(1, DIM).astype("float32")
        with pytest.raises(ValueError, match="top_k"):
            flat_loaded.search(q, top_k=-1)

    def test_top_k_gt_ntotal_returns_ntotal_results(self, flat_loaded, add_vecs):
        q = np.random.rand(1, DIM).astype("float32")
        ntotal = flat_loaded.ntotal()
        I, D = flat_loaded.search(q, top_k=ntotal + 100)
        assert I.shape[1] == ntotal

    def test_top_k_gt_ntotal_does_not_raise(self, flat_loaded, add_vecs):
        q = np.random.rand(1, DIM).astype("float32")
        flat_loaded.search(q, top_k=flat_loaded.ntotal() + 1)

    def test_3d_query_raises(self, flat_loaded):
        q = np.random.rand(1, 1, DIM).astype("float32")
        with pytest.raises(ValueError):
            flat_loaded.search(q, top_k=1)


# ── exception hierarchy ───────────────────────────────────────────────────────

class TestExceptionHierarchy:

    def test_faiss_config_error_is_value_error(self):
        from libs.exceptions import FaissConfigError
        assert issubclass(FaissConfigError, ValueError)

    def test_index_not_initialized_is_faiss_error(self):
        from libs.exceptions import FaissError
        assert issubclass(IndexNotInitializedError, FaissError)

    def test_faiss_index_error_is_faiss_error(self):
        from libs.exceptions import FaissError
        assert issubclass(FaissIndexError, FaissError)
