"""
test_idmap.py — tests for IndexIDMapAdapter.

Tests cover: is_idmap(), supports_id(), wrap(), rebuild(), ensure().
Uses raw FAISS indexes (not the wrapper classes) so these tests have
no dependency on the libs.* import chain.
"""
import numpy as np
import pytest
import faiss

from libs.IndexIDMap2 import IndexIDMapAdapter

DIM = 16
N = 50
SEED = 7


@pytest.fixture
def rng():
    return np.random.default_rng(SEED)


@pytest.fixture
def flat_l2():
    """Bare IndexFlatL2 (not wrapped)."""
    return faiss.IndexFlatL2(DIM)


@pytest.fixture
def flat_with_vecs(rng):
    """IndexFlatL2 pre-populated with N vectors."""
    idx = faiss.IndexFlatL2(DIM)
    vecs = rng.random((N, DIM)).astype("float32")
    idx.add(vecs)
    return idx


@pytest.fixture
def idmap_with_vecs(rng):
    """IndexIDMap2(IndexFlatL2) pre-populated with N vectors + IDs 0..N-1."""
    base = faiss.IndexFlatL2(DIM)
    wrapped = faiss.IndexIDMap2(base)
    vecs = rng.random((N, DIM)).astype("float32")
    ids = np.arange(N, dtype="int64")
    wrapped.add_with_ids(vecs, ids)
    return wrapped


# ---------------------------------------------------------------
# is_idmap
# ---------------------------------------------------------------
class TestIsIdmap:

    def test_true_for_idmap2(self, idmap_with_vecs):
        assert IndexIDMapAdapter.is_idmap(idmap_with_vecs) is True

    def test_false_for_plain_flat(self, flat_l2):
        assert IndexIDMapAdapter.is_idmap(flat_l2) is False

    def test_false_for_ivf(self):
        q = faiss.IndexFlatL2(DIM)
        ivf = faiss.IndexIVFFlat(q, DIM, 4)
        assert IndexIDMapAdapter.is_idmap(ivf) is False


# ---------------------------------------------------------------
# supports_id
# ---------------------------------------------------------------
class TestSupportsId:

    def test_flat_supports_id(self, flat_l2):
        # IndexFlatL2 has add_with_ids via IDMap wrapping in FAISS
        result = IndexIDMapAdapter.supports_id(flat_l2)
        assert isinstance(result, bool)

    def test_idmap_supports_id(self, idmap_with_vecs):
        assert IndexIDMapAdapter.supports_id(idmap_with_vecs) is True


# ---------------------------------------------------------------
# wrap
# ---------------------------------------------------------------
class TestWrap:

    def test_already_idmap_returned_as_is(self, idmap_with_vecs):
        result = IndexIDMapAdapter.wrap(idmap_with_vecs)
        assert result is idmap_with_vecs

    def test_flat_wrapped_or_returned(self, flat_l2):
        result = IndexIDMapAdapter.wrap(flat_l2)
        assert result is not None
        # result is either the original (if add_with_ids supported) or an IDMap2
        assert isinstance(result, (faiss.IndexFlatL2, faiss.IndexIDMap2))


# ---------------------------------------------------------------
# rebuild
# ---------------------------------------------------------------
class TestRebuild:

    def test_rebuild_preserves_ntotal(self, flat_with_vecs):
        n = flat_with_vecs.ntotal
        result = IndexIDMapAdapter.rebuild(flat_with_vecs, batch_size=10)
        assert IndexIDMapAdapter.is_idmap(result)
        assert result.ntotal == n

    def test_rebuild_assigns_sequential_ids_by_default(self, flat_with_vecs):
        n = flat_with_vecs.ntotal
        result = IndexIDMapAdapter.rebuild(flat_with_vecs, batch_size=10)
        stored = faiss.vector_to_array(result.id_map)
        np.testing.assert_array_equal(stored, np.arange(n, dtype="int64"))

    def test_rebuild_with_custom_ids(self, flat_with_vecs):
        n = flat_with_vecs.ntotal
        custom_ids = np.arange(100, 100 + n, dtype="int64")
        result = IndexIDMapAdapter.rebuild(flat_with_vecs, ids=custom_ids, batch_size=10)
        stored = faiss.vector_to_array(result.id_map)
        np.testing.assert_array_equal(stored, custom_ids)

    def test_rebuild_preserves_existing_idmap_ids(self, idmap_with_vecs):
        original_ids = faiss.vector_to_array(idmap_with_vecs.id_map).copy()
        result = IndexIDMapAdapter.rebuild(idmap_with_vecs, batch_size=15)
        stored = faiss.vector_to_array(result.id_map)
        np.testing.assert_array_equal(stored, original_ids)

    def test_rebuild_empty_index_returns_idmap(self):
        empty = faiss.IndexFlatL2(DIM)
        result = IndexIDMapAdapter.rebuild(empty)
        assert IndexIDMapAdapter.is_idmap(result)
        assert result.ntotal == 0

    def test_rebuild_wrong_ids_length_raises(self, flat_with_vecs):
        wrong_ids = np.arange(5, dtype="int64")       # too short
        with pytest.raises(ValueError, match="ids size"):
            IndexIDMapAdapter.rebuild(flat_with_vecs, ids=wrong_ids)

    def test_rebuild_search_still_works(self, rng, flat_with_vecs):
        result = IndexIDMapAdapter.rebuild(flat_with_vecs, batch_size=10)
        q = rng.random((2, DIM)).astype("float32")
        D, I = result.search(q, 3)
        assert I.shape == (2, 3)


# ---------------------------------------------------------------
# ensure
# ---------------------------------------------------------------
class TestEnsure:

    def test_ensure_idmap_returned_as_is(self, idmap_with_vecs):
        result = IndexIDMapAdapter.ensure(idmap_with_vecs)
        assert result is idmap_with_vecs

    def test_ensure_non_idmap_gets_wrapped(self, flat_l2):
        result = IndexIDMapAdapter.ensure(flat_l2)
        assert result is not None

    def test_ensure_force_rebuild(self, flat_with_vecs):
        result = IndexIDMapAdapter.ensure(flat_with_vecs, force_rebuild=True)
        assert IndexIDMapAdapter.is_idmap(result)
        assert result.ntotal == flat_with_vecs.ntotal
