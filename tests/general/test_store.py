"""
test_store.py - tests for FaissStore (high-level facade).

Covers:
  - create(): all four modes, invalid mode
  - add(): auto-ID assignment, 1-D input, IVF auto-train, cumulative IDs
  - search(): single vector, batch, top_k clamping, exact NN for "exact" mode
  - delete(): int, list, ndarray; size decrements correctly
  - properties: size, mode, dimension, is_trained
  - save() / load(): roundtrip for every mode; next_id restored; results match
  - modes(): returns dict with all four keys
  - error paths: bad mode, search on empty store, dimension mismatch
"""
import threading

import numpy as np
import pytest

from libs.store import FaissStore

DIM = 16
N = 50
TOP_K = 5
SEED = 7


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(SEED)


@pytest.fixture(scope="module")
def vecs(rng):
    return rng.random((N, DIM)).astype("float32")


@pytest.fixture(scope="module")
def query(rng):
    return rng.random((DIM,)).astype("float32")


@pytest.fixture(scope="module")
def queries(rng):
    return rng.random((3, DIM)).astype("float32")


class TestCreate:

    @pytest.mark.parametrize("mode", ["exact", "fast", "balanced", "memory"])
    def test_all_modes_instantiate(self, mode):
        store = FaissStore.create(dimension=DIM, mode=mode)
        assert store.mode == mode
        assert store.dimension == DIM

    def test_default_mode_is_fast(self):
        store = FaissStore.create(dimension=DIM)
        assert store.mode == "fast"

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="Unknown mode"):
            FaissStore.create(dimension=DIM, mode="turbo")

    def test_non_ivf_modes_are_pretrained(self):
        for mode in ("exact", "fast"):
            store = FaissStore.create(dimension=DIM, mode=mode)
            assert store.is_trained is True

    def test_ivf_modes_start_untrained(self):
        for mode in ("balanced", "memory"):
            store = FaissStore.create(dimension=DIM, mode=mode)
            assert store.is_trained is False


class TestAdd:

    def test_returns_sequential_ids_from_zero(self, vecs):
        store = FaissStore.create(dimension=DIM, mode="exact")
        ids = store.add(vecs)
        assert ids[0] == 0
        assert ids[-1] == N - 1
        assert len(ids) == N

    def test_ids_continue_across_calls(self, vecs):
        store = FaissStore.create(dimension=DIM, mode="exact")
        ids1 = store.add(vecs[:10])
        ids2 = store.add(vecs[10:20])
        assert ids1[-1] == 9
        assert ids2[0] == 10
        assert ids2[-1] == 19

    def test_size_increments(self, vecs):
        store = FaissStore.create(dimension=DIM, mode="fast")
        assert store.size == 0
        store.add(vecs[:20])
        assert store.size == 20
        store.add(vecs[20:])
        assert store.size == N

    def test_1d_vector_accepted(self, vecs):
        store = FaissStore.create(dimension=DIM, mode="exact")
        ids = store.add(vecs[0])
        assert len(ids) == 1
        assert store.size == 1

    @pytest.mark.parametrize("mode", ["balanced", "memory"])
    def test_ivf_auto_trains_on_first_add(self, vecs, mode):
        store = FaissStore.create(dimension=DIM, mode=mode)
        assert store.is_trained is False
        store.add(vecs)
        assert store.is_trained is True

    def test_bad_ndim_raises(self):
        store = FaissStore.create(dimension=DIM, mode="exact")
        with pytest.raises(ValueError):
            store.add(np.zeros((2, 3, DIM), dtype="float32"))


class TestSearch:

    def test_returns_list_of_dicts(self, vecs, query):
        store = FaissStore.create(dimension=DIM, mode="exact")
        store.add(vecs)
        results = store.search(query, top_k=TOP_K)
        assert isinstance(results, list)
        assert len(results) == TOP_K
        for result in results:
            assert "id" in result and "score" in result

    def test_results_sorted_descending(self, vecs, query):
        store = FaissStore.create(dimension=DIM, mode="exact")
        store.add(vecs)
        results = store.search(query, top_k=TOP_K)
        scores = [result["score"] for result in results]
        assert scores == sorted(scores, reverse=True)

    def test_ids_in_valid_range(self, vecs, query):
        store = FaissStore.create(dimension=DIM, mode="exact")
        store.add(vecs)
        results = store.search(query, top_k=TOP_K)
        for result in results:
            assert 0 <= result["id"] < N

    def test_exact_mode_finds_stored_vector(self, vecs):
        store = FaissStore.create(
            dimension=DIM,
            mode="exact",
            vectornormalize=False,
            metric="l2",
        )
        store.add(vecs)
        results = store.search(vecs[0], top_k=1)
        assert results[0]["id"] == 0
        assert results[0]["score"] == pytest.approx(0.0, abs=1e-5)

    def test_l2_results_stay_in_faiss_order(self):
        store = FaissStore.create(
            dimension=2,
            mode="exact",
            vectornormalize=False,
            metric="l2",
        )
        store.add(np.array([[0, 0], [1, 1], [10, 10]], dtype="float32"))
        results = store.search(np.array([0, 0], dtype="float32"), top_k=3)
        assert [result["id"] for result in results] == [0, 1, 2]

    def test_batch_query_adds_query_idx(self, vecs, queries):
        store = FaissStore.create(dimension=DIM, mode="exact")
        store.add(vecs)
        results = store.search(queries, top_k=1)
        assert all("query_idx" in result for result in results)
        query_indices = {result["query_idx"] for result in results}
        assert query_indices == {0, 1, 2}

    def test_batch_results_remain_grouped_by_query(self):
        store = FaissStore.create(
            dimension=2,
            mode="exact",
            vectornormalize=False,
            metric="l2",
        )
        store.add(np.array([[0, 0], [10, 10], [20, 20]], dtype="float32"))
        queries = np.array([[0, 0], [20, 20]], dtype="float32")
        results = store.search(queries, top_k=2)
        assert results == [
            {"id": 0, "score": 0.0, "query_idx": 0},
            {"id": 1, "score": 200.0, "query_idx": 0},
            {"id": 2, "score": 0.0, "query_idx": 1},
            {"id": 1, "score": 200.0, "query_idx": 1},
        ]

    def test_top_k_respected(self, vecs, query):
        store = FaissStore.create(dimension=DIM, mode="fast")
        store.add(vecs)
        for top_k in (1, 3, 5):
            results = store.search(query, top_k=top_k)
            assert len(results) == top_k

    def test_search_empty_store_raises(self, query):
        store = FaissStore.create(dimension=DIM, mode="exact")
        with pytest.raises(Exception):
            store.search(query, top_k=1)

    @pytest.mark.parametrize("mode", ["balanced", "memory"])
    def test_ivf_modes_search_after_add(self, vecs, query, mode):
        store = FaissStore.create(dimension=DIM, mode=mode)
        store.add(vecs)
        results = store.search(query, top_k=TOP_K)
        assert len(results) == TOP_K


class TestDelete:

    def test_delete_single_int(self, vecs):
        store = FaissStore.create(dimension=DIM, mode="exact")
        store.add(vecs)
        store.delete(0)
        assert store.size == N - 1

    def test_delete_list(self, vecs):
        store = FaissStore.create(dimension=DIM, mode="exact")
        store.add(vecs)
        store.delete([0, 1, 2])
        assert store.size == N - 3

    def test_delete_ndarray(self, vecs):
        store = FaissStore.create(dimension=DIM, mode="exact")
        store.add(vecs)
        store.delete(np.array([0, 1, 2, 3, 4], dtype="int64"))
        assert store.size == N - 5

    def test_fast_mode_delete_rebuilds_index(self, vecs):
        store = FaissStore.create(dimension=DIM, mode="fast")
        store.add(vecs)
        store.delete(0)
        assert store.size == N - 1

        results = store.search(vecs[1], top_k=5)
        returned_ids = {result["id"] for result in results}
        assert 0 not in returned_ids

    def test_fast_mode_delete_does_not_reuse_ids(self, vecs):
        store = FaissStore.create(dimension=DIM, mode="fast")
        store.add(vecs)
        store.delete([0, 1, 2])

        new_ids = store.add(vecs[:2])
        assert new_ids.tolist() == [N, N + 1]


class TestProperties:

    def test_size_starts_at_zero(self):
        store = FaissStore.create(dimension=DIM, mode="exact")
        assert store.size == 0

    def test_mode_property(self):
        store = FaissStore.create(dimension=DIM, mode="balanced")
        assert store.mode == "balanced"

    def test_dimension_property(self):
        store = FaissStore.create(dimension=DIM, mode="exact")
        assert store.dimension == DIM

    def test_repr_contains_key_info(self, vecs):
        store = FaissStore.create(dimension=DIM, mode="fast")
        store.add(vecs)
        result = repr(store)
        assert "fast" in result
        assert str(DIM) in result
        assert str(N) in result


class TestConcurrency:

    def test_concurrent_adds_keep_ids_unique(self, vecs):
        store = FaissStore.create(dimension=DIM, mode="exact")
        batches = [vecs[i * 5:(i + 1) * 5].copy() for i in range(4)]
        assigned = []
        errors = []

        def worker(batch):
            try:
                assigned.append(store.add(batch))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(batch,)) for batch in batches]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert not errors
        all_ids = np.concatenate(assigned)
        assert len(all_ids) == len(set(all_ids.tolist()))
        assert store.size == 20


class TestModes:

    def test_returns_all_four_modes(self):
        modes = FaissStore.modes()
        assert set(modes.keys()) == {"exact", "fast", "balanced", "memory"}

    def test_values_are_strings(self):
        for description in FaissStore.modes().values():
            assert isinstance(description, str) and len(description) > 0


class TestSaveLoad:

    @pytest.mark.parametrize("mode", ["exact", "fast", "balanced", "memory"])
    def test_roundtrip_size_preserved(self, vecs, tmp_path, mode):
        store = FaissStore.create(dimension=DIM, mode=mode)
        store.add(vecs)
        store.save(str(tmp_path), name=f"store_{mode}")
        loaded = FaissStore.load(str(tmp_path), name=f"store_{mode}")
        assert loaded.size == N

    @pytest.mark.parametrize("mode", ["exact", "fast", "balanced", "memory"])
    def test_roundtrip_next_id_preserved(self, vecs, tmp_path, mode):
        store = FaissStore.create(dimension=DIM, mode=mode)
        store.add(vecs)
        store.save(str(tmp_path), name=f"nid_{mode}")
        loaded = FaissStore.load(str(tmp_path), name=f"nid_{mode}")
        new_ids = loaded.add(vecs[:1])
        assert new_ids[0] == N

    @pytest.mark.parametrize("mode", ["exact", "fast", "balanced", "memory"])
    def test_roundtrip_metadata_preserved(self, vecs, tmp_path, mode):
        store = FaissStore.create(dimension=DIM, mode=mode)
        store.add(vecs)
        store.save(str(tmp_path), name=f"meta_{mode}")
        loaded = FaissStore.load(str(tmp_path), name=f"meta_{mode}")
        assert loaded.mode == mode
        assert loaded.dimension == DIM
        assert loaded.is_trained is True

    def test_roundtrip_search_results_match(self, vecs, query, tmp_path):
        store = FaissStore.create(
            dimension=DIM,
            mode="exact",
            vectornormalize=False,
            metric="l2",
        )
        store.add(vecs)
        before = store.search(query, top_k=TOP_K)
        store.save(str(tmp_path), name="exact_rt")
        loaded = FaissStore.load(str(tmp_path), name="exact_rt")
        after = store.search(query, top_k=TOP_K)
        assert [result["id"] for result in before] == [result["id"] for result in after]

    def test_save_creates_expected_files(self, vecs, tmp_path):
        store = FaissStore.create(dimension=DIM, mode="exact")
        store.add(vecs)
        store.save(str(tmp_path), name="files_test")
        assert (tmp_path / "files_test.faiss").exists()
        assert (tmp_path / "files_testmeta.json").exists()
        assert (tmp_path / "files_test_store.json").exists()

    def test_default_name_is_store(self, vecs, tmp_path):
        subdir = tmp_path / "default_name"
        subdir.mkdir()
        store = FaissStore.create(dimension=DIM, mode="exact")
        store.add(vecs)
        store.save(str(subdir))
        loaded = FaissStore.load(str(subdir))
        assert loaded.size == N
