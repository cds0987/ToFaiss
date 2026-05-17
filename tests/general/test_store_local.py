"""
test_store_local.py — broader integration tests for FaissStore local workflows.

Focuses on realistic usage patterns:
  - Incremental add across multiple batches, then save/load and continue
  - Full state integrity: size, next_id, search results, is_trained
  - Multiple save/load cycles (save → load → add → save → load)
  - Delete then save/load: deleted vectors must not resurface
  - Search quality: cosine similarity, exact NN, score ordering
  - Two stores in the same directory under different names
  - Mode conflict guardrail: load() raises ValueError when mode mismatches stored mode
  - Overwrite: second save to same path should replace the first
  - All four modes exercised end-to-end with local persistence
  - Large-ish batches (500 vectors) to exercise IVF auto-train at realistic scale
"""
import json
import os

import numpy as np
import pytest

from libs.store import FaissStore

# ── constants ─────────────────────────────────────────────────────────────────
DIM = 32          # larger than unit tests for more realistic distances
SMALL = 50        # first batch
MEDIUM = 100      # second batch
LARGE = 500       # stress batch for IVF
TOP_K = 5
SEED = 99


# ── module-scoped fixtures ────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(SEED)


@pytest.fixture(scope="module")
def small_vecs(rng):
    return rng.random((SMALL, DIM)).astype("float32")


@pytest.fixture(scope="module")
def medium_vecs(rng):
    return rng.random((MEDIUM, DIM)).astype("float32")


@pytest.fixture(scope="module")
def large_vecs(rng):
    return rng.random((LARGE, DIM)).astype("float32")


@pytest.fixture(scope="module")
def query(rng):
    return rng.random((DIM,)).astype("float32")


@pytest.fixture(scope="module")
def queries(rng):
    return rng.random((5, DIM)).astype("float32")


# ── helper ────────────────────────────────────────────────────────────────────

def _save_and_reload(store: FaissStore, directory: str, name: str) -> FaissStore:
    store.save(directory, name)
    return FaissStore.load(directory, name)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Incremental add → save → load → continue adding
# ─────────────────────────────────────────────────────────────────────────────

class TestIncrementalBuild:

    def test_add_two_batches_then_save_load(self, small_vecs, medium_vecs, query, tmp_path):
        store = FaissStore.create(dimension=DIM, mode="exact", vectornormalize=False, metric="l2")
        ids1 = store.add(small_vecs)
        ids2 = store.add(medium_vecs)

        assert ids1[0] == 0 and ids1[-1] == SMALL - 1
        assert ids2[0] == SMALL and ids2[-1] == SMALL + MEDIUM - 1
        assert store.size == SMALL + MEDIUM

        loaded = _save_and_reload(store, str(tmp_path), "incremental")

        assert loaded.size == SMALL + MEDIUM
        assert loaded._next_id == SMALL + MEDIUM

    def test_continue_adding_after_load(self, small_vecs, medium_vecs, query, tmp_path):
        store = FaissStore.create(dimension=DIM, mode="exact", vectornormalize=False, metric="l2")
        store.add(small_vecs)
        loaded = _save_and_reload(store, str(tmp_path), "continue_add")

        ids_new = loaded.add(medium_vecs)
        assert ids_new[0] == SMALL              # continues from where original left off
        assert ids_new[-1] == SMALL + MEDIUM - 1
        assert loaded.size == SMALL + MEDIUM

    def test_search_after_continued_add(self, small_vecs, medium_vecs, query, tmp_path):
        store = FaissStore.create(dimension=DIM, mode="exact", vectornormalize=False, metric="l2")
        store.add(small_vecs)
        loaded = _save_and_reload(store, str(tmp_path), "search_continue")
        loaded.add(medium_vecs)

        results = loaded.search(query, top_k=TOP_K)
        assert len(results) == TOP_K
        all_ids = {r["id"] for r in results}
        assert all_ids.issubset(set(range(SMALL + MEDIUM)))

    def test_three_batch_accumulation(self, small_vecs, medium_vecs, rng, tmp_path):
        extra = rng.random((20, DIM)).astype("float32")
        store = FaissStore.create(dimension=DIM, mode="fast")
        store.add(small_vecs)
        store.add(medium_vecs)
        store.add(extra)
        assert store.size == SMALL + MEDIUM + 20

        loaded = _save_and_reload(store, str(tmp_path), "three_batch")
        assert loaded.size == SMALL + MEDIUM + 20
        assert loaded._next_id == SMALL + MEDIUM + 20


# ─────────────────────────────────────────────────────────────────────────────
# 2. Multiple save/load cycles
# ─────────────────────────────────────────────────────────────────────────────

class TestMultipleSaveLoadCycles:

    def test_save_load_save_load(self, small_vecs, medium_vecs, query, tmp_path):
        store = FaissStore.create(dimension=DIM, mode="exact", vectornormalize=False, metric="l2")
        store.add(small_vecs)

        # cycle 1
        s1 = _save_and_reload(store, str(tmp_path), "cycle")
        assert s1.size == SMALL

        # add more, cycle 2
        s1.add(medium_vecs)
        s2 = _save_and_reload(s1, str(tmp_path), "cycle")   # overwrite same name

        assert s2.size == SMALL + MEDIUM
        assert s2._next_id == SMALL + MEDIUM

    def test_search_consistent_across_cycles(self, small_vecs, query, tmp_path):
        store = FaissStore.create(dimension=DIM, mode="exact", vectornormalize=False, metric="l2")
        store.add(small_vecs)
        before = store.search(query, top_k=TOP_K)

        s1 = _save_and_reload(store, str(tmp_path), "consistent1")
        after1 = s1.search(query, top_k=TOP_K)

        s2 = _save_and_reload(s1, str(tmp_path), "consistent1")
        after2 = s2.search(query, top_k=TOP_K)

        assert [r["id"] for r in before] == [r["id"] for r in after1]
        assert [r["id"] for r in after1] == [r["id"] for r in after2]

    def test_overwrite_replaces_old_data(self, small_vecs, medium_vecs, query, tmp_path):
        store_v1 = FaissStore.create(dimension=DIM, mode="fast")
        store_v1.add(small_vecs)
        store_v1.save(str(tmp_path), "overwrite")

        store_v2 = FaissStore.create(dimension=DIM, mode="fast")
        store_v2.add(medium_vecs)
        store_v2.save(str(tmp_path), "overwrite")   # same name — overwrites

        loaded = FaissStore.load(str(tmp_path), "overwrite")
        assert loaded.size == MEDIUM   # v2, not v1


# ─────────────────────────────────────────────────────────────────────────────
# 3. Delete then save/load
# ─────────────────────────────────────────────────────────────────────────────

class TestDeletePersistence:

    def test_deleted_ids_absent_after_reload(self, small_vecs, query, tmp_path):
        store = FaissStore.create(dimension=DIM, mode="exact", vectornormalize=False, metric="l2")
        store.add(small_vecs)
        store.delete([0, 1, 2])
        assert store.size == SMALL - 3

        loaded = _save_and_reload(store, str(tmp_path), "del_persist")
        assert loaded.size == SMALL - 3

        results = loaded.search(query, top_k=TOP_K)
        returned_ids = {r["id"] for r in results}
        assert 0 not in returned_ids
        assert 1 not in returned_ids
        assert 2 not in returned_ids

    def test_delete_half_then_reload_search(self, small_vecs, query, tmp_path):
        store = FaissStore.create(dimension=DIM, mode="exact", vectornormalize=False, metric="l2")
        store.add(small_vecs)
        delete_ids = list(range(0, SMALL, 2))    # every even ID
        store.delete(delete_ids)
        expected_size = SMALL - len(delete_ids)

        loaded = _save_and_reload(store, str(tmp_path), "del_half")
        assert loaded.size == expected_size

        results = loaded.search(query, top_k=min(TOP_K, expected_size))
        for r in results:
            assert r["id"] % 2 == 1              # only odd IDs should remain

    def test_add_after_delete_and_reload(self, small_vecs, medium_vecs, tmp_path):
        store = FaissStore.create(dimension=DIM, mode="exact", vectornormalize=False, metric="l2")
        store.add(small_vecs)
        store.delete([0, 1])

        loaded = _save_and_reload(store, str(tmp_path), "add_after_del")
        new_ids = loaded.add(medium_vecs[:5])

        # new IDs continue from SMALL, not reusing 0 or 1
        assert new_ids[0] == SMALL
        assert loaded.size == (SMALL - 2) + 5

    def test_fast_mode_delete_persists_after_reload(self, small_vecs, tmp_path):
        store = FaissStore.create(dimension=DIM, mode="fast")
        store.add(small_vecs)
        store.delete([0, 1, 2])

        loaded = _save_and_reload(store, str(tmp_path), "fast_del_persist")
        assert loaded.size == SMALL - 3

        results = loaded.search(small_vecs[3], top_k=10)
        returned_ids = {r["id"] for r in results}
        assert returned_ids.isdisjoint({0, 1, 2})


# ─────────────────────────────────────────────────────────────────────────────
# 4. Search quality
# ─────────────────────────────────────────────────────────────────────────────

class TestSearchQuality:

    def test_exact_mode_nn_is_correct_l2(self, small_vecs):
        store = FaissStore.create(dimension=DIM, mode="exact", vectornormalize=False, metric="l2")
        store.add(small_vecs)
        # query == stored[7] → nearest neighbour must be ID 7, distance 0
        results = store.search(small_vecs[7], top_k=1)
        assert results[0]["id"] == 7
        assert results[0]["score"] == pytest.approx(0.0, abs=1e-4)

    def test_exact_mode_nn_is_correct_cosine(self, small_vecs):
        store = FaissStore.create(dimension=DIM, mode="exact", vectornormalize=True)
        store.add(small_vecs)
        # after L2-normalisation, IP of a vector with itself == 1.0
        results = store.search(small_vecs[3], top_k=1)
        assert results[0]["id"] == 3
        assert results[0]["score"] == pytest.approx(1.0, abs=1e-4)

    def test_scores_strictly_ordered(self, small_vecs, query):
        store = FaissStore.create(dimension=DIM, mode="exact")
        store.add(small_vecs)
        results = store.search(query, top_k=10)
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_no_duplicate_ids_in_results(self, small_vecs, query):
        store = FaissStore.create(dimension=DIM, mode="exact")
        store.add(small_vecs)
        results = store.search(query, top_k=20)
        ids = [r["id"] for r in results]
        assert len(ids) == len(set(ids))

    def test_batch_query_covers_all_query_indices(self, small_vecs, queries):
        store = FaissStore.create(dimension=DIM, mode="exact")
        store.add(small_vecs)
        results = store.search(queries, top_k=3)
        found_indices = {r["query_idx"] for r in results}
        assert found_indices == set(range(len(queries)))

    def test_search_quality_preserved_after_save_load(self, small_vecs, tmp_path):
        store = FaissStore.create(dimension=DIM, mode="exact", vectornormalize=False, metric="l2")
        store.add(small_vecs)
        # pick a known stored vector as query
        q = small_vecs[10].copy()
        before = store.search(q, top_k=3)

        loaded = _save_and_reload(store, str(tmp_path), "quality_rt")
        after = loaded.search(q, top_k=3)

        assert [r["id"] for r in before] == [r["id"] for r in after]
        for b, a in zip(before, after):
            assert b["score"] == pytest.approx(a["score"], abs=1e-5)

    def test_top_k_greater_than_size_is_clamped(self, small_vecs, query):
        store = FaissStore.create(dimension=DIM, mode="exact")
        store.add(small_vecs[:3])
        results = store.search(query, top_k=100)   # ask for more than stored
        assert len(results) == 3


# ─────────────────────────────────────────────────────────────────────────────
# 5. All four modes — end-to-end local persistence
# ─────────────────────────────────────────────────────────────────────────────

class TestAllModesLocalPersistence:

    @pytest.mark.parametrize("mode", ["exact", "fast", "balanced", "memory"])
    def test_full_workflow(self, large_vecs, query, tmp_path, mode):
        """create → add → search → save → load → search again, results match."""
        kwargs = {"metric": "l2", "vectornormalize": False} if mode == "exact" else {}
        store = FaissStore.create(dimension=DIM, mode=mode, **kwargs)
        store.add(large_vecs)

        before = store.search(query, top_k=TOP_K)
        assert len(before) == TOP_K

        loaded = _save_and_reload(store, str(tmp_path), f"full_{mode}")

        assert loaded.size == LARGE
        assert loaded.mode == mode
        assert loaded.dimension == DIM
        assert loaded.is_trained is True

        after = loaded.search(query, top_k=TOP_K)
        assert len(after) == TOP_K
        # top-1 should match (ANN modes may differ in lower ranks)
        assert before[0]["id"] == after[0]["id"]

    @pytest.mark.parametrize("mode", ["exact", "fast", "balanced", "memory"])
    def test_files_exist_after_save(self, small_vecs, tmp_path, mode):
        store = FaissStore.create(dimension=DIM, mode=mode)
        store.add(small_vecs)
        name = f"files_{mode}"
        store.save(str(tmp_path), name)

        assert os.path.isfile(os.path.join(str(tmp_path), f"{name}.faiss"))
        assert os.path.isfile(os.path.join(str(tmp_path), f"{name}meta.json"))
        assert os.path.isfile(os.path.join(str(tmp_path), f"{name}_store.json"))

    @pytest.mark.parametrize("mode", ["balanced", "memory"])
    def test_ivf_modes_auto_train_with_large_batch(self, large_vecs, query, mode):
        store = FaissStore.create(dimension=DIM, mode=mode)
        assert store.is_trained is False
        store.add(large_vecs)
        assert store.is_trained is True
        assert store.size == LARGE
        results = store.search(query, top_k=TOP_K)
        assert len(results) == TOP_K


# ─────────────────────────────────────────────────────────────────────────────
# 6. Two stores in same directory
# ─────────────────────────────────────────────────────────────────────────────

class TestMultipleStoresInDirectory:

    def test_two_stores_coexist(self, small_vecs, medium_vecs, query, tmp_path):
        store_a = FaissStore.create(dimension=DIM, mode="exact", vectornormalize=False, metric="l2")
        store_a.add(small_vecs)

        store_b = FaissStore.create(dimension=DIM, mode="fast")
        store_b.add(medium_vecs)

        store_a.save(str(tmp_path), "store_a")
        store_b.save(str(tmp_path), "store_b")

        loaded_a = FaissStore.load(str(tmp_path), "store_a")
        loaded_b = FaissStore.load(str(tmp_path), "store_b")

        assert loaded_a.size == SMALL
        assert loaded_b.size == MEDIUM
        assert loaded_a.mode == "exact"
        assert loaded_b.mode == "fast"

    def test_stores_dont_interfere(self, small_vecs, medium_vecs, query, tmp_path):
        store_a = FaissStore.create(dimension=DIM, mode="exact", vectornormalize=False, metric="l2")
        store_a.add(small_vecs)

        store_b = FaissStore.create(dimension=DIM, mode="exact", vectornormalize=False, metric="l2")
        store_b.add(medium_vecs)

        store_a.save(str(tmp_path), "no_interfere_a")
        store_b.save(str(tmp_path), "no_interfere_b")

        la = FaissStore.load(str(tmp_path), "no_interfere_a")
        lb = FaissStore.load(str(tmp_path), "no_interfere_b")

        # IDs in a are 0..SMALL-1, IDs in b are 0..MEDIUM-1 (independent counters)
        res_a = la.search(query, top_k=1)
        res_b = lb.search(query, top_k=1)

        # both return valid IDs — results come from their respective indexes
        assert 0 <= res_a[0]["id"] < SMALL
        assert 0 <= res_b[0]["id"] < MEDIUM


# ─────────────────────────────────────────────────────────────────────────────
# 7. Store metadata JSON content
# ─────────────────────────────────────────────────────────────────────────────

class TestStoreMetaJSON:

    def test_meta_json_fields(self, small_vecs, tmp_path):
        store = FaissStore.create(dimension=DIM, mode="balanced")
        store.add(small_vecs)
        store.save(str(tmp_path), "meta_check")

        meta_path = os.path.join(str(tmp_path), "meta_check_store.json")
        with open(meta_path) as f:
            meta = json.load(f)

        assert meta["mode"] == "balanced"
        assert meta["dimension"] == DIM
        assert meta["next_id"] == SMALL

    def test_meta_json_next_id_updates_after_more_adds(self, small_vecs, medium_vecs, tmp_path):
        store = FaissStore.create(dimension=DIM, mode="fast")
        store.add(small_vecs)
        store.save(str(tmp_path), "meta_nid_1")
        store.add(medium_vecs)
        store.save(str(tmp_path), "meta_nid_2")

        with open(os.path.join(str(tmp_path), "meta_nid_1_store.json")) as f:
            m1 = json.load(f)
        with open(os.path.join(str(tmp_path), "meta_nid_2_store.json")) as f:
            m2 = json.load(f)

        assert m1["next_id"] == SMALL
        assert m2["next_id"] == SMALL + MEDIUM


# ─────────────────────────────────────────────────────────────────────────────
# 8. HNSW-specific kwargs forwarded
# ─────────────────────────────────────────────────────────────────────────────

class TestKwargsForwarding:

    def test_hnsw_custom_M(self, small_vecs, query):
        store = FaissStore.create(dimension=DIM, mode="fast", M=64)
        store.add(small_vecs)
        results = store.search(query, top_k=TOP_K)
        assert len(results) == TOP_K

    def test_hnsw_custom_efConstruction(self, small_vecs, query):
        store = FaissStore.create(dimension=DIM, mode="fast", efConstruction=400)
        store.add(small_vecs)
        results = store.search(query, top_k=TOP_K)
        assert len(results) == TOP_K

    def test_kwargs_do_not_break_save_load(self, small_vecs, query, tmp_path):
        store = FaissStore.create(dimension=DIM, mode="fast", M=48, efConstruction=300)
        store.add(small_vecs)
        loaded = _save_and_reload(store, str(tmp_path), "kwargs_rt")
        results = loaded.search(query, top_k=TOP_K)
        assert len(results) == TOP_K


# ─────────────────────────────────────────────────────────────────────────────
# 9. Mode conflict guardrail
# ─────────────────────────────────────────────────────────────────────────────

class TestModeConflictGuardrail:

    @pytest.mark.parametrize("saved_mode,wrong_mode", [
        ("fast",     "exact"),
        ("fast",     "balanced"),
        ("fast",     "memory"),
        ("exact",    "fast"),
        ("balanced", "fast"),
        ("balanced", "memory"),
        ("memory",   "balanced"),
    ])
    def test_raises_on_mode_mismatch(self, small_vecs, tmp_path, saved_mode, wrong_mode):
        store = FaissStore.create(dimension=DIM, mode=saved_mode)
        store.add(small_vecs)
        store.save(str(tmp_path), f"conflict_{saved_mode}_{wrong_mode}")

        with pytest.raises(ValueError, match="Mode conflict"):
            FaissStore.load(
                str(tmp_path),
                f"conflict_{saved_mode}_{wrong_mode}",
                mode=wrong_mode,
            )

    def test_error_message_names_both_modes(self, small_vecs, tmp_path):
        store = FaissStore.create(dimension=DIM, mode="fast")
        store.add(small_vecs)
        store.save(str(tmp_path), "msg_check")

        with pytest.raises(ValueError) as exc_info:
            FaissStore.load(str(tmp_path), "msg_check", mode="balanced")

        msg = str(exc_info.value)
        assert "fast" in msg
        assert "balanced" in msg

    def test_correct_mode_does_not_raise(self, small_vecs, tmp_path):
        store = FaissStore.create(dimension=DIM, mode="fast")
        store.add(small_vecs)
        store.save(str(tmp_path), "correct_mode")

        loaded = FaissStore.load(str(tmp_path), "correct_mode", mode="fast")
        assert loaded.mode == "fast"
        assert loaded.size == SMALL

    def test_no_mode_arg_always_succeeds(self, small_vecs, tmp_path):
        """Omitting mode entirely never raises — loads whatever was saved."""
        for saved_mode in ("exact", "fast", "balanced", "memory"):
            store = FaissStore.create(dimension=DIM, mode=saved_mode)
            store.add(small_vecs)
            store.save(str(tmp_path), f"no_mode_{saved_mode}")
            loaded = FaissStore.load(str(tmp_path), f"no_mode_{saved_mode}")
            assert loaded.mode == saved_mode
