"""
test_store_hf.py — FaissStore integration tests against the real HuggingFace Hub.

Requires .env with HUGGINGFACE_API_KEY and HUGGINGFACE_USERNAME.
All tests are skipped automatically when credentials are absent.

Covers:
  - save_hf(): uploads all three files, overwrite does not raise
  - load_hf(): size, mode, dimension, next_id, is_trained restored correctly
  - Roundtrip search: top-1 result matches before and after upload/download
  - Incremental: add more vectors after load_hf, IDs continue from next_id
  - Mode conflict guardrail on load_hf
  - All four modes end-to-end via HF
"""
import numpy as np
import pytest

from libs.store import FaissStore

pytestmark = pytest.mark.hf

DIM = 16
N = 40
TOP_K = 5
SEED = 77


# ── fixtures ─────────────────────────────────────────────────────────────────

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
def extra_vecs(rng):
    return rng.random((10, DIM)).astype("float32")


# ── helpers ───────────────────────────────────────────────────────────────────

def _hf_roundtrip(store: FaissStore, repo_id: str, name: str) -> FaissStore:
    store.save_hf(repo_id, name)
    return FaissStore.load_hf(repo_id, name)


# ── save_hf() ─────────────────────────────────────────────────────────────────

class TestSaveHF:

    def test_save_does_not_raise(self, vecs, hf_repo_id):
        store = FaissStore.create(dimension=DIM, mode="fast")
        store.add(vecs)
        store.save_hf(hf_repo_id, "store_save_test")

    def test_save_overwrite_does_not_raise(self, vecs, hf_repo_id):
        store = FaissStore.create(dimension=DIM, mode="fast")
        store.add(vecs)
        store.save_hf(hf_repo_id, "store_overwrite")
        store.save_hf(hf_repo_id, "store_overwrite")   # second upload — must not raise


# ── load_hf() ─────────────────────────────────────────────────────────────────

class TestLoadHF:

    def test_size_restored(self, vecs, hf_repo_id):
        store = FaissStore.create(dimension=DIM, mode="fast")
        store.add(vecs)
        loaded = _hf_roundtrip(store, hf_repo_id, "store_size")
        assert loaded.size == N

    def test_mode_restored(self, vecs, hf_repo_id):
        store = FaissStore.create(dimension=DIM, mode="exact")
        store.add(vecs)
        loaded = _hf_roundtrip(store, hf_repo_id, "store_mode")
        assert loaded.mode == "exact"

    def test_dimension_restored(self, vecs, hf_repo_id):
        store = FaissStore.create(dimension=DIM, mode="fast")
        store.add(vecs)
        loaded = _hf_roundtrip(store, hf_repo_id, "store_dim")
        assert loaded.dimension == DIM

    def test_next_id_restored(self, vecs, hf_repo_id):
        store = FaissStore.create(dimension=DIM, mode="fast")
        store.add(vecs)
        loaded = _hf_roundtrip(store, hf_repo_id, "store_nid")
        assert loaded._next_id == N

    def test_is_trained_true_after_load(self, vecs, hf_repo_id):
        store = FaissStore.create(dimension=DIM, mode="balanced")
        store.add(vecs)
        loaded = _hf_roundtrip(store, hf_repo_id, "store_trained")
        assert loaded.is_trained is True

    def test_load_nonexistent_raises(self, hf_repo_id):
        with pytest.raises(Exception):
            FaissStore.load_hf(hf_repo_id, "does_not_exist_xyz")


# ── search after load_hf ──────────────────────────────────────────────────────

class TestSearchAfterLoadHF:

    def test_search_returns_results(self, vecs, query, hf_repo_id):
        store = FaissStore.create(dimension=DIM, mode="fast")
        store.add(vecs)
        loaded = _hf_roundtrip(store, hf_repo_id, "store_search")
        results = loaded.search(query, top_k=TOP_K)
        assert len(results) == TOP_K

    def test_top1_matches_before_and_after_upload(self, vecs, query, hf_repo_id):
        store = FaissStore.create(dimension=DIM, mode="exact", vectornormalize=False, metric="l2")
        store.add(vecs)
        before = store.search(query, top_k=1)

        loaded = _hf_roundtrip(store, hf_repo_id, "store_top1")
        after = loaded.search(query, top_k=1)

        assert before[0]["id"] == after[0]["id"]

    def test_scores_sorted_descending_after_load(self, vecs, query, hf_repo_id):
        store = FaissStore.create(dimension=DIM, mode="fast")
        store.add(vecs)
        loaded = _hf_roundtrip(store, hf_repo_id, "store_sorted")
        results = loaded.search(query, top_k=TOP_K)
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_exact_nn_after_hf_roundtrip(self, vecs, hf_repo_id):
        store = FaissStore.create(dimension=DIM, mode="exact", vectornormalize=False, metric="l2")
        store.add(vecs)
        loaded = _hf_roundtrip(store, hf_repo_id, "store_exact_nn")
        results = loaded.search(vecs[5], top_k=1)
        assert results[0]["id"] == 5
        assert results[0]["score"] == pytest.approx(0.0, abs=1e-4)


# ── incremental add after load_hf ─────────────────────────────────────────────

class TestIncrementalAfterLoadHF:

    def test_ids_continue_from_next_id(self, vecs, extra_vecs, hf_repo_id):
        store = FaissStore.create(dimension=DIM, mode="fast")
        store.add(vecs)
        loaded = _hf_roundtrip(store, hf_repo_id, "store_incr")
        new_ids = loaded.add(extra_vecs)
        assert new_ids[0] == N
        assert new_ids[-1] == N + len(extra_vecs) - 1

    def test_size_grows_after_add_post_load(self, vecs, extra_vecs, hf_repo_id):
        store = FaissStore.create(dimension=DIM, mode="fast")
        store.add(vecs)
        loaded = _hf_roundtrip(store, hf_repo_id, "store_incr_size")
        loaded.add(extra_vecs)
        assert loaded.size == N + len(extra_vecs)

    def test_search_finds_newly_added_ids(self, vecs, extra_vecs, hf_repo_id):
        store = FaissStore.create(dimension=DIM, mode="fast")
        store.add(vecs)
        loaded = _hf_roundtrip(store, hf_repo_id, "store_incr_search")
        loaded.add(extra_vecs)

        # query with one of the newly added vectors — it should appear in results
        new_q = extra_vecs[0]
        results = loaded.search(new_q, top_k=5)
        returned_ids = {r["id"] for r in results}
        assert N in returned_ids   # ID N is extra_vecs[0]


# ── mode conflict guardrail on load_hf ───────────────────────────────────────

class TestModeConflictHF:

    def test_raises_on_mode_mismatch(self, vecs, hf_repo_id):
        store = FaissStore.create(dimension=DIM, mode="fast")
        store.add(vecs)
        store.save_hf(hf_repo_id, "store_conflict")

        with pytest.raises(ValueError, match="Mode conflict"):
            FaissStore.load_hf(hf_repo_id, "store_conflict", mode="balanced")

    def test_error_message_names_both_modes(self, vecs, hf_repo_id):
        store = FaissStore.create(dimension=DIM, mode="fast")
        store.add(vecs)
        store.save_hf(hf_repo_id, "store_conflict_msg")

        with pytest.raises(ValueError) as exc_info:
            FaissStore.load_hf(hf_repo_id, "store_conflict_msg", mode="exact")

        msg = str(exc_info.value)
        assert "fast" in msg
        assert "exact" in msg

    def test_correct_mode_passes(self, vecs, hf_repo_id):
        store = FaissStore.create(dimension=DIM, mode="fast")
        store.add(vecs)
        store.save_hf(hf_repo_id, "store_correct_mode")

        loaded = FaissStore.load_hf(hf_repo_id, "store_correct_mode", mode="fast")
        assert loaded.mode == "fast"

    def test_no_mode_arg_always_passes(self, vecs, hf_repo_id):
        store = FaissStore.create(dimension=DIM, mode="balanced")
        store.add(vecs)
        store.save_hf(hf_repo_id, "store_no_mode")

        loaded = FaissStore.load_hf(hf_repo_id, "store_no_mode")
        assert loaded.mode == "balanced"


# ── all four modes end-to-end via HF ─────────────────────────────────────────

class TestAllModesHF:

    @pytest.mark.parametrize("mode", ["exact", "fast", "balanced", "memory"])
    def test_full_hf_workflow(self, vecs, query, hf_repo_id, mode):
        """create → add → save_hf → load_hf → search, top-1 matches."""
        kwargs = {"metric": "l2", "vectornormalize": False} if mode == "exact" else {}
        store = FaissStore.create(dimension=DIM, mode=mode, **kwargs)
        store.add(vecs)
        before = store.search(query, top_k=1)

        loaded = _hf_roundtrip(store, hf_repo_id, f"store_mode_{mode}")
        after = loaded.search(query, top_k=1)

        assert loaded.size == N
        assert loaded.mode == mode
        assert before[0]["id"] == after[0]["id"]
