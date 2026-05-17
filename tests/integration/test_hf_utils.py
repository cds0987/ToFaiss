"""
Integration tests for save_faiss_hf / load_faiss_hf against the real
HuggingFace Hub.  Requires .env with HUGGINGFACE_API_KEY and
HUGGINGFACE_USERNAME.
"""
import numpy as np
import pytest
import faiss

pytestmark = pytest.mark.hf

from libs.utils import save_faiss_hf, load_faiss_hf

DIM = 16
N = 40
SEED = 42


@pytest.fixture(scope="module")
def flat_index():
    rng = np.random.default_rng(SEED)
    vecs = rng.random((N, DIM)).astype("float32")
    idx = faiss.IndexFlatL2(DIM)
    idx.add(vecs)
    return idx, vecs


class TestSaveFaissHF:
    def test_save_returns_repo_path(self, flat_index, hf_repo_id):
        idx, _ = flat_index
        result = save_faiss_hf(idx, hf_repo_id, "test_flat")
        assert result == f"{hf_repo_id}/test_flat.faiss"

    def test_save_overwrite_does_not_raise(self, flat_index, hf_repo_id):
        idx, _ = flat_index
        save_faiss_hf(idx, hf_repo_id, "test_flat")  # second upload
        save_faiss_hf(idx, hf_repo_id, "test_flat")  # overwrite — should be fine


class TestLoadFaissHF:
    @pytest.fixture(autouse=True)
    def upload_first(self, flat_index, hf_repo_id):
        """Ensure the file exists on HF before each load test."""
        idx, _ = flat_index
        save_faiss_hf(idx, hf_repo_id, "test_flat")

    def test_load_returns_index(self, hf_repo_id):
        loaded = load_faiss_hf(hf_repo_id, "test_flat.faiss")
        assert isinstance(loaded, faiss.Index)

    def test_load_ntotal_matches(self, flat_index, hf_repo_id):
        _, vecs = flat_index
        loaded = load_faiss_hf(hf_repo_id, "test_flat.faiss")
        assert loaded.ntotal == len(vecs)

    def test_load_search_matches_original(self, flat_index, hf_repo_id):
        idx, vecs = flat_index
        loaded = load_faiss_hf(hf_repo_id, "test_flat.faiss")

        query = vecs[:3]
        D_orig, I_orig = idx.search(query, k=5)
        D_load, I_load = loaded.search(query, k=5)

        np.testing.assert_array_equal(I_orig, I_load)
        np.testing.assert_allclose(D_orig, D_load, rtol=1e-5)

    def test_load_nonexistent_raises(self, hf_repo_id):
        with pytest.raises(Exception):
            load_faiss_hf(hf_repo_id, "does_not_exist.faiss")


class TestRoundTrip:
    """Upload then download, verify data integrity end-to-end."""

    def test_ivfflat_roundtrip(self, hf_repo_id):
        rng = np.random.default_rng(SEED + 1)
        train_vecs = rng.random((200, DIM)).astype("float32")
        add_vecs = rng.random((40, DIM)).astype("float32")

        quantizer = faiss.IndexFlatL2(DIM)
        idx = faiss.IndexIVFFlat(quantizer, DIM, 5)
        idx.train(train_vecs)
        idx.add(add_vecs)

        save_faiss_hf(idx, hf_repo_id, "test_ivfflat")
        loaded = load_faiss_hf(hf_repo_id, "test_ivfflat.faiss")

        assert loaded.ntotal == idx.ntotal

        query = add_vecs[:3]
        idx.nprobe = 3
        loaded.nprobe = 3
        _, I_orig = idx.search(query, k=5)
        _, I_load = loaded.search(query, k=5)
        np.testing.assert_array_equal(I_orig, I_load)
