"""
conftest.py — shared fixtures and sys.modules patching.

Stubs out external I/O dependencies (huggingface_hub) before any
libs.* import so the test suite runs without those packages installed.
"""
import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pytest


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Stub helper
# ─────────────────────────────────────────────────────────────────────────────
def _stub(dotted_name: str):
    """Create a bare ModuleType and register it in sys.modules."""
    mod = types.ModuleType(dotted_name)
    sys.modules[dotted_name] = mod
    return mod


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Patch huggingface_hub (network I/O — not needed in tests)
# ─────────────────────────────────────────────────────────────────────────────
_hf = _stub("huggingface_hub")
_hf.upload_file = MagicMock()
_hf.hf_hub_download = MagicMock()


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Shared test constants
# ─────────────────────────────────────────────────────────────────────────────
DIM = 16        # divisible by m=8 — required for PQ / IVFPQ
N_TRAIN = 200   # auto nlist ≈ 200 // 39 = 5
N_ADD = 40
N_QUERY = 3
TOP_K = 3
SEED = 42


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Session-scoped fixtures  (always copy before mutating)
# ─────────────────────────────────────────────────────────────────────────────
@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(SEED)


@pytest.fixture(scope="session")
def train_vecs(rng):
    """Random float32 matrix for IVF training (N_TRAIN × DIM)."""
    return rng.random((N_TRAIN, DIM)).astype("float32")


@pytest.fixture(scope="session")
def add_vecs(rng):
    """Random float32 matrix to add to indexes (N_ADD × DIM)."""
    return rng.random((N_ADD, DIM)).astype("float32")


@pytest.fixture(scope="session")
def add_ids():
    """Sequential int64 IDs matching add_vecs."""
    return np.arange(N_ADD, dtype="int64")


@pytest.fixture(scope="session")
def query_vecs(rng):
    """Random float32 query matrix (N_QUERY × DIM)."""
    return rng.random((N_QUERY, DIM)).astype("float32")
