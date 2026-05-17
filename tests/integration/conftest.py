"""
Integration-test conftest.

Runs AFTER tests/conftest.py (parent), which stubs huggingface_hub at
module level.  We undo that stub here so the real package is used, then
load credentials from .env and set HF_TOKEN for the huggingface_hub client.
"""
import os
import sys
import pathlib

import pytest
from dotenv import load_dotenv


# ── 1. Remove the stub injected by the parent conftest ───────────────────────
#   This must happen before any libs.* module is imported (i.e. before the
#   test module itself is collected), so we do it at module level.
for _mod in list(sys.modules):
    if _mod == "huggingface_hub" or _mod.startswith("huggingface_hub."):
        del sys.modules[_mod]

# Also drop any already-cached libs.* that imported from the stub, so they
# re-import with the real huggingface_hub when the test module loads them.
for _mod in list(sys.modules):
    if _mod.startswith("libs.") or _mod == "libs":
        del sys.modules[_mod]


# ── 2. Load .env and map HUGGINGFACE_API_KEY → HF_TOKEN ──────────────────────
_env_path = pathlib.Path(__file__).parents[2] / ".env"
load_dotenv(_env_path)

_api_key = os.getenv("HUGGINGFACE_API_KEY")
if _api_key and not os.getenv("HF_TOKEN"):
    os.environ["HF_TOKEN"] = _api_key


# ── 3. Fixtures ───────────────────────────────────────────────────────────────
@pytest.fixture(scope="session")
def hf_repo_id() -> str:
    """Dataset repo to use for integration tests.  Must exist on HF Hub."""
    username = os.getenv("HUGGINGFACE_USERNAME")
    if not username:
        pytest.skip("HUGGINGFACE_USERNAME not set in .env")
    return f"{username}/faiss-integration-test"


@pytest.fixture(scope="session", autouse=True)
def ensure_hf_repo(hf_repo_id):
    """Create the HF dataset repo if it doesn't exist yet."""
    from huggingface_hub import create_repo
    create_repo(hf_repo_id, repo_type="dataset", exist_ok=True)
