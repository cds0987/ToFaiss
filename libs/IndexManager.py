import threading
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np

from .base import FaissIndex


class IndexManager:
    """
    Thread-safe container for a live-serving FAISS index with atomic hot-swap.

    Typical production lifecycle
    ----------------------------
    1. Load v1 and start serving:
           mgr = IndexManager.from_local("/data", "index_v1")

    2. Build v2 offline (separate process / thread):
           new_index = IndexIVFFlat(...)
           new_index.train(vecs)
           new_index.add(ids, vecs)

    3. Swap without downtime:
           old = mgr.swap(new_index)
           # In-flight searches on old complete normally.
           # New searches immediately use new_index.

    Thread safety
    -------------
    - swap() is serialised by an internal Lock.
    - search() / async_search() capture a reference to self._index before
      calling into it; a concurrent swap() does not affect an in-flight search.
    - The underlying FaissIndex uses _RWLock so concurrent searches are
      parallel and writes (add/delete) are exclusive.
    """

    def __init__(self, index: Optional[FaissIndex] = None):
        self._index: Optional[FaissIndex] = index
        self._swap_lock = threading.Lock()

    # ── index access ──────────────────────────────────────────────────────────

    @property
    def index(self) -> Optional[FaissIndex]:
        return self._index

    def ntotal(self) -> int:
        idx = self._index
        return idx.ntotal() if idx is not None else 0

    # ── hot-swap ──────────────────────────────────────────────────────────────

    def swap(self, new_index: FaissIndex) -> Optional[FaissIndex]:
        """
        Atomically replace the current index. Returns the old index.
        In-flight searches on the old index complete normally.
        """
        with self._swap_lock:
            old = self._index
            self._index = new_index
        return old

    # ── search pass-through ───────────────────────────────────────────────────

    def _get_index(self) -> FaissIndex:
        idx = self._index
        if idx is None:
            raise RuntimeError("IndexManager has no index loaded.")
        return idx

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        idx = self._get_index()  # capture reference before any swap
        return idx.search(query_vector, top_k)

    async def async_search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        idx = self._get_index()  # capture reference before any swap
        return await idx.async_search(query_vector, top_k)

    # ── factory loaders ───────────────────────────────────────────────────────

    @classmethod
    def from_local(cls, directory: str, filename: str) -> "IndexManager":
        """Load index + metadata from the local filesystem."""
        from .load import load_faiss_index
        index = load_faiss_index(
            directoryidx=directory, fileidx=filename,
            directorymeta=directory, filemeta=filename,
        )
        return cls(index)

    @classmethod
    def from_hf(cls, repo_id: str, filename: str) -> "IndexManager":
        """Load index + metadata from a HuggingFace Hub dataset repo."""
        from .load import load_faiss_index
        index = load_faiss_index(
            directoryidx=repo_id, fileidx=filename,
            directorymeta=repo_id, filemeta=filename,
        )
        return cls(index)

    @classmethod
    def from_config(cls, source: Union[str, Path, dict]) -> "IndexManager":
        """
        Instantiate an (untrained) index from a config file or dict.
        Call index.train() and index.add() before serving.
        """
        from .config import FaissConfig
        if isinstance(source, dict):
            config = FaissConfig.from_dict(source)
        else:
            path = Path(source)
            if path.suffix in (".yaml", ".yml"):
                config = FaissConfig.from_yaml(source)
            else:
                config = FaissConfig.from_json(source)
        return cls(config.build())

    # ── convenience ───────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        idx = self._index
        if idx is None:
            return "IndexManager(empty)"
        return f"IndexManager({type(idx).__name__}, ntotal={idx.ntotal()})"
