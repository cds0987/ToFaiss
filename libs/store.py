"""
store.py - developer-friendly high-level wrapper around ToFaiss indexes.

Hides the train -> add -> search ceremony behind a simple API and auto-assigns
vector IDs so callers never have to manage them.

    store = FaissStore.create(dimension=768, mode="fast")
    store.add(vectors)
    results = store.search(query, top_k=5)
    store.save("./my_store")

    store2 = FaissStore.load("./my_store")
"""

import json
import logging
import os
import tempfile
import threading
from typing import Dict, List, Optional, Union

import faiss
import numpy as np

from .config import FaissConfig
from .load import load_faiss_index

logger = logging.getLogger(__name__)


_MODE_CONFIGS: Dict[str, dict] = {
    "exact": {
        "index_type": "IndexFlat",
        "description": (
            "Brute-force exact search. Perfect recall. "
            "Best for small datasets (< 100k) or generating ground truth."
        ),
    },
    "fast": {
        "index_type": "IndexHNSW",
        "description": (
            "Graph-based approximate search. Lowest latency, high recall. "
            "Uses more memory than IVF variants. No training required."
        ),
    },
    "balanced": {
        "index_type": "IndexIVFFlat",
        "description": (
            "IVF with flat storage. Good speed/recall tradeoff. "
            "Recommended for 100k-10M vectors. Requires training."
        ),
    },
    "memory": {
        "index_type": "IndexIVFSQ",
        "description": (
            "IVF with 8-bit scalar quantization. Smallest memory footprint. "
            "Good for very large datasets where RAM is constrained."
        ),
    },
}

_IVF_MODES = {"balanced", "memory"}
_STORE_META_SUFFIX = "_store.json"


class FaissStore:
    """
    High-level, dev-friendly wrapper around ToFaiss FAISS indexes.

    Create via FaissStore.create() or FaissStore.load().
    Do not call __init__ directly.
    """

    def __init__(
        self,
        index,
        mode: str,
        dimension: int,
        next_id: int = 0,
        trained: bool = False,
    ):
        self._index = index
        self._mode = mode
        self._dimension = dimension
        self._next_id = next_id
        self._trained = trained
        self._state_lock = threading.RLock()

    @classmethod
    def create(
        cls,
        dimension: int,
        mode: str = "fast",
        vectornormalize: bool = True,
        **kwargs,
    ) -> "FaissStore":
        if mode not in _MODE_CONFIGS:
            raise ValueError(
                f"Unknown mode {mode!r}. "
                f"Available: {sorted(_MODE_CONFIGS)}. "
                f"Call FaissStore.modes() for descriptions."
            )

        cfg = FaissConfig({
            "index_type": _MODE_CONFIGS[mode]["index_type"],
            "dimension": dimension,
            "vectornormalize": vectornormalize,
            **kwargs,
        })
        index = cfg.build()
        trained = mode not in _IVF_MODES

        logger.info("FaissStore created: mode=%s, dimension=%d", mode, dimension)
        return cls(index, mode, dimension, next_id=0, trained=trained)

    def add(self, vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, dtype="float32")
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.ndim != 2:
            raise ValueError(f"vectors must be 1-D or 2-D, got shape {vectors.shape}")

        with self._state_lock:
            n = len(vectors)
            ids = np.arange(self._next_id, self._next_id + n, dtype="int64")

            if not self._trained:
                logger.info("IVF index not yet trained - auto-training on %d vectors.", n)
                self._index.train(vectors)
                self._trained = True

            self._index.add(ids, vectors)
            self._next_id += n
            return ids

    def search(
        self,
        query: np.ndarray,
        top_k: int = 5,
    ) -> List[dict]:
        query = np.asarray(query, dtype="float32")
        is_batch = query.ndim == 2

        with self._state_lock:
            index = self._index

        ids_arr, scores_arr = index.search(query, top_k)

        results = []
        for row_idx, (row_ids, row_scores) in enumerate(zip(ids_arr, scores_arr)):
            for vid, score in zip(row_ids, row_scores):
                if vid == -1:
                    continue
                entry = {"id": int(vid), "score": float(score)}
                if is_batch:
                    entry["query_idx"] = row_idx
                results.append(entry)

        return results

    def delete(self, ids: Union[int, List[int], np.ndarray]) -> None:
        if isinstance(ids, int):
            ids = [ids]
        ids = np.asarray(ids, dtype="int64").reshape(-1)
        if len(ids) == 0:
            return

        with self._state_lock:
            if self._mode == "fast":
                self._index = self._rebuild_fast_without_ids(self._index, ids)
                return

            self._index.delete(ids)

    def _rebuild_fast_without_ids(self, current_index, ids_to_delete: np.ndarray):
        current = current_index.index
        live_ids = faiss.vector_to_array(current.id_map).astype("int64", copy=False)

        if len(live_ids) == 0:
            return current_index

        delete_set = set(ids_to_delete.tolist())
        keep_mask = np.array([idx not in delete_set for idx in live_ids], dtype=bool)
        if keep_mask.all():
            return current_index

        replacement = type(current_index)(
            dimension=self._dimension,
            M=current_index.M,
            efConstruction=current_index.efConstruction,
            vectornormalize=current_index.vectornormalize,
        )

        if keep_mask.any():
            base = faiss.downcast_index(current.index)
            vectors = np.asarray(
                base.reconstruct_n(0, int(base.ntotal)),
                dtype="float32",
            )
            replacement.add(live_ids[keep_mask], vectors[keep_mask])

        return replacement

    @property
    def size(self) -> int:
        with self._state_lock:
            return self._index.ntotal()

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def is_trained(self) -> bool:
        with self._state_lock:
            return self._trained

    def save(self, directory: str, name: str = "store") -> None:
        os.makedirs(directory, exist_ok=True)
        with self._state_lock:
            self._index.save_local(directory, name)

            store_meta = {
                "mode": self._mode,
                "dimension": self._dimension,
                "next_id": self._next_id,
            }
            meta_path = os.path.join(directory, name + _STORE_META_SUFFIX)
            with open(meta_path, "w", encoding="utf-8") as fh:
                json.dump(store_meta, fh, indent=2)

        logger.info("FaissStore saved to %s/%s", directory, name)

    @classmethod
    def load(
        cls,
        directory: str,
        name: str = "store",
        mode: Optional[str] = None,
    ) -> "FaissStore":
        meta_path = os.path.join(directory, name + _STORE_META_SUFFIX)
        with open(meta_path, "r", encoding="utf-8") as fh:
            store_meta = json.load(fh)

        stored_mode = store_meta["mode"]
        if mode is not None and mode != stored_mode:
            raise ValueError(
                f"Mode conflict: requested {mode!r} but this store was saved "
                f"as {stored_mode!r} ({_MODE_CONFIGS[stored_mode]['index_type']}). "
                f"Call FaissStore.load({directory!r}, {name!r}) without a mode "
                f"argument to load it as-is, or pass mode={stored_mode!r}."
            )

        index = load_faiss_index(
            directoryidx=directory,
            fileidx=name,
            directorymeta=directory,
            filemeta=name,
        )

        instance = cls(
            index=index,
            mode=stored_mode,
            dimension=store_meta["dimension"],
            next_id=store_meta["next_id"],
            trained=True,
        )
        logger.info("FaissStore loaded from %s/%s", directory, name)
        return instance

    def save_hf(self, repo_id: str, name: str = "store") -> None:
        from huggingface_hub import upload_file

        with self._state_lock:
            self._index.save_hf(repo_id, name)

            store_meta = {
                "mode": self._mode,
                "dimension": self._dimension,
                "next_id": self._next_id,
            }
            with tempfile.TemporaryDirectory() as tmpdir:
                meta_filename = name + _STORE_META_SUFFIX
                meta_path = os.path.join(tmpdir, meta_filename)
                with open(meta_path, "w", encoding="utf-8") as fh:
                    json.dump(store_meta, fh, indent=2)
                upload_file(
                    repo_id=repo_id,
                    repo_type="dataset",
                    path_or_fileobj=meta_path,
                    path_in_repo=meta_filename,
                )

        logger.info("FaissStore uploaded to %s/%s", repo_id, name)

    @classmethod
    def load_hf(
        cls,
        repo_id: str,
        name: str = "store",
        mode: Optional[str] = None,
    ) -> "FaissStore":
        from huggingface_hub import hf_hub_download

        meta_filename = name + _STORE_META_SUFFIX
        meta_path = hf_hub_download(
            repo_id=repo_id,
            filename=meta_filename,
            repo_type="dataset",
        )
        with open(meta_path, "r", encoding="utf-8") as fh:
            store_meta = json.load(fh)

        stored_mode = store_meta["mode"]
        if mode is not None and mode != stored_mode:
            raise ValueError(
                f"Mode conflict: requested {mode!r} but this store was saved "
                f"as {stored_mode!r} ({_MODE_CONFIGS[stored_mode]['index_type']}). "
                f"Call FaissStore.load_hf({repo_id!r}, {name!r}) without a mode "
                f"argument to load it as-is, or pass mode={stored_mode!r}."
            )

        index = load_faiss_index(
            directoryidx=repo_id,
            fileidx=name,
            directorymeta=repo_id,
            filemeta=name,
        )

        instance = cls(
            index=index,
            mode=stored_mode,
            dimension=store_meta["dimension"],
            next_id=store_meta["next_id"],
            trained=True,
        )
        logger.info("FaissStore loaded from HF %s/%s", repo_id, name)
        return instance

    @staticmethod
    def modes() -> Dict[str, str]:
        return {k: v["description"] for k, v in _MODE_CONFIGS.items()}

    def __repr__(self) -> str:
        return (
            f"FaissStore(mode={self._mode!r}, dimension={self._dimension}, "
            f"size={self.size}, trained={self._trained})"
        )
