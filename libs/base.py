import logging
import threading
from contextlib import contextmanager
from typing import Optional, Tuple

import faiss
import numpy as np

from vectorIndex.base import VectorIndex
from .exceptions import (
    DimensionMismatchError,
    FaissIndexError,
    IndexNotInitializedError,
    IndexNotTrainedError,
)
from .utils import (
    _get_metadata,
    get_faiss_min_points_per_centroid,
    load_faiss_hf,
    load_faiss_local,
    save_faiss_hf,
    save_faiss_local,
)
from utils.saveFiletoHgface import save_json_hf
from utils.savefileLocal import save_json_local

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Readers-writer lock
# ─────────────────────────────────────────────────────────────────────────────

class _RWLock:
    """
    Write-preference readers-writer lock: many concurrent readers, one exclusive writer.

    Reads (search) run in parallel.
    Writes (add / delete / train) wait for all active reads to finish,
    then block new reads until the write completes.

    Write-preference: once a writer is waiting, new readers block so the writer
    is not starved by a continuous stream of readers.
    """

    def __init__(self):
        self._cond = threading.Condition(threading.Lock())
        self._readers = 0
        self._writing = False
        self._pending_writers = 0

    @contextmanager
    def read_lock(self):
        with self._cond:
            while self._writing or self._pending_writers > 0:
                self._cond.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._cond:
                self._readers -= 1
                if self._readers == 0:
                    self._cond.notify_all()

    @contextmanager
    def write_lock(self):
        with self._cond:
            self._pending_writers += 1
            while self._writing or self._readers > 0:
                self._cond.wait()
            self._pending_writers -= 1
            self._writing = True
        try:
            yield
        finally:
            with self._cond:
                self._writing = False
                self._cond.notify_all()


# ─────────────────────────────────────────────────────────────────────────────
# Base index
# ─────────────────────────────────────────────────────────────────────────────

class FaissIndex(VectorIndex):

    def __init__(self, *args, **kwargs):
        self.index = None
        self.vectornormalize: bool = kwargs.get("vectornormalize", False)
        self.gpu: int = 0
        self._rwlock = _RWLock()

    # ── internal helpers ──────────────────────────────────────────────────────

    def _unwrap_index(self, index):
        while hasattr(index, "index"):
            index = index.index
        return faiss.downcast_index(index)

    def _require_index(self):
        if self.index is None:
            raise IndexNotInitializedError("Index is not initialized.")

    # ── public API ────────────────────────────────────────────────────────────

    def ntotal(self) -> int:
        self._require_index()
        return self.index.ntotal

    def _set_nprobe(self, nprobe: int) -> None:
        """Set nprobe without acquiring a lock. Caller must hold write_lock."""
        ivf_index = self._unwrap_index(self.index)
        if hasattr(ivf_index, "nprobe"):
            ivf_index.nprobe = nprobe

    def set_nprobe(self, nprobe: int) -> None:
        """Thread-safe nprobe setter. Blocks until all in-flight searches finish."""
        with self._rwlock.write_lock():
            self._set_nprobe(nprobe)

    def train(self, vectors: np.ndarray) -> None:
        self._require_index()

        vectors = np.asarray(vectors, dtype="float32")
        if vectors.ndim != 2:
            raise ValueError(f"vectors must be 2-D, got shape {vectors.shape}")
        if len(vectors) == 0:
            raise ValueError("vectors array is empty")

        with self._rwlock.write_lock():
            if self.vectornormalize:
                vectors = vectors.copy()
                faiss.normalize_L2(vectors)
            base = self._unwrap_index(self.index)
            if not base.is_trained:
                base.train(vectors)

    def add(self, ids: np.ndarray, vectors: np.ndarray) -> None:
        self._require_index()

        vectors = np.asarray(vectors, dtype="float32")
        ids = np.asarray(ids, dtype="int64")

        if vectors.ndim != 2:
            raise ValueError(f"vectors must be 2-D, got shape {vectors.shape}")
        if len(vectors) == 0:
            raise ValueError("vectors array is empty")
        if vectors.shape[0] != ids.shape[0]:
            raise ValueError(
                f"ids length ({ids.shape[0]}) != vectors count ({vectors.shape[0]})"
            )
        if vectors.shape[1] != self.index.d:
            raise DimensionMismatchError(
                f"Vector dimension {vectors.shape[1]} != index dimension {self.index.d}"
            )

        base = self._unwrap_index(self.index)
        if hasattr(base, "is_trained") and not base.is_trained:
            raise IndexNotTrainedError("Index must be trained before adding vectors.")

        with self._rwlock.write_lock():
            if self.vectornormalize:
                vectors = vectors.copy()
                faiss.normalize_L2(vectors)
            if hasattr(self.index, "add_with_ids"):
                self.index.add_with_ids(vectors, ids)
            else:
                logger.warning(
                    "Index type %s does not support add_with_ids; IDs will not be stored.",
                    type(self.index).__name__,
                )
                self.index.add(vectors)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Search the index.

        Returns (ids, distances) — note: ids first, distances second.
        This is the reverse of FAISS native (D, I) convention.
        """
        self._require_index()

        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")

        # np.array always copies, preventing caller's array from being mutated by normalize_L2
        query_vector = np.array(query_vector, dtype="float32")
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
        if query_vector.ndim != 2:
            raise ValueError(f"query_vector must be 1-D or 2-D, got shape {query_vector.shape}")
        if query_vector.shape[1] != self.index.d:
            raise DimensionMismatchError(
                f"Query dimension {query_vector.shape[1]} != index dimension {self.index.d}"
            )

        if self.vectornormalize:
            faiss.normalize_L2(query_vector)

        with self._rwlock.read_lock():
            ntotal = self.index.ntotal
            if ntotal == 0:
                raise FaissIndexError("Cannot search an empty index.")
            if top_k > ntotal:
                logger.warning("top_k (%d) > ntotal (%d); clamping to ntotal.", top_k, ntotal)
                top_k = ntotal
            D, I = self.index.search(query_vector, top_k)

        return I, D

    def delete(self, ids: np.ndarray) -> None:
        self._require_index()
        ids = np.asarray(ids, dtype="int64")
        with self._rwlock.write_lock():
            self.index.remove_ids(ids)

    def save(self, directory: Optional[str] = None, filename: Optional[str] = None, **kwargs) -> None:
        self._require_index()
        local = kwargs.get("local", False)
        with self._rwlock.write_lock():
            metadata = _get_metadata(self)
            if local:
                save_faiss_local(self.index, directory, filename)
                save_json_local(metadata, directory, filename + "meta")
            else:
                save_faiss_hf(self.index, directory, filename)
                save_json_hf(metadata, repo_id=directory, filename=filename)

    def save_local(self, directory: str, filename: str) -> None:
        """Save index and metadata to the local filesystem."""
        self.save(directory, filename, local=True)

    def save_hf(self, repo_id: str, filename: str) -> None:
        """Upload index and metadata to a HuggingFace Hub dataset repo."""
        self.save(repo_id, filename, local=False)


# ─────────────────────────────────────────────────────────────────────────────
# IVF subclass
# ─────────────────────────────────────────────────────────────────────────────

class FaissIndexIVF(FaissIndex):

    def __init__(
        self,
        dimension: int = 384,
        nlist: Optional[int] = None,
        nprobe: Optional[int] = None,
        metric: str = "ip",
        vectornormalize: bool = True,
        min_points_per_centroid: Optional[int] = None,
        pca_dim: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(vectornormalize=vectornormalize)
        self.dimension = dimension
        self.nlist = nlist
        self.nprobe = nprobe
        self.metric = metric
        self.pca_dim = pca_dim
        self.min_points_per_centroid = (
            min_points_per_centroid
            if min_points_per_centroid is not None
            else get_faiss_min_points_per_centroid()
        )

    # ── internal helpers ──────────────────────────────────────────────────────

    def _get_metric(self) -> int:
        return faiss.METRIC_INNER_PRODUCT if self.metric == "ip" else faiss.METRIC_L2

    def _create_quantizer(self, dim: Optional[int] = None):
        metric = self._get_metric()
        dim = dim if dim is not None else self.dimension
        if metric == faiss.METRIC_INNER_PRODUCT:
            return faiss.IndexFlatIP(dim)
        return faiss.IndexFlatL2(dim)

    def _build_ivf(self, quantizer, metric, nlist):
        raise NotImplementedError

    def setmin_points_per_centroid(self) -> None:
        min_pts = (
            self.min_points_per_centroid
            if self.min_points_per_centroid is not None
            else get_faiss_min_points_per_centroid()
        )
        base = self._unwrap_index(self.index)
        if hasattr(base, "cp"):
            base.cp.min_points_per_centroid = min_pts

    def _create_index(self) -> None:
        if self.index is not None:
            return
        metric = self._get_metric()
        core_dim = self.pca_dim if self.pca_dim is not None else self.dimension
        quantizer = self._create_quantizer(core_dim)
        core_index = self._build_ivf(quantizer, metric, self.nlist)

        if self.pca_dim is not None:
            pca = faiss.PCAMatrix(self.dimension, self.pca_dim)
            self.index = faiss.IndexPreTransform(pca, core_index)
        else:
            self.index = core_index
        self.setmin_points_per_centroid()

    # ── train (override) ──────────────────────────────────────────────────────

    def train(self, vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype="float32")

        if vectors.ndim != 2:
            raise ValueError(f"vectors must be 2-D, got shape {vectors.shape}")
        if len(vectors) == 0:
            raise ValueError("vectors array is empty")
        if vectors.shape[1] != self.dimension:
            raise DimensionMismatchError(
                f"Vector dimension {vectors.shape[1]} != configured dimension {self.dimension}"
            )

        with self._rwlock.write_lock():
            if self.vectornormalize:
                vectors = vectors.copy()
                faiss.normalize_L2(vectors)

            if self.nlist is None:
                self.nlist = max(int(len(vectors) / self.min_points_per_centroid), 1)
                logger.info(
                    "Auto nlist = %d (derived from %d training vectors).",
                    self.nlist,
                    len(vectors),
                )

            self._create_index()
            if not self.index.is_trained:
                self.index.train(vectors)
            if self.nprobe is not None:
                self._set_nprobe(self.nprobe)
