from .registry import CLASS_REGISTRY

# ── IVF family ───────────────────────────────────────────────────────────────
from .ivflat                  import IndexIVFFlat
from .ivfpq                   import IndexIVFPQ
from .ivfsq                   import IndexIVFSQ
from .ivfpqr                  import IndexIVFPQR
from .ivfhnsq                 import IndexIVF_HNSW
from .ivfLocalSearchQuantizer import IndexIVFLocalSearchQuantizer
from .ivfResidualQuantizer    import IndexIVFResidualQuantizer

# ── Non-IVF ──────────────────────────────────────────────────────────────────
from .Iflat import IndexFlat
from .hnsw  import IndexHNSW
from .pq    import IndexPQ
from .xsq   import IndexSQ
from .xlsh  import IndexLSH

# ── High-level store ─────────────────────────────────────────────────────────
from .store import FaissStore

# ── Production manager ────────────────────────────────────────────────────────
from .IndexManager import IndexManager

# ── Load helper ──────────────────────────────────────────────────────────────
from .load import load_faiss_index

# ── Config framework ─────────────────────────────────────────────────────────
from .config import FaissConfig, FaissProjectConfig

# ── Exceptions ───────────────────────────────────────────────────────────────
from .exceptions import (
    FaissError,
    FaissIndexError,
    FaissConfigError,
    DimensionMismatchError,
    IndexNotInitializedError,
    IndexNotTrainedError,
)

__all__ = [
    # Index classes
    "IndexIVFFlat",
    "IndexIVFPQ",
    "IndexIVFSQ",
    "IndexIVFPQR",
    "IndexIVF_HNSW",
    "IndexIVFLocalSearchQuantizer",
    "IndexIVFResidualQuantizer",
    "IndexFlat",
    "IndexHNSW",
    "IndexPQ",
    "IndexSQ",
    "IndexLSH",
    # High-level store
    "FaissStore",
    # Manager
    "IndexManager",
    # Config
    "FaissConfig",
    "FaissProjectConfig",
    # Load
    "load_faiss_index",
    # Registry
    "CLASS_REGISTRY",
    # Exceptions
    "FaissError",
    "FaissIndexError",
    "FaissConfigError",
    "DimensionMismatchError",
    "IndexNotInitializedError",
    "IndexNotTrainedError",
]
