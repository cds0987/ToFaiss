# Supported Features

Current snapshot of everything implemented, tested, and available in this project.

---

## Index Types (15)

### Non-IVF — no training required

| Class | File | Delete | Notes |
|---|---|---|---|
| `IndexFlat` | `libs/Iflat.py` | Yes | Exact brute-force. `metric="ip"` or `"l2"`. 100% recall. |
| `IndexHNSW` | `libs/hnsw.py` | **No** | Graph-based ANN. Fast queries. Delete raises `RuntimeError` (FAISS limitation). |
| `IndexPQ` | `libs/pq.py` | Yes | Product quantization. Requires `train()`. `dimension % m == 0`. |
| `IndexSQ` | `libs/xsq.py` | Yes | Scalar quantization. Requires `train()`. Better recall than PQ. |
| `IndexLSH` | `libs/xlsh.py` | Yes | Binary hashing. No training. Low recall (~60–80%). |

### IVF — training required before `add()`

| Class | File | Quantizer | Extra params |
|---|---|---|---|
| `IndexIVFFlat` | `libs/ivflat.py` | Flat | — |
| `IndexIVFPQ` | `libs/ivfpq.py` | Flat | `m`, `nbits` |
| `IndexIVFSQ` | `libs/ivfsq.py` | Flat | `qtype` |
| `IndexIVFPQR` | `libs/ivfpqr.py` | Flat | `m`, `nbits`, `m_refine`, `nbits_refine` |
| `IndexIVFResidualQuantizer` | `libs/ivfResidualQuantizer.py` | Flat | `M`, `nbits` |
| `IndexIVFLocalSearchQuantizer` | `libs/ivfLocalSearchQuantizer.py` | Flat | `M`, `nbits` |
| `IndexIVF_HNSW` | `libs/ivfhnsq.py` | HNSW graph | `M`, `efConstruction` |

All IVF indexes support:
- Auto `nlist` when not set (derived from training set size)
- Optional PCA pre-transform via `pca_dim`
- `nprobe` tuning at construction and runtime via `set_nprobe()`
- `min_points_per_centroid` override

---

## High-Level Interface — FaissStore

`FaissStore` (`libs/store.py`) is a developer-friendly facade that hides index selection, training, and ID management.

```python
from libs import FaissStore

# Create
store = FaissStore.create(dimension=768, mode="fast")

# Add — IDs auto-assigned from 0, IVF modes auto-train on first batch
ids = store.add(vectors)             # returns np.ndarray[int64]

# Search — returns [{"id": int, "score": float}, ...]
results = store.search(query, top_k=5)

# Batch search — results gain "query_idx" key
results = store.search(queries_2d, top_k=5)

# Delete
store.delete(42)
store.delete([1, 2, 3])

# Inspect
store.size        # int
store.mode        # "fast"
store.dimension   # 768
store.is_trained  # bool

# Local persistence
store.save("./my_store")
store2 = FaissStore.load("./my_store")

# HuggingFace Hub persistence
store.save_hf("username/my-repo")
store3 = FaissStore.load_hf("username/my-repo")

# Discover available modes
FaissStore.modes()
```

### Mode → index mapping

| Mode | Index | Training | Delete | Notes |
|---|---|---|---|---|
| `"exact"` | `IndexFlat` | No | Yes | Perfect recall. Default metric: `ip`. |
| `"fast"` | `IndexHNSW` | No | Yes* | Lowest latency. Default. Delete is implemented by rebuilding the HNSW index without removed IDs. |
| `"balanced"` | `IndexIVFFlat` | Auto on first `add()` | Yes | Good speed/recall tradeoff. |
| `"memory"` | `IndexIVFSQ` | Auto on first `add()` | Yes | Smallest footprint. |

\* FAISS itself does not support `remove_ids()` on HNSW. `FaissStore` emulates delete for `mode="fast"` by reconstructing the stored vectors from the live index and rebuilding a fresh `IndexHNSW` with only the surviving IDs.

### Mode conflict guard

`load()` and `load_hf()` accept an optional `mode` argument. If it does not match the stored mode, a `ValueError` is raised immediately with a clear message before the index is loaded.

```python
# Raises: Mode conflict: requested 'balanced' but this store was saved as 'fast' (IndexHNSW).
FaissStore.load("./my_store", mode="balanced")
```

### Persistence files

`save("./dir", name="store")` writes three files:

| File | Content |
|---|---|
| `store.faiss` | FAISS binary index |
| `storemeta.json` | Index reconstruction metadata (class, params) |
| `store_store.json` | FaissStore state: `mode`, `dimension`, `next_id` |

All three are in `.gitignore` and excluded from version control.

### Fast-mode delete behavior

`FaissStore.delete()` supports `mode="fast"` even though raw FAISS HNSW does not.

- The current HNSW vectors and IDs are reconstructed from the live `IndexIDMap2`.
- Deleted IDs are filtered out.
- A new `IndexHNSW` is built with the same `dimension`, `M`, `efConstruction`, and `vectornormalize` settings.
- Remaining vectors are re-added with their original IDs.
- `next_id` is preserved, so future `add()` calls continue assigning new monotonic IDs instead of reusing deleted ones.

Tradeoff:
- Delete in `fast` mode is an `O(N)` rebuild, so it is suitable for occasional deletes, not high-frequency churn.

---

## Config-Driven Instantiation

`FaissConfig` and `FaissProjectConfig` (`libs/config.py`) enable declarative index creation from dicts, JSON files, or YAML files.

```python
from libs import FaissConfig, FaissProjectConfig

# Single index from YAML
cfg = FaissConfig.from_yaml("index.yaml")
index = cfg.build()

# Multiple named indexes
proj = FaissProjectConfig.from_yaml("project.yaml")
retriever = proj.build("retriever")
cache     = proj.build("cache")
```

Supported sources: `dict`, JSON path, JSON string, YAML path, YAML string, file-like object.

---

## Persistence

### Local filesystem

```python
index.save_local("./indexes", "my_index")
loaded = load_faiss_index(directoryidx="./indexes", fileidx="my_index")
```

Writes `my_index.faiss` + `my_indexmeta.json`. Reconstruction is fully metadata-driven — all constructor parameters are restored automatically.

### HuggingFace Hub

```python
index.save_hf("username/my-dataset-repo", "my_index")
loaded = load_faiss_index(directoryidx="username/my-dataset-repo", fileidx="my_index")
```

`load_faiss_index` tries local first, then falls back to HF Hub automatically.

---

## Thread Safety

All indexes use a write-preference readers-writer lock (`_RWLock` in `libs/base.py`):

- **Reads** (`search`): run concurrently — no lock held during FAISS C++ search (GIL released).
- **Writes** (`add`, `delete`, `train`): exclusive. Pending writers block new readers (write-preference prevents writer starvation).
- **`set_nprobe()`**: acquires write lock; waits for in-flight searches to complete.

`IndexManager` (`libs/IndexManager.py`) provides atomic hot-swap for zero-downtime index replacement in production.

---

## Async Search

All indexes expose `async_search()` via the `VectorIndex` abstract interface:

```python
ids, distances = await index.async_search(query_vector, top_k=10)
```

Delegates to a thread pool via `asyncio.to_thread()`. Safe for use in FastAPI / asyncio event loops.

---

## GPU Support

`FaissGPUUtils` (`libs/gpuUtils.py`) provides CPU ↔ GPU migration:

```python
from libs.gpuUtils import FaissGPUUtils

gpu_index = FaissGPUUtils.to_gpu(cpu_index, gpu_id=0)
cpu_index = FaissGPUUtils.to_cpu(gpu_index)
```

Save always converts to CPU first. GPU indexes cannot be written to disk directly.

---

## ID Mapping

`IndexIDMapAdapter` (`libs/IndexIDMap2.py`) wraps any index to support custom integer IDs via `add_with_ids` / `remove_ids`. Memory-efficient rebuild uses batched reconstruction with explicit `gc.collect()`.

---

## Exception Hierarchy

```
FaissError (base)
├── FaissIndexError       — search/add operation errors (empty index, etc.)
├── FaissConfigError(ValueError) — bad config key or unknown index_type
├── DimensionMismatchError — query/vector dimension != index dimension
├── IndexNotInitializedError — index is None
└── IndexNotTrainedError   — add() called before train() on IVF indexes
```

---

## Known Limitations

| Limitation | Affected | Workaround |
|---|---|---|
| Raw HNSW has no native `remove_ids()` | `IndexHNSW` used directly | Rebuild index from scratch without deleted IDs, or use `FaissStore mode="fast"` which does this automatically |
| IVF auto-train uses first `add()` batch only | `FaissStore mode="balanced"/"memory"` | Pass a representative training batch first |
| GPU indexes cannot be saved directly | All GPU indexes | `FaissGPUUtils.to_cpu()` before save |
| No bulk `async_search` | All indexes | Call `async_search` in `asyncio.gather()` |
| HuggingFace Hub rate limit | Integration tests | Run `pytest tests/integration/` deliberately, not in CI loops |

---

## Test Coverage

| Suite | Location | Count | What it covers |
|---|---|---|---|
| General unit | `tests/general/` | ~200 | All 15 index types, config, ID mapping, async, validation, save/load roundtrips |
| FaissStore unit | `tests/general/test_store.py` | 49 | create, add, search, delete, properties, save/load, modes |
| FaissStore local | `tests/general/test_store_local.py` | 44 | Incremental build, multi-cycle save/load, delete persistence, search quality, mode conflict guardrail |
| Production | `tests/production/` | ~20 | Thread safety, concurrent reads/writes, async performance, stress/scale |
| HF integration | `tests/integration/` | 30 | FaissStore + raw index utils against real HuggingFace Hub |

Run local tests (default):
```bash
pytest                        # 302 tests, ~6 seconds, no network
```

Run HF integration tests (deliberately, requires `.env`):
```bash
pytest tests/integration/
```

---

## File Reference

```
libs/
├── store.py              ← FaissStore (high-level facade)          NEW
├── base.py               ← FaissIndex, FaissIndexIVF, _RWLock
├── config.py             ← FaissConfig, FaissProjectConfig
├── registry.py           ← CLASS_REGISTRY, filter_kwargs
├── load.py               ← load_faiss_index
├── utils.py              ← local + HF save/load utilities
├── IndexManager.py       ← production hot-swap
├── IndexIDMap2.py        ← custom ID adapter
├── gpuUtils.py           ← CPU ↔ GPU helpers
├── exceptions.py         ← typed error hierarchy
├── Iflat.py              ← IndexFlat
├── hnsw.py               ← IndexHNSW
├── pq.py                 ← IndexPQ
├── xsq.py                ← IndexSQ
├── xlsh.py               ← IndexLSH
├── ivflat.py             ← IndexIVFFlat
├── ivfpq.py              ← IndexIVFPQ
├── ivfsq.py              ← IndexIVFSQ
├── ivfpqr.py             ← IndexIVFPQR
├── ivfResidualQuantizer.py
├── ivfLocalSearchQuantizer.py
└── ivfhnsq.py            ← IndexIVF_HNSW

vectorIndex/
└── base.py               ← VectorIndex (abstract, async_search)

docs/
├── supported-features.md ← this file
├── overview.md
├── index-types.md
├── configuration.md
├── persistence.md
├── thread-safety.md
├── async.md
├── gpu.md
└── id-mapping.md
```
