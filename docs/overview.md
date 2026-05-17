# Overview

A production-ready Python wrapper around [FAISS](https://github.com/facebookresearch/faiss) that provides config-driven index instantiation, async search, HuggingFace Hub persistence, and thread-safe concurrent access.

---

## Architecture

```
vectorIndex/base.py          ← Abstract interface (VectorIndex)
        │
libs/base.py                 ← Concrete base classes (FaissIndex, FaissIndexIVF)
        │
        ├── libs/Iflat.py          IndexFlat
        ├── libs/hnsw.py           IndexHNSW
        ├── libs/pq.py             IndexPQ
        ├── libs/xsq.py            IndexSQ
        ├── libs/xlsh.py           IndexLSH
        ├── libs/ivflat.py         IndexIVFFlat
        ├── libs/ivfpq.py          IndexIVFPQ
        ├── libs/ivfsq.py          IndexIVFSQ
        ├── libs/ivfpqr.py         IndexIVFPQR
        ├── libs/ivfhnsq.py        IndexIVF_HNSW
        ├── libs/ivfResidualQuantizer.py
        └── libs/ivfLocalSearchQuantizer.py

libs/config.py               ← FaissConfig, FaissProjectConfig
libs/registry.py             ← CLASS_REGISTRY, filter_kwargs, from_metadata
libs/utils.py                ← save/load (local + HuggingFace Hub)
libs/load.py                 ← load_faiss_index (full reconstruction)
libs/IndexIDMap2.py          ← IndexIDMapAdapter
libs/gpuUtils.py             ← FaissGPUUtils, faissIndexTogpu/cpu
libs/exceptions.py           ← Exception hierarchy
```

---

## Quick Start

### Direct instantiation

```python
from libs import IndexFlat, IndexIVFFlat
import numpy as np

# Non-IVF: create → add → search
index = IndexFlat(dimension=128, metric="l2", vectornormalize=False)
index._create_index()
index.add(ids=np.arange(1000, dtype="int64"), vectors=np.random.rand(1000, 128).astype("float32"))
ids, distances = index.search(np.random.rand(1, 128).astype("float32"), top_k=10)

# IVF: create → train → add → search
index = IndexIVFFlat(dimension=128, nprobe=32, metric="l2", vectornormalize=False)
index.train(train_vectors)
index.add(ids, add_vectors)
ids, distances = index.search(query, top_k=10)
```

### Config-driven instantiation

```python
from libs import FaissConfig

config = FaissConfig.from_yaml("config.yaml")
index = config.build()
```

```yaml
# config.yaml
index_type: IndexIVFFlat
dimension: 128
nprobe: 32
metric: l2
vectornormalize: false
```

### Async search (production / FastAPI)

```python
@app.post("/search")
async def search(query: QueryRequest):
    vector = embed(query.text)
    ids, distances = await index.async_search(vector, top_k=10)
    return {"ids": ids.tolist()}
```

---

## Component Summary

| Component | File | Purpose |
|---|---|---|
| `VectorIndex` | `vectorIndex/base.py` | Abstract interface + `async_search` |
| `FaissIndex` | `libs/base.py` | Base: add/search/delete/save, RLock for writes |
| `FaissIndexIVF` | `libs/base.py` | IVF base: train, auto-nlist, PCA, nprobe |
| Index classes (10) | `libs/*.py` | Concrete FAISS index implementations |
| `FaissConfig` | `libs/config.py` | Single-index config from dict/JSON/YAML |
| `FaissProjectConfig` | `libs/config.py` | Multi-index project config |
| `CLASS_REGISTRY` | `libs/registry.py` | Name → class mapping for config system |
| `save/load` utils | `libs/utils.py` | Local filesystem and HuggingFace Hub I/O |
| `load_faiss_index` | `libs/load.py` | Full index reconstruction from metadata |
| `IndexIDMapAdapter` | `libs/IndexIDMap2.py` | Custom ID management |
| `FaissGPUUtils` | `libs/gpuUtils.py` | CPU ↔ GPU migration |
| Exceptions | `libs/exceptions.py` | Typed error hierarchy |

---

## Index Selection Guide

| Use case | Recommended index | Notes |
|---|---|---|
| Exact search, small dataset | `IndexFlat` | No training, perfect recall |
| Approximate, graph-based | `IndexHNSW` | Fast query, no delete support |
| Approximate, large dataset | `IndexIVFFlat` | Needs training, tune nprobe |
| Memory-constrained | `IndexIVFPQ` / `IndexPQ` | Lossy compression |
| Fast scalar compression | `IndexIVFSQ` / `IndexSQ` | Better recall than PQ |
| Binary hashing | `IndexLSH` | Very fast, low recall |
| HNSW-partitioned IVF | `IndexIVF_HNSW` | Best graph + IVF hybrid |

See [index-types.md](index-types.md) for full details.
