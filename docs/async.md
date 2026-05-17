# Async Search

All index classes expose `async_search()` for use in async frameworks (FastAPI, aiohttp, etc.) without blocking the event loop.

---

## How it works

```
async_search(query, top_k)
    └── asyncio.to_thread(search, query, top_k)
            └── runs sync search() in ThreadPoolExecutor
                    └── FAISS C++ search (releases GIL → true parallelism)
```

`async_search` is defined on `VectorIndex` (the abstract base) and inherited by all 10 index classes. It delegates to `asyncio.to_thread`, which pushes the blocking `search()` call to the default thread pool so the event loop stays free.

FAISS releases the Python GIL during its C++ search code, meaning multiple concurrent `async_search` calls run in parallel on multi-core hardware.

---

## Usage

### Basic

```python
ids, distances = await index.async_search(query_vector, top_k=10)
```

Return type is identical to `search()`: `Tuple[np.ndarray, np.ndarray]` where `ids` shape is `(n_queries, top_k)` and `distances` shape is `(n_queries, top_k)`.

### FastAPI

```python
from fastapi import FastAPI
import numpy as np

app = FastAPI()

# Build and train index at startup
@app.on_event("startup")
async def startup():
    app.state.index = IndexIVFFlat(dimension=128, nprobe=32, metric="l2")
    app.state.index.train(train_vectors)
    app.state.index.add(ids, vectors)

@app.post("/search")
async def search(query: QueryRequest):
    vector = np.array(query.embedding, dtype="float32").reshape(1, -1)
    ids, distances = await app.state.index.async_search(vector, top_k=10)
    return {
        "ids": ids[0].tolist(),
        "distances": distances[0].tolist(),
    }
```

### Concurrent batch

```python
import asyncio

queries = [embed(text) for text in texts]

results = await asyncio.gather(*[
    index.async_search(q, top_k=5)
    for q in queries
])
```

---

## nprobe configuration

`nprobe` is a **construction-time parameter**, not a per-request parameter. It is set once after training and shared across all searches.

```python
# Correct — set once at construction
index = IndexIVFFlat(dimension=128, nprobe=64, metric="l2")
index.train(train_vectors)

# Then all searches use nprobe=64, no locking needed
ids, distances = await index.async_search(query, top_k=10)
```

To change nprobe at runtime (e.g., between A/B test variants), use `set_nprobe()` — but do not call it concurrently with ongoing searches:

```python
# Safe only when no searches are in flight
index.set_nprobe(128)
```

---

## Thread safety model

| Operation | Lock | Safe for concurrent calls |
|---|---|---|
| `search()` / `async_search()` | None (pure read) | Yes |
| `add()` | `RLock` | Serialized |
| `delete()` | `RLock` | Serialized |
| `train()` | `RLock` | Serialized |
| `set_nprobe()` | `RLock` | Serialized |

**Important**: do not call `add()` or `delete()` concurrently with `search()`. FAISS does not guarantee safety for concurrent read + write. In production, separate the write phase (index building) from the read phase (serving) using index snapshots or a read-write lock at the application level.

---

## Benchmark results

Index: `IndexIVFFlat`, 128-dim, 50k vectors, `nprobe=64`.
30 concurrent requests, measured on a multi-core machine.

| Mode | Total time (30 requests) | Avg per request |
|---|---|---|
| Sequential sync | ~30 ms | ~1.0 ms |
| Concurrent async | ~10 ms | ~0.33 ms |
| **Speedup** | **~3×** | |

### Event loop responsiveness

The most important production benefit is that `async_search` does not block the event loop:

```
Sync search (blocking):
  Event loop → search() ████████████ → event loop resumes
  Other coroutines: ░░░░░░░░░░░░  (blocked, 0 ticks)

Async search (non-blocking):
  Event loop → dispatch to thread → continues immediately
  Thread:            ████████████ → future resolves
  Other coroutines:  ✓✓✓✓✓✓✓✓✓✓  (run freely during search)
```

This means health checks, database queries, and other API endpoints remain responsive while FAISS searches run in the background.
