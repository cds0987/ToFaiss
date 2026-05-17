# Thread Safety

This document describes the concurrency model, what is safe to do in parallel, and what is not.

---

## Lock design

`FaissIndex` uses a single `threading.RLock` (`self._lock`) to protect **write operations** only:

| Method | Lock held | Reason |
|---|---|---|
| `search()` | No | FAISS reads are thread-safe |
| `async_search()` | No | Delegates to `search()` via thread pool |
| `add()` | Yes | Modifies index state |
| `delete()` | Yes | Modifies index state |
| `train()` | Yes | Modifies index state |
| `set_nprobe()` | Yes | Modifies shared nprobe setting |

---

## Concurrent reads are safe

Multiple threads or coroutines can call `search()` / `async_search()` simultaneously:

```python
# Safe — all run in parallel
results = await asyncio.gather(
    index.async_search(q1, top_k=10),
    index.async_search(q2, top_k=10),
    index.async_search(q3, top_k=10),
)
```

FAISS releases the Python GIL during its C++ computation, so threads genuinely run in parallel on multi-core hardware.

---

## Concurrent writes are serialized

Multiple `add()` or `delete()` calls queue up at the `RLock`:

```python
# These run one at a time — second waits for first
thread1: index.add(ids_batch_1, vecs_batch_1)
thread2: index.add(ids_batch_2, vecs_batch_2)   # waits
```

This is correct behavior — FAISS does not support concurrent writes.

---

## Concurrent read + write is NOT safe

FAISS does not guarantee safety when a search and a write overlap. The `RLock` only protects writes from each other, not from concurrent reads.

**Do not do this:**
```python
# UNSAFE — add() and search() can overlap
asyncio.create_task(index.async_search(query, top_k=10))
index.add(new_ids, new_vectors)   # concurrent with the search above
```

### Production pattern: separate build from serve

The recommended production approach is to **never write to a live-serving index**:

```python
# Phase 1: Build (offline, no concurrent searches)
index.train(train_vectors)
index.add(ids, vectors)
index.save(directory="username/my-repo", filename="v2")

# Phase 2: Serve (read-only, no concurrent writes)
index = load_faiss_index(...)
# Only search() from here — no add/delete
```

For live updates, swap the entire index atomically:

```python
import threading

_index_lock = threading.Lock()
_current_index = load_faiss_index(...)

def swap_index(new_index):
    global _current_index
    with _index_lock:
        _current_index = new_index   # atomic reference swap

async def search(query):
    with _index_lock:
        idx = _current_index         # get reference under lock
    # search outside lock — multiple readers proceed concurrently
    return await idx.async_search(query, top_k=10)
```

---

## nprobe thread safety

`nprobe` is configured **once at construction time** and applied after `train()`. It is not changed per-request:

```python
# Set once — no locking needed during search
index = IndexIVFFlat(dimension=128, nprobe=64)
index.train(train_vectors)

# All concurrent searches use nprobe=64 safely
await asyncio.gather(*[index.async_search(q) for q in queries])
```

`set_nprobe()` is protected by the `RLock` and safe to call, but **do not call it while searches are in flight** — the new value may or may not be seen by running searches.

---

## Summary

| Scenario | Safe? |
|---|---|
| Multiple concurrent `search()` / `async_search()` | Yes |
| Sequential `add()` from multiple threads | Yes (serialized) |
| `add()` while searches are running | No |
| `delete()` while searches are running | No |
| `set_nprobe()` between batches (no active searches) | Yes |
| `set_nprobe()` while searches are running | No |
