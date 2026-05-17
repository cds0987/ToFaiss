# ID Mapping

FAISS indexes natively use sequential integer positions (0, 1, 2, …) as identifiers. `IndexIDMapAdapter` wraps any index in `faiss.IndexIDMap2` to support **arbitrary int64 IDs** — e.g., database primary keys, hash values, or any non-sequential identifiers.

---

## Why it matters

Without ID mapping:
```
add(vectors)       → FAISS assigns position 0, 1, 2, ...
search(query)      → returns positions 0, 1, 2
                     # you have no way to know which database row this is
```

With ID mapping (`IndexIDMap2`):
```
add_with_ids(vectors, ids=[1001, 2034, 5678])  → stored with your IDs
search(query)      → returns [1001, 5678, ...]  # your original IDs
```

All wrapper classes (`IndexFlat`, `IndexHNSW`, `IndexPQ`, etc.) **automatically wrap their underlying index in `IndexIDMap2`** during `_create_index()`, so `add(ids, vectors)` always works with custom IDs.

---

## IndexIDMapAdapter API

`IndexIDMapAdapter` is a static utility class for lower-level ID management.

### Check if index has ID mapping

```python
from libs.IndexIDMap2 import IndexIDMapAdapter

IndexIDMapAdapter.is_idmap(index)      # True if faiss.IndexIDMap2
IndexIDMapAdapter.supports_id(index)   # True if supports add_with_ids
```

### Wrap an index

Non-destructive — if already an `IndexIDMap2`, returns it as-is:

```python
wrapped = IndexIDMapAdapter.wrap(index)
```

### Rebuild with custom IDs

Reconstructs the index vectors and reassigns IDs. Useful when migrating from position-based to ID-based access, or when you need to remap IDs after bulk operations.

```python
import numpy as np

# Rebuild with sequential IDs (default)
new_index = IndexIDMapAdapter.rebuild(index)

# Rebuild with custom IDs
ids = np.array([1001, 2034, 5678, ...], dtype="int64")
new_index = IndexIDMapAdapter.rebuild(index, ids=ids)
```

| Parameter | Default | Description |
|---|---|---|
| `ids` | None (sequential 0..N-1) | Custom int64 IDs |
| `batch_size` | 10000 | Vectors reconstructed per batch (memory safety) |
| `to_cpu` | True | Convert GPU index to CPU before rebuild |

Raises `ValueError` if `len(ids) != index.ntotal`.

### Ensure ID mapping exists

```python
# Pass-through if already IndexIDMap2, wrap otherwise
index = IndexIDMapAdapter.ensure(index)

# Force rebuild even if already IDMap2
index = IndexIDMapAdapter.ensure(index, force_rebuild=True, ids=custom_ids)
```

---

## Accessing stored IDs

After search, returned IDs are your original values:

```python
ids, distances = index.search(query, top_k=5)
# ids shape: (n_queries, top_k)
# ids[0] = [1001, 5678, 2034, ...]  ← your original int64 IDs
```

To inspect all stored IDs on an `IndexIDMap2`:

```python
import faiss
stored_ids = faiss.vector_to_array(index.index.id_map)
```

---

## Delete by ID

```python
ids_to_remove = np.array([1001, 5678], dtype="int64")
index.delete(ids_to_remove)
```

`delete()` calls `index.remove_ids()`, which is supported by `IndexIDMap2`. Non-IVF indexes without IDMap support (e.g., raw `IndexHNSWFlat`) do not support deletion — this is why all wrapper classes use `IndexIDMap2`.

> **Exception**: `IndexHNSW` raises `RuntimeError` on `delete()`. HNSW graphs cannot remove nodes without full reconstruction.
