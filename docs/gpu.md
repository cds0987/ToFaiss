# GPU Support

GPU-accelerated FAISS indexes deliver significantly faster search on large datasets. `FaissGPUUtils` provides CPU ↔ GPU migration, and all wrapper classes track their GPU state via `self.gpu`.

---

## Requirements

```toml
# pyproject.toml
[project.optional-dependencies]
gpu = ["faiss-gpu>=1.7.4"]
```

Install with: `pip install faissdev[gpu]`

GPU support requires CUDA-compatible hardware and drivers.

---

## Moving an index to GPU

### Via FaissGPUUtils (raw FAISS index)

```python
from libs.gpuUtils import FaissGPUUtils

# Move to GPU device 0
gpu_index = FaissGPUUtils.to_gpu(cpu_index, device=0)

# Move back to CPU
cpu_index = FaissGPUUtils.to_cpu(gpu_index)

# Clone (leave original intact)
gpu_clone = FaissGPUUtils.clone_to_gpu(cpu_index, device=0)
cpu_clone = FaissGPUUtils.clone_to_cpu(gpu_index)
```

### Via helper functions (wrapper instances)

```python
from libs.gpuUtils import faissIndexTogpu, faissIndexTocpu

# Modifies the wrapper instance in-place (sets index.gpu = 1)
faissIndexTogpu(my_index, device=0)

# Convert back (sets index.gpu = 0, frees GPU resources)
faissIndexTocpu(my_index)
```

`faissIndexTogpu` and `faissIndexTocpu` operate on the full wrapper object (`IndexFlat`, `IndexIVFFlat`, etc.) and update the `gpu` attribute, which is recorded in metadata on save.

---

## GPU resource management

```python
# Create a shared resource object (optional — avoids re-allocating GPU memory)
res = FaissGPUUtils.create_gpu_resources()

# Reuse across multiple index moves
gpu_index1 = FaissGPUUtils.to_gpu(cpu_index1, device=0, res=res)
gpu_index2 = FaissGPUUtils.to_gpu(cpu_index2, device=0, res=res)
```

---

## Check GPU compatibility

Not all FAISS index types can be moved to GPU (e.g., `IndexIDMap2` is not directly GPU-compatible):

```python
FaissGPUUtils.is_gpu_supported(index)   # True / False
FaissGPUUtils.is_gpu_index(index)       # True if already on GPU
```

---

## Saving GPU indexes

GPU indexes are automatically converted to CPU before writing to disk. No manual conversion needed:

```python
# Works transparently — _prepare_index_for_saving() handles GPU→CPU
my_index.save(directory="/data", filename="model", local=True)
```

The saved `.faiss` file is always a CPU index and can be loaded on any machine.

---

## Multi-GPU

```python
# Move to a specific device
gpu_index = FaissGPUUtils.to_gpu(cpu_index, device=1)   # GPU 1
```

For sharding across multiple GPUs, use `faiss.index_cpu_to_all_gpus()` directly on the underlying `index.index` attribute.

---

## Workflow example

```python
from libs import IndexIVFFlat
from libs.gpuUtils import faissIndexTogpu, faissIndexTocpu

# 1. Build and train on CPU (training is usually fast enough on CPU)
index = IndexIVFFlat(dimension=128, nprobe=32, metric="l2")
index.train(train_vectors)
index.add(ids, vectors)

# 2. Move to GPU for fast serving
faissIndexTogpu(index, device=0)

# 3. Search on GPU (same API, transparent acceleration)
result_ids, distances = index.search(query, top_k=10)

# 4. Save — automatically converts to CPU
index.save(directory="/data", filename="ivfflat", local=True)

# 5. Convert back to CPU if needed (e.g., before adding new vectors)
faissIndexTocpu(index)
index.add(new_ids, new_vectors)
faissIndexTogpu(index, device=0)
```
