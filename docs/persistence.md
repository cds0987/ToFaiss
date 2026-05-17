# Persistence

Indexes can be saved and loaded from the local filesystem or HuggingFace Hub. Every save also writes a metadata JSON file that records the index class and parameters, enabling full reconstruction.

---

## Save

### Via index instance

```python
# Save to local filesystem
index.save(directory="/data/indexes", filename="my_index", local=True)
# Creates: /data/indexes/my_index.faiss
#          /data/indexes/my_index.json

# Save to HuggingFace Hub (dataset repo)
index.save(directory="username/my-dataset", filename="my_index")
# Uploads: username/my-dataset/my_index.faiss
#          username/my-dataset/my_index.json
```

### Via utility functions

```python
from libs.utils import save_faiss_local, save_faiss_hf

# Local
path = save_faiss_local(index.index, directory="/data", filename="my_index")

# HuggingFace Hub
ref = save_faiss_hf(index.index, repo_id="username/my-dataset", filename="my_index")
```

---

## Load

### Full reconstruction (recommended)

`load_faiss_index` reads both the `.faiss` file and the metadata `.json`, then reconstructs the original wrapper class with all parameters.

```python
from libs import load_faiss_index

# From local filesystem
index = load_faiss_index(
    directoryidx="/data/indexes",
    fileidx="my_index",
    directorymeta="/data/indexes",
    filemeta="my_index",
)

# From HuggingFace Hub
index = load_faiss_index(
    directoryidx="username/my-dataset",
    fileidx="my_index.faiss",
    directorymeta="username/my-dataset",
    filemeta="my_index.json",
)
```

The returned object is the original wrapper instance (`IndexIVFFlat`, `IndexFlat`, etc.) with all its parameters restored, ready for `search()`.

### Raw FAISS index only

```python
from libs.utils import load_faiss_local, load_faiss_hf

# Local — returns bare faiss.Index object
index = load_faiss_local(directory="/data/indexes", filename="my_index")

# HuggingFace Hub — downloads to HF cache, returns bare faiss.Index
index = load_faiss_hf(repo_id="username/my-dataset", filename="my_index.faiss")
```

---

## HuggingFace Hub setup

Set credentials via environment variable or `.env` file:

```dotenv
HUGGINGFACE_API_KEY=hf_xxxxxxxxxxxxxxxxxxxx
HUGGINGFACE_USERNAME=your-username
```

The library maps `HUGGINGFACE_API_KEY` → `HF_TOKEN` which `huggingface_hub` reads automatically.

All indexes are stored as **dataset** repos (`repo_type="dataset"`).

Create the repo once before first upload:

```python
from huggingface_hub import create_repo
create_repo("username/my-dataset", repo_type="dataset", exist_ok=True)
```

---

## Metadata format

The metadata JSON records enough information to reconstruct the wrapper:

```json
{
    "class": "IndexIVFFlat",
    "dimension": 128,
    "nlist": 256,
    "metric": "ip",
    "m": null,
    "nbits": null,
    "pca_dim": null,
    "vectornormalize": true,
    "min_points_per_centroid": 39,
    "gpu": false
}
```

`load_faiss_index` uses `CLASS_REGISTRY` to look up the class by `"class"`, then calls `filter_kwargs` to pass only the relevant parameters to the constructor.

---

## GPU indexes

GPU indexes are automatically converted to CPU before saving:

```python
# _prepare_index_for_saving() calls faiss.index_gpu_to_cpu() if needed
index.save(directory="/data", filename="gpu_index", local=True)
# Saved as a CPU index — reload on any machine
```

---

## File naming

The `.faiss` extension is appended automatically if not present:

```python
save_faiss_local(index, "/data", "my_index")    # → /data/my_index.faiss
save_faiss_local(index, "/data", "my_index.faiss")  # → /data/my_index.faiss (no double extension)
```
