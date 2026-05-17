# Index Types

All 10 index types, their parameters, use cases, and tradeoffs.

---

## Class Hierarchy

```
VectorIndex (abstract)
└── FaissIndex
    ├── IndexFlat          exact search
    ├── IndexHNSW          graph-based approximate
    ├── IndexPQ            product quantization
    ├── IndexSQ            scalar quantization
    ├── IndexLSH           locality-sensitive hashing
    └── FaissIndexIVF      IVF base (requires training)
        ├── IndexIVFFlat
        ├── IndexIVFPQ
        ├── IndexIVFSQ
        ├── IndexIVFPQR
        ├── IndexIVFResidualQuantizer
        ├── IndexIVFLocalSearchQuantizer
        └── IndexIVF_HNSW
```

---

## Common Parameters (all indexes)

| Parameter | Type | Default | Description |
|---|---|---|---|
| `dimension` | int | 384 | Vector dimension |
| `vectornormalize` | bool | True | L2-normalize vectors before add/search |
| `metric` | str | `"ip"` | `"ip"` (inner product) or `"l2"` (Euclidean) |

> **Note**: `metric="ip"` with `vectornormalize=True` is equivalent to cosine similarity.

---

## Non-IVF Indexes

These indexes do **not** require training. Call `_create_index()` before `add()`.

### IndexFlat

Exact brute-force search. Guarantees perfect recall.

```python
from libs import IndexFlat

index = IndexFlat(
    dimension=128,
    metric="l2",        # or "ip"
    vectornormalize=False,
)
index._create_index()
```

| Parameter | Default | Notes |
|---|---|---|
| `dimension` | 384 | |
| `metric` | `"ip"` | `"ip"` requires `vectornormalize=True` |
| `vectornormalize` | `True` | |

- Recall: **100%**
- Memory: `4 × N × D` bytes (float32, no compression)
- Scales to: ~1M vectors (larger → slow)
- Supports delete: yes

---

### IndexHNSW

Hierarchical Navigable Small World graph. Very fast queries, good recall.

```python
from libs import IndexHNSW

index = IndexHNSW(
    dimension=128,
    M=32,               # connections per node (higher = better recall, more memory)
    efConstruction=200, # build-time quality (higher = better graph, slower build)
    vectornormalize=True,
)
index._create_index()
```

| Parameter | Default | Notes |
|---|---|---|
| `M` | 32 | 16–64 typical range |
| `efConstruction` | 200 | 100–500 typical range |

- Recall: ~95–99%
- Memory: ~`(4 × D + 8 × M)` bytes per vector
- Scales to: 10M+ vectors
- Supports delete: **no** (raises `RuntimeError`)

---

### IndexPQ

Product Quantization. Compresses vectors into compact codes.

```python
from libs import IndexPQ

index = IndexPQ(
    dimension=128,
    m=8,      # number of sub-vectors (must divide dimension evenly)
    nbits=8,  # bits per sub-vector code (8 → 256 codewords)
    vectornormalize=True,
)
index._create_index()
index.train(train_vectors)  # PQ requires training
```

| Parameter | Default | Notes |
|---|---|---|
| `m` | 8 | `dimension` must be divisible by `m` |
| `nbits` | 8 | Use 4 for small training sets |

- Memory: `m × nbits / 8` bytes per vector
- Recall: ~85–95% (lossy)
- Requires training: yes

---

### IndexSQ

Scalar Quantization. Better recall than PQ at same memory cost.

```python
from libs import IndexSQ
import faiss

index = IndexSQ(
    dimension=128,
    qtype=faiss.ScalarQuantizer.QT_8bit,  # 8-bit quantization
    vectornormalize=True,
)
index._create_index()
index.train(train_vectors)
```

| `qtype` options | Memory | Notes |
|---|---|---|
| `QT_8bit` | 1 byte/dim | Default |
| `QT_4bit` | 0.5 byte/dim | More compression |
| `QT_fp16` | 2 bytes/dim | Higher precision |

- Recall: ~97–99% (better than PQ)
- Requires training: yes

---

### IndexLSH

Locality-Sensitive Hashing. Binary hashing, no training needed.

```python
from libs import IndexLSH

index = IndexLSH(
    dimension=128,
    nbits=256,  # hash code length (≥ dimension recommended)
    vectornormalize=True,
)
index._create_index()
# No training required
```

| Parameter | Default | Notes |
|---|---|---|
| `nbits` | 256 | Higher = better recall, more memory |

- Recall: ~60–80% (low, but very fast)
- Memory: `nbits / 8` bytes per vector
- Requires training: no

---

## IVF Indexes (require training)

IVF (Inverted File) indexes cluster vectors into `nlist` groups. At search time, only `nprobe` groups are scanned.

### Common IVF Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `nlist` | int | auto | Number of IVF clusters. Auto = `max(1, N_train / min_points_per_centroid)` |
| `nprobe` | int | None | Clusters to scan at search time. Set at construction, applied after training |
| `min_points_per_centroid` | int | FAISS default (39) | Minimum training points per cluster |
| `pca_dim` | int | None | Reduce vectors to this dim before indexing (PCA pre-transform) |

**nprobe vs recall tradeoff**: higher nprobe → better recall, slower search. Start with `nprobe = nlist * 0.1`.

---

### IndexIVFFlat

IVF with exact distance computation within each cluster.

```python
from libs import IndexIVFFlat

index = IndexIVFFlat(
    dimension=128,
    nlist=256,   # or None for auto
    nprobe=32,
    metric="l2",
    vectornormalize=False,
)
index.train(train_vectors)
index.add(ids, add_vectors)
```

- Recall: ~95–99% (depends on nprobe)
- Memory: same as flat per cluster
- Best for: medium datasets (100k–10M), balanced recall/speed

---

### IndexIVFPQ

IVF + Product Quantization. Best memory efficiency for large datasets.

```python
from libs import IndexIVFPQ

index = IndexIVFPQ(
    dimension=128,
    m=8,      # PQ sub-vectors
    nbits=4,  # bits per code (4 for small datasets, 8 for large)
    nlist=256,
    nprobe=32,
    metric="l2",
)
index.train(train_vectors)
```

- Memory: `m × nbits / 8` bytes per vector
- Recall: ~85–95%
- Best for: 10M+ vectors, memory-constrained environments

---

### IndexIVFSQ

IVF + Scalar Quantization. Better recall than IVFPQ.

```python
from libs import IndexIVFSQ
import faiss

index = IndexIVFSQ(
    dimension=128,
    qtype=faiss.ScalarQuantizer.QT_8bit,
    nlist=256,
    nprobe=32,
    metric="l2",
)
index.train(train_vectors)
```

---

### IndexIVFPQR

IVF + PQ with Refinement. Re-ranks top results using the original vectors.

```python
from libs import IndexIVFPQR

index = IndexIVFPQR(
    dimension=128,
    m=8,           # PQ sub-vectors for coarse search
    nbits=4,
    m_refine=8,    # PQ sub-vectors for refinement
    nbits_refine=4,
    nlist=256,
    nprobe=32,
    metric="l2",
)
index.train(train_vectors)
```

- Recall: higher than IVFPQ due to refinement step
- Latency: higher than IVFPQ (two-stage search)

---

### IndexIVFResidualQuantizer

IVF + Residual Quantization. Encodes quantization residuals for better accuracy.

```python
from libs import IndexIVFResidualQuantizer

index = IndexIVFResidualQuantizer(
    dimension=128,
    M=8,     # residual quantization stages
    nbits=8,
    nlist=256,
    nprobe=32,
    metric="l2",
)
index.train(train_vectors)
```

---

### IndexIVFLocalSearchQuantizer

IVF + Local Search Quantization. Alternative quantizer with local search optimization.

```python
from libs import IndexIVFLocalSearchQuantizer

index = IndexIVFLocalSearchQuantizer(
    dimension=128,
    M=8,
    nbits=8,
    nlist=256,
    nprobe=32,
    metric="l2",
)
index.train(train_vectors)
```

---

### IndexIVF_HNSW

IVF where the quantizer (cluster assignment) uses an HNSW graph instead of flat search. Faster assignment at large nlist.

```python
from libs import IndexIVF_HNSW

index = IndexIVF_HNSW(
    dimension=128,
    M=32,              # HNSW graph connections
    efConstruction=200,
    nlist=1024,        # can afford large nlist because HNSW assignment is fast
    nprobe=64,
    metric="l2",
)
index.train(train_vectors)
```

- Best for: very large nlist (1k+) where flat quantizer assignment becomes a bottleneck

---

## Comparison Table

| Index | Training | Delete | Memory | Recall | Best Scale |
|---|---|---|---|---|---|
| `IndexFlat` | No | Yes | High (4×D×N bytes) | 100% | < 1M |
| `IndexHNSW` | No | **No** | Medium | 95–99% | 1M–50M |
| `IndexPQ` | Yes | Yes | Low | 85–95% | 1M–50M |
| `IndexSQ` | Yes | Yes | Medium-low | 97–99% | 1M–50M |
| `IndexLSH` | No | Yes | Low | 60–80% | < 5M |
| `IndexIVFFlat` | Yes | Yes | High | 95–99% | 100k–10M |
| `IndexIVFPQ` | Yes | Yes | **Very low** | 85–95% | 10M+ |
| `IndexIVFSQ` | Yes | Yes | Low | 95–98% | 1M–50M |
| `IndexIVFPQR` | Yes | Yes | Low | 90–97% | 1M–20M |
| `IndexIVFResidualQuantizer` | Yes | Yes | Low | 90–97% | 1M–20M |
| `IndexIVFLocalSearchQuantizer` | Yes | Yes | Low | 90–97% | 1M–20M |
| `IndexIVF_HNSW` | Yes | Yes | Medium | 95–99% | 1M–100M |
