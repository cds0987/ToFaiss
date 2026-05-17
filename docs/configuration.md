# Configuration

Config-driven index instantiation via `FaissConfig` (single index) and `FaissProjectConfig` (multiple indexes).

---

## FaissConfig

A `dict` subclass that holds index parameters and can instantiate the index via `build()`.

### Creating a config

**From dict:**
```python
from libs import FaissConfig

config = FaissConfig.from_dict({
    "index_type": "IndexIVFFlat",
    "dimension": 128,
    "nprobe": 32,
    "metric": "l2",
    "vectornormalize": False,
})
```

**From JSON file:**
```python
config = FaissConfig.from_json("config.json")
config = FaissConfig.from_json(Path("config.json"))
config = FaissConfig.from_json(open("config.json"))
```

**From YAML file** (requires `pyyaml`):
```python
config = FaissConfig.from_yaml("config.yaml")
config = FaissConfig.from_yaml(yaml_string)
config = FaissConfig.from_yaml(open("config.yaml"))
```

### Building an index

```python
index = config.build()
# Returns the instantiated index class with all parameters applied.
# Does NOT train or add vectors.
```

### Config dict behavior

`FaissConfig` inherits `dict`, so standard dict operations work:

```python
config["dimension"]          # 128
"nprobe" in config           # True
config.get("nlist", None)    # None if not set
```

Unknown keys are silently ignored — safe to include extra metadata.

---

## JSON format

```json
{
    "index_type": "IndexIVFFlat",
    "dimension": 128,
    "nlist": 256,
    "nprobe": 32,
    "metric": "l2",
    "vectornormalize": false
}
```

### IndexFlat
```json
{
    "index_type": "IndexFlat",
    "dimension": 128,
    "metric": "ip",
    "vectornormalize": true
}
```

### IndexHNSW
```json
{
    "index_type": "IndexHNSW",
    "dimension": 128,
    "M": 32,
    "efConstruction": 200,
    "vectornormalize": true
}
```

### IndexIVFPQ
```json
{
    "index_type": "IndexIVFPQ",
    "dimension": 128,
    "m": 8,
    "nbits": 4,
    "nlist": 256,
    "nprobe": 32,
    "metric": "l2",
    "vectornormalize": false
}
```

---

## YAML format

```yaml
index_type: IndexIVFFlat
dimension: 128
nlist: 256
nprobe: 32
metric: l2
vectornormalize: false
```

---

## FaissProjectConfig

Manages multiple named indexes in a single config file.

### Structure

```json
{
    "indexes": {
        "text_embeddings": {
            "index_type": "IndexIVFFlat",
            "dimension": 768,
            "nprobe": 64,
            "metric": "ip",
            "vectornormalize": true
        },
        "image_embeddings": {
            "index_type": "IndexIVFPQ",
            "dimension": 512,
            "m": 16,
            "nbits": 8,
            "nprobe": 32,
            "metric": "l2",
            "vectornormalize": false
        }
    }
}
```

```yaml
# project.yaml
indexes:
  text_embeddings:
    index_type: IndexIVFFlat
    dimension: 768
    nprobe: 64
    metric: ip
    vectornormalize: true

  image_embeddings:
    index_type: IndexIVFPQ
    dimension: 512
    m: 16
    nbits: 8
    nprobe: 32
    metric: l2
    vectornormalize: false
```

### Usage

```python
from libs import FaissProjectConfig

project = FaissProjectConfig.from_yaml("project.yaml")

# Access individual configs
config = project["text_embeddings"]   # returns FaissConfig

# Check membership
"text_embeddings" in project          # True

# List all names
project.names()                       # ["text_embeddings", "image_embeddings"]

# Build one index
text_index = project.build("text_embeddings")

# Build all indexes at once
all_indexes = project.build_all()
# {"text_embeddings": <IndexIVFFlat>, "image_embeddings": <IndexIVFPQ>}
```

---

## CLASS_REGISTRY

All index classes are registered in `libs.registry.CLASS_REGISTRY` under their class name:

```python
from libs.registry import CLASS_REGISTRY

CLASS_REGISTRY.keys()
# dict_keys(['IndexFlat', 'IndexHNSW', 'IndexPQ', 'IndexSQ', 'IndexLSH',
#            'IndexIVFFlat', 'IndexIVFPQ', 'IndexIVFSQ', 'IndexIVFPQR',
#            'IndexIVF_HNSW', 'IndexIVFResidualQuantizer',
#            'IndexIVFLocalSearchQuantizer'])
```

`FaissConfig.build()` looks up `index_type` in this registry. Using an unknown `index_type` raises `ValueError`.

---

## Error handling

| Situation | Exception |
|---|---|
| Missing `index_type` key | `ValueError` |
| Empty `index_type` string | `ValueError` |
| Unknown `index_type` value | `ValueError` |
| Non-dict passed to `from_dict` | `TypeError` |
| File not found | `FileNotFoundError` |
| Missing `indexes` key in project | `ValueError` |
| `indexes` value is not a dict | `TypeError` |
| Build unknown index name | `KeyError` |
| Access unknown index name | `KeyError` |
