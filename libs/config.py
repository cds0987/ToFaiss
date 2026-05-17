"""
config.py — config-driven FAISS index instantiation.

Allows developers to declare index type and parameters in a dict, JSON
file, or YAML file, then call .build() to get a ready-to-use index object.

    # single index
    cfg = FaissConfig({"index_type": "IndexIVFPQ", "dimension": 768, "m": 8})
    idx = cfg.build()
    idx.train(vecs)

    # project with multiple named indexes
    proj = FaissProjectConfig.from_yaml("project.yaml")
    retriever = proj.build("retriever")
    cache     = proj.build("cache")

Key design decisions
--------------------
- Uses ``index_type`` (not ``class``) as the discriminator so project configs
  are visually distinct from the save/load metadata format.
- FaissConfig inherits dict so it can be passed anywhere a plain dict is
  expected (serialization, logging, etc.).
- filter_kwargs strips unknown keys, consistent with the load system.
- All class modules are imported here to ensure CLASS_REGISTRY is populated
  even when config.py is the sole entry point.
"""

import io
import json
import os
from typing import Any, Dict, Union

from .registry import CLASS_REGISTRY, filter_kwargs

# ── Ensure every index class is registered ──────────────────────────────────
# These imports are intentionally side-effect-only (populate CLASS_REGISTRY).
from . import ivflat           # noqa: F401
from . import ivfpq            # noqa: F401
from . import ivfsq            # noqa: F401
from . import ivfpqr           # noqa: F401
from . import ivfResidualQuantizer   # noqa: F401
from . import ivfLocalSearchQuantizer  # noqa: F401
from . import ivfhnsq          # noqa: F401
from . import Iflat            # noqa: F401
from . import hnsw             # noqa: F401
from . import pq               # noqa: F401
from . import xsq              # noqa: F401
from . import xlsh             # noqa: F401


# ─────────────────────────────────────────────────────────────────────────────
# FaissConfig
# ─────────────────────────────────────────────────────────────────────────────

class FaissConfig(dict):
    """
    Configuration for a single FAISS index.

    Must contain the key ``index_type`` whose value matches a key in
    CLASS_REGISTRY (e.g. ``"IndexIVFFlat"``, ``"IndexHNSW"``).
    All other keys are forwarded as constructor kwargs; unknown keys are
    silently ignored via filter_kwargs.

    Inherits :class:`dict` so the config is directly JSON-serialisable and
    can be compared, merged, or logged without unwrapping.
    """

    _TYPE_KEY = "index_type"

    # ── constructors ─────────────────────────────────────────────────────────

    @classmethod
    def from_dict(cls, d: dict) -> "FaissConfig":
        if not isinstance(d, dict):
            raise TypeError(f"Expected dict, got {type(d).__name__}")
        return cls(d)

    @classmethod
    def from_json(cls, source: Union[str, os.PathLike, io.IOBase]) -> "FaissConfig":
        """
        Accept a JSON path string, pathlib.Path, raw JSON string, or
        file-like object.
        """
        if hasattr(source, "read"):
            data = json.load(source)
        else:
            text = str(source)
            # heuristic: if no newlines and not a JSON literal → treat as path
            stripped = text.strip()
            if stripped.startswith("{") or stripped.startswith("["):
                data = json.loads(text)
            else:
                with open(text, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
        return cls.from_dict(data)

    @classmethod
    def from_yaml(cls, source: Union[str, os.PathLike, io.IOBase]) -> "FaissConfig":
        """
        Accept a YAML path string, pathlib.Path, raw YAML string, or
        file-like object. Requires PyYAML.
        """
        yaml = _require_yaml()
        if hasattr(source, "read"):
            data = yaml.safe_load(source)
        else:
            text = str(source)
            # if it contains newlines it is almost certainly a raw YAML string
            if "\n" in text:
                data = yaml.safe_load(text)
            else:
                with open(text, "r", encoding="utf-8") as fh:
                    data = yaml.safe_load(fh)
        return cls.from_dict(data)

    # ── validation ───────────────────────────────────────────────────────────

    def _resolve_class(self) -> type:
        index_type = self.get(self._TYPE_KEY)
        if not index_type:
            raise ValueError(
                f"FaissConfig is missing required key '{self._TYPE_KEY}'. "
                f"Available types: {sorted(CLASS_REGISTRY)}"
            )
        if index_type not in CLASS_REGISTRY:
            raise ValueError(
                f"Unknown index_type '{index_type}'. "
                f"Registered types: {sorted(CLASS_REGISTRY)}"
            )
        return CLASS_REGISTRY[index_type]

    # ── build ─────────────────────────────────────────────────────────────────

    def build(self):
        """Instantiate and return the configured FAISS index object."""
        cls = self._resolve_class()
        params = {k: v for k, v in self.items() if k != self._TYPE_KEY}
        kwargs = filter_kwargs(cls, params)
        return cls(**kwargs)

    def __repr__(self) -> str:
        return f"FaissConfig({dict.__repr__(self)})"


# ─────────────────────────────────────────────────────────────────────────────
# FaissProjectConfig
# ─────────────────────────────────────────────────────────────────────────────

class FaissProjectConfig:
    """
    Holds multiple named :class:`FaissConfig` entries for a project.

    Expected dict / JSON / YAML layout::

        {
            "indexes": {
                "retriever": {"index_type": "IndexIVFFlat",  "dimension": 768},
                "cache":     {"index_type": "IndexHNSW",     "dimension": 768}
            }
        }

    The top-level key ``"indexes"`` is mandatory.
    """

    _TOP_KEY = "indexes"

    def __init__(self, configs: Dict[str, FaissConfig]):
        if not isinstance(configs, dict):
            raise TypeError(f"Expected dict, got {type(configs).__name__}")
        self._configs: Dict[str, FaissConfig] = configs

    # ── constructors ─────────────────────────────────────────────────────────

    @classmethod
    def from_dict(cls, d: dict) -> "FaissProjectConfig":
        if not isinstance(d, dict):
            raise TypeError(f"Expected dict, got {type(d).__name__}")
        raw = d.get(cls._TOP_KEY)
        if raw is None:
            raise ValueError(
                f"FaissProjectConfig dict must contain top-level key "
                f"'{cls._TOP_KEY}'. Got keys: {list(d.keys())}"
            )
        if not isinstance(raw, dict):
            raise TypeError(
                f"'{cls._TOP_KEY}' must map names to config dicts, "
                f"got {type(raw).__name__}"
            )
        return cls({name: FaissConfig.from_dict(cfg) for name, cfg in raw.items()})

    @classmethod
    def from_json(cls, source: Union[str, os.PathLike, io.IOBase]) -> "FaissProjectConfig":
        if hasattr(source, "read"):
            data = json.load(source)
        else:
            text = str(source)
            stripped = text.strip()
            if stripped.startswith("{") or stripped.startswith("["):
                data = json.loads(text)
            else:
                with open(text, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
        return cls.from_dict(data)

    @classmethod
    def from_yaml(cls, source: Union[str, os.PathLike, io.IOBase]) -> "FaissProjectConfig":
        yaml = _require_yaml()
        if hasattr(source, "read"):
            data = yaml.safe_load(source)
        else:
            text = str(source)
            if "\n" in text:
                data = yaml.safe_load(text)
            else:
                with open(text, "r", encoding="utf-8") as fh:
                    data = yaml.safe_load(fh)
        return cls.from_dict(data)

    # ── introspection ─────────────────────────────────────────────────────────

    def names(self):
        """Return list of registered index names."""
        return list(self._configs.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._configs

    def __getitem__(self, name: str) -> FaissConfig:
        if name not in self._configs:
            raise KeyError(
                f"No config named '{name}'. Available: {self.names()}"
            )
        return self._configs[name]

    # ── build ─────────────────────────────────────────────────────────────────

    def build(self, name: str):
        """Build and return one named index."""
        return self[name].build()

    def build_all(self) -> Dict[str, Any]:
        """Build all indexes. Returns ``{name: index_instance}``."""
        return {name: cfg.build() for name, cfg in self._configs.items()}

    def __repr__(self) -> str:
        return f"FaissProjectConfig(indexes={self.names()})"


# ─────────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────────

def _require_yaml():
    try:
        import yaml
        return yaml
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required for YAML support. "
            "Install it with: pip install pyyaml"
        ) from exc
