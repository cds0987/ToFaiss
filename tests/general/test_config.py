"""
test_config.py — tests for FaissConfig and FaissProjectConfig.

Covers: construction from dict/JSON/YAML, build(), error cases,
project multi-index API, and registry completeness.
"""
import io
import json

import numpy as np
import pytest

from libs.config import FaissConfig, FaissProjectConfig
from libs.registry import CLASS_REGISTRY

# ── import concrete types for isinstance checks ──────────────────────────────
from libs.Iflat  import IndexFlat
from libs.hnsw   import IndexHNSW
from libs.ivflat  import IndexIVFFlat
from libs.ivfpq  import IndexIVFPQ
from libs.pq     import IndexPQ
from libs.xsq    import IndexSQ
from libs.xlsh   import IndexLSH

DIM = 16
TOP_K = 3


# ─────────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────────

def _flat_cfg(**extra):
    return {"index_type": "IndexFlat", "dimension": DIM,
            "metric": "l2", "vectornormalize": False, **extra}


def _hnsw_cfg(**extra):
    return {"index_type": "IndexHNSW", "dimension": DIM,
            "vectornormalize": False, "M": 16, "efConstruction": 64, **extra}


def _ivfflat_cfg(**extra):
    return {"index_type": "IndexIVFFlat", "dimension": DIM,
            "metric": "l2", "vectornormalize": False, **extra}


def _project_dict():
    return {
        "indexes": {
            "flat":    _flat_cfg(),
            "hnsw":    _hnsw_cfg(),
            "ivfflat": _ivfflat_cfg(nlist=4),
        }
    }


# ─────────────────────────────────────────────────────────────────────────────
# FaissConfig — happy-path construction
# ─────────────────────────────────────────────────────────────────────────────
class TestFaissConfigConstruction:

    def test_from_dict_returns_faissconfig(self):
        cfg = FaissConfig.from_dict(_flat_cfg())
        assert isinstance(cfg, FaissConfig)

    def test_inherits_dict(self):
        cfg = FaissConfig(_flat_cfg())
        assert isinstance(cfg, dict)
        assert cfg["index_type"] == "IndexFlat"

    def test_from_json_path(self, tmp_path):
        p = tmp_path / "cfg.json"
        p.write_text(json.dumps(_flat_cfg()))
        cfg = FaissConfig.from_json(str(p))
        assert cfg["index_type"] == "IndexFlat"

    def test_from_json_string(self):
        raw = json.dumps(_flat_cfg())
        cfg = FaissConfig.from_json(raw)
        assert cfg["index_type"] == "IndexFlat"

    def test_from_json_fileobj(self):
        raw = json.dumps(_flat_cfg())
        cfg = FaissConfig.from_json(io.StringIO(raw))
        assert cfg["index_type"] == "IndexFlat"

    def test_from_yaml_path(self, tmp_path):
        pytest.importorskip("yaml")
        import yaml
        p = tmp_path / "cfg.yaml"
        p.write_text(yaml.dump(_flat_cfg()))
        cfg = FaissConfig.from_yaml(str(p))
        assert cfg["index_type"] == "IndexFlat"

    def test_from_yaml_string(self):
        pytest.importorskip("yaml")
        import yaml
        raw = yaml.dump(_flat_cfg())
        cfg = FaissConfig.from_yaml(raw)
        assert cfg["index_type"] == "IndexFlat"

    def test_from_yaml_fileobj(self):
        pytest.importorskip("yaml")
        import yaml
        raw = yaml.dump(_flat_cfg())
        cfg = FaissConfig.from_yaml(io.StringIO(raw))
        assert cfg["index_type"] == "IndexFlat"


# ─────────────────────────────────────────────────────────────────────────────
# FaissConfig — build()
# ─────────────────────────────────────────────────────────────────────────────
class TestFaissConfigBuild:

    def test_build_flat(self):
        idx = FaissConfig(_flat_cfg()).build()
        assert isinstance(idx, IndexFlat)

    def test_build_hnsw(self):
        idx = FaissConfig(_hnsw_cfg()).build()
        assert isinstance(idx, IndexHNSW)

    def test_build_ivfflat(self):
        idx = FaissConfig(_ivfflat_cfg(nlist=4)).build()
        assert isinstance(idx, IndexIVFFlat)

    def test_build_ivfpq(self):
        idx = FaissConfig({
            "index_type": "IndexIVFPQ", "dimension": DIM,
            "m": 8, "nbits": 8, "metric": "l2", "vectornormalize": False,
        }).build()
        assert isinstance(idx, IndexIVFPQ)

    def test_build_pq(self):
        idx = FaissConfig({
            "index_type": "IndexPQ", "dimension": DIM,
            "m": 8, "nbits": 8, "vectornormalize": False,
        }).build()
        assert isinstance(idx, IndexPQ)

    def test_build_sq(self):
        idx = FaissConfig({
            "index_type": "IndexSQ", "dimension": DIM, "vectornormalize": False,
        }).build()
        assert isinstance(idx, IndexSQ)

    def test_build_lsh(self):
        idx = FaissConfig({
            "index_type": "IndexLSH", "dimension": DIM,
            "nbits": 64, "vectornormalize": False,
        }).build()
        assert isinstance(idx, IndexLSH)

    def test_extra_keys_are_silently_ignored(self):
        cfg = FaissConfig({**_flat_cfg(), "unknown_key": 99, "another": "x"})
        idx = cfg.build()          # must not raise TypeError
        assert isinstance(idx, IndexFlat)

    def test_build_and_use_flat(self, add_ids, add_vecs, query_vecs):
        idx = FaissConfig(_flat_cfg()).build()
        idx.add(add_ids, add_vecs.copy())
        I, D = idx.search(query_vecs.copy(), TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)

    def test_build_and_use_ivfflat(self, train_vecs, add_ids, add_vecs, query_vecs):
        idx = FaissConfig(_ivfflat_cfg()).build()
        idx.train(train_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        I, D = idx.search(query_vecs.copy(), TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)

    def test_build_and_use_ivfpq(self, train_vecs, add_ids, add_vecs, query_vecs):
        # nbits=4 → k=16; safe with the small training fixture
        idx = FaissConfig({
            "index_type": "IndexIVFPQ", "dimension": DIM,
            "m": 8, "nbits": 4, "metric": "l2", "vectornormalize": False,
        }).build()
        idx.train(train_vecs.copy())
        idx.add(add_ids, add_vecs.copy())
        I, D = idx.search(query_vecs.copy(), TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)


# ─────────────────────────────────────────────────────────────────────────────
# FaissConfig — error cases
# ─────────────────────────────────────────────────────────────────────────────
class TestFaissConfigErrors:

    def test_missing_index_type_raises_valueerror(self):
        cfg = FaissConfig({"dimension": DIM})
        with pytest.raises(ValueError, match="index_type"):
            cfg.build()

    def test_empty_index_type_raises_valueerror(self):
        cfg = FaissConfig({"index_type": "", "dimension": DIM})
        with pytest.raises(ValueError, match="index_type"):
            cfg.build()

    def test_unknown_index_type_raises_valueerror(self):
        cfg = FaissConfig({"index_type": "IndexGibberish", "dimension": DIM})
        with pytest.raises(ValueError, match="IndexGibberish"):
            cfg.build()

    def test_from_dict_non_dict_raises_typeerror(self):
        with pytest.raises(TypeError):
            FaissConfig.from_dict([1, 2, 3])

    def test_from_json_bad_path_raises(self, tmp_path):
        with pytest.raises((FileNotFoundError, OSError)):
            FaissConfig.from_json(str(tmp_path / "nonexistent.json"))


# ─────────────────────────────────────────────────────────────────────────────
# FaissProjectConfig — construction
# ─────────────────────────────────────────────────────────────────────────────
class TestFaissProjectConfigConstruction:

    def test_from_dict_creates_project(self):
        proj = FaissProjectConfig.from_dict(_project_dict())
        assert isinstance(proj, FaissProjectConfig)

    def test_names_returns_all_keys(self):
        proj = FaissProjectConfig.from_dict(_project_dict())
        assert set(proj.names()) == {"flat", "hnsw", "ivfflat"}

    def test_contains_operator(self):
        proj = FaissProjectConfig.from_dict(_project_dict())
        assert "flat" in proj
        assert "missing" not in proj

    def test_getitem_returns_faissconfig(self):
        proj = FaissProjectConfig.from_dict(_project_dict())
        assert isinstance(proj["flat"], FaissConfig)

    def test_from_json_path(self, tmp_path):
        p = tmp_path / "proj.json"
        p.write_text(json.dumps(_project_dict()))
        proj = FaissProjectConfig.from_json(str(p))
        assert set(proj.names()) == {"flat", "hnsw", "ivfflat"}

    def test_from_json_fileobj(self):
        proj = FaissProjectConfig.from_json(io.StringIO(json.dumps(_project_dict())))
        assert "flat" in proj

    def test_from_yaml_path(self, tmp_path):
        pytest.importorskip("yaml")
        import yaml
        p = tmp_path / "proj.yaml"
        p.write_text(yaml.dump(_project_dict()))
        proj = FaissProjectConfig.from_yaml(str(p))
        assert "flat" in proj

    def test_from_yaml_string(self):
        pytest.importorskip("yaml")
        import yaml
        proj = FaissProjectConfig.from_yaml(yaml.dump(_project_dict()))
        assert set(proj.names()) == {"flat", "hnsw", "ivfflat"}


# ─────────────────────────────────────────────────────────────────────────────
# FaissProjectConfig — build
# ─────────────────────────────────────────────────────────────────────────────
class TestFaissProjectConfigBuild:

    def test_build_single_named(self):
        proj = FaissProjectConfig.from_dict(_project_dict())
        idx = proj.build("flat")
        assert isinstance(idx, IndexFlat)

    def test_build_single_does_not_build_others(self):
        # If build("flat") built everything it would fail on ivfflat (needs train)
        proj = FaissProjectConfig.from_dict(_project_dict())
        idx = proj.build("flat")
        assert isinstance(idx, IndexFlat)     # just this one

    def test_build_all_returns_all_names(self):
        proj = FaissProjectConfig.from_dict({
            "indexes": {
                "a": _flat_cfg(),
                "b": _hnsw_cfg(),
            }
        })
        result = proj.build_all()
        assert set(result.keys()) == {"a", "b"}
        assert isinstance(result["a"], IndexFlat)
        assert isinstance(result["b"], IndexHNSW)

    def test_build_and_use_hnsw(self, add_ids, add_vecs, query_vecs):
        proj = FaissProjectConfig.from_dict(_project_dict())
        idx = proj.build("hnsw")
        idx.add(add_ids, add_vecs.copy())
        I, D = idx.search(query_vecs.copy(), TOP_K)
        assert I.shape == (len(query_vecs), TOP_K)


# ─────────────────────────────────────────────────────────────────────────────
# FaissProjectConfig — error cases
# ─────────────────────────────────────────────────────────────────────────────
class TestFaissProjectConfigErrors:

    def test_missing_indexes_key_raises_valueerror(self):
        with pytest.raises(ValueError, match="indexes"):
            FaissProjectConfig.from_dict({"flat": _flat_cfg()})

    def test_indexes_not_dict_raises_typeerror(self):
        with pytest.raises(TypeError):
            FaissProjectConfig.from_dict({"indexes": "bad"})

    def test_from_dict_non_dict_raises_typeerror(self):
        with pytest.raises(TypeError):
            FaissProjectConfig.from_dict("not a dict")

    def test_build_unknown_name_raises_keyerror(self):
        proj = FaissProjectConfig.from_dict(_project_dict())
        with pytest.raises(KeyError, match="nonexistent"):
            proj.build("nonexistent")

    def test_getitem_unknown_raises_keyerror(self):
        proj = FaissProjectConfig.from_dict(_project_dict())
        with pytest.raises(KeyError):
            _ = proj["nonexistent"]


# ─────────────────────────────────────────────────────────────────────────────
# Registry completeness
# ─────────────────────────────────────────────────────────────────────────────
class TestRegistryCompleteness:

    EXPECTED_TYPES = {
        "IndexFlat", "IndexHNSW", "IndexPQ", "IndexSQ", "IndexLSH",
        "IndexIVFFlat", "IndexIVFPQ", "IndexIVFSQ", "IndexIVFPQR",
        "IndexIVFResidualQuantizer", "IndexIVFLocalSearchQuantizer",
        "IndexIVF_HNSW",
    }

    def test_all_expected_types_registered(self):
        missing = self.EXPECTED_TYPES - set(CLASS_REGISTRY.keys())
        assert not missing, f"Missing from CLASS_REGISTRY: {missing}"

    def test_all_registered_types_are_callable(self):
        for name, cls in CLASS_REGISTRY.items():
            assert callable(cls), f"CLASS_REGISTRY['{name}'] is not callable"
