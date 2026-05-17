import logging
import os
import tempfile

import faiss
from huggingface_hub import upload_file, hf_hub_download

logger = logging.getLogger(__name__)


# ── filename helpers ──────────────────────────────────────────────────────────

def _normalize_faiss_filename(filename: str) -> str:
    if not filename.endswith(".faiss"):
        filename = filename + ".faiss"
    return filename


# ── metadata ──────────────────────────────────────────────────────────────────

def _get_metadata(obj) -> dict:
    return {
        "class":                   obj.__class__.__name__,
        "dimension":               getattr(obj, "dimension", None),
        "nlist":                   getattr(obj, "nlist", None),
        "nprobe":                  getattr(obj, "nprobe", None),
        "metric":                  getattr(obj, "metric", None),
        # lowercase m/nbits: IndexIVFPQ, IndexPQ, IndexLSH
        "m":                       getattr(obj, "m", None),
        "nbits":                   getattr(obj, "nbits", None),
        # uppercase M/efConstruction: IndexHNSW, IndexIVF_HNSW,
        #   IndexIVFLocalSearchQuantizer, IndexIVFResidualQuantizer
        "M":                       getattr(obj, "M", None),
        "efConstruction":          getattr(obj, "efConstruction", None),
        # qtype: IndexSQ, IndexIVFSQ
        "qtype":                   getattr(obj, "qtype", None),
        # IndexIVFPQR refinement stage
        "m_refine":                getattr(obj, "m_refine", None),
        "nbits_refine":            getattr(obj, "nbits_refine", None),
        "pca_dim":                 getattr(obj, "pca_dim", None),
        "vectornormalize":         getattr(obj, "vectornormalize", False),
        "min_points_per_centroid": getattr(obj, "min_points_per_centroid", None),
        "gpu":                     True if getattr(obj, "gpu", 0) == 1 else False,
    }


# ── GPU / CPU conversion ──────────────────────────────────────────────────────

def _prepare_index_for_saving(index, clone: bool = False):
    """Move index to CPU if needed, then optionally clone it."""
    if hasattr(faiss, "index_gpu_to_cpu"):
        try:
            index = faiss.index_gpu_to_cpu(index)
        except RuntimeError:
            pass  # already a CPU index

    if clone:
        index = faiss.clone_index(index)

    return index


# ── local save / load ─────────────────────────────────────────────────────────

def save_faiss_local(index, directory: str, filename: str) -> str:
    filename = _normalize_faiss_filename(filename)
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, filename)
    index = _prepare_index_for_saving(index, clone=True)
    faiss.write_index(index, path)
    logger.info("Saved index to %s", path)
    return path


def load_faiss_local(directory: str, filename: str):
    filename = _normalize_faiss_filename(filename)
    path = os.path.join(directory, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Index not found: {path}")
    return faiss.read_index(path)


# ── HuggingFace save / load ───────────────────────────────────────────────────

def save_faiss_hf(index, repo_id: str, filename: str) -> str:
    filename = _normalize_faiss_filename(filename)
    index = _prepare_index_for_saving(index)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, filename)
        faiss.write_index(index, path)
        upload_file(
            repo_id=repo_id,
            repo_type="dataset",
            path_or_fileobj=path,
            path_in_repo=filename,
        )
    logger.info("Uploaded index to %s/%s", repo_id, filename)
    return f"{repo_id}/{filename}"


def load_faiss_hf(repo_id: str, filename: str):
    filename = _normalize_faiss_filename(filename)
    path = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename=filename,
    )
    return faiss.read_index(path)


# ── misc ──────────────────────────────────────────────────────────────────────

def get_faiss_min_points_per_centroid() -> int:
    clus = faiss.Clustering(1, 1)
    return clus.min_points_per_centroid


def get_printable_index(index):
    actual_index = index.index if hasattr(index, "index") else index
    return faiss.downcast_index(actual_index)
