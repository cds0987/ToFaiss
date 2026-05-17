import logging

from .registry import from_metadata
from .utils import load_faiss_hf, load_faiss_local
from utils.loadHgface import load_json_hf
from utils.loadFileLocal import load_json_local

logger = logging.getLogger(__name__)


def _metadata_filename(filemeta: str, fileidx: str) -> str:
    return (filemeta or fileidx) + "meta.json"


def _load_local_artifacts(
    directoryidx: str,
    fileidx: str,
    directorymeta: str,
    filemeta: str,
):
    index = load_faiss_local(directoryidx, fileidx)
    metadata = load_json_local(
        directorymeta or directoryidx,
        _metadata_filename(filemeta, fileidx),
    )
    return index, metadata


def _load_hf_artifacts(
    directoryidx: str,
    fileidx: str,
    directorymeta: str,
    filemeta: str,
):
    index = load_faiss_hf(directoryidx, fileidx)
    metadata = load_json_hf(
        directorymeta or directoryidx,
        _metadata_filename(filemeta, fileidx),
    )
    return index, metadata


def load_faiss_index(
    directoryidx: str = None,
    fileidx: str = None,
    directorymeta: str = None,
    filemeta: str = None,
    **kwargs,
):
    """
    Load a FAISS index and reconstruct its wrapper object.

    The index binary and metadata JSON must come from the same backend.
    We first try the local filesystem for both artifacts, then try
    HuggingFace Hub for both artifacts.
    """
    try:
        index, metadata = _load_local_artifacts(
            directoryidx=directoryidx,
            fileidx=fileidx,
            directorymeta=directorymeta,
            filemeta=filemeta,
        )
        logger.info("Loaded index and metadata from local storage.")
    except FileNotFoundError:
        logger.info("Local artifact set missing or incomplete, trying HuggingFace Hub.")
        try:
            index, metadata = _load_hf_artifacts(
                directoryidx=directoryidx,
                fileidx=fileidx,
                directorymeta=directorymeta,
                filemeta=filemeta,
            )
        except Exception as exc:
            raise FileNotFoundError(
                f"Index '{fileidx}' and matching metadata were not found locally "
                "or on HuggingFace Hub."
            ) from exc

    faiss_index = from_metadata(metadata)
    faiss_index.index = index

    # FAISS resets nprobe to 1 when reading IVF indexes from disk.
    if getattr(faiss_index, "nprobe", None) is not None:
        faiss_index.set_nprobe(faiss_index.nprobe)

    return faiss_index
