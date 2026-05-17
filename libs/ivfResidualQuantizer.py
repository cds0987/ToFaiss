import faiss
from .base import FaissIndexIVF


class IndexIVFResidualQuantizer(FaissIndexIVF):

    def __init__(self, M: int = 8, nbits: int = 8, **kwargs):
        super().__init__(**kwargs)
        self.M = M
        self.nbits = nbits

    def _build_ivf(self, quantizer, metric, nlist):
        index = faiss.IndexIVFResidualQuantizer(
            quantizer,
            quantizer.d,
            nlist,
            self.M,
            self.nbits,
            metric
        )
        index.by_residual = True
        return index

from .registry import CLASS_REGISTRY
CLASS_REGISTRY['IndexIVFResidualQuantizer'] = IndexIVFResidualQuantizer
