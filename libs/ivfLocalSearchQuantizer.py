import faiss
from .base import FaissIndexIVF

class IndexIVFLocalSearchQuantizer(FaissIndexIVF):

    def __init__(self, M=8, nbits=8, **kwargs):
        super().__init__(**kwargs)
        self.M = M
        self.nbits = nbits

    def _build_ivf(self, quantizer, metric, nlist):
        return faiss.IndexIVFLocalSearchQuantizer(
            quantizer,
            quantizer.d,
            nlist,
            self.M,
            self.nbits,
            metric
        )

from .registry import CLASS_REGISTRY
CLASS_REGISTRY['IndexIVFLocalSearchQuantizer'] = IndexIVFLocalSearchQuantizer
