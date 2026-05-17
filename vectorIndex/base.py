from abc import ABC, abstractmethod
from typing import Tuple

import numpy as np


class VectorIndex(ABC):

    @abstractmethod
    def add(self, ids: np.ndarray, vectors: np.ndarray):
        pass

    @abstractmethod
    def search(self, query_vector: np.ndarray, top_k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        pass

    async def async_search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        import asyncio
        return await asyncio.to_thread(self.search, query_vector, top_k)

    @abstractmethod
    def delete(self, ids: np.ndarray):
        pass

    @abstractmethod
    def save(self, path: str):
        pass

    def load(self, path: str):
        pass
