"""
test_async_basic.py — correctness tests for async_search.

Covers: return shape, parity with sync search, 1-D query reshape,
and concurrent correctness (many tasks, mixed top_k).
"""
import asyncio

import numpy as np
import pytest

from libs.Iflat import IndexFlat
from libs.ivflat import IndexIVFFlat

DIM = 16


@pytest.fixture()
def flat_index(add_vecs, add_ids):
    idx = IndexFlat(dimension=DIM, metric="l2", vectornormalize=False)
    idx.add(add_ids, add_vecs)
    return idx


@pytest.fixture()
def ivf_index(train_vecs, add_vecs, add_ids):
    idx = IndexIVFFlat(dimension=DIM, nprobe=2, metric="l2", vectornormalize=False)
    idx.train(train_vecs)
    idx.add(add_ids, add_vecs)
    return idx


class TestAsyncSearchBasic:

    @pytest.mark.asyncio
    async def test_returns_ids_and_distances(self, flat_index, query_vecs):
        I, D = await flat_index.async_search(query_vecs, top_k=3)
        assert I.shape == (len(query_vecs), 3)
        assert D.shape == (len(query_vecs), 3)

    @pytest.mark.asyncio
    async def test_matches_sync_search(self, flat_index, query_vecs):
        I_async, D_async = await flat_index.async_search(query_vecs, top_k=5)
        I_sync, D_sync = flat_index.search(query_vecs, top_k=5)
        np.testing.assert_array_equal(I_async, I_sync)
        np.testing.assert_allclose(D_async, D_sync)

    @pytest.mark.asyncio
    async def test_1d_query_auto_reshaped(self, flat_index, query_vecs):
        single = query_vecs[0]
        I, D = await flat_index.async_search(single, top_k=3)
        assert I.shape == (1, 3)

    @pytest.mark.asyncio
    async def test_nprobe_applied_from_constructor(self, ivf_index, query_vecs):
        I, D = await ivf_index.async_search(query_vecs, top_k=3)
        assert I.shape == (len(query_vecs), 3)


class TestAsyncSearchConcurrency:

    @pytest.mark.asyncio
    async def test_concurrent_searches_return_consistent_results(self, flat_index, query_vecs):
        """10 concurrent async_search calls must all return the same result."""
        tasks = [flat_index.async_search(query_vecs, top_k=5) for _ in range(10)]
        results = await asyncio.gather(*tasks)

        I_ref, D_ref = results[0]
        for I, D in results[1:]:
            np.testing.assert_array_equal(I, I_ref)
            np.testing.assert_allclose(D, D_ref)

    @pytest.mark.asyncio
    async def test_concurrent_mixed_top_k(self, flat_index, query_vecs):
        """Concurrent searches with different top_k must not interfere."""
        t1 = flat_index.async_search(query_vecs, top_k=1)
        t5 = flat_index.async_search(query_vecs, top_k=5)
        (I1, _), (I5, _) = await asyncio.gather(t1, t5)
        assert I1.shape == (len(query_vecs), 1)
        assert I5.shape == (len(query_vecs), 5)
        np.testing.assert_array_equal(I1[:, 0], I5[:, 0])
