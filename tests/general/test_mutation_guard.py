"""
test_mutation_guard.py — regression tests for in-place vector mutation.

Verifies that train(), add(), and search() never mutate the caller's NumPy
arrays, even when vectornormalize=True triggers faiss.normalize_L2().
"""
import numpy as np
import pytest

from libs.Iflat import IndexFlat
from libs.ivflat import IndexIVFFlat

DIM = 16


# ── add() ─────────────────────────────────────────────────────────────────────

class TestAddMutationGuard:

    def test_with_normalize_does_not_mutate(self, add_ids, add_vecs):
        idx = IndexFlat(dimension=DIM, metric="ip", vectornormalize=True)
        original = add_vecs.copy()
        idx.add(add_ids, add_vecs)
        np.testing.assert_array_equal(
            add_vecs, original,
            err_msg="add() must not mutate the caller's vectors when vectornormalize=True",
        )

    def test_without_normalize_does_not_mutate(self, add_ids, add_vecs):
        idx = IndexFlat(dimension=DIM, metric="l2", vectornormalize=False)
        original = add_vecs.copy()
        idx.add(add_ids, add_vecs)
        np.testing.assert_array_equal(add_vecs, original)


# ── train() ───────────────────────────────────────────────────────────────────

class TestTrainMutationGuard:

    def test_with_normalize_does_not_mutate(self, train_vecs):
        idx = IndexIVFFlat(dimension=DIM, metric="ip", vectornormalize=True)
        original = train_vecs.copy()
        idx.train(train_vecs)
        np.testing.assert_array_equal(
            train_vecs, original,
            err_msg="train() must not mutate the caller's vectors when vectornormalize=True",
        )

    def test_without_normalize_does_not_mutate(self, train_vecs):
        idx = IndexIVFFlat(dimension=DIM, metric="l2", vectornormalize=False)
        original = train_vecs.copy()
        idx.train(train_vecs)
        np.testing.assert_array_equal(train_vecs, original)


# ── search() ──────────────────────────────────────────────────────────────────

class TestSearchMutationGuard:

    def test_with_normalize_does_not_mutate(self, add_ids, add_vecs, query_vecs):
        idx = IndexFlat(dimension=DIM, metric="ip", vectornormalize=True)
        idx.add(add_ids, add_vecs.copy())
        original = query_vecs.copy()
        idx.search(query_vecs, top_k=3)
        np.testing.assert_array_equal(
            query_vecs, original,
            err_msg="search() must not mutate the caller's query vector when vectornormalize=True",
        )

    def test_without_normalize_does_not_mutate(self, add_ids, add_vecs, query_vecs):
        idx = IndexFlat(dimension=DIM, metric="l2", vectornormalize=False)
        idx.add(add_ids, add_vecs.copy())
        original = query_vecs.copy()
        idx.search(query_vecs, top_k=3)
        np.testing.assert_array_equal(query_vecs, original)

    def test_1d_query_does_not_mutate(self, add_ids, add_vecs):
        idx = IndexFlat(dimension=DIM, metric="ip", vectornormalize=True)
        idx.add(add_ids, add_vecs.copy())
        q = add_vecs[0].copy()
        original = q.copy()
        idx.search(q, top_k=1)
        np.testing.assert_array_equal(
            q, original,
            err_msg="search() must not mutate a 1-D query vector",
        )
