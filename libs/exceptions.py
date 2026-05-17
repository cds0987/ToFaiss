"""
Custom exception hierarchy for the FAISS wrapper.

Catching FaissError catches every error this library raises.
Subclasses allow callers to handle specific failure modes.
"""


class FaissError(Exception):
    """Base exception — catch this to handle any library error."""


class FaissIndexError(FaissError):
    """An index operation failed (add, search, delete, train)."""


class FaissConfigError(FaissError, ValueError):
    """Configuration is missing required keys or contains invalid values."""


class DimensionMismatchError(FaissIndexError):
    """Vector dimensions do not match the index dimension."""


class IndexNotInitializedError(FaissIndexError):
    """An operation was attempted on an index that has not been built yet."""


class IndexNotTrainedError(FaissIndexError):
    """Vectors were added to an index that has not been trained."""
