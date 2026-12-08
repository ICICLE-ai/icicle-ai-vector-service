"""Pluggable vector stores. Services depend on ``base.VectorStore`` only."""

from .base import CollectionMissing, VectorStore
from .registry import build_store

__all__ = ["CollectionMissing", "VectorStore", "build_store"]
