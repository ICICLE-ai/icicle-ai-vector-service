"""Result reranking: vector methods (mmr, cosine_rescore) and cross-encoders (ONNX or HTTP)."""

from .base import CrossEncoder
from .http import HttpCrossEncoder
from .onnx import OnnxCrossEncoder, is_available
from .vector import cosine_rescore, cosine_sim, mmr_rerank

__all__ = ["CrossEncoder", "HttpCrossEncoder", "OnnxCrossEncoder", "cosine_rescore", "cosine_sim", "is_available", "mmr_rerank"]
