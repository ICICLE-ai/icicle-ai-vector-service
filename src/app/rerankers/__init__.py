"""Result reranking: vector methods (mmr, cosine_rescore) and the ONNX cross-encoder."""

from .onnx import OnnxCrossEncoder, is_available
from .vector import cosine_rescore, cosine_sim, mmr_rerank

__all__ = ["OnnxCrossEncoder", "cosine_rescore", "cosine_sim", "is_available", "mmr_rerank"]
