"""OpenAPI helpers shared by v2 routes."""

from __future__ import annotations

from typing import Any

from ..problems import Problem

_DESCRIPTIONS = {
    400: "Bad request (e.g. `confirmation_required`, `rerank_model_not_allowed`).",
    401: "Missing, expired or invalid token (`unauthenticated`).",
    403: "Wrong tenant, or `shared_read_only` / `shared_admin_only`.",
    404: "`collection_not_found` or `embedding_not_found`.",
    409: "`vector_dimension_mismatch`, `embedding_model_mismatch` or `sparse_index_missing`.",
    422: "`validation_error` (field errors in `errors[]`) or `invalid_collection_name`.",
    501: "`capability_not_supported` by the configured vector store.",
    503: "`unavailable` (e.g. cross-encoder not installed).",
}


def problems(*statuses: int) -> dict[int | str, dict[str, Any]]:
    codes = (401, 422, *statuses)
    return {
        code: {
            "model": Problem,
            "description": _DESCRIPTIONS[code],
            "content": {"application/problem+json": {}},
        }
        for code in sorted(set(codes))
    }
