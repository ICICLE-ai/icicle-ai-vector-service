"""Typed service errors. Each carries an HTTP status and a stable ``code``.

Services raise these; the API layer renders them (problem+json on v2, the
legacy ``{"detail": ...}`` shape on v1). Messages may echo the caller's own
input but never anything about other users.
"""

from __future__ import annotations

from typing import Any


class ServiceError(Exception):
    status: int = 500
    code: str = "internal_error"
    title: str = "Internal error"

    def __init__(self, detail: str, **context: Any) -> None:
        super().__init__(detail)
        self.detail = detail
        self.context = context


class BadRequest(ServiceError):
    status, code, title = 400, "bad_request", "Bad request"


class ConfirmationRequired(BadRequest):
    code, title = "confirmation_required", "Confirmation required"


class RerankModelNotAllowed(BadRequest):
    code, title = "rerank_model_not_allowed", "Reranker model not allowed"


class Unauthenticated(ServiceError):
    status, code, title = 401, "unauthenticated", "Authentication required"


class Forbidden(ServiceError):
    status, code, title = 403, "forbidden", "Forbidden"


class SharedReadOnly(Forbidden):
    code, title = "shared_read_only", "Shared collection is read-only for you"


class SharedAdminOnly(Forbidden):
    code, title = "shared_admin_only", "Only shared-collection admins may do this"


class NotFound(ServiceError):
    status, code, title = 404, "not_found", "Not found"


class CollectionNotFound(NotFound):
    code, title = "collection_not_found", "Collection not found"

    def __init__(self, collection: str) -> None:
        super().__init__(f"Collection '{collection}' not found.", collection=collection)


class EmbeddingNotFound(NotFound):
    code, title = "embedding_not_found", "Embedding not found"

    def __init__(self, embedding_id: str, collection: str) -> None:
        super().__init__(
            f"Embedding '{embedding_id}' not found in collection '{collection}'.",
            id=embedding_id,
            collection=collection,
        )


class Conflict(ServiceError):
    status, code, title = 409, "conflict", "Conflict"


class DimensionMismatch(Conflict):
    code, title = "vector_dimension_mismatch", "Vector dimension mismatch"


class EmbeddingModelMismatch(Conflict):
    code, title = "embedding_model_mismatch", "Embedding model mismatch"


class SparseIndexMissing(Conflict):
    code, title = "sparse_index_missing", "Collection has no keyword index"


class InvalidCollectionName(ServiceError):
    status, code, title = 422, "invalid_collection_name", "Invalid collection name"


class CapabilityNotSupported(ServiceError):
    status, code, title = 501, "capability_not_supported", "Not supported by this store"


class Unavailable(ServiceError):
    status, code, title = 503, "unavailable", "Temporarily unavailable"
