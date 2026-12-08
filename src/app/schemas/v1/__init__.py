"""/v1 request and response models (frozen contract; deprecated in favour of /v2)."""

from .collections import CollectionDetail, CollectionInfo, CollectionList, PurgeResponse
from .embeddings import (
    BulkDeleteRequest,
    BulkDeleteResponse,
    DeleteResponse,
    EmbeddingCreate,
    EmbeddingListResponse,
    EmbeddingRecord,
    EmbeddingUpdate,
)
from .search import (
    RerankedItem,
    RerankMethod,
    RerankMethodInfo,
    RerankMethodList,
    RerankRequest,
    RerankResponse,
    ResultItem,
    RetrieveRequest,
    RetrieveResponse,
)

__all__ = [
    "BulkDeleteRequest",
    "BulkDeleteResponse",
    "CollectionDetail",
    "CollectionInfo",
    "CollectionList",
    "DeleteResponse",
    "EmbeddingCreate",
    "EmbeddingListResponse",
    "EmbeddingRecord",
    "EmbeddingUpdate",
    "PurgeResponse",
    "RerankMethod",
    "RerankMethodInfo",
    "RerankMethodList",
    "RerankRequest",
    "RerankResponse",
    "RerankedItem",
    "ResultItem",
    "RetrieveRequest",
    "RetrieveResponse",
]
