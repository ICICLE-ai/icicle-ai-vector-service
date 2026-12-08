"""Shared fixtures.

Hermetic: an in-memory Qdrant behind the real ``QdrantStore``, and a stubbed
current user, so no Qdrant server or token is needed (the BM25 and
cross-encoder ONNX models are downloaded once and cached).

Authentication is covered by ``tests/unit/test_security.py``; HTTP tests
exercise authorisation — that a correctly identified user only reaches what
they are allowed to.
"""

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
import pytest_asyncio

os.environ.setdefault("QDRANT_URL", "http://localhost:6333")
os.environ.setdefault("AUTH_PRESET", "tapis")
os.environ.setdefault("TAPIS_ISSUER", "https://example.tapis.io/v3/tokens")
os.environ.setdefault("TAPIS_JWKS_URL", "https://example.tapis.io/jwks.json")
os.environ.setdefault("TAPIS_TENANT_ID", "icicleai")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from httpx import ASGITransport, AsyncClient  # noqa: E402
from qdrant_client import AsyncQdrantClient  # noqa: E402

from src.app.api.deps import get_services  # noqa: E402
from src.app.core.security import UserContext, get_current_user  # noqa: E402
from src.app.core.settings import settings  # noqa: E402
from src.app.domain.shared import SharedCatalog, SharedCollectionSpec  # noqa: E402
from src.app.main import app  # noqa: E402
from src.app.services.collections import provision_shared  # noqa: E402
from src.app.services.container import Services, build_services  # noqa: E402
from src.app.stores.qdrant import QdrantStore  # noqa: E402

ALICE = "alice"
BOB = "bob"
CAROL = "carol"


class Client:
    """HTTP client bound to a switchable current user: ``client.as_user("bob")``."""

    def __init__(self, http: AsyncClient) -> None:
        self._http = http
        self.username = ALICE

    def as_user(self, username: str) -> "Client":
        self.username = username
        return self

    def __getattr__(self, name: str):
        return getattr(self._http, name)


@pytest_asyncio.fixture
async def qdrant() -> AsyncQdrantClient:
    client = AsyncQdrantClient(location=":memory:")
    yield client
    await client.close()


@pytest_asyncio.fixture
async def services(qdrant: AsyncQdrantClient) -> Services:
    svc = build_services(settings, store=QdrantStore(qdrant))
    yield svc
    svc.cpu.shutdown()


@pytest_asyncio.fixture
async def client(services: Services) -> Client:
    holder: dict[str, Client] = {}

    async def _user() -> UserContext:
        return UserContext(username=holder["client"].username, issuer="test", tenant="icicleai")

    app.dependency_overrides[get_services] = lambda: services
    app.dependency_overrides[get_current_user] = _user
    original_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def _noop(_app):
        yield

    app.router.lifespan_context = _noop
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        holder["client"] = Client(http)
        yield holder["client"]

    app.dependency_overrides.clear()
    app.router.lifespan_context = original_lifespan


@pytest.fixture
def declare_shared(services: Services):
    """``await declare_shared(shared_icicle={...})`` installs and provisions a catalog."""

    async def _declare(**specs: dict) -> None:
        services.catalog = SharedCatalog(
            {name: SharedCollectionSpec.model_validate(spec) for name, spec in specs.items()}
        )
        await provision_shared(services)

    return _declare


# --- helpers -------------------------------------------------------------


def vector(seed: float = 1.0, dim: int = 4) -> list[float]:
    """A deterministic test vector. ``seed`` varies the first component."""
    return [seed, 0.5, 0.2, 0.1][:dim] + [0.0] * max(0, dim - 4)


async def store(
    client: Client,
    collection: str = "biology",
    topic: str | None = None,
    text: str = "a chunk",
    embedding: list[float] | None = None,
    metadata: dict | None = None,
    expect: int = 201,
) -> str:
    """Store one embedding through /v1 and return its id."""
    body = {
        "embedding": embedding if embedding is not None else vector(),
        "collection": collection,
        "chunks": [text],
        "embedding_model": "test-model",
    }
    if topic:
        body["topic"] = topic
    if metadata:
        body["metadata"] = metadata
    response = await client.post("/v1/embeddings", json=body)
    assert response.status_code == expect, response.text
    return response.json()["id"] if response.status_code == 201 else ""


async def add(
    client: Client,
    collection: str,
    items: list[dict],
    expect: int = 201,
) -> list[str]:
    """Add embeddings through /v2 and return their ids."""
    body = {
        "items": [
            {"embedding_model": "test-model", "chunks": ["a chunk"], **item} for item in items
        ]
    }
    response = await client.post(f"/v2/collections/{collection}/embeddings", json=body)
    assert response.status_code == expect, response.text
    return [i["id"] for i in response.json()["items"]] if response.status_code == 201 else []


@pytest.fixture
def anyio_backend():
    return "asyncio"
