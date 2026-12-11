<div align="center">

# ICICLE AI Vector Service

**Secure, multi-tenant vector search for RAG: hybrid search, plug-in rerankers and shared collections, configured entirely by env.**

[![Build](https://github.com/ICICLE-ai/icicle-ai-vector-service/actions/workflows/build-push-deploy.yml/badge.svg)](https://github.com/ICICLE-ai/icicle-ai-vector-service/actions/workflows/build-push-deploy.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Version](https://img.shields.io/badge/version-2.0.0-informational.svg)](pyproject.toml)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![OpenAPI](https://img.shields.io/badge/OpenAPI-3.1-6BA539.svg?logo=openapiinitiative&logoColor=white)](openapi.json)
[![Qdrant](https://img.shields.io/badge/Qdrant-vector%20store-DC244C.svg)](https://qdrant.tech/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU-005CED.svg)](https://onnxruntime.ai/)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED.svg?logo=docker&logoColor=white)](#how-to-deploy-on-tapis-or-anywhere)

[Quickstart](#quickstart-run-it-and-search-in-five-minutes) · [Configuration](#configuration-at-a-glance) · [API](#api-endpoints) · [Architecture](#architecture) · [Docs](docs/) · [Issues](https://github.com/ICICLE-ai/icicle-ai-vector-service/issues)

</div>

Self-hosted retrieval API for RAG. Clients send embeddings from any model; the service stores them per user and returns ranked results through one versioned REST API.

- **Four search modes, one endpoint:** `similarity`, `mmr`, `hybrid` (dense + BM25, fused with RRF) and `keyword` (BM25), with filters on topic, metadata, text and time.
- **Plug-in rerankers, picked by env:** a cross-encoder in-process on CPU (ONNX, `bge-reranker-base` or MiniLM), or any TEI, vLLM, Infinity or Cohere-compatible reranking server on CPU or GPU. Scores are 0–1.
- **Isolated by default, shareable on purpose:** every user's collections are physically separate; shared collections that the whole tenant can search, with editor and admin roles, are declared in env.
- **Vendor-neutral auth, picked by env:** `none` for local dev, any OIDC provider (Keycloak, Auth0, Entra ID, Okta, …), or Tapis. Several issuers and tenants are supported.
- **One image, any deployment:** every setting is an environment variable; nothing provider-specific is baked in. The vector store sits behind an interface (Qdrant today).

Pairs with the [ICICLE AI Embed Service](https://github.com/ICICLE-ai/icicle-ai-embed-service): that service produces vectors, this one stores and searches them.

**Tags:** `AI4CI` `Software`

### License

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

This project is licensed under the GNU General Public License v3.0. See [LICENSE](LICENSE) for details.

## References

- [Qdrant Documentation](https://qdrant.tech/documentation/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [fastembed (ONNX BM25 and cross-encoders)](https://github.com/qdrant/fastembed)
- [ONNX Runtime](https://onnxruntime.ai/)
- [Text Embeddings Inference (reranking server)](https://github.com/huggingface/text-embeddings-inference)
- [OpenID Connect Discovery](https://openid.net/specs/openid-connect-discovery-1_0.html)
- [RFC 9457: Problem Details for HTTP APIs](https://www.rfc-editor.org/rfc/rfc9457)
- [Tapis Project](https://tapis-project.org/)
- [Diataxis Framework](https://diataxis.fr/)

## Acknowledgements

*National Science Foundation (NSF) funded AI institute for Intelligent Cyberinfrastructure with Computational Learning in the Environment (ICICLE) (OAC 2112606)*

## Issue Reporting

Please report issues via [GitHub Issues](https://github.com/ICICLE-ai/icicle-ai-vector-service/issues). Include steps to reproduce, expected behavior, and any relevant logs. Quote the `X-Request-ID` from the response when reporting a failed request.

---

# Tutorials

## Quickstart: run it and search in five minutes

You need Docker and an access token (for ICICLE AI, see [How to get your access token](#how-to-get-your-access-token)).

**1. Start Qdrant**

```bash
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant
```

**2. Configure.** Copy the template and fill in your values. Only `QDRANT_URL` is required:

```bash
cp .env.example .env
```

```bash
QDRANT_URL=http://host.docker.internal:6333

# Auth (optional): your identity provider's issuer
AUTH_PRESET=oidc
AUTH_ISSUER=<your issuer URL>
AUTH_AUDIENCE=<your API audience>
```

Without `AUTH_PRESET` the service runs **without authentication** and logs a warning; use that only on a trusted network. Tapis deployments use `AUTH_PRESET=tapis` (see [How to configure authentication](#how-to-configure-authentication)). Every variable is listed in [docs/configuration.md](docs/configuration.md).

**3. Run the service**

```bash
docker run --env-file .env -p 8000:8000 ghcr.io/icicle-ai/icicle-ai-vector-service:latest
curl localhost:8000/readyz        # {"ready": true}
```

Interactive API docs are at <http://localhost:8000/docs>.

**4. Store two passages.** Use your own embedding model; three dimensions keep the example short.

```bash
export TOKEN=...   # your access token
curl -s -X POST localhost:8000/v2/collections/biology/embeddings \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"items": [
        {"embedding": [0.9, 0.1, 0.0], "chunks": ["Photosynthesis turns light into chemical energy."], "embedding_model": "demo"},
        {"embedding": [0.1, 0.9, 0.0], "chunks": ["Mitosis produces two identical daughter cells."], "embedding_model": "demo"}
      ]}'
```

**5. Search** by meaning, by keyword, or both:

```bash
curl -s localhost:8000/v2/search -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"collection": "biology", "mode": "hybrid", "query_embedding": [0.8, 0.2, 0.0], "query_text": "light energy", "top_k": 1}'
```

The first passage comes back with its score, text, metadata and timestamps.

## Local development

```bash
uv venv && uv pip install -e ".[dev]"
uvicorn src.app.main:app --reload     # reads .env from the working directory
```

---

# How-To Guides

## How to get your access token

Every endpoint except `/healthz`, `/readyz` and `/v2/capabilities` needs a JWT whenever auth is on. Get it from your identity provider and send it in the header the deployment expects: `Authorization: Bearer <token>` (oidc) or `X-Tapis-Token: <token>` (tapis). `GET /v2/capabilities` → `auth.headers` shows which. The examples here use `Authorization: Bearer`.

ICICLE AI users: in the [ICICLE AI Tapis UI](https://icicleai.tapis.io), click your username (bottom left) → **Copy Access Token**, and send it as `X-Tapis-Token`.

![Getting your Tapis access token](docs/images/tapis-access-token.png)

## How to configure authentication

Authentication is vendor-neutral and set entirely through environment variables:

| `AUTH_PRESET` | For | You also set |
|---|---|---|
| `none` *(default)* | Local development, trusted networks | Nothing. Every request acts as `AUTH_ANONYMOUS_USER`, and a warning is logged at startup |
| `oidc` | Keycloak, Auth0, Entra ID, Okta, Google, … | `AUTH_ISSUER` (keys found by OIDC discovery), usually `AUTH_AUDIENCE` |
| `tapis` | Tapis tenants | `AUTH_ISSUER`, `AUTH_JWKS_URL`, `AUTH_TENANTS` |

- Several issuers can be accepted at once with `AUTH_ISSUERS`.
- Headers, claims, audience and algorithms can each be overridden with `AUTH_*` variables.
- Signing keys are cached per issuer and refreshed on key rotation.
- Tokens from issuers that aren't configured are rejected without any network call.

Full list, caching details and provider examples: [docs/configuration.md](docs/configuration.md#auth).

| Problem | Status | `code` |
|---|---|---|
| No token | `401` | `unauthenticated` (the message lists the accepted headers) |
| Expired, malformed, wrongly signed or unknown-issuer token | `401` | `unauthenticated` (generic message) |
| Token from a tenant that isn't allowed | `403` | `forbidden` |

## How to add embeddings

```bash
curl -s -X POST localhost:8000/v2/collections/biology/embeddings \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"items": [{
        "embedding": [0.12, -0.34, 0.56],
        "chunks": ["Photosynthesis converts light into chemical energy."],
        "embedding_model": "BAAI/bge-base-en-v1.5",
        "topic": "plant",
        "metadata": {"source": "notes.pdf", "page": 1}
      }]}'
```

- Up to `MAX_BATCH` (256) items per call, all with the same dimension.
- The first write creates the collection and fixes its dimension.
- `topic` and `metadata` can be filtered on later.
- `chunks` (or `text`) feed keyword search and the cross-encoder.

## How to search

One endpoint, `POST /v2/search`. Pick a `mode`:

| `mode` | Send | Use it for |
|---|---|---|
| `similarity` | `query_embedding` | Semantic match (the default choice) |
| `mmr` | `query_embedding` (+ `fetch_k`, `lambda`) | Results without near-duplicates |
| `keyword` | `query_text` | Exact terms, names, codes |
| `hybrid` | both | General RAG: meaning plus exact terms |

Narrow any mode with `filter`:

```json
"filter": {"topic": "plant", "metadata": {"source": ["a.pdf", "b.pdf"]},
           "text_contains": "chlorophyll", "created_after": "2026-01-01T00:00:00Z"}
```

Keyword and hybrid search work on collections created by v2. Older collections answer `409 sparse_index_missing`, while similarity and MMR keep working on them. See [docs/search.md](docs/search.md) for how each mode works and how to tune it.

## How to rerank

Add a `rerank` stage to any search:

```json
{"collection": "facts", "mode": "similarity", "query_embedding": [...],
 "query_text": "What is the capital of France?", "top_k": 5,
 "rerank": {"method": "cross_encoder", "fetch_k": 50}}
```

- **`cross_encoder`** reads the query and each passage together, so it judges relevance rather than vector distance. It needs `query_text`. `rerank_score` is 0–1. It runs in-process on CPU (ONNX) by default, or on a separate reranking service (below).
- **`cosine_rescore`** recomputes exact cosine similarity over the candidates. It needs `query_embedding`.

Choose a model with `rerank.model` from `GET /v2/capabilities`.

## How to use an external reranker (CPU or GPU service)

Point the service at any reranking server that speaks one of two common APIs:

```bash
# Text Embeddings Inference (POST /rerank)
RERANK_BACKEND=tei
RERANK_URL=http://reranker:8080/rerank
RERANK_MODEL=BAAI/bge-reranker-base   # the model that server hosts

# vLLM, Infinity, Jina or Cohere (POST /v1/rerank)
RERANK_BACKEND=cohere
RERANK_URL=http://reranker:8000/v1/rerank
RERANK_MODEL=BAAI/bge-reranker-base
RERANK_API_KEY=<optional bearer token>
```

- The API and requests stay the same. Only the place where scoring runs changes.
- If the reranker is down or times out (`RERANK_TIMEOUT_SECONDS`, default 10), a cross-encoder rerank request answers `503`. Searches without rerank are unaffected.
- `tei` hosts one model, so only `RERANK_MODEL` can be requested. With `cohere`, requests can pick any model in `RERANK_ALLOWED_MODELS`.

## How to share a collection with everyone in the tenant

Declare it in the environment and restart. Without `SHARED_COLLECTIONS` the service runs with personal collections only.

```bash
SHARED_COLLECTIONS={"shared_docs":{"dimension":768,"embedding_model":"google/embeddinggemma-300m","editors":["alice","bob"],"admins":["alice"]}}
```

`dimension` and `embedding_model` must match the model your clients embed with. The service never runs that model: it rejects vectors of another length, and requests that name a different model.

| Field | Set it to |
|---|---|
| `dimension` | Your model's output size, from its model card (e.g. 768) |
| `embedding_model` | The model name your clients send as `embedding_model` |
| `editors` | Usernames (as in the token) who may add, update and delete points |
| `admins` | Editors who may also empty or delete the collection (default: all editors) |

- Every user can search `shared_docs`.
- Clients use the same endpoints with `"collection": "shared_docs"`.
- Several collections, or a mounted file instead (`SHARED_COLLECTIONS_FILE`): see [docs/shared-collections.md](docs/shared-collections.md).

## How to update and delete

```bash
# Partial update; the keyword index follows the new text
curl -s -X PATCH localhost:8000/v2/collections/biology/embeddings/$ID \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" -d '{"topic": "botany"}'

# One point
curl -s -X DELETE localhost:8000/v2/collections/biology/embeddings/$ID -H "Authorization: Bearer $TOKEN"

# Many points: by ids, by filter, or all
curl -s -X POST localhost:8000/v2/collections/biology/embeddings:delete \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" -d '{"filter": {"topic": "botany"}}'

# Everything you own, across your personal collections (shared data is untouched)
curl -s -X DELETE "localhost:8000/v2/collections?confirm=true" -H "Authorization: Bearer $TOKEN"
```

## How to deploy on Tapis (or anywhere)

1. Use the published image `ghcr.io/icicle-ai/icicle-ai-vector-service:<version>`.
2. Set the environment variables from `.env.example` on the pod. For Tapis that means `AUTH_PRESET=tapis` plus `AUTH_ISSUER`, `AUTH_JWKS_URL` and `AUTH_TENANTS`. Pods upgraded from v1 **must rename** `TAPIS_ISSUER` → `AUTH_ISSUER`, `TAPIS_JWKS_URL` → `AUTH_JWKS_URL`, `TAPIS_TENANT_ID` → `AUTH_TENANTS` and add `AUTH_PRESET=tapis`. Startup refuses to run while an old name is set, rather than starting without authentication.
3. Set `WEB_CONCURRENCY` (default `2`). Start with `1`, load-test, then try `2` (see [Design choices](#design-choices)).
4. Restart. The pod is ready when `/readyz` returns `200`.

Sizing (workers, CPU pool, memory), logging and upgrade notes are in [docs/operations.md](docs/operations.md).

## How to run the tests

```bash
uv pip install -e ".[dev]"
pytest -q --cov                 # as CI runs it; coverage floor in pyproject.toml
python scripts/export_openapi.py  # after changing a route or schema (CI checks it)
```

The suite is hermetic: it uses an in-memory Qdrant and a stubbed user, so it needs no server and no token. Only the small BM25 and cross-encoder models download, once.

| Folder | What it covers |
|---|---|
| `tests/unit` | Filters (property-based), auth with real signed tokens, settings, logging, components, startup |
| `tests/contract` | One behavioural suite run against every vector-store implementation |
| `tests/v1` | The deprecated API, unchanged, including the isolation guarantees |
| `tests/v2` | Search modes, embeddings, collections, shared-collection access, event-loop and log-privacy checks, a second backend |

Load and quality benchmarks are in [benchmark/](benchmark/README.md).

---

# Explanation

## Architecture

```mermaid
flowchart LR
    C[Clients] -- JWT --> API["FastAPI<br/>v2 (+ deprecated v1)"]
    API --> S[Services]
    S --> VS{{VectorStore interface}}
    VS --> Q[(Qdrant)]
    S --> P[[CPU pool<br/>BM25 · MMR · ONNX cross-encoder]]
    S -. optional .-> R[(Reranker service<br/>TEI · vLLM · Infinity)]
```

- Routes call services.
- Services depend only on the `VectorStore` interface, so another database is one adapter plus a passing contract test.
- CPU-heavy work runs in a bounded thread pool, so it never blocks the event loop.
- By default the image runs two uvicorn workers.

More in [docs/architecture.md](docs/architecture.md).

## Design choices

| Choice | Why | Trade-off / when to change |
|---|---|---|
| A stateless service in front of the vector database | Adds per-user isolation, shared-collection roles, hybrid search and reranking from your login tokens. Qdrant alone has one key that sees all data | One extra hop (a few ms). Scale the service and the database separately |
| The database behind an interface (`VectorStore`) | Swapping Qdrant for another database is one adapter plus a passing contract test | Features a database lacks fall back to the service or answer `501` |
| One physical collection per user and name | Strong isolation; deleting a user's data is dropping their collections | Many users × collections strains Qdrant; then move to one collection with a tenant field |
| Clients send vectors; the service never embeds | Any embedding model works, and no GPU is needed here | Shared collections must declare the clients' model and dimension |
| Reranker in-process on CPU (ONNX) by default | No extra service, no network, runs anywhere; small models are fast on a shortlist | Each worker loads its own copy. Use an external reranker for GPUs, big models or heavy traffic |
| Cheap math (BM25, MMR, RRF) stays in-process | Milliseconds of work; a network hop would cost more | — |
| CPU work in a bounded thread pool | The event loop keeps serving while models run | Pool size = CPU limit ÷ workers, set automatically |
| `WEB_CONCURRENCY` workers (default 2) | A second event loop uses another core for parsing and validation | Memory: every worker holds its own models. Start with 1, measure, then try 2 |
| All configuration from env; auth by preset | One image deploys anywhere without code changes | Misconfiguration fails at startup, not at request time |
| English only (BM25, rerank models) | Matches the models shipped | Other languages need other models |

## How user isolation works

- **Identity comes only from the signed token**, verified against a configured issuer. A `user_id` sent in a request body is ignored.
- **Personal collections are physically separate.** `alice` + `biology` is stored as `alice_<hash>__biology`. The hash covers both tenant and username, so two users can never share a collection.
- **Every query is also pinned to the caller** (`user_id = caller`) as defence in depth. That rule is built in exactly one function, and caller filters can only narrow results, never widen them.
- **Other users' ids answer `404`**, the same as missing ones, so nobody can tell what exists.
- **Shared collections live under a reserved prefix** that no user namespace can produce. Readers, editors and admins are enforced in one module.
- **Logs never contain user information.** That covers usernames, collection names, query text and IPs. Tests enforce it.

## Why v2

- Hybrid and keyword search need query text, with different required fields per mode, and reranking belongs inside the same call.
- Fitting that into `/v1/retrieve` and `/v1/rerank` would have changed what their fields mean and broken existing clients.
- So `/v2` is a new strict contract with RFC 9457 errors, and `/v1` stays as deprecated adapters over the same code.

The migration table is in [docs/api.md](docs/api.md#migrating-from-v1).

---

# Reference

## API endpoints

| Method | Endpoint | Auth | Description |
| --- | --- | --- | --- |
| `POST` | `/v2/search` | yes | Search: `similarity`, `mmr`, `hybrid` or `keyword`, optional `rerank` |
| `GET` | `/v2/collections` | yes | List collections you can read (personal and shared) |
| `DELETE` | `/v2/collections?confirm=true` | yes | Delete everything you own (shared data untouched) |
| `GET` | `/v2/collections/{c}` | yes | Inspect one collection |
| `DELETE` | `/v2/collections/{c}` | yes | Delete one collection (shared: admins only) |
| `POST` | `/v2/collections/{c}/embeddings` | yes | Add embeddings (batch) |
| `GET` | `/v2/collections/{c}/embeddings` | yes | Page through embeddings |
| `GET` · `PATCH` · `DELETE` | `/v2/collections/{c}/embeddings/{id}` | yes | Read / update / delete one embedding |
| `POST` | `/v2/collections/{c}/embeddings:delete` | yes | Delete by ids, filter, or all |
| `GET` | `/v2/capabilities` | no | Modes, rerank models, store features, limits, auth header |
| `GET` | `/healthz` · `/readyz` | no | Liveness · readiness |
| | `/v1/*` | yes | **Deprecated**, still served. See [docs/api.md](docs/api.md#versioning) |

Errors on `/v2` are RFC 9457 `application/problem+json` with a stable `code`.

## Configuration at a glance

Only `QDRANT_URL` is always required. Every variable, with defaults: [docs/configuration.md](docs/configuration.md).

| Variable | Default | Purpose |
| --- | --- | --- |
| `QDRANT_URL` / `QDRANT_API_KEY` | — / none | Vector store |
| `AUTH_PRESET` | `none` | `none`, `oidc` or `tapis` |
| `AUTH_ISSUER` / `AUTH_JWKS_URL` | — / discovered | Token issuer (required for `oidc`/`tapis`) |
| `AUTH_TENANTS` | — | Accepted tenants (required for `tapis`) |
| `AUTH_HEADERS` | from preset | Token headers, e.g. `X-Tapis-Token,Authorization` |
| `RERANK_BACKEND` | `onnx` | `onnx` (in-process), `tei` or `cohere` (remote, needs `RERANK_URL`) |
| `RERANK_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | Default cross-encoder |
| `RERANK_PRELOAD` | `false` | Load the reranker at startup |
| `SHARED_COLLECTIONS` | none | Shared collections (JSON), see above |
| `WEB_CONCURRENCY` | `2` | Uvicorn workers; start with `1` and measure |
| `ALLOWED_ORIGINS` | `*` | Browser origins (CORS) |
| `LOG_FORMAT` / `LOG_LEVEL` | `text` / `INFO` | Logging |

## Documentation

| Document | Contents |
| --- | --- |
| [docs/api.md](docs/api.md) | Every endpoint, request and response fields, error codes, v1 → v2 migration |
| [docs/search.md](docs/search.md) | Retrieval modes, reranking, models, filters, tuning |
| [docs/configuration.md](docs/configuration.md) | Every environment variable |
| [docs/shared-collections.md](docs/shared-collections.md) | Declaring and managing shared collections |
| [docs/architecture.md](docs/architecture.md) | Components, layers, request flow, adding a vector store |
| [docs/operations.md](docs/operations.md) | Running, sizing, probes, logging, upgrading |
| [openapi.json](openapi.json) | Machine-readable API schema; served live at `/openapi.json`, Swagger UI at `/docs` |
