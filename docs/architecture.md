# Architecture

How the service is put together, why, and how to extend it.

## System view

```mermaid
flowchart LR
    subgraph Clients
        RAG[RAG apps / notebooks]
        Portal[Web portal]
    end

    subgraph Pod["Container (one image, configured by env)"]
        direction TB
        subgraph W1["uvicorn worker 1"]
            API1[FastAPI app] --> SVC1[Services]
            SVC1 --> POOL1[[CPU pool<br/>BM25 · MMR · ONNX]]
        end
        subgraph W2["uvicorn worker 2"]
            API2[FastAPI app] --> SVC2[Services]
            SVC2 --> POOL2[[CPU pool]]
        end
    end

    IdP[(Identity provider<br/>Tapis / OIDC JWKS)]
    Store[(Vector store<br/>Qdrant)]
    HF[(Model hub<br/>first download only)]

    RAG -- "JWT + JSON" --> Pod
    Portal -- "JWT + JSON" --> Pod
    API1 & API2 -. "verify signature (cached keys)" .-> IdP
    SVC1 & SVC2 -- "dense / sparse / hybrid queries" --> Store
    POOL1 & POOL2 -. "fetch models once (or baked)" .-> HF
```

- **Stateless workers.** Every worker holds its own store client, model copies and
  CPU pool. Scale by adding workers or replicas; nothing is shared in memory.
- **One image, any environment.** All configuration is environment variables
  ([configuration.md](configuration.md)).
- **Clients bring their own dense embeddings.** The service computes only the BM25
  sparse vectors (for keyword/hybrid search) and cross-encoder scores.

## Layers

```mermaid
flowchart TB
    subgraph HTTP["api/  (HTTP only)"]
        V2["v2 routes"]
        V1["v1 routes (deprecated adapters)"]
        MW["middleware · problems · deps"]
    end
    subgraph Services["services/  (business logic)"]
        S["search · embeddings · collections · targets"]
    end
    subgraph Ports["interfaces"]
        VS["stores/base.VectorStore"]
        SE["encoders.SparseEncoder"]
        RR["rerankers (ONNX, HTTP, vector)"]
    end
    subgraph Adapters
        Q["stores/qdrant"]
        X["future: pgvector, Milvus, …"]
    end
    subgraph Domain["domain/  (pure)"]
        D["Owner · Target · filters · naming · shared catalog"]
    end
    subgraph Core["core/"]
        C["settings · security · authz · errors · logging · executor"]
    end

    V2 --> S
    V1 --> S
    S --> VS & SE & RR
    VS --> Q
    VS -.-> X
    S --> D
    Q --> D
    HTTP --> Core
    Services --> Core
```

| Rule | Where it is enforced |
|---|---|
| Routes only translate HTTP ↔ service calls | `api/v1`, `api/v2` |
| Services depend on interfaces, never on a database client | `services/` imports `stores.base` only |
| Only one package imports `qdrant_client` | `stores/qdrant/` |
| The tenancy rule lives in one function | `domain/filters.for_target` |
| CPU-bound work never runs on the event loop | `core/executor.CpuExecutor` |

## A search, end to end

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant M as Middleware
    participant A as Auth
    participant S as Search service
    participant P as CPU pool
    participant Q as Vector store

    C->>M: POST /v2/search (JWT, mode=hybrid, rerank=cross_encoder)
    M->>M: request id, start timers
    M->>A: verify token (JWKS cached, off-loop)
    A-->>S: Owner(username, tenant)
    S->>S: resolve target (personal or shared), validate model/dimension
    S->>P: BM25 encode query_text
    P-->>S: sparse vector
    S->>Q: prefetch dense + sparse → RRF fusion (filtered by owner)
    Q-->>S: candidates (fetch_k)
    S->>P: cross-encoder scores (semaphore-capped)
    P-->>S: scores
    S-->>M: top_k results
    M-->>C: 200 JSON + X-Request-ID + Server-Timing
```

## Isolation model

```mermaid
flowchart LR
    T[Verified token] --> O["Owner(username, tenant)"]
    O --> R{"Name in<br/>shared catalog?"}
    R -- no --> P["alice_9f2a1c4e7b30__biology<br/>(physically separate)"]
    R -- yes --> S["_shared__shared_docs"]
    P --> F1["filter: user_id = alice AND criteria"]
    S --> F2["filter: criteria only<br/>(writes need editor, deletes need admin)"]
```

- **Personal collections** are separate physical collections named from a hash of
  `(tenant, username)`. A user cannot address another user's collection, and every
  query is additionally pinned to `user_id = caller` (defence in depth).
- **Shared collections** are declared by the operator and live under `_shared__`,
  a prefix no user namespace can produce. See [shared-collections.md](shared-collections.md).
- Ids from another user's collection answer `404`, never `403`, so their existence
  is not revealed.

## Data model

Each point stores:

| Field | Meaning |
|---|---|
| dense vector | The client's embedding (cosine) |
| `bm25` sparse vector | Computed from `text` or the joined `chunks` (v2 collections) |
| `user_id` | Creator (from the token) |
| `collection`, `topic`, `metadata` | Caller's organisation and filters |
| `chunks`, `text` | Passage text (full-text indexed) |
| `embedding_model`, `vector_dim` | Provenance |
| `created_at`, `updated_at` | ISO-8601 UTC, millisecond precision, `Z` suffix |
| `updated_by` | Last editor (shared collections) |

## Adding another vector store

1. Implement `stores/base.VectorStore` (about a dozen async methods).
2. Translate `domain/filters` (`Eq`, `AnyOf`, `HasIds`, `TextMatch`, `TimeRange`)
   into the backend's filter language. Do not add tenancy logic — it is already in
   the tree you receive.
3. Declare honest `StoreCapabilities`. Without `native_fusion`, hybrid search is
   fused by the service with RRF. Without `sparse`/`full_text`/`datetime_filter`,
   those features answer `501 capability_not_supported`.
4. Register a factory in `stores/registry.FACTORIES` and add the name to
   `Settings.vector_store`.
5. Add the store to the `store` fixture in `tests/contract/test_store_contract.py`
   and make the suite pass. `tests/fakes.InMemoryStore` is a complete reference
   implementation.

## Package map

```
src/app/
  main.py            app factory, lifespan, health probes
  api/               deps, problem+json, middleware, v1/, v2/
  core/              settings, security (JWT), authz, errors, logging, executor, clock, context
  domain/            models, filters (tenancy), naming, shared catalog
  services/          container, targets, search, embeddings, collections
  stores/            base (interface), registry, qdrant/
  encoders/          BM25 sparse encoder
  rerankers/         cross-encoders (ONNX in-process, HTTP remote), MMR, cosine rescoring
  retrieval/         RRF fusion fallback
  schemas/           common, v1/ (frozen), v2/
```
