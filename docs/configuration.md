# Configuration

Every setting is an environment variable — the image has nothing deployment-specific
baked in. Locally, put them in `.env` (`cp .env.example .env`) and run
`docker run --env-file .env -p 8000:8000 IMAGE`. On Tapis Pods, Kubernetes or any
other platform, set them on the container. Values are validated at startup; a bad
value stops the service with a message naming the variable.

Lists and objects are JSON (`["a","b"]`, `{"k":"v"}`). Empty values (`KEY=`) mean unset.

## Required

| Variable | Example |
|---|---|
| `QDRANT_URL` | `https://qdrant.example.org:443` |
| `AUTH_ISSUER` (legacy `TAPIS_ISSUER`) | `https://icicleai.tapis.io/v3/tokens` |
| `AUTH_JWKS_URL` (legacy `TAPIS_JWKS_URL`) | JWKS endpoint of the issuer |
| `AUTH_ALLOWED_TENANTS` (legacy `TAPIS_TENANT_ID`) | `["icicleai"]` — required by the `tapis` preset |

## Vector store

| Variable | Default | Notes |
|---|---|---|
| `VECTOR_STORE` | `qdrant` | Backend; see [architecture.md](architecture.md#adding-another-vector-store) |
| `QDRANT_URL` | — | Append `:443` behind an HTTPS proxy (client default is 6333) |
| `QDRANT_API_KEY` | unset | |
| `QDRANT_PREFER_GRPC` | `false` | gRPC transport (port 6334) |
| `QDRANT_TIMEOUT` | `30` | Seconds |

## Auth

`AUTH_PRESET` fills in defaults; any explicit `AUTH_*` value overrides them.

| Variable | `tapis` default | `oidc` default | Notes |
|---|---|---|---|
| `AUTH_PRESET` | `tapis` | | `tapis` or `oidc` |
| `AUTH_HEADERS` | `["X-Tapis-Token","Authorization"]` | `["Authorization"]` | First present header wins; `Authorization` expects `Bearer <jwt>` |
| `AUTH_USERNAME_CLAIM` | `tapis/username`, then `sub` | `sub` | |
| `AUTH_TENANT_CLAIM` | `tapis/tenant_id` | none | Without a tenant claim, the issuer is the tenant |
| `AUTH_ALLOWED_TENANTS` | required | optional | |
| `AUTH_REQUIRED_CLAIMS` | `{"tapis/token_type":"access"}` | `{}` | Exact-match claims |
| `AUTH_AUDIENCE` | unset (not checked) | unset | Set to enforce `aud` |
| `AUTH_ALGORITHMS` | `["RS256"]` | `["RS256"]` | |
| `AUTH_LEEWAY_SECONDS` | `30` | `30` | Clock-skew tolerance |
| `AUTH_JWKS_CACHE_SECONDS` | `300` | `300` | Signing-key cache |

Example — Keycloak:

```bash
AUTH_PRESET=oidc
AUTH_ISSUER=https://sso.example.org/realms/research
AUTH_JWKS_URL=https://sso.example.org/realms/research/protocol/openid-connect/certs
AUTH_AUDIENCE=vector-service
AUTH_USERNAME_CLAIM=preferred_username
```

## Server and performance

| Variable | Default | Notes |
|---|---|---|
| `WEB_CONCURRENCY` | `2` | Uvicorn worker processes (read by uvicorn itself) |
| `CPU_POOL_SIZE` | `0` = CPUs ÷ workers | Threads per worker for BM25, MMR and cross-encoder work |
| `ONNX_THREADS` | `0` = 1 | Intra-op threads per cross-encoder call |
| `RERANK_CONCURRENCY` | `0` = `CPU_POOL_SIZE` | Concurrent cross-encoder batches per worker |
| `COLLECTION_CACHE_SECONDS` | `30` | Collection-metadata cache; `0` disables |
| `ALLOWED_ORIGINS` | `["*"]` | CORS |

Sizing guidance is in [operations.md](operations.md#sizing).

## Search and rerank

| Variable | Default | Notes |
|---|---|---|
| `SPARSE_MODEL` | `Qdrant/bm25` | English BM25 |
| `RERANK_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | Always added to the allowlist |
| `RERANK_ALLOWED_MODELS` | `["Xenova/ms-marco-MiniLM-L-6-v2","BAAI/bge-reranker-base"]` | Requests may only pick these |
| `RERANK_PRELOAD` | `false` | Load the default model at startup |
| `RERANK_MAX_CANDIDATES` | `128` | Per-request ceiling |

## Storage

| Variable | Default | Notes |
|---|---|---|
| `DROP_EMPTY_COLLECTIONS` | `true` | Drop a personal collection its owner empties (frees its dimension). Shared collections are never dropped. |

## Shared collections

| Variable | Default | Notes |
|---|---|---|
| `SHARED_COLLECTIONS` | `{}` | JSON object; see [shared-collections.md](shared-collections.md) |
| `SHARED_COLLECTIONS_FILE` | unset | Path to the same JSON as a file. Not together with the above. |

## Logging

| Variable | Default | Notes |
|---|---|---|
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `LOG_FORMAT` | `text` | `json` for log pipelines |

## Limits

| Variable | Default |
|---|---|
| `MAX_VECTOR_DIM` | `8192` |
| `MAX_BATCH` | `256` items per add |
| `MAX_CHUNKS` | `1024` per item |
| `MAX_TEXT_CHARS` | `100000` per chunk / text |

## Lifecycle and models

| Variable | Default | Notes |
|---|---|---|
| `V1_SUNSET` | unset | HTTP-date sent as `Sunset` on `/v1` |
| `FASTEMBED_CACHE_PATH` | `/opt/models` (image) | Model cache; mount a volume to keep downloads |

## Removed in v2

`RERANK_THREADS` (use `ONNX_THREADS`) and `RERANK_MAX_LENGTH` (the ONNX tokenizer
truncates to the model's limit) are ignored if still set, so old pod definitions keep
booting.
