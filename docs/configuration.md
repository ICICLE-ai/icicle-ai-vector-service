# Configuration

Every setting is an environment variable — the image has nothing deployment-specific
baked in. Locally, put them in `.env` (`cp .env.example .env`) and run
`docker run --env-file .env -p 8000:8000 IMAGE`. On Tapis Pods, Kubernetes or any
other platform, set them on the container. Values are validated at startup; a bad
value stops the service with a message naming the variable.

Lists and objects are JSON (`["a","b"]`, `{"k":"v"}`). Empty values (`KEY=`) mean unset.

## What you must set

| Mode | Variables |
|---|---|
| Always | `QDRANT_URL` |
| No auth (default, trusted networks only) | nothing else — `AUTH_PRESET` defaults to `none` |
| Tapis | `AUTH_PRESET=tapis`, `AUTH_ISSUER`, `AUTH_TENANTS`, and `AUTH_JWKS_URL` unless the issuer serves OIDC discovery |
| Any OIDC provider | `AUTH_PRESET=oidc`, `AUTH_ISSUER` (or `AUTH_ISSUERS`); `AUTH_AUDIENCE` recommended |

Everything else is optional and has a default.

## Vector store

| Variable | Default | Notes |
|---|---|---|
| `VECTOR_STORE` | `qdrant` | Backend; see [architecture.md](architecture.md#adding-another-vector-store) |
| `QDRANT_URL` | — | Append `:443` behind an HTTPS proxy (client default is 6333) |
| `QDRANT_API_KEY` | unset | |
| `QDRANT_PREFER_GRPC` | `false` | gRPC transport (port 6334) |
| `QDRANT_TIMEOUT` | `30` | Seconds |

## Auth

`AUTH_PRESET` picks the mode and is never inferred from other variables. Presets
only fill in defaults; any explicit `AUTH_*` value overrides them.

| Variable | `none` | `oidc` default | `tapis` default | Notes |
|---|---|---|---|---|
| `AUTH_PRESET` | **default** | | | `none`, `oidc` or `tapis` |
| `AUTH_ISSUER` | must be unset | required (or `AUTH_ISSUERS`) | required (or `AUTH_ISSUERS`) | Exact `iss` value; `{tenant}` expands to one issuer per `AUTH_TENANTS` entry |
| `AUTH_JWKS_URL` | must be unset | discovered | discovered | Omit to use `{issuer}/.well-known/openid-configuration`; `{tenant}` allowed |
| `AUTH_ISSUERS` | | | | JSON list `[{"issuer", "jwks_url"?, "audience"?}]`, merged with `AUTH_ISSUER` |
| `AUTH_HEADERS` | | `Authorization` | `X-Tapis-Token` | Comma list, read in order; `Authorization` strips `Bearer ` |
| `AUTH_AUDIENCE` | | unset | unset | `aud` is checked only when set (per-issuer `audience` wins) |
| `AUTH_ALGORITHMS` | | `RS256` | `RS256` | Comma list; asymmetric only (`none` and `HS*` are refused) |
| `AUTH_USERNAME_CLAIM` | | `preferred_username,sub` | `tapis/username,sub` | First present claim wins |
| `AUTH_TENANT_CLAIM` | | unset | `tapis/tenant_id` | Claim that names the tenant (e.g. `tid`); a mismatch answers `403` |
| `AUTH_TENANTS` | must be unset | optional | required | Comma list of accepted tenant-claim values. Needs a tenant claim |
| `AUTH_REQUIRED_CLAIMS` | | `{}` | `{"tapis/token_type":"access"}` | JSON: claim → string (exact) or list (any of). Replaces the preset's map; `AUTH_TENANTS` is added unless the map names the tenant claim |
| `AUTH_LEEWAY_SECONDS` | | `30` | `30` | Clock skew on `exp`/`nbf` |
| `AUTH_JWKS_CACHE_SECONDS` | | `300` | `300` | Key cache lifetime per issuer |
| `AUTH_JWKS_MIN_REFRESH_SECONDS` | | `30` | `30` | Minimum gap between refetches on an unknown `kid` |
| `AUTH_HTTP_TIMEOUT_SECONDS` | | `5` | `5` | Discovery and JWKS fetches |
| `AUTH_ANONYMOUS_USER` | `anonymous` | | | Identity every request uses in `none` mode |

**Fail-closed rules (startup errors):** a JWT preset with no issuer; `AUTH_PRESET=none`
while any issuer variable is set (a forgotten preset must not expose the service);
`tapis` without `AUTH_TENANTS`; `AUTH_TENANTS` without a tenant claim; a retired
v1 variable (`TAPIS_ISSUER`, `TAPIS_JWKS_URL`, `TAPIS_TENANT_ID`) still set; unsafe algorithms; duplicate issuers; discovery
that fails or returns a different `issuer` than configured.

### How a request is checked

1. The token comes from the first header in `AUTH_HEADERS` that is present; none → `401`.
2. `iss` is read from the unverified token and must be one of the configured issuers.
   Otherwise `401` — and no network call is made. Keys are only ever fetched from
   configured URLs, never from a URL inside the token (`jku`/`x5u` are ignored).
3. The signature is verified with that issuer's keys; `exp`, `nbf`, `iss` and, if
   configured, `aud` are checked. `exp` is mandatory.
4. `AUTH_REQUIRED_CLAIMS` must match. A tenant mismatch is `403`; every other failure
   is `401` with a generic message (the reason is logged, without user data).
5. The caller becomes `{username, issuer, tenant}`. Personal collections are
   namespaced by (tenant, username), or (issuer, username) when there is no tenant claim.

Token parsing, signature checks and key fetches run in a worker thread, never on the
event loop.

### Key caching

- **Where:** in memory, per worker process, one cache per configured issuer. Nothing
  is written to disk or shared between workers or replicas.
- **Discovery:** once per process at startup (only for issuers without a `jwks_url`).
- **Keys:** fetched on the first request that needs them, then reused for
  `AUTH_JWKS_CACHE_SECONDS`.
- **Rotation:** a token whose `kid` is not cached triggers one refetch, at most once
  per `AUTH_JWKS_MIN_REFRESH_SECONDS`, so forged `kid`s cannot flood the identity provider.
- **Outages:** if a refresh fails, the cached keys keep working until a refresh succeeds.
- **Tokens are not cached.** Every request is fully verified (an RSA check takes well
  under a millisecond).

Examples (also in `.env.example`):

```bash
# Tapis
AUTH_PRESET=tapis
AUTH_ISSUER=https://<tenant>.tapis.io/v3/tokens
AUTH_JWKS_URL=<tenant JWKS URL>
AUTH_TENANTS=<tenant>

# Keycloak
AUTH_PRESET=oidc
AUTH_ISSUER=https://sso.example.org/realms/research
AUTH_AUDIENCE=vector-service

# Two issuers at once
AUTH_PRESET=oidc
AUTH_ISSUERS=[{"issuer":"https://a.example.org","audience":"vectors"},{"issuer":"https://b.example.org"}]
```

## Server and performance

| Variable | Default | Notes |
|---|---|---|
| `WEB_CONCURRENCY` | `2` | Uvicorn worker processes (read by uvicorn itself) |
| `CPU_POOL_SIZE` | `0` = CPUs ÷ workers | Threads per worker for BM25, MMR and cross-encoder work |
| `ONNX_THREADS` | `0` = 1 | Intra-op threads per cross-encoder call |
| `RERANK_CONCURRENCY` | `0` = `CPU_POOL_SIZE` | Concurrent cross-encoder batches (or remote calls) per worker |
| `COLLECTION_CACHE_SECONDS` | `30` | Collection-metadata cache; `0` disables |
| `ALLOWED_ORIGINS` | `*` | Browser origins allowed by CORS: `*`, a comma list, or JSON |
| `OMP_NUM_THREADS` | `1` (image) | Native OpenMP threads per task. Keep `1`: the CPU pool parallelises |
| `OPENBLAS_NUM_THREADS` | `1` (image) | NumPy BLAS threads per task (MMR, rescoring). Keep `1` |
| `TOKENIZERS_PARALLELISM` | `false` (image) | Tokenizer threads per call. Keep `false` |

CORS allows only the token headers in effect (from the preset or `AUTH_HEADERS`) plus
`Content-Type` and `X-Request-ID`. A browser app that sends `Authorization: Bearer` to a
`tapis` deployment needs `AUTH_HEADERS=X-Tapis-Token,Authorization`; otherwise its
preflight is refused.

Sizing guidance is in [operations.md](operations.md#sizing).

## Search and rerank

| Variable | Default | Notes |
|---|---|---|
| `SPARSE_MODEL` | `Qdrant/bm25` | English BM25 |
| `RERANK_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | Always added to the allowlist |
| `RERANK_ALLOWED_MODELS` | `Xenova/ms-marco-MiniLM-L-6-v2,BAAI/bge-reranker-base` | Comma list or JSON. Requests may only pick these |
| `RERANK_PRELOAD` | `false` | Load the default model at startup |
| `RERANK_MAX_CANDIDATES` | `128` | Most candidates a cross-encoder scores per request; extras (least similar) are dropped. Caps rerank cost |
| `RERANK_BACKEND` | `onnx` | `onnx` (in-process CPU), `tei` or `cohere` (remote service) |
| `RERANK_URL` | unset | Remote endpoint, e.g. `http://reranker:8080/rerank`. Required for `tei`/`cohere`; refused with `onnx` |
| `RERANK_API_KEY` | unset | Sent as `Authorization: Bearer` to the remote reranker |
| `RERANK_TIMEOUT_SECONDS` | `10` | Remote call timeout; failures answer `503` |

With a remote backend, `RERANK_MODEL` is passed as given (no ONNX aliasing), `RERANK_PRELOAD`
and `ONNX_THREADS` do nothing, and `tei` allows only `RERANK_MODEL`.

## Storage

| Variable | Default | Notes |
|---|---|---|
| `DROP_EMPTY_COLLECTIONS` | `true` | Drop a personal collection its owner empties (frees its dimension). Shared collections are never dropped. |

## Shared collections

| Variable | Default | Notes |
|---|---|---|
| `SHARED_COLLECTIONS` | `{}` | JSON object; see [shared-collections.md](shared-collections.md) |
| `SHARED_COLLECTIONS_FILE` | unset | Path to the same JSON as a file. Not together with the above. |

Each entry's `dimension` and `embedding_model` must match the model clients embed with
(e.g. `768` / `google/embeddinggemma-300m`). The service never runs that model.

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
truncates to the model's limit) are ignored if still set. The v1 auth variables are retired, and startup refuses
to run while one is set: rename `TAPIS_ISSUER` → `AUTH_ISSUER`, `TAPIS_JWKS_URL` →
`AUTH_JWKS_URL`, `TAPIS_TENANT_ID` → `AUTH_TENANTS`, and add `AUTH_PRESET=tapis`.
