# Operations

Running, sizing, observing and upgrading the service.

## Run

```bash
# Local Qdrant + service
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant
cp .env.example .env            # fill in QDRANT_URL and AUTH_* (see configuration.md)
docker run --env-file .env -p 8000:8000 ghcr.io/icicle-ai/icicle-ai-vector-service:latest
curl localhost:8000/readyz      # {"ready": true}
```

Offline clusters: build with `--build-arg BAKE_MODELS=1` (and optionally
`--build-arg BAKE_RERANK_MODEL=BAAI/bge-reranker-base`) to ship the BM25 and
cross-encoder models inside the image. Otherwise they download once on first use
into `FASTEMBED_CACHE_PATH`; mount a volume there to keep them across restarts.

## Probes

| Probe | Endpoint | Meaning |
|---|---|---|
| Liveness | `GET /healthz` | Process is up (reports store reachability, never fails on it) |
| Readiness | `GET /readyz` | `200` only when the vector store answers; `503` otherwise |

The image's `HEALTHCHECK` uses `/readyz`.

## Concurrency model

```mermaid
flowchart TB
    subgraph Container
        U[uvicorn master] --> W1 & W2
        subgraph W1["worker (process)"]
            L1[event loop<br/>I/O: HTTP, Qdrant, JWKS] --> P1[[CPU pool: CPU_POOL_SIZE threads]]
            P1 --> S1{{semaphore: RERANK_CONCURRENCY}}
        end
        subgraph W2["worker (process)"]
            L2[event loop] --> P2[[CPU pool]]
        end
    end
```

- The event loop does only I/O. BM25 encoding, MMR, cosine rescoring and
  cross-encoder inference run in a bounded thread pool (NumPy and ONNX Runtime
  release the GIL), so a slow rerank never stalls other requests. This is tested:
  a 500 ms blocking rerank leaves event-loop lag under 100 ms.
- JWKS fetches run off-loop and signing keys are cached (`AUTH_JWKS_CACHE_SECONDS`).
- Collection metadata is cached for `COLLECTION_CACHE_SECONDS` (positive entries
  only), replacing a full collection listing per request.

## Sizing

Each worker is a separate process with its own models and pool.

| Pod CPUs | `WEB_CONCURRENCY` | `CPU_POOL_SIZE` | `ONNX_THREADS` | Notes |
|---|---|---|---|---|
| 2 | 2 | 1 | 1 | Small pods |
| 4 | 2 | 2 | 1 | Default shape |
| 8 | 2 | 4 | 1 | Rerank-heavy: same; search-heavy: `WEB_CONCURRENCY=4`, pool 2 |
| 16 | 4 | 4 | 1 | |

**Finding the right worker count:** start with `WEB_CONCURRENCY=1`, run
`benchmark/k6/v2_search.js` at your expected load (with and without rerank), then
repeat with `2`. Keep `2` only if p95 latency improves and memory fits.

With `RERANK_BACKEND=tei|cohere` no reranker is loaded in the pod, so workers cost
only the base process and BM25.

Rule of thumb: `WEB_CONCURRENCY × CPU_POOL_SIZE × ONNX_THREADS ≈ CPUs`. Leaving
the `0` defaults derives the pool from the container's cgroup CPU limit.

Memory per worker (approximate):

| Component | RAM |
|---|---|
| Base process + BM25 | ~200 MB |
| MiniLM-L-6 cross-encoder (default) | +~100 MB |
| bge-reranker-base | +~1.2 GB |

So the default image with 2 workers needs ~600 MB; with `bge-reranker-base` plan for ~3 GB.

## Logging

Every line has an ISO-8601 UTC timestamp and the request id.

```
2026-12-08T18:17:51.874Z INFO [app.access] rid=68ceddc8… POST /v2/search 200 12.4ms scope=shared
```

`LOG_FORMAT=json` emits one JSON object per line with `ts`, `level`, `logger`,
`request_id`, `msg`, and for access lines `method`, `route`, `status`,
`duration_ms`, `scope`.

**Privacy policy — enforced by tests.** Logs never contain usernames, tenant ids,
collection names (routes are logged as templates such as
`/v2/collections/{collection}`), query text, passage text, vectors, tokens or
client IPs. Uvicorn's own access log (which includes IPs and raw paths) is
disabled, HTTP-client logs that would print store URLs are silenced, and a
redaction filter scrubs physical collection names from any message as a last
line of defence. Correlate a user report through the `X-Request-ID` they received.

## Data timestamps

Stored points carry `created_at` and `updated_at` (UTC, millisecond precision,
`Z` suffix), indexed for range filters (`created_after` / `created_before`).
Shared-collection points also record `updated_by`.

## Upgrading from v1.x

1. **Update the pod's auth variables before deploying.** Rename `TAPIS_ISSUER` →
   `AUTH_ISSUER`, `TAPIS_JWKS_URL` → `AUTH_JWKS_URL`, `TAPIS_TENANT_ID` →
   `AUTH_TENANTS`, and add `AUTH_PRESET=tapis`. v2 never infers the auth mode, and
   it refuses to start while an old name is set, so a missed rename cannot run the
   service unauthenticated. The Tapis preset reads only `X-Tapis-Token`; add
   `AUTH_HEADERS=X-Tapis-Token,Authorization` to also accept Bearer tokens.
   `RERANK_THREADS`/`RERANK_MAX_LENGTH` are ignored; legacy model names map to
   their ONNX equivalents.
2. If `RERANK_MODEL=bge-reranker-base` was set, it now resolves to
   `BAAI/bge-reranker-base` on ONNX; consider the much faster default MiniLM for
   English corpora.
3. Existing collections keep similarity/MMR. New collections get keyword/hybrid.
   Startup adds `created_at` indexes to existing collections automatically.
4. Move clients to `/v2` at your pace; set `V1_SUNSET` when you pick a date.

## Benchmarks

`benchmark/` holds the k6 load tests, scaling and retrieval-quality suites
(see [benchmark/README.md](../benchmark/README.md)). For v2:

```bash
export BASE_URL=https://HOST TAPIS_TOKENS=tok1,tok2,tok3
k6 run benchmark/k6/v2_search.js                         # all modes at 50 RPS
SHARED_COLLECTION=shared_docs k6 run benchmark/k6/v2_search.js
```

Watch `dropped_iterations` first (the service could not keep up), then p95 per mode.
