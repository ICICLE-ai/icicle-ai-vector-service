# API reference (v2)

Base path `/v2`. Interactive docs: `/docs` (Swagger) and `/redoc`; the full schema
is [`openapi.json`](../openapi.json).

## Conventions

| Topic | Rule |
|---|---|
| Auth | JWT in the deployment's configured header (`X-Tapis-Token` with the Tapis preset, `Authorization: Bearer` with OIDC; `GET /v2/capabilities` → `auth.headers`). Public: `/healthz`, `/readyz`, `/v2/capabilities`. No auth at all when the deployment runs `AUTH_PRESET=none`. |
| Bodies | JSON. Unknown fields are rejected (`422`), so typos surface. |
| Vectors | Finite numbers only, length 1…`MAX_VECTOR_DIM`. |
| Timestamps | RFC 3339 UTC, e.g. `2026-12-08T18:16:54.059Z`. Filters need an offset (`Z` or `+00:00`). |
| Tracing | Send `X-Request-ID` (≤ 64 chars `[A-Za-z0-9._-]`) or one is generated; it is echoed back and appears in logs and errors. |
| Timing | `Server-Timing` header breaks down `bm25`, `store`, `mmr`, `rerank`, `total` (ms). |
| Errors | `application/problem+json` (RFC 9457) — see [Errors](#errors). |

## Endpoints

| Method & path | Purpose |
|---|---|
| `POST /v2/search` | Search a collection (four modes, optional rerank) |
| `GET /v2/collections` | List collections you can read (`scope=all\|personal\|shared`, `detail=basic\|full`, `limit`, `offset`) |
| `GET /v2/collections/{collection}` | One collection's stats |
| `DELETE /v2/collections/{collection}` | Delete a collection (shared: admins only, emptied not dropped) |
| `DELETE /v2/collections?confirm=true` | Delete everything you own in personal collections |
| `POST /v2/collections/{collection}/embeddings` | Add embeddings (batch ≤ `MAX_BATCH`) |
| `GET /v2/collections/{collection}/embeddings` | Page through embeddings (`limit`, `cursor`, `topic`) — no vectors |
| `GET /v2/collections/{collection}/embeddings/{id}` | One embedding |
| `PATCH /v2/collections/{collection}/embeddings/{id}` | Partial update |
| `DELETE /v2/collections/{collection}/embeddings/{id}` | Delete one (`204`) |
| `POST /v2/collections/{collection}/embeddings:delete` | Delete by `ids`, `filter`, or `all` |
| `GET /v2/capabilities` | Modes, rerankers, store features, limits |
| `GET /healthz` · `GET /readyz` | Liveness · readiness (`503` until the store answers) |

`{collection}` is your own collection name, or the name of a shared collection.
Writing to a personal collection that does not exist creates it; its vector
dimension is fixed by the first embedding.

## Search

```http
POST /v2/search
```

| Field | Modes | Notes |
|---|---|---|
| `collection` | all | required |
| `mode` | — | `similarity` · `mmr` · `hybrid` · `keyword` |
| `query_embedding` | similarity, mmr, hybrid (required); keyword (only for `cosine_rescore`) | must match the collection's dimension |
| `query_text` | hybrid, keyword (required); others (only for `cross_encoder`) | English |
| `top_k` | all | 1–100, default 10 |
| `fetch_k` | mmr | ≥ `top_k`, ≤ 500, default 50 |
| `lambda` | mmr | 0–1, default 0.7 (1 = relevance, 0 = diversity) |
| `prefetch_k` | hybrid | candidates per side before fusion, ≥ `top_k`, default 50 |
| `filter` | all | `topic`, `metadata`, `text_contains`, `created_after`, `created_before` |
| `rerank` | all | `{"method":"cross_encoder","model"?,"fetch_k"?}` or `{"method":"cosine_rescore","fetch_k"?}` |
| `embedding_model` | all | checked against shared collections' declared model |

Example — hybrid with a cross-encoder rerank:

```bash
curl -s https://HOST/v2/search \
  -H "X-Tapis-Token: $TOKEN" -H "Content-Type: application/json" \
  -d '{
    "collection": "biology",
    "mode": "hybrid",
    "query_embedding": [0.12, -0.03, 0.88],
    "query_text": "CRISPR off-target effects",
    "top_k": 5,
    "filter": {"topic": "genetics", "created_after": "2026-01-01T00:00:00Z"},
    "rerank": {"method": "cross_encoder", "fetch_k": 50}
  }'
```

```json
{
  "collection": "biology",
  "scope": "personal",
  "mode": "hybrid",
  "rerank": {"method": "cross_encoder", "model": "Xenova/ms-marco-MiniLM-L-6-v2"},
  "top_k": 5,
  "candidates": 50,
  "results": [
    {
      "id": "2f6c…",
      "score": 0.0325,
      "rerank_score": 0.9871,
      "topic": "genetics",
      "text": null,
      "chunks": ["CRISPR-Cas9 off-target activity was measured…"],
      "metadata": {"source": "review.pdf"},
      "embedding_model": "BAAI/bge-base-en-v1.5",
      "created_at": "2026-03-02T10:30:00.000Z",
      "updated_at": "2026-03-02T10:30:00.000Z"
    }
  ]
}
```

`score` is the stage-one score: cosine for dense, BM25 for keyword, RRF for hybrid.
`rerank_score` is set when MMR or a rerank stage produced the order. Cross-encoder
scores are 0–1 (higher = more relevant). Scores are comparable only within one response. More in [search.md](search.md).

## Embeddings

Add (batch):

```bash
curl -s -X POST https://HOST/v2/collections/biology/embeddings \
  -H "X-Tapis-Token: $TOKEN" -H "Content-Type: application/json" \
  -d '{"items": [{
        "embedding": [0.12, -0.34, 0.56],
        "chunks": ["Photosynthesis converts light into chemical energy."],
        "embedding_model": "BAAI/bge-base-en-v1.5",
        "topic": "plant",
        "metadata": {"source": "notes.pdf", "page": 1}
      }]}'
```

`201` returns `{collection, scope, count, items: [record]}`. A record:

```json
{
  "id": "9b1d…", "collection": "biology", "scope": "personal",
  "topic": "plant", "text": null, "chunks": ["Photosynthesis converts…"],
  "metadata": {"source": "notes.pdf", "page": 1}, "token_ids": [],
  "embedding_model": "BAAI/bge-base-en-v1.5", "vector_dim": 3,
  "created_by": "alice", "updated_by": null,
  "created_at": "2026-12-08T18:16:54.059Z", "updated_at": "2026-12-08T18:16:54.059Z"
}
```

`created_by`/`updated_by` are shown on your own data and to shared-collection
editors; readers of a shared collection see `null`.

Update — send only the fields to change (`topic` and `text` accept `null` to clear):

```bash
curl -s -X PATCH https://HOST/v2/collections/biology/embeddings/9b1d… \
  -H "X-Tapis-Token: $TOKEN" -H "Content-Type: application/json" \
  -d '{"chunks": ["Revised passage"], "metadata": {"source": "v2.pdf"}}'
```

Bulk delete — exactly one selector:

```json
{"ids": ["9b1d…", "a2c4…"]}
{"filter": {"topic": "plant", "metadata": {"source": "old.pdf"}}}
{"all": true}
```

## Errors

Every error on `/v2` is a problem document:

```json
{
  "type": "https://github.com/ICICLE-ai/icicle-ai-vector-service/blob/main/docs/api.md#vector_dimension_mismatch",
  "title": "Vector dimension mismatch",
  "status": 409,
  "detail": "Vector dimension mismatch: collection 'biology' stores 768-dimensional vectors, but the supplied query embedding has 384. …",
  "code": "vector_dimension_mismatch",
  "instance": "/v2/search",
  "request_id": "e8b3dc1746f74155876c8f5ba4a668e7",
  "context": {"collection": "biology", "expected": 768, "got": 384}
}
```

Validation errors add `errors: [{loc, msg, type}]` and `detail` names the first field.

| Status | `code` | When |
|---|---|---|
| 400 | `confirmation_required` | `DELETE /v2/collections` without `confirm=true` |
| 400 | `rerank_model_not_allowed` | model not in `RERANK_ALLOWED_MODELS` |
| 401 | `unauthenticated` | missing token (message lists accepted headers); expired, invalid or unknown-issuer token (generic message) |
| 403 | `forbidden` | token's tenant claim is not accepted |
| 403 | `shared_read_only` | write to a shared collection without being an editor |
| 403 | `shared_admin_only` | delete a whole shared collection (or `all`) without being an admin |
| 404 | `collection_not_found` · `embedding_not_found` · `not_found` | also for other users' ids, so existence never leaks |
| 409 | `vector_dimension_mismatch` | vector width differs from the collection's |
| 409 | `embedding_model_mismatch` | model differs from a shared collection's declared model |
| 409 | `sparse_index_missing` | keyword/hybrid on a collection created before v2 |
| 422 | `validation_error` | body/query failed validation |
| 422 | `invalid_collection_name` | name has no letters or digits |
| 500 | `internal_error` | unexpected; quote `request_id` |
| 501 | `capability_not_supported` | the configured store lacks the feature |
| 503 | `unavailable` | cross-encoder runtime not installed |

## Versioning

**Why a v2.** v1 split search into `/v1/retrieve` (embedding only) and
`/v1/rerank`, and had no text input. Hybrid and keyword search need `query_text`
next to — or instead of — an embedding, with different required fields per mode,
and reranking belongs inside the same call. Fitting that into v1 would have
changed what its fields mean, which breaks existing clients. v2 is a clean,
strict contract; v1 stays as thin adapters over the same services.

**v1 status.** Deprecated, not removed. Every v1 response carries
`Deprecation: true` and `Link: </v2/search>; rel="successor-version"`, and
`Sunset: <date>` once `V1_SUNSET` is set. v1 gains shared-collection access and
the ONNX reranker; its request and response shapes are unchanged. Two v1
behaviours did change: a missing token is now `401` (was `422`), and v1 errors
add a `code` field next to `detail`.

### Migrating from v1

| v1 | v2 |
|---|---|
| `POST /v1/embeddings` (one item, `collection` in body) | `POST /v2/collections/{c}/embeddings` with `{"items": [...]}` |
| `GET /v1/embeddings/{id}?collection=c` | `GET /v2/collections/{c}/embeddings/{id}` |
| `PUT /v1/embeddings/{id}?collection=c` | `PATCH /v2/collections/{c}/embeddings/{id}` |
| `DELETE /v1/embeddings/{id}?collection=c` → `200` | `DELETE /v2/collections/{c}/embeddings/{id}` → `204` |
| `POST /v1/embeddings/bulk-delete` | `POST /v2/collections/{c}/embeddings:delete` |
| `GET /v1/collections/{c}/embeddings?offset=` | `GET /v2/collections/{c}/embeddings?cursor=` |
| `POST /v1/retrieve` | `POST /v2/search` with `"mode": "similarity"` |
| `POST /v1/rerank` `method=mmr` | `POST /v2/search` with `"mode": "mmr"` |
| `POST /v1/rerank` `method=cross_encoder` | `POST /v2/search` with `"rerank": {"method": "cross_encoder"}` |
| `GET /v1/rerank/methods` | `GET /v2/capabilities` |
| `filter.conditions` | `filter.metadata` |
| `{"detail": "..."}` errors | problem+json with `code` |
| `user_id` in responses | `created_by` on records (visibility rules above) |
