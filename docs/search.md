# Search

Four ways to find candidates, two ways to reorder them. Text features (BM25,
cross-encoder) are tuned for **English**; dense similarity works with whatever
language your embedding model supports.

```mermaid
flowchart LR
    Q[Query] --> M{mode}
    M -- similarity --> D[Dense ANN<br/>top_k]
    M -- mmr --> D2[Dense ANN<br/>fetch_k] --> MMR[MMR<br/>λ]
    M -- keyword --> B[BM25<br/>sparse]
    M -- hybrid --> H1[Dense prefetch_k] & H2[BM25 prefetch_k] --> RRF[RRF fusion]
    D & MMR & B & RRF --> R{rerank?}
    R -- none --> OUT[top_k]
    R -- cross_encoder --> CE[ONNX cross-encoder] --> OUT
    R -- cosine_rescore --> CR[exact cosine] --> OUT
```

## Modes

| Mode | Needs | Good for | Cost |
|---|---|---|---|
| `similarity` | `query_embedding` | Semantic match; the default | One ANN query |
| `mmr` | `query_embedding` | Removing near-duplicate passages | ANN over `fetch_k` + O(top_k·fetch_k) NumPy |
| `keyword` | `query_text` | Exact terms, names, codes, acronyms | One sparse query + BM25 encoding |
| `hybrid` | both | General RAG: semantic recall plus exact-term precision | Two prefetches fused in the store |

**Similarity** — HNSW approximate nearest neighbours under cosine distance. Filters
are applied during the graph traversal, not afterwards, so `top_k` is always filled
when enough matching points exist.

**MMR** (Maximal Marginal Relevance) — fetches `fetch_k` candidates, then greedily
picks the one maximising `λ·relevance − (1−λ)·max_similarity_to_already_picked`.
`λ = 1` reproduces the plain ranking; `λ = 0` is pure diversity. MMR trades a little
relevance for variety — it de-duplicates, it does not improve relevance.

**Keyword** — BM25 over the passage text (`text`, or the joined `chunks`). Each
point stores a sparse vector computed at write time with the English
[`Qdrant/bm25`](https://huggingface.co/Qdrant/bm25) model (stemming, stop words);
the store applies inverse document frequency at query time, so scores reflect
how rare each term is in *that* collection.

**Hybrid** — runs dense and BM25 searches (`prefetch_k` each, same filters) and
merges them with Reciprocal Rank Fusion: `score = Σ 1 / (60 + rank)`. RRF uses
ranks, not raw scores, so cosine and BM25 scales never need calibrating. Qdrant
fuses server-side; stores without native fusion are fused by the service.

> Keyword and hybrid need the BM25 vectors, which only collections **created by
> v2** have. Older collections answer `409 sparse_index_missing`; similarity and
> MMR keep working. To enable hybrid, re-upload the data into a new collection.
> `GET /v2/collections` shows `hybrid_enabled` per collection.

## Reranking

| Method | Reads text? | Needs | What it does |
|---|---|---|---|
| `cross_encoder` | yes | `query_text` | Scores each (query, passage) pair with a transformer |
| `cosine_rescore` | no | `query_embedding` | Exact cosine re-sort; fixes approximate-search near-ties |

### Why a cross-encoder helps

```
  BI-ENCODER (all search modes)                  CROSS-ENCODER (rerank)

  query ──> [encoder] ──> vector ─┐              query ──┐
                                  ├─> cosine              ├─> [transformer] ─> relevance
  passage ─> [encoder] ──> vector ┘              passage ─┘

  Encoded separately, compared once.             Encoded together; every query token
  Fast: passage vectors exist already.           attends to every passage token.
                                                 One forward pass per candidate.
```

From the test suite — query "What is the capital of France?":

```
  dense ranking                 cross-encoder
  1. Eiffel Tower is 330 m…     1. Paris is the capital of France.
  2. Paris is the capital…      2. Berlin is the capital of Germany.
  3. Berlin is the capital…     3. Eiffel Tower is 330 m…
```

The stages compose: retrieval cheaply narrows millions of vectors to ~50, the
cross-encoder spends real compute ordering just those.

### Models

The cross-encoder runs on ONNX Runtime (CPU) via [fastembed](https://github.com/qdrant/fastembed).
Choose per request with `rerank.model` (must be in `RERANK_ALLOWED_MODELS`) or set
`RERANK_MODEL`.

| Model | Size | Speed | Notes |
|---|---|---|---|
| `Xenova/ms-marco-MiniLM-L-6-v2` *(default)* | ~80 MB | fastest | English, MS MARCO-trained |
| `Xenova/ms-marco-MiniLM-L-12-v2` | ~120 MB | fast | English, more accurate |
| `BAAI/bge-reranker-base` | ~1 GB | slower | Stronger; also multilingual |
| `jinaai/jina-reranker-v1-tiny-en` | ~130 MB | fast | English, long passages |

Legacy names `cross-encoder/ms-marco-MiniLM-L-6-v2` and `bge-reranker-base` are
accepted as aliases. In-process (ONNX) cross-encoder scores pass through a sigmoid, so `rerank_score`
is always 0–1 and the order is unchanged. Remote rerankers return their own scores
(usually 0–1). Compare scores only within a response. Candidates beyond `RERANK_MAX_CANDIDATES` are dropped from the
tail (the least similar) rather than rejected.

## Filters

All conditions are ANDed, and always under the tenancy condition:

```json
"filter": {
  "topic": "genetics",
  "metadata": {"source": ["a.pdf", "b.pdf"], "year": 2026},
  "text_contains": "CRISPR",
  "created_after": "2026-01-01T00:00:00Z",
  "created_before": "2026-12-31T23:59:59Z"
}
```

- `metadata` keys address fields inside `metadata` only (a list value means any-of).
- `text_contains` is a full-text must-match over `chunks` (word match,
  case-insensitive on a Qdrant server).
- Time bounds are inclusive and need a timezone.

## Tuning

| Knob | Raise it when | Cost |
|---|---|---|
| `top_k` | You need more context | Response size |
| `fetch_k` (mmr / rerank) | Results look too similar, or the reranker misses good passages | Linear in candidates; cross-encoder ~linear in `fetch_k` |
| `prefetch_k` (hybrid) | One signal dominates and good results are missing | Two larger prefetches |
| `lambda` (mmr) | Lower for more variety | — |
| `RERANK_MAX_CANDIDATES` | Hard ceiling protecting CPU | Pod CPU |

Look at `Server-Timing` (`bm25`, `store`, `mmr`, `rerank`) to see where time goes.
