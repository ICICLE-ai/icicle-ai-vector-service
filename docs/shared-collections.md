# Shared collections

A shared collection is one corpus that **every authenticated user of the tenant
can search**, that **editors can change**, and that **admins can empty**. Personal
collections are unaffected; a deployment without shared collections behaves
exactly like one that never had the feature.

```mermaid
flowchart LR
    subgraph Readers["Any tenant user"]
        R1[search · list · get]
    end
    subgraph Editors
        E1[add · update · delete points]
    end
    subgraph Admins
        A1[delete the whole collection<br/>delete with all=true]
    end
    Readers & Editors & Admins --> S[("_shared__shared_docs")]
```

## Declare one

Set `SHARED_COLLECTIONS` (JSON) on the container and restart:

```bash
SHARED_COLLECTIONS={"shared_docs":{"dimension":768,"embedding_model":"google/embeddinggemma-300m","editors":["alice","bob"],"admins":["alice"]}}
```

**Match your embedding source.** The service stores and searches vectors; it never runs
the embedding model. Set `dimension` to that model's output size (from its model card)
and `embedding_model` to the name clients send. Uploads of another length, or naming
another model, are rejected. Models that can shorten their output (Matryoshka) are fine
if every client uses the same size.

| Field | Required | Meaning |
|---|---|---|
| `dimension` | yes | Output size of your embedding model; fixed once the collection holds data |
| `embedding_model` | yes | Name clients send as `embedding_model`; any other is rejected |
| `editors` | yes | Usernames (as in the token) allowed to write |
| `admins` | no | Subset of editors allowed to delete the whole collection; defaults to all editors |
| `distance` | no | `cosine` (only option) |
| `read` | no | `tenant` (only option): every authenticated user reads |

Several collections are easier in a mounted file. Set `SHARED_COLLECTIONS_FILE=/config/shared.json`
(not both):

```json
{
  "shared_docs": {"dimension": 768, "embedding_model": "google/embeddinggemma-300m",
                  "editors": ["alice", "bob", "carol"], "admins": ["alice"]},
  "lab_papers":  {"dimension": 1024, "embedding_model": "<your model>", "editors": ["dave"]}
}
```

**Where to set it**

| Platform | How |
|---|---|
| Local / Docker | Add the line to `.env`, then `docker run --env-file .env …` |
| Tapis Pods | Add it to the pod's environment variables, then restart the pod |
| Kubernetes | ConfigMap or Secret → env, or mount the JSON and use `SHARED_COLLECTIONS_FILE` |

## What happens at startup

1. The JSON is validated: unknown keys, empty editor lists, admins who are not
   editors, names without letters/digits, two names that normalise to the same
   collection, or a dimension above `MAX_VECTOR_DIM` stop the service with a clear
   message.
2. Each missing collection is created with the declared dimension (dense + BM25,
   so hybrid search works). Creation is idempotent, so several workers starting
   together are fine.
3. If an existing shared collection's dimension differs from the config, startup
   fails rather than silently mismatching.
4. If any user already has a *personal* collection with the same name, a warning
   with the count is logged: requests for that name now reach the shared one.

**Adding, changing, removing**

- **Add** an entry any time and restart; it is created on boot.
- **Change editors/admins/model** and restart; takes effect immediately.
- **Remove** an entry and the data stays in the store untouched — it is simply no
  longer reachable by name. Re-adding the entry restores access.
- **Change the dimension**: not possible for existing data; use a new name.

## Using it

Clients just pass the shared name as `collection` — the same endpoints, v1 or v2:

```bash
# Anyone in the tenant
curl -s https://HOST/v2/search -H "X-Tapis-Token: $TOKEN" -H "Content-Type: application/json" \
  -d '{"collection":"shared_docs","mode":"hybrid","query_embedding":[...],"query_text":"soil carbon","top_k":5}'

# Editors only (others get 403 shared_read_only)
curl -s -X POST https://HOST/v2/collections/shared_docs/embeddings -H "X-Tapis-Token: $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"items":[{"embedding":[...],"chunks":["..."],"embedding_model":"google/embeddinggemma-300m"}]}'
```

`GET /v2/collections` lists shared collections next to personal ones with
`scope: "shared"`, `can_write`, and the declared `embedding_model`, so a client
knows which model to embed queries with.

## Rules enforced

| Rule | Error |
|---|---|
| Writes need an editor | `403 shared_read_only` |
| Deleting the collection, or `{"all": true}`, needs an admin | `403 shared_admin_only` |
| Writes must use the declared model | `409 embedding_model_mismatch` |
| Queries that declare `embedding_model` must match it | `409 embedding_model_mismatch` |
| Vectors must match the dimension | `409 vector_dimension_mismatch` |
| Admin delete empties, never drops | `collection_dropped: false` |
| Purge (`DELETE /v2/collections?confirm=true`) never touches shared data | — |

Points keep their creator (`user_id`) and record the last editor (`updated_by`).
Those usernames are shown to editors only; readers see `null`.

## Choosing the model

Everyone querying a shared collection must embed with the same model that built
it — a different model with the same dimension returns confident nonsense. Pin it
in `embedding_model`, have clients read it from `GET /v2/collections`, and send
`embedding_model` with queries so mismatches are rejected instead of silently
returning poor results.

## Beyond environment variables

The env-based catalog suits small deployments: a few collections, a handful of
editors, changes via restart. Larger setups can later move authorisation to token
claims (roles/groups from an OIDC provider) or the Tapis Security Kernel; the
access checks live in one module (`core/authz.py`), so that is a contained change.
