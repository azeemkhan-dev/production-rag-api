# Production RAG API

Ask questions about a set of documents and get answers that point to the passage they came from.
Work in progress: the API works, with caching and rate limiting. Answer evaluation and Docker come next.

## Data

I use [RepLiQA](https://huggingface.co/datasets/ServiceNow/repliqa) (Monteiro et al., 2024, CC BY 4.0).
Its documents were written for the dataset, so a model can't answer from memory. About one question in
five has no answer in its document, which makes it useful for testing "I don't know".

The evaluation uses 200 of the 3,591 documents in split 0, picked with a fixed seed:

| | Questions |
|---|---|
| Answerable, supporting passage located | 757 |
| Answerable, passage not located (left out of retrieval scores) | 7 |
| Unanswerable | 236 |
| **Total** | **1,000** |

Passages are stored as character positions in the document, so every chunking strategy is scored
against the same target. The ids and positions are in `evalsets/subset-200.json`.

## Chunking and search

Three ways of cutting documents share one interface: fixed 200-word windows with 40 words of overlap,
paragraph and sentence splits packed up to 200 words, and small-to-big, which searches 60-word pieces but
returns the 200-word section around them.

Search combines BM25 and dense vectors with reciprocal rank fusion (Cormack et al., 2009). Qdrant holds the
vectors and the text, and BM25 is rebuilt from it at startup.

## API

| Endpoint | What it does |
|---|---|
| `POST /v1/query` | Answer a question with citations, as JSON or as an event stream with `"stream": true` |
| `POST /v1/retrieve` | Search only, no model call |
| `GET /v1/documents`, `GET /v1/documents/{id}` | List documents, read one |
| `POST /v1/documents` | Add a document; the same text twice gives the same id |
| `DELETE /v1/documents/{id}` | Remove a document and its chunks |
| `GET /healthz`, `GET /readyz` | Process is up, databases are reachable |

Every `/v1` request needs a key: `Authorization: Bearer <key>`. Errors are `application/problem+json` with a
request id.

Each citation gives the quoted sentence and its position in the document. Citation numbers that point to no
passage are removed, and an answer left without a valid citation is replaced with "The documents don't answer
this."

```
export RAGAPI_API_KEYS="me=change-this-to-a-long-key"
uvicorn --factory ragapi.api.app:create_app
```

Without further settings the answer is the best matching sentence, which needs no model key. For written
answers set `RAGAPI_PROVIDER=gemini` and `RAGAPI_GEMINI_API_KEY`. The other settings are in
`src/ragapi/settings.py`.

## Cache and rate limit

Both need Redis (`RAGAPI_REDIS_URL`) and are off without it.

- **Answers** are cached for a day under the question, the prompt version, the model and a fingerprint of the
  stored documents. Adding or removing a document changes the fingerprint, so an old answer is never served
  for a new set of documents. Question vectors have their own cache.
- **The rate limit** is a sliding-window log: a sorted set of request times per key, checked and updated in one
  Lua script. Without the script, two servers could both see one free place and both take it. It uses Redis's
  clock, and a refused request gets 429 with `Retry-After`.
- **If Redis goes down**, requests still work without the cache. The limiter lets them pass by default;
  set `RAGAPI_RATE_LIMIT_FAIL_OPEN=false` to refuse them with 503.

## Setup

```
python -m venv .venv
.venv/bin/pip install -e ".[data,embed,dev]"     # Windows: .venv\Scripts\pip
pytest
```

To rebuild the subset, download `data/repliqa_0-00000-of-00001.parquet` from the dataset page, save it as
`data/raw/repliqa_0.parquet` and run `python -m ragapi.data.prepare`.

## Author

Azeem Khan, connect.azeemkhan@gmail.com. MIT license.
