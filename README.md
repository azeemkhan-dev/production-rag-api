# Production RAG API

Ask questions about a set of documents and get short answers that quote the sentence they came from. If the
documents don't have the answer, the API says so.

It is a FastAPI service with hybrid search over Qdrant, a Redis cache, a rate limiter that several servers
can share, and a check in CI that fails the build when search gets worse.

![Asking a question, opening its source, asking again from the cache, and a question the documents don't answer](docs/demo.gif)

## Run it

```
docker compose up --build
```

Then open http://localhost:8000. Twenty sample documents are loaded on the first start. Without a model key
the answer is the best matching sentence. For written answers, start it with a Gemini key:

```
RAGAPI_PROVIDER=gemini RAGAPI_GEMINI_API_KEY=... docker compose up --build
```

## Results

Measured on 25 December 2026 on a laptop (Ryzen 5 2500U, 7 GB of usable memory, no GPU). The data is 200
documents and 1,000 questions from [RepLiQA](https://huggingface.co/datasets/ServiceNow/repliqa).

### Search

757 questions whose supporting passage I could locate. Recall@5 is the share of that passage covered by the
first five results.

| Chunking | Search | Recall@5 | nDCG@10 | Words sent to the model |
|---|---|---|---|---|
| Fixed windows, 200 words | BM25 | 0.984 | 0.941 | 972 |
| | Dense | 0.940 | 0.845 | 931 |
| | Hybrid | 0.980 | 0.924 | 960 |
| Paragraphs and sentences, up to 200 words | BM25 | 0.975 | 0.939 | 829 |
| | Dense | 0.936 | 0.854 | 812 |
| | Hybrid | 0.976 | 0.920 | 824 |
| Small-to-big, 60 and 200 words | BM25 | 0.968 | 0.921 | 836 |
| | Dense | 0.975 | 0.915 | 831 |
| | **Hybrid (default)** | **0.984** | **0.934** | **834** |

Hybrid search did not win everywhere. With 200-word chunks, plain BM25 ranks better than hybrid: nDCG@10 is
0.018 higher with fixed windows (95% interval 0.008 to 0.028). These questions often repeat names from the
documents, which suits keyword search. Hybrid beats both of its parts only with small-to-big chunks.

I chose small-to-big with hybrid search because it has the same recall as fixed windows with BM25 and sends
the model 14% fewer words. Its lead over the other two hybrid setups in recall is too small to be sure of.

### Answers

`gemini-3.5-flash-lite` wrote the answers. It also graded them, so the grades may be generous.

| | 100 questions | 25 new questions |
|---|---|---|
| Correct, of the answerable ones | 77 of 80 | 25 of 25 |
| Refused although the answer was there | 2 of 80 | 0 of 25 |
| Supported by the passages they cite | 86 of 88 | 25 of 25 |
| Citations that point to the right passage | 93% | 100% |
| Refused, of the unanswerable ones | 10 of 20 | not tested |

The first run got 68 of 80. In 10 of its 11 wrong refusals the model had answered but left out the `[1]`
marker, and my citation check threw the answer away. Now a sentence without a marker gets the passage that
contains at least 70% of its words. If one sentence has no such passage, the answer is still refused. I found
that bug on the 100 questions, so the second column uses questions I hadn't looked at. The model left out the
markers in 4 of those 25.

I later made that check stricter, because it only counted shared words: "never paid" could be given a source that
says "paid". It now also compares numbers and negation, and it covers answers where only some sentences have a
marker. My first version refused one right answer, because it read "wasn't just" in the source as a denial. With
that corrected, all 125 answers come out the same from the saved model replies, so the table still holds. These
questions contain no case that the stricter check should catch; the unit tests do.

The last row looks low because RepLiQA calls a question unanswerable when its own document has no answer, but
this service searches all 200. Of the 10 questions it did answer, 9 were graded as supported by the passages
they cite.

### Cache and rate limiter

Measured on 28 December 2026 with `scripts/bench.sh`: a MacBook Pro running Docker (x86_64, 8 processors), a real
Redis, and 8 requests at a time.

| | Requests | Median | 95th percentile | Per second |
|---|---|---|---|---|
| Not in the cache | 60 | 182 ms | 265 ms | 41 |
| In the cache | 300 | 20 ms | 29 ms | 366 |

This run used the built-in provider, which makes no model call. The first row is therefore search and citation
checking only, and with a real model the cache also saves the time of that call.

For the limiter, 701 requests went to two API servers sharing a limit of 500. Exactly 500 were accepted and 201 got
a 429. One limiter check takes 0.28 ms at the median and 0.40 ms at the 95th percentile.

## How it works

```mermaid
flowchart TD
    Q[Question] --> A[API key] --> L{Rate limit}
    L -- over the limit --> E[429 with Retry-After]
    L --> C{Answer cached?}
    C -- yes --> R[Answer with citations]
    C -- no --> B[BM25] & D[Dense search in Qdrant]
    B & D --> F[Reciprocal rank fusion] --> M[Model] --> K[Citation check] --> R
```

**Search.** Documents are cut into 60-word pieces for searching, and the model gets the 200-word section around
each match. BM25 and `bge-small-en-v1.5` vectors are combined with reciprocal rank fusion. Qdrant is the only
store; BM25 is rebuilt from it at startup.

**Citations.** Each one gives the quoted sentence and its character position in the document. Numbers that point
to no passage are removed. A sentence without a source is matched to a passage by its words, numbers and negation,
and if none fits, the whole answer is replaced with "The documents don't answer this."

**Cache.** Answers are kept for a day under the question, the prompt version, the model and a fingerprint of the
stored documents. Adding or removing a document changes the fingerprint, so an answer from the old set is never
served for the new one.

**Rate limit.** A sliding-window log: one sorted set of request times per key, checked and updated in a single Lua
script. Without the script, two servers could both see the last free place and both take it.

**When Redis is down**, requests still work without the cache and the limiter lets them pass. Set
`RAGAPI_RATE_LIMIT_FAIL_OPEN=false` to refuse them with 503. Testing this path turned up two problems. The Redis
client retries ten times by default, so one lookup took over 8 seconds. And in a burst of 701 requests it opened
so many connections that some timed out, which let 26 requests past a limit of 500. The client now retries once
and shares 16 connections.

## API

| Endpoint | What it does |
|---|---|
| `POST /v1/query` | Answer a question, as JSON or as an event stream with `"stream": true` |
| `POST /v1/retrieve` | Search only, no model call |
| `GET /v1/documents`, `GET /v1/documents/{id}` | List documents, read one |
| `POST /v1/documents` | Add a document; the same text twice gives the same id |
| `DELETE /v1/documents/{id}` | Remove a document and its chunks |
| `GET /healthz`, `GET /readyz` | The process is up; the databases can be reached |

```
export RAGAPI_API_KEYS="me=change-this-to-a-long-key"
docker compose up --build -d

curl http://localhost:8000/v1/query \
  -H "Authorization: Bearer change-this-to-a-long-key" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is a self-healing network in the context of telecommunications?"}'
```

Errors are `application/problem+json` with a request id. The interactive reference is at `/docs`, and all
settings are in `src/ragapi/settings.py`.

## Tests

```
python -m venv .venv
.venv/bin/pip install -e ".[data,embed,dev]"     # Windows: .venv\Scripts\pip
pytest
```

The Redis tests run on fakeredis, and also on a real server if `RAGAPI_TEST_REDIS_URL` is set. In CI:

- `python -m ragapi.eval.gate` runs real search on 20 frozen documents and 60 questions, and fails if Recall@5
  or nDCG@10 drops by more than 0.005.
- `scripts/bench.sh` builds the containers, runs the tests on a real Redis, and sends 701 parallel requests to two
  API servers to check that exactly the limit gets through.

To repeat the full evaluation, download `data/repliqa_0-00000-of-00001.parquet` from the dataset page and save it as
`data/raw/repliqa_0.parquet`. Then run `python -m ragapi.eval.benchmark` for search and
`python -m ragapi.eval.answers` for answers. The second needs a Gemini key and makes about 190 calls.

## Limits

- With several API servers, a document added through one is found by the others only after they restart. Their
  cached answers stay correct, because the cache key depends on the documents each server has loaded.
- BM25 and the document texts are held in memory. That is fine for thousands of documents, not for millions.
- On this data keyword search is already close to perfect, so it can't show how much hybrid search would help on
  questions worded differently from the documents.
- The citation check compares words, not meaning. "Sales rose sharply in March" could be given a source that says
  they fell, and a citation the model wrote itself is only checked for pointing to a real passage.
- The model that grades the answers is the one that wrote them, and I haven't compared its grades with a person's.

## Credits

RepLiQA by Monteiro et al. (2024), CC BY 4.0; 20 of its documents are included in `evalsets/mini.json`.
Reciprocal rank fusion is from Cormack et al. (2009).

Azeem Khan, connect.azeemkhan@gmail.com. MIT license.
