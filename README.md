# Production RAG API

Ask questions about a set of documents and get answers that point to the passage they came from.
Work in progress: the data layer, chunking and hybrid search are in place. Answering comes next.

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

## Setup

```
python -m venv .venv
.venv/bin/pip install -e ".[data,dev]"     # Windows: .venv\Scripts\pip
pytest
```

To rebuild the subset, download `data/repliqa_0-00000-of-00001.parquet` from the dataset page, save it as
`data/raw/repliqa_0.parquet` and run `python -m ragapi.data.prepare`.

## Author

Azeem Khan, connect.azeemkhan@gmail.com. MIT license.
