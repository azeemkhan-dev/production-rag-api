# Production RAG API

Ask questions about a set of documents and get answers that point to the passage they came from.
Work in progress: the data layer is in place, search and answering come next.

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
