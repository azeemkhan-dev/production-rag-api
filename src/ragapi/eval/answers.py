"""Answer evaluation on 100 questions, 20 of which the documents can't answer.

    python -m ragapi.eval.answers
    python -m ragapi.eval.answers --holdout 25    other answerable questions, to check a fix

Scores that need no judge: refusals, citation precision and token F1. A model judges
correctness against the reference answer and whether the cited passages support the answer.
"""

from __future__ import annotations

import asyncio
import json
import re
import string
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from ragapi.chunking import SmallToBigChunker
from ragapi.data.models import Corpus, Question
from ragapi.data.repliqa import load_repliqa
from ragapi.data.subset import pick_documents, restrict
from ragapi.eval.replay import ReplayProvider
from ragapi.generation.providers import GeminiProvider
from ragapi.retrieval.embeddings import CachedEmbedder, FastEmbedder
from ragapi.service.rag import Answer, RagService
from ragapi.settings import Settings

ANSWERABLE, UNANSWERABLE = 80, 20

JUDGE = """You grade answers to questions. Reply with JSON only:
{"correct": true or false, "supported": true or false}

correct: the answer gives the same key facts as the reference answer. Extra detail and
different wording are fine. A missing or contradicted key fact is not.
supported: every claim in the answer is stated in the passages. Judge this from the
passages alone, not from the reference or from what you know."""


def judge_prompt(question: str, reference: str, answer: str, passages: Sequence[str]) -> str:
    body = "\n\n".join(f"Passage {n}:\n{text}" for n, text in enumerate(passages, start=1))
    return f"{body}\n\nQuestion: {question}\nReference answer: {reference}\nAnswer: {answer}"


def parse_verdict(reply: str) -> dict[str, bool] | None:
    match = re.search(r"\{.*?\}", reply, re.DOTALL)
    if match is None:
        return None
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return None
    if not all(isinstance(data.get(k), bool) for k in ("correct", "supported")):
        return None
    return {"correct": data["correct"], "supported": data["supported"]}


def _f1_tokens(text: str) -> list[str]:
    text = re.sub(r"\[\d+\]", " ", text.lower())
    text = text.translate(str.maketrans("", "", string.punctuation))
    return [t for t in text.split() if t not in {"a", "an", "the"}]


def token_f1(answer: str, reference: str) -> float:
    """Word overlap as SQuAD measures it, with citation markers removed."""
    a, b = _f1_tokens(answer), _f1_tokens(reference)
    shared = sum((Counter(a) & Counter(b)).values())
    return 2 * shared / (len(a) + len(b)) if shared else 0.0


def citation_precision(answer: Answer, document_id: str, gold: tuple[int, int]) -> float:
    """Share of cited passages that contain some of the gold passage."""
    good = 0
    for citation in answer.citations:
        chunk = answer.hits[citation.passage].chunk
        overlaps = min(chunk.context_end, gold[1]) > max(chunk.context_start, gold[0])
        good += chunk.document_id == document_id and overlaps
    return good / len(answer.citations)


def pick_questions(corpus: Corpus, manifest: dict[str, Any], holdout: int = 0) -> list[Question]:
    """The 100 questions, or `holdout` answerable ones that aren't among them."""
    ids = pick_documents(manifest["gold"], ANSWERABLE + holdout, "answers")[ANSWERABLE:] or [
        *pick_documents(manifest["gold"], ANSWERABLE, "answers"),
        *pick_documents(manifest["unanswerable"], UNANSWERABLE, "answers"),
    ]
    by_id = {q.id: q for q in corpus.questions}
    return [by_id[i] for i in ids]


async def evaluate(
    service: RagService,
    judge: ReplayProvider,
    questions: Sequence[Question],
    gold: dict[str, list[int]],
) -> list[dict[str, Any]]:
    rows = []
    for number, question in enumerate(questions, start=1):
        pieces = [piece async for piece in service.answer(question.text)]
        answer = pieces[-1]
        assert isinstance(answer, Answer)
        row: dict[str, Any] = {
            "id": question.id,
            "answerable": question.answerable,
            "answered": answer.answered,
            "answer": answer.text,
        }
        if answer.answered:
            cited = [answer.hits[c.passage].chunk.context for c in answer.citations]
            prompt = judge_prompt(question.text, question.answer, answer.text, cited)
            verdict = parse_verdict(await judge.complete(JUDGE, prompt))
            row["judged"] = verdict is not None
            row.update(verdict or {})
            if question.answerable:
                start, end = gold[question.id]
                row["citation_precision"] = citation_precision(
                    answer, question.document_id, (start, end)
                )
                row["token_f1"] = token_f1(answer.text, question.answer)
        rows.append(row)
        if number % 10 == 0:
            print(f"{number}/{len(questions)} questions", flush=True)
    return rows


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    can = [r for r in rows if r["answerable"]]
    cannot = [r for r in rows if not r["answerable"]]
    answered = [r for r in can if r["answered"]]
    judged = [r for r in answered if r["judged"]]
    supported = [r for r in rows if r.get("judged")]
    return {
        "answerable": len(can),
        "unanswerable": len(cannot),
        "false_refusals": len(can) - len(answered),
        "correct_refusals": sum(not r["answered"] for r in cannot),
        "correct": sum(r["correct"] for r in judged),
        "supported": sum(r["supported"] for r in supported),
        "supported_of": len(supported),
        "unreadable_verdicts": sum(r.get("judged") is False for r in rows),
        "citation_precision": _mean([r["citation_precision"] for r in answered]),
        "token_f1": _mean([r["token_f1"] for r in answered]),
    }


async def main(holdout: int = 0) -> None:
    settings = Settings()
    manifest = json.loads(Path("evalsets/subset-200.json").read_text(encoding="utf-8"))
    corpus = restrict(
        load_repliqa(settings.data_dir / "raw" / "repliqa_0.parquet"), manifest["documents"]
    )
    key = settings.gemini_api_key.get_secret_value()
    if not key:
        raise SystemExit("set RAGAPI_GEMINI_API_KEY")
    model = ReplayProvider(
        GeminiProvider(settings.gemini_model, key),
        settings.data_dir / "replies",
        pause_s=4.5,
        max_calls=60,
    )
    service = RagService(
        QdrantClient(location=":memory:"),
        CachedEmbedder(
            FastEmbedder(cache_dir=settings.data_dir / "models"),
            settings.data_dir / "cache",
            shard_size=128,
        ),
        SmallToBigChunker(),
        model,
        top_k=settings.top_k,
        answer_timeout_s=600,  # covers the pauses between calls
    )
    await service.add_documents(corpus.documents)
    rows = await evaluate(
        service, model, pick_questions(corpus, manifest, holdout), manifest["gold"]
    )
    result = {"model": model.name, "judge": model.name, "summary": summarize(rows), "rows": rows}
    path = Path("results/answers-holdout.json" if holdout else "results/answers.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{model.calls} model calls")
    print(json.dumps(result["summary"], indent=1))


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[2]) if sys.argv[1:2] == ["--holdout"] else 0))
