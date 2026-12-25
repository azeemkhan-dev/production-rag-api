from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from ragapi.data.models import Question
from ragapi.eval.answers import evaluate, parse_verdict, summarize, token_f1
from ragapi.eval.gate import failures, measure
from ragapi.eval.replay import ReplayProvider
from ragapi.generation.providers import ProviderError
from ragapi.retrieval.embeddings import HashEmbedder
from ragapi.service.rag import RagService
from tests.conftest import BAKERY, RIVER


class Flaky:
    name = "flaky"

    def __init__(self, failures: int = 0, reply: str = "ok") -> None:
        self.failures = failures
        self.reply = reply

    async def stream(self, system: str, user: str) -> AsyncIterator[str]:
        if self.failures:
            self.failures -= 1
            raise ProviderError("busy")
        yield self.reply


@pytest.mark.asyncio
async def test_replies_are_saved_and_replayed(tmp_path: Path) -> None:
    first = ReplayProvider(Flaky(failures=1), tmp_path, backoff_s=0)
    assert await first.complete("s", "u") == "ok"
    assert first.calls == 2  # the failed call counts, because it uses quota too
    second = ReplayProvider(Flaky(reply="different"), tmp_path)
    assert (await second.complete("s", "u"), second.calls) == ("ok", 0)


@pytest.mark.asyncio
async def test_call_budget_is_a_hard_stop(tmp_path: Path) -> None:
    provider = ReplayProvider(Flaky(failures=9), tmp_path, max_calls=2, backoff_s=0)
    with pytest.raises(RuntimeError, match="stopped after 2"):
        await provider.complete("s", "u")


def test_verdict_parsing() -> None:
    good = '```json\n{"correct": true, "supported": false}\n```'
    assert parse_verdict(good) == {"correct": True, "supported": False}
    for bad in ("yes", '{"correct": "true", "supported": true}', '{"correct": true}', "{x}"):
        assert parse_verdict(bad) is None


def test_token_f1_ignores_citations_and_articles() -> None:
    assert token_f1("The dam broke [1].", "Dam broke") == 1.0
    assert token_f1("Dam", "River") == 0.0


@pytest.mark.asyncio
async def test_whole_evaluation_with_stand_in_models(service: RagService, tmp_path: Path) -> None:
    river, _ = await service.add_text(RIVER)
    await service.add_text(BAKERY)
    start = RIVER.index("The river")
    questions = [
        Question("q1", river.id, "When did the river flood the old market?", "3 May", "", True),
        Question("q2", river.id, "Who chairs the moon club?", "", "", False),
    ]
    judge = ReplayProvider(Flaky(reply='{"correct": true, "supported": true}'), tmp_path)
    rows = await evaluate(service, judge, questions, {"q1": [start, start + 44]})
    summary = summarize(rows)
    assert (summary["correct"], summary["supported"], summary["supported_of"]) == (1, 1, 1)
    assert (summary["correct_refusals"], summary["false_refusals"]) == (1, 0)
    assert summary["citation_precision"] == 1.0


def test_gate_fails_only_on_a_real_drop() -> None:
    baseline = {"recall_at_5": 0.95, "ndcg_at_10": 0.9}
    assert failures({"recall_at_5": 0.947, "ndcg_at_10": 0.99}, baseline) == []
    assert len(failures({"recall_at_5": 0.9, "ndcg_at_10": 0.9}, baseline)) == 1


def test_frozen_benchmark_is_complete_and_beats_chance() -> None:
    mini = json.loads(Path("evalsets/mini.json").read_text(encoding="utf-8"))
    assert (len(mini["documents"]), len(mini["questions"])) == (20, 60)
    assert measure(mini, HashEmbedder())["recall_at_5"] > 0.8
