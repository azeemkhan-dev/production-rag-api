from __future__ import annotations

import pytest

from ragapi.eval.benchmark import paired_interval


def test_interval_is_exact_when_every_pair_differs_by_the_same_amount() -> None:
    result = paired_interval([0.6] * 4, [0.5] * 4, ["a", "a", "b", "c"], samples=200)
    assert result == pytest.approx((0.1, 0.1, 0.1))


def test_interval_resamples_whole_documents() -> None:
    a, b = [1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]
    mean, low, high = paired_interval(a, b, ["x", "x", "y", "y"], samples=2000)
    assert (mean, low, high) == (0.5, 0.0, 1.0)
