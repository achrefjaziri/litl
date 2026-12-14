"""Step 14 review regressions, added red before validation hardening."""

from copy import deepcopy
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from litl.core.interfaces import LoopContext, SignalResult
from litl.optimizers.episelect import EpiSelectOptimizer, EpiSelectOptimizerConfig


def _optimizer(*, global_average: bool = True) -> EpiSelectOptimizer:
    return EpiSelectOptimizer(
        EpiSelectOptimizerConfig(
            domains=("a", "b"),
            initial_tokens=1,
            tokens_per_step=1,
            forecast_tokens=8,
            batch_size=2,
            do_global_avg=global_average,
        )
    )


def _signal() -> SignalResult:
    return SignalResult(
        0.5,
        diagnostics={
            "train_loss_curve": [2.0 + 8.0 * (index + 1) ** -0.4 for index in range(8)]
        },
    )


@pytest.mark.parametrize("kind", ["boolean_weights", "array_weights", "array_id"])
def test_equal_but_invalid_request_is_rejected_atomically(kind: str) -> None:
    optimizer = _optimizer()
    spec = optimizer.ask(LoopContext(0, 17))
    if kind == "array_id":
        bad_id: Any = np.array([spec.id])
        spec = replace(spec, id=bad_id)
    else:
        weights = (
            {"a": True, "b": False}
            if kind == "boolean_weights"
            else {"a": np.array([1.0]), "b": np.array([0.0])}
        )
        spec = replace(spec, conditioning={"weights": weights})
    before, metrics = optimizer.state_dict(), optimizer.last_metrics()
    with pytest.raises(ValueError):
        optimizer.tell(spec, ("a", "b"), _signal())
    assert optimizer.state_dict() == before
    assert optimizer.last_metrics() == metrics


@pytest.mark.parametrize(
    "kind", ["average_mismatch", "probabilities", "average_probabilities"]
)
def test_impossible_probability_state_is_rejected_atomically(kind: str) -> None:
    optimizer = _optimizer(global_average=kind != "average_mismatch")
    for step in range(2):
        optimizer.tell(
            optimizer.ask(LoopContext(step, 17 + step)),
            (f"{step}-a", f"{step}-b"),
            _signal(),
        )
    before, metrics = optimizer.state_dict(), optimizer.last_metrics()
    malformed = deepcopy(before)
    if kind == "average_mismatch":
        malformed["average_probabilities"] = [0.99, 0.01]
    else:
        malformed[kind] = [5e-324, 1.0]
    with pytest.raises(ValueError):
        optimizer.load_state_dict(malformed)
    assert optimizer.state_dict() == before
    assert optimizer.last_metrics() == metrics
