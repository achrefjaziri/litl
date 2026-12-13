"""Step 13 Pass A: discrete UCB conditioning and plain control-state contracts."""

from __future__ import annotations

import importlib
import math
import random
from copy import deepcopy
from dataclasses import replace
from typing import Any, ClassVar, Protocol, cast, get_type_hints

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError

from litl.core.interfaces import (
    Capability,
    EvalRequest,
    GenerationSpec,
    LoopContext,
    Optimizer,
    SignalResult,
)
from litl.core.store import dumps_plain, loads_plain
from litl.testing import OptimizerContractTests

ARMS = [
    {"weights": {"a": 1.0, "b": 0.0, "c": 0.0}},
    {"weights": {"a": 0.0, "b": 1.0, "c": 0.0}},
    {"weights": {"a": 0.0, "b": 0.0, "c": 1.0}},
]


class _OtherConfig(BaseModel):
    pass


class Bandit(Optimizer, Protocol):
    def last_metrics(self) -> dict[str, float]: ...


def _module() -> Any:
    # Missing Pass B modules fail at execution, keeping Red collection intact.
    return importlib.import_module("litl.optimizers.bandit")


def _optimizer(**overrides: Any) -> Bandit:
    module = _module()
    params = {"arms": deepcopy(ARMS), "batch_size": 2} | overrides
    config = module.UCBBanditOptimizerConfig.model_validate(params)
    return cast(Bandit, module.UCBBanditOptimizer.from_config(config))


def _tell(optimizer: Bandit, step: int, reward: float) -> GenerationSpec:
    spec = optimizer.ask(LoopContext(step, 31 + step))
    ids = tuple(f"example-{step}-{i}" for i in range(spec.n))
    assert optimizer.tell(spec, ids, SignalResult(reward)) is None
    return spec


def _with_statistics(optimizer: Bandit, counts: list[int], means: list[float]) -> None:
    optimizer.load_state_dict(
        optimizer.state_dict() | {"counts": counts, "means": means}
    )


class TestBanditContract(OptimizerContractTests):
    def make_optimizer(self) -> Optimizer:
        return _optimizer()

    def make_loop_context(self) -> LoopContext:
        return LoopContext(0, 17)

    def make_signal_result(self) -> SignalResult:
        return SignalResult(0.75)


def test_schema_factory_and_independent_capability_metadata() -> None:
    module = _module()
    cls, schema = module.UCBBanditOptimizer, module.UCBBanditOptimizerConfig
    assert set(module.__all__) == {"UCBBanditOptimizer", "UCBBanditOptimizerConfig"}
    hints = get_type_hints(cls)
    assert hints["required_capabilities"] == ClassVar[frozenset[Capability]]
    assert hints["config_schema"] == ClassVar[type[BaseModel]]
    assert cls.required_capabilities == frozenset({Capability.CONDITIONABLE})
    assert cls.config_schema is schema
    assert schema.model_config["extra"] == "forbid"
    assert schema.model_config["frozen"] is True
    assert schema.model_config["allow_inf_nan"] is False
    assert set(schema.model_fields) == {
        "arms",
        "batch_size",
        "exploration",
        "include_generated",
    }
    config = schema.model_validate({"arms": deepcopy(ARMS)})
    assert config.batch_size == 32
    assert config.exploration == 2.0
    assert config.include_generated is True
    with pytest.raises(ValidationError):
        config.batch_size = 1
    with pytest.raises(TypeError, match="UCBBanditOptimizerConfig"):
        cls.from_config(_OtherConfig())


@pytest.mark.parametrize(
    "overrides",
    [
        {"arms": []},
        {"arms": None},
        {"arms": "not-arms"},
        {"arms": [1]},
        {"arms": ["arm"]},
        {"arms": [{"value": 1}, {"value": 1}]},
        {"arms": [{"a": 1, "b": 2}, {"b": 2, "a": 1}]},
        {"arms": [{"value": float("nan")}]},
        {"arms": [{"nested": [float("inf")]}]},
        {"arms": [{"value": {1, 2}}]},
        {"arms": [{1: "not-a-JSON-key"}]},
        {"batch_size": 0},
        {"batch_size": -1},
        {"batch_size": True},
        {"batch_size": 1.5},
        {"batch_size": "2"},
        {"exploration": -0.1},
        {"exploration": True},
        {"exploration": "2"},
        {"exploration": float("nan")},
        {"exploration": float("inf")},
        {"include_generated": 1},
        {"include_generated": "true"},
        {"unknown": 1},
    ],
)
def test_schema_rejects_invalid_parameters(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _module().UCBBanditOptimizerConfig.model_validate({"arms": ARMS} | overrides)


def test_schema_requires_arms_and_accepts_general_json_conditioning() -> None:
    schema = _module().UCBBanditOptimizerConfig
    with pytest.raises(ValidationError):
        schema.model_validate({})
    arms = [{"prompt": "text", "values": [None, True, 2, 0.5]}, {}]
    optimizer = _optimizer(arms=arms, exploration=0.0)
    assert optimizer.ask(LoopContext(0, 0)).conditioning == arms[0]


@pytest.mark.parametrize("include_generated", [True, False])
def test_untried_order_read_only_ask_and_current_evaluation_contract(
    include_generated: bool,
) -> None:
    optimizer = _optimizer(include_generated=include_generated)
    for round_ in range(len(ARMS)):
        before = deepcopy(optimizer.state_dict())
        context = LoopContext(100 + round_, 17)
        spec = optimizer.ask(context)
        assert optimizer.ask(context) == spec
        assert optimizer.state_dict() == before
        assert spec.n == 2
        assert spec.conditioning == ARMS[round_]
        assert spec.metadata["arm_index"] == round_
        assert spec.metadata["round"] == round_
        assert spec.evals == (
            {"generated": EvalRequest(include_generated=True)}
            if include_generated
            else {}
        )
        assert (
            optimizer.tell(spec, (f"{round_}-a", f"{round_}-b"), SignalResult(2.0))
            is None
        )
    assert optimizer.state_dict()["counts"] == [1, 1, 1]
    assert optimizer.state_dict()["means"] == [2.0, 2.0, 2.0]


@pytest.mark.parametrize(
    "counts,means,exploration",
    [
        ([1, 4, 9], [0.0, 0.7, 0.8], 2.0),
        ([1, 4, 9], [0.0, 0.7, 0.8], 0.0),
        ([30, 2, 7], [0.8, 0.2, 0.4], 0.5),
        ([3, 5, 1], [-4.0, -3.0, -5.0], 4.0),
    ],
)
def test_exact_ucb_score_selects_expected_arm(
    counts: list[int],
    means: list[float],
    exploration: float,
) -> None:
    optimizer = _optimizer(exploration=exploration)
    _with_statistics(optimizer, counts, means)
    scores = [
        mean + math.sqrt(exploration * math.log(sum(counts)) / count)
        for count, mean in zip(counts, means, strict=True)
    ]
    assert len(set(scores)) == len(scores)
    expected = max(range(len(scores)), key=scores.__getitem__)
    spec = optimizer.ask(LoopContext(50, 19))
    assert spec.metadata["arm_index"] == expected
    assert spec.metadata["round"] == sum(counts)
    assert spec.conditioning == ARMS[expected]


def test_exact_ties_are_seeded_and_preserve_global_rngs() -> None:
    optimizer = _optimizer()
    _with_statistics(optimizer, [2, 2, 2], [1.0, 1.0, 1.0])
    python_before = random.getstate()
    numpy_before = dumps_plain(np.random.get_state())
    selected: set[int] = set()
    before = optimizer.state_dict()
    for seed in range(32):
        context = LoopContext(9, seed)
        first = optimizer.ask(context)
        assert optimizer.ask(context) == first
        selected.add(first.metadata["arm_index"])
    assert selected == {0, 1, 2}
    assert optimizer.state_dict() == before
    _tell(optimizer, 10, 0.75)
    assert random.getstate() == python_before
    assert dumps_plain(np.random.get_state()) == numpy_before


def test_running_means_and_metrics_are_exact_and_detached() -> None:
    optimizer = _optimizer(arms=[ARMS[0]])
    assert optimizer.last_metrics() == {}
    for step, reward in enumerate((2.0, -2.0, 9.0)):
        _tell(optimizer, step, reward)
    assert optimizer.state_dict()["counts"] == [3]
    assert optimizer.state_dict()["means"] == [3.0]
    metrics = optimizer.last_metrics()
    assert metrics == {
        "arm_index": 0.0,
        "count": 3.0,
        "mean_reward": 3.0,
        "reward": 9.0,
    }
    assert all(type(value) is float for value in metrics.values())
    metrics["count"] = -1.0
    assert optimizer.last_metrics()["count"] == 3.0


def test_bandit_concentrates_on_best_arm_with_seeded_noisy_rewards() -> None:
    optimizer = _optimizer()
    reward_rng = random.Random(127)
    arm_means = [-0.5, 0.25, 1.5]
    choices: list[int] = []
    for step in range(500):
        spec = optimizer.ask(LoopContext(step, 313 + step))
        arm = spec.metadata["arm_index"]
        choices.append(arm)
        reward = arm_means[arm] + reward_rng.gauss(0.0, 0.1)
        assert (
            optimizer.tell(spec, (f"{step}-a", f"{step}-b"), SignalResult(reward))
            is None
        )
    assert choices[:3] == [0, 1, 2]
    assert choices[-200:].count(2) >= 190
    assert optimizer.state_dict()["counts"][2] >= 450


@pytest.mark.parametrize(
    "context",
    [
        LoopContext(-1, 0),
        LoopContext(True, 0),
        LoopContext(0, True),
        LoopContext(0, cast(int, "seed")),
        LoopContext(cast(int, 1.5), 0),
    ],
)
def test_invalid_context_fails_without_mutating_state(context: LoopContext) -> None:
    optimizer = _optimizer()
    before = optimizer.state_dict()
    with pytest.raises(ValueError):
        optimizer.ask(context)
    assert optimizer.state_dict() == before


@pytest.mark.parametrize(
    "change",
    [
        {"n": 1},
        {"n": True},
        {"conditioning": ARMS[1]},
        {"metadata": {}},
        {"metadata": {"arm_index": 3, "round": 0}},
        {"metadata": {"arm_index": -1, "round": 0}},
        {"metadata": {"arm_index": True, "round": 0}},
        {"metadata": {"arm_index": 0, "round": True}},
        {"metadata": {"arm_index": 0, "round": 1}},
        {"metadata": {"arm_index": 1, "round": 0}},
        {"evals": {}},
    ],
)
def test_malformed_or_mismatched_spec_is_rejected_atomically(
    change: dict[str, Any],
) -> None:
    optimizer = _optimizer()
    spec = optimizer.ask(LoopContext(0, 1))
    before = optimizer.state_dict()
    with pytest.raises(ValueError):
        optimizer.tell(replace(spec, **change), ("a", "b"), SignalResult(1.0))
    assert optimizer.state_dict() == before
    assert optimizer.last_metrics() == {}


def test_repeated_tell_and_outdated_round_are_rejected_atomically() -> None:
    optimizer = _optimizer()
    first = optimizer.ask(LoopContext(0, 7))
    duplicate = optimizer.ask(LoopContext(0, 7))
    assert optimizer.tell(first, ("a", "b"), SignalResult(0.5)) is None
    before, metrics = optimizer.state_dict(), optimizer.last_metrics()
    for spec in (first, duplicate):
        with pytest.raises(ValueError):
            optimizer.tell(spec, ("c", "d"), SignalResult(99.0))
        assert optimizer.state_dict() == before
        assert optimizer.last_metrics() == metrics


@pytest.mark.parametrize(
    "ids",
    [
        (),
        ("a",),
        ("a", "b", "c"),
        ("a", "a"),
        ("", "b"),
        (" ", "b"),
        (1, "b"),
        ["a", "b"],
    ],
)
def test_invalid_generated_ids_fail_atomically(ids: Any) -> None:
    optimizer = _optimizer()
    spec = optimizer.ask(LoopContext(0, 1))
    before = optimizer.state_dict()
    with pytest.raises(ValueError):
        optimizer.tell(spec, ids, SignalResult(1.0))
    assert optimizer.state_dict() == before
    assert optimizer.last_metrics() == {}


@pytest.mark.parametrize(
    "reward", [float("nan"), float("inf"), -float("inf"), True, "1", None]
)
def test_invalid_reward_fails_atomically(reward: Any) -> None:
    optimizer = _optimizer()
    spec = optimizer.ask(LoopContext(0, 1))
    before = optimizer.state_dict()
    with pytest.raises(ValueError):
        optimizer.tell(spec, ("a", "b"), SignalResult(reward))
    assert optimizer.state_dict() == before
    assert optimizer.last_metrics() == {}


def test_control_state_plain_codec_and_deterministic_continuation() -> None:
    optimizer = _optimizer()
    for step, reward in enumerate((0.3, -0.5, 1.1, 2.0, 0.0)):
        _tell(optimizer, step, reward)
    state = optimizer.state_dict()
    assert set(state) == {"version", "config_fingerprint", "counts", "means"}
    assert type(state["version"]) is int and state["version"] == 1
    assert isinstance(state["config_fingerprint"], str) and state["config_fingerprint"]
    decoded = loads_plain(dumps_plain(state))
    assert decoded == state
    restored = _optimizer()
    restored.load_state_dict(decoded)
    state["counts"][0] = 9999
    decoded["means"][0] = -9999.0
    assert restored.state_dict() == optimizer.state_dict()
    for step in range(5, 20):
        context = LoopContext(step, 57 + step)
        assert restored.ask(context) == optimizer.ask(context)
        assert _tell(restored, step, step / 7) == _tell(optimizer, step, step / 7)
        assert dumps_plain(restored.state_dict()) == dumps_plain(optimizer.state_dict())


@pytest.mark.parametrize(
    "overrides",
    [
        {"arms": list(reversed(ARMS))},
        {"batch_size": 3},
        {"exploration": 0.5},
        {"include_generated": False},
    ],
)
def test_state_fingerprint_rejects_different_configuration(
    overrides: dict[str, Any],
) -> None:
    optimizer = _optimizer(**overrides)
    before = optimizer.state_dict()
    with pytest.raises(ValueError):
        optimizer.load_state_dict(_optimizer().state_dict())
    assert optimizer.state_dict() == before


@pytest.mark.parametrize(
    "change",
    [
        {"version": 2},
        {"version": True},
        {"version": "1"},
        {"config_fingerprint": "wrong"},
        {"config_fingerprint": None},
        {"counts": [1, 1]},
        {"counts": [1, 1, 1, 1]},
        {"counts": [1, -1, 1]},
        {"counts": [1, True, 1]},
        {"counts": [1, 1.0, 1]},
        {"counts": [1, "1", 1]},
        {"counts": (1, 1, 1)},
        {"counts": None},
        {"means": [1.0, 1.0]},
        {"means": [1.0, 1.0, 1.0, 1.0]},
        {"means": [1.0, float("nan"), 1.0]},
        {"means": [1.0, float("inf"), 1.0]},
        {"means": [1.0, -float("inf"), 1.0]},
        {"means": [1.0, True, 1.0]},
        {"means": [1.0, "1", 1.0]},
        {"means": (1.0, 1.0, 1.0)},
        {"means": None},
        {"counts": [0, 1, 1], "means": [1.0, 1.0, 1.0]},
        {"unknown": 1},
    ],
)
def test_malformed_state_is_rejected_atomically(change: dict[str, Any]) -> None:
    optimizer = _optimizer()
    for step in range(3):
        _tell(optimizer, step, 1.0)
    before, metrics = optimizer.state_dict(), optimizer.last_metrics()
    with pytest.raises(ValueError):
        optimizer.load_state_dict(before | change)
    assert optimizer.state_dict() == before
    assert optimizer.last_metrics() == metrics


@pytest.mark.parametrize("key", ["version", "config_fingerprint", "counts", "means"])
def test_missing_state_keys_fail_atomically(key: str) -> None:
    optimizer = _optimizer()
    before = optimizer.state_dict()
    invalid = deepcopy(before)
    del invalid[key]
    with pytest.raises(ValueError):
        optimizer.load_state_dict(invalid)
    assert optimizer.state_dict() == before


@pytest.mark.parametrize("state", [None, [], "state", 7])
def test_nonmapping_state_fails_atomically(state: Any) -> None:
    optimizer = _optimizer()
    before = optimizer.state_dict()
    with pytest.raises(ValueError):
        optimizer.load_state_dict(state)
    assert optimizer.state_dict() == before


def test_constructor_and_requests_detach_nested_configuration() -> None:
    module = _module()
    arms = deepcopy(ARMS)
    config = module.UCBBanditOptimizerConfig.model_validate(
        {"arms": arms, "batch_size": 2}
    )
    optimizer = cast(Bandit, module.UCBBanditOptimizer.from_config(config))
    before = optimizer.state_dict()
    arms[0]["weights"]["a"] = 999.0
    config.arms[0]["weights"]["a"] = -99.0
    request = optimizer.ask(LoopContext(0, 3))
    assert request.conditioning == ARMS[0]
    assert request.conditioning is not None
    request.conditioning["weights"]["a"] = 99.0
    request.metadata["round"] = 100
    request.evals.clear()
    repeated = optimizer.ask(LoopContext(0, 3))
    assert repeated.conditioning == ARMS[0]
    assert repeated.metadata["round"] == 0
    assert repeated.evals == {"generated": EvalRequest(include_generated=True)}
    assert optimizer.state_dict() == before
