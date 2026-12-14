"""Step 14 Pass A: diagonal curve forecasts and atomic optimizer contracts."""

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
    GenerationSpec,
    LoopContext,
    Optimizer,
    SignalResult,
)
from litl.core.store import dumps_plain, loads_plain
from litl.testing import OptimizerContractTests

PARAMS: dict[str, Any] = {
    "domains": ["steep", "entropy", "medium", "slow", "small"],
    "initial_tokens": 1,
    "tokens_per_step": 1,
    "forecast_tokens": 20,
    "batch_size": 2,
}


class EpiSelect(Optimizer, Protocol):
    def fit_curve(
        self, losses: tuple[float, ...] | list[float]
    ) -> dict[str, float]: ...
    def domain_weights(self) -> dict[str, float]: ...
    def last_metrics(self) -> dict[str, float]: ...


def _module() -> Any:
    # Pass A must collect and type-check before the implementation exists.
    return importlib.import_module("litl.optimizers.episelect")


def _optimizer(**overrides: Any) -> EpiSelect:
    module = _module()
    params = deepcopy(PARAMS) | overrides
    config = module.EpiSelectOptimizerConfig.model_validate(params)
    return cast(EpiSelect, module.EpiSelectOptimizer.from_config(config))


def _curve(
    entropy: float = 2.0,
    amplitude: float = 8.0,
    exponent: float = 0.4,
    *,
    size: int = 64,
    initial: int = 1,
    spacing: int = 1,
) -> list[float]:
    return [
        entropy + amplitude * (initial + i * spacing) ** -exponent for i in range(size)
    ]


def _signal(curve: list[float] | None = None) -> SignalResult:
    return SignalResult(
        0.5, diagnostics={"train_loss_curve": _curve() if curve is None else curve}
    )


def _tell(
    optimizer: EpiSelect, step: int, curve: list[float] | None = None
) -> GenerationSpec:
    spec = optimizer.ask(LoopContext(step, 31 + step))
    ids = tuple(f"example-{step}-{i}" for i in range(spec.n))
    assert optimizer.tell(spec, ids, _signal(curve)) is None
    return spec


class TestEpiSelectContract(OptimizerContractTests):
    def make_optimizer(self) -> Optimizer:
        return _optimizer()

    def make_loop_context(self) -> LoopContext:
        return LoopContext(0, 17)

    def make_signal_result(self) -> SignalResult:
        return _signal()


def test_strict_schema_metadata_factory_and_verified_defaults() -> None:
    module = _module()
    cls, schema = module.EpiSelectOptimizer, module.EpiSelectOptimizerConfig
    assert set(module.__all__) == {"EpiSelectOptimizer", "EpiSelectOptimizerConfig"}
    hints = get_type_hints(cls)
    assert hints["required_capabilities"] == ClassVar[frozenset[Capability]]
    assert hints["config_schema"] == ClassVar[type[BaseModel]]
    assert cls.required_capabilities == frozenset({Capability.CONDITIONABLE})
    assert cls.config_schema is schema
    assert schema.model_config["extra"] == "forbid"
    assert schema.model_config["frozen"] is True
    assert schema.model_config["allow_inf_nan"] is False
    config = schema.model_validate(
        {key: value for key, value in PARAMS.items() if key != "batch_size"}
    )
    assert config.batch_size == 32
    assert config.alpha_min == 0.001 and config.alpha_max == 0.8
    assert config.min_points == 3
    assert config.tau == 1.0 and config.ema == 0.9
    assert config.do_global_avg is True
    with pytest.raises(ValidationError):
        config.tau = 2.0

    class OtherConfig(BaseModel):
        pass

    with pytest.raises(TypeError, match="EpiSelectOptimizerConfig"):
        cls.from_config(OtherConfig())


@pytest.mark.parametrize(
    "missing", ["domains", "initial_tokens", "tokens_per_step", "forecast_tokens"]
)
def test_no_invented_scientific_defaults(missing: str) -> None:
    params = deepcopy(PARAMS)
    del params[missing]
    with pytest.raises(ValidationError):
        _module().EpiSelectOptimizerConfig.model_validate(params)


@pytest.mark.parametrize(
    "overrides",
    [
        {"domains": []},
        {"domains": ["x", "x"]},
        {"domains": [" "]},
        {"domains": [1]},
        {"domains": "x"},
        {"domains": {"x"}},
        {"batch_size": 0},
        {"batch_size": True},
        {"batch_size": "2"},
        {"initial_tokens": 0},
        {"initial_tokens": True},
        {"initial_tokens": 2**53},
        {"tokens_per_step": 0},
        {"tokens_per_step": 1.5},
        {"tokens_per_step": False},
        {"forecast_tokens": 0},
        {"forecast_tokens": -1},
        {"forecast_tokens": "10"},
        {"tau": 0.0},
        {"tau": True},
        {"tau": "1"},
        {"tau": float("inf")},
        {"ema": -0.01},
        {"ema": 1.01},
        {"ema": float("nan")},
        {"alpha_min": 0.0},
        {"alpha_min": 0.9},
        {"alpha_max": 0.001},
        {"alpha_max": float("inf")},
        {"min_points": 2},
        {"min_points": True},
        {"do_global_avg": 1},
        {"unknown": 1},
    ],
)
def test_schema_rejections(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _module().EpiSelectOptimizerConfig.model_validate(PARAMS | overrides)


@pytest.mark.parametrize("exponent", [0.001, 0.08, 0.25, 0.53, 0.8])
@pytest.mark.parametrize("entropy", [0.0, 2.5, 15.0])
def test_exact_power_law_parameters_and_epiplexity_forecast(
    exponent: float, entropy: float
) -> None:
    optimizer = _optimizer(initial_tokens=4, tokens_per_step=7, forecast_tokens=100)
    fit = optimizer.fit_curve(
        _curve(entropy, 9.0, exponent, initial=4, spacing=7, size=80)
    )
    assert fit["entropy"] == pytest.approx(entropy, abs=2e-5)
    assert fit["amplitude"] == pytest.approx(9.0, rel=2e-5)
    assert fit["exponent"] == pytest.approx(exponent, abs=2e-6)
    assert fit["rmse"] < 1e-7
    observed = 4 + 79 * 7
    target = observed + 100
    assert fit["observed_tokens"] == observed
    assert fit["forecast_tokens"] == target
    expected = exponent * 9.0 * target**-exponent
    assert fit["marginal_gain"] == pytest.approx(expected, rel=2e-5)
    # Explicitly catch accidentally implementing ADO's loss slope instead.
    assert fit["marginal_gain"] > 100 * expected / target
    assert all(type(value) is float and math.isfinite(value) for value in fit.values())


def test_five_domains_recover_entropy_and_concentrate_on_reducible_loss() -> None:
    optimizer = _optimizer(ema=0.0, tau=0.2)
    parameters = [
        (2.0, 40.0, 0.5),
        (18.0, 0.01, 0.3),
        (3.0, 6.0, 0.3),
        (6.0, 1.0, 0.1),
        (2.0, 0.5, 0.6),
    ]
    gains = []
    for index, (entropy, amplitude, exponent) in enumerate(parameters):
        curve = _curve(entropy, amplitude, exponent)
        fitted = optimizer.fit_curve(curve)
        assert fitted["entropy"] == pytest.approx(entropy, abs=1e-5)
        assert fitted["amplitude"] == pytest.approx(amplitude, rel=1e-4)
        assert fitted["exponent"] == pytest.approx(exponent, abs=1e-5)
        spec = _tell(optimizer, index, curve)
        assert spec.conditioning == {
            "weights": {
                name: float(i == index) for i, name in enumerate(PARAMS["domains"])
            }
        }
        gains.append(exponent * amplitude * 84**-exponent)
    weights = optimizer.domain_weights()
    denominator = sum(math.exp((gain - max(gains)) / 0.2) for gain in gains)
    for name, gain in zip(PARAMS["domains"], gains, strict=True):
        expected = math.exp((gain - max(gains)) / 0.2) / denominator
        assert weights[name] == pytest.approx(expected, abs=1e-7)
    assert weights["steep"] > 0.99
    assert weights["steep"] > 1000 * weights["entropy"]


def test_noisy_curve_fit_and_longer_horizon_diminishing_gain() -> None:
    rng = np.random.default_rng(128)
    clean = np.array(_curve(2.0, 10.0, 0.35, size=300))
    noisy = (clean + rng.normal(0.0, 0.002, len(clean))).tolist()
    short = _optimizer(forecast_tokens=1).fit_curve(noisy)
    long = _optimizer(forecast_tokens=10000).fit_curve(noisy)
    assert short["entropy"] == pytest.approx(2.0, abs=0.02)
    assert short["amplitude"] == pytest.approx(10.0, abs=0.02)
    assert short["exponent"] == pytest.approx(0.35, abs=0.003)
    assert 0 < short["rmse"] < 0.004
    assert 0 < long["marginal_gain"] < short["marginal_gain"]


def test_minimum_length_and_interior_local_increases() -> None:
    fit = _optimizer().fit_curve(_curve(size=3))
    assert fit["exponent"] == pytest.approx(0.4, abs=1e-5)
    curve = _curve(size=100)
    curve[50] = curve[49] + 0.01
    fit = _optimizer().fit_curve(curve)
    assert fit["marginal_gain"] > 0 and fit["rmse"] > 0
    with pytest.raises(ValueError, match="(?i)(curve|points|length)"):
        _optimizer(min_points=4).fit_curve(_curve(size=3))


@pytest.mark.parametrize(
    "curve",
    [
        [],
        [1.0],
        [3.0, 2.0],
        [2.0] * 6,
        [1.0, 2.0, 3.0, 4.0],
        [0.0, 0.0, 0.0],
        [-1.0, -2.0, -3.0],
        [3.0, float("nan"), 1.0],
        [3.0, float("inf"), 1.0],
        [True, 2.0, 1.0],
        ["3", 2.0, 1.0],
        [1e300, 1e300, 1e300],
        None,
        "curve",
        {"a": 1.0},
    ],
)
def test_invalid_or_unidentifiable_curves_fail_loudly(curve: Any) -> None:
    optimizer = _optimizer()
    before = dumps_plain(optimizer.state_dict())
    with pytest.raises(
        ValueError, match="(?i)(curve|loss|finite|decreas|degenerate|points)"
    ):
        optimizer.fit_curve(curve)
    assert dumps_plain(optimizer.state_dict()) == before


def test_token_coordinate_overflow_fails_loudly() -> None:
    with pytest.raises(ValueError, match="(?i)(token|coordinate)"):
        _optimizer(initial_tokens=2**53 - 1).fit_curve(_curve())


def test_read_only_seeded_asks_local_rng_and_detached_boundaries() -> None:
    optimizer = _optimizer(ema=0.0)
    python_before = random.getstate()
    numpy_before = dumps_plain(np.random.get_state())
    for step in range(5):
        _tell(optimizer, step)
    before = dumps_plain(optimizer.state_dict())
    for seed in range(20):
        ctx = LoopContext(8, seed)
        assert optimizer.ask(ctx) == optimizer.ask(ctx)
        assert dumps_plain(optimizer.state_dict()) == before
    choices = {
        optimizer.ask(LoopContext(8, seed)).metadata["domain_index"]
        for seed in range(100)
    }
    assert len(choices) > 1
    assert random.getstate() == python_before
    assert dumps_plain(np.random.get_state()) == numpy_before
    spec = optimizer.ask(LoopContext(8, 1))
    assert spec.conditioning is not None
    spec.conditioning["weights"].clear()
    optimizer.domain_weights().clear()
    optimizer.last_metrics().clear()
    state = optimizer.state_dict()
    state["counts"][0] += 100
    assert dumps_plain(optimizer.state_dict()) == before


@pytest.mark.parametrize("ema", [0.0, 0.9, 1.0])
@pytest.mark.parametrize("do_global_avg", [False, True])
def test_exact_smoothing_and_running_average(ema: float, do_global_avg: bool) -> None:
    optimizer = _optimizer(domains=["a", "b"], ema=ema, do_global_avg=do_global_avg)
    _tell(optimizer, 0, _curve(amplitude=20.0))
    assert optimizer.domain_weights() == {"a": 0.5, "b": 0.5}
    _tell(optimizer, 1, _curve(amplitude=1.0))
    gain_a, gain_b = [0.4 * amplitude * 84**-0.4 for amplitude in [20.0, 1.0]]
    soft_a = 1 / (1 + math.exp(gain_b - gain_a))
    first = ema * 0.5 + (1 - ema) * soft_a
    assert optimizer.domain_weights()["a"] == pytest.approx(first, abs=1e-7)
    average = (0.5 + first) / 2 if do_global_avg else first
    # Replace the selected domain by its original curve so scores stay fixed.
    spec = optimizer.ask(LoopContext(2, 33))
    index = spec.metadata["domain_index"]
    optimizer.tell(
        spec, ("again-0", "again-1"), _signal(_curve(amplitude=[20.0, 1.0][index]))
    )
    assert optimizer.domain_weights()["a"] == pytest.approx(
        ema * average + (1 - ema) * soft_a, abs=1e-7
    )


def test_softmax_extreme_temperature_and_probability_floor() -> None:
    optimizer = _optimizer(domains=["a", "b"], ema=0.0, tau=1e-300)
    _tell(optimizer, 0, _curve(amplitude=40.0))
    _tell(optimizer, 1, _curve(amplitude=0.1))
    weights = optimizer.domain_weights()
    assert weights["a"] == pytest.approx(1.0 / (1 + 1e-8), abs=1e-14)
    assert weights["b"] == pytest.approx(1e-8 / (1 + 1e-8), abs=1e-18)
    assert sum(weights.values()) == pytest.approx(1.0)


def test_repeated_rollback_curves_do_not_accumulate_fake_training_tokens() -> None:
    optimizer = _optimizer(domains=["only"])
    for step in range(4):
        _tell(optimizer, step)
        fit = optimizer.state_dict()["fits"][0]
        assert fit["observed_tokens"] == 64.0
        assert fit["forecast_tokens"] == 84.0
        assert optimizer.domain_weights() == {"only": 1.0}


def test_codec_checkpoint_round_trip_continuation_and_detachment() -> None:
    optimizer = _optimizer()
    for step in range(7):
        _tell(optimizer, step, _curve(amplitude=8.0 + step))
    saved = loads_plain(dumps_plain(optimizer.state_dict()))
    restored = _optimizer()
    restored.load_state_dict(saved)
    assert dumps_plain(restored.state_dict()) == dumps_plain(optimizer.state_dict())
    saved["fits"][0]["entropy"] = 999.0
    for step in range(7, 12):
        assert _tell(restored, step) == _tell(optimizer, step)
        assert dumps_plain(restored.state_dict()) == dumps_plain(optimizer.state_dict())
        assert restored.last_metrics() == optimizer.last_metrics()


@pytest.mark.parametrize(
    "change",
    [
        {"version": True},
        {"version": 2},
        {"config_fingerprint": "bad"},
        {"config_fingerprint": np.array(["bad"])},
        {"counts": [1]},
        {"counts": [True, 1, 1, 1, 1]},
        {"counts": [-1, 1, 1, 1, 1]},
        {"counts": [2**53, 1, 1, 1, 1]},
        {"counts": [0, 1, 1, 1, 1]},
        {"fits": [None] * 5},
        {"fits": []},
        {"probabilities": [0.0] * 5},
        {"probabilities": [-0.2, 0.3, 0.3, 0.3, 0.3]},
        {"probabilities": [float("nan")] * 5},
        {"probabilities": [True] * 5},
        {"average_probabilities": [0.2] * 4},
        {"average_probabilities": [0.1] * 5},
        {"unexpected": 1},
    ],
)
def test_state_rejection_is_atomic(change: dict[str, Any]) -> None:
    optimizer = _optimizer()
    for step in range(5):
        _tell(optimizer, step)
    before, metrics = deepcopy(optimizer.state_dict()), optimizer.last_metrics()
    with pytest.raises(ValueError):
        optimizer.load_state_dict(deepcopy(before) | change)
    assert optimizer.state_dict() == before
    assert optimizer.last_metrics() == metrics


@pytest.mark.parametrize(
    "key,value",
    [
        ("entropy", -1.0),
        ("amplitude", 0.0),
        ("exponent", 0.0),
        ("exponent", 2.0),
        ("rmse", float("inf")),
        ("rmse", -1.0),
        ("observed_tokens", 0.0),
        ("forecast_tokens", 65.0),
        ("marginal_gain", float("nan")),
        ("marginal_gain", 999.0),
        ("extra", 1.0),
    ],
)
def test_malformed_fitted_state_is_atomic(key: str, value: float) -> None:
    optimizer = _optimizer()
    _tell(optimizer, 0)
    before = deepcopy(optimizer.state_dict())
    corrupted = deepcopy(before)
    corrupted["fits"][0][key] = value
    with pytest.raises(ValueError):
        optimizer.load_state_dict(corrupted)
    assert optimizer.state_dict() == before


@pytest.mark.parametrize(
    "kind",
    [
        "missing_curve",
        "tuple_curve",
        "nonfinite_reward",
        "duplicate_ids",
        "short_ids",
        "stale",
        "conditioning",
        "metadata",
        "id",
        "evals",
        "n",
    ],
)
def test_rejected_tells_preserve_state_and_metrics(kind: str) -> None:
    optimizer = _optimizer()
    spec = _tell(optimizer, 0)
    if kind != "stale":
        spec = optimizer.ask(LoopContext(1, 32))
    signal, ids = _signal(), ("first", "second")
    if kind == "missing_curve":
        signal = SignalResult(0.5)
    elif kind == "tuple_curve":
        signal = SignalResult(
            0.5, diagnostics=cast(Any, {"train_loss_curve": tuple(_curve())})
        )
    elif kind == "nonfinite_reward":
        signal = replace(signal, value=float("nan"))
    elif kind == "duplicate_ids":
        ids = ("same", "same")
    elif kind == "short_ids":
        ids = cast(Any, ("one",))
    elif kind == "conditioning":
        spec = replace(spec, conditioning={"weights": {"steep": 0.5}})
    elif kind == "metadata":
        spec = replace(spec, metadata=spec.metadata | {"domain_index": True})
    elif kind == "id":
        spec = replace(spec, id="forged")
    elif kind == "evals":
        spec = replace(spec, evals={"bad": cast(Any, None)})
    elif kind == "n":
        spec = replace(spec, n=1)
    before, metrics = deepcopy(optimizer.state_dict()), optimizer.last_metrics()
    with pytest.raises(ValueError):
        optimizer.tell(spec, ids, signal)
    assert optimizer.state_dict() == before
    assert optimizer.last_metrics() == metrics


def test_missing_and_mismatched_state_keys_rejected_without_mutation() -> None:
    optimizer = _optimizer()
    _tell(optimizer, 0)
    before = optimizer.state_dict()
    for key in before:
        malformed = deepcopy(before)
        del malformed[key]
        with pytest.raises(ValueError):
            optimizer.load_state_dict(malformed)
        assert optimizer.state_dict() == before
    with pytest.raises(ValueError, match="(?i)(config|fingerprint)"):
        _optimizer(forecast_tokens=21).load_state_dict(before)


@pytest.mark.parametrize(
    "curve", [[], [3.0, 2.0], [2.0] * 4, [1.0, 2.0, 3.0], [3.0, float("nan"), 1.0]]
)
def test_invalid_curve_tell_is_atomic(curve: list[float]) -> None:
    optimizer = _optimizer()
    _tell(optimizer, 0)
    before, metrics = deepcopy(optimizer.state_dict()), optimizer.last_metrics()
    spec = optimizer.ask(LoopContext(1, 32))
    with pytest.raises(ValueError):
        optimizer.tell(spec, ("a", "b"), _signal(curve))
    assert optimizer.state_dict() == before
    assert optimizer.last_metrics() == metrics


@pytest.mark.parametrize("step,seed", [(-1, 0), (True, 0), (0, True), (0, "1")])
def test_malformed_context_cannot_advance_state(step: Any, seed: Any) -> None:
    optimizer = _optimizer()
    before = optimizer.state_dict()
    with pytest.raises(ValueError):
        optimizer.ask(LoopContext(step, seed))
    assert optimizer.state_dict() == before
