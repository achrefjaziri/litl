"""Diagonal EpiSelect forecasts from independently rolled-back domain probes.

This NumPy adapter implements the companion repository's diagonal power law and
endpoint epiplexity derivative. Its bounded least-squares fitter and short-probe
coordinates are local adaptations, not the upstream cross-domain JAX solver.
See docs/DESIGN.md for pinned defaults, units, and the explicit fidelity boundary.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from copy import deepcopy
from typing import Any, ClassVar, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from litl.core.interfaces import (
    Capability,
    EvalRequest,
    GenerationSpec,
    LoopContext,
    SignalResult,
)

__all__ = ["EpiSelectOptimizer", "EpiSelectOptimizerConfig"]

_MAX_EXACT = 2**53 - 1
_FIT_KEYS = {
    "entropy",
    "amplitude",
    "exponent",
    "rmse",
    "observed_tokens",
    "forecast_tokens",
    "marginal_gain",
}


def _number(value: object, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite plain number")
    assert isinstance(value, (int, float))
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _gain(amplitude: float, exponent: float, tokens: float) -> float:
    try:
        value = math.exp(
            math.log(exponent) + math.log(amplitude) - exponent * math.log(tokens)
        )
    except OverflowError as exc:
        raise ValueError("Curve marginal gain is not representable") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Curve marginal gain must be finite and positive")
    return value


class EpiSelectOptimizerConfig(BaseModel):
    """Explicit token coordinates and strict, backend-free fitting/weighting knobs.

    initial_tokens is the coordinate of the first pre-update training loss;
    tokens_per_step is the declared spacing, not a measured generation count.
    forecast_tokens advances beyond the last observed coordinate. No upstream
    defaults exist for these rollback coordinates, so all three are required.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    domains: tuple[str, ...]
    initial_tokens: int = Field(gt=0, le=_MAX_EXACT, strict=True)
    tokens_per_step: int = Field(gt=0, le=_MAX_EXACT, strict=True)
    forecast_tokens: int = Field(gt=0, le=_MAX_EXACT, strict=True)
    batch_size: int = Field(default=32, gt=0, strict=True)
    alpha_min: float = Field(default=0.001, gt=0, strict=True)
    alpha_max: float = Field(default=0.8, gt=0, strict=True)
    min_points: int = Field(default=3, ge=3, strict=True)
    tau: float = Field(default=1.0, gt=0, strict=True)
    ema: float = Field(default=0.9, ge=0, le=1, strict=True)
    do_global_avg: bool = Field(default=True, strict=True)

    @field_validator("domains", mode="before")
    @classmethod
    def validate_domains(cls, value: Any) -> Any:
        """Keep stable config order; reject duplicate, blank and coerced names."""
        if (
            type(value) not in (list, tuple)
            or not value
            or any(type(name) is not str or not name.strip() for name in value)
            or len(set(value)) != len(value)
        ):
            raise ValueError("domains requires unique nonblank string names")
        return value

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        """A positive-width exponent interval is required for identifiable fitting."""
        if self.alpha_min >= self.alpha_max:
            raise ValueError("alpha_min must be smaller than alpha_max")
        return self


class EpiSelectOptimizer:
    """Fit per-domain curves and sample whole batches by forecast probabilities.

    Warmup probes each domain once. Later asks choose a domain using a local RNG
    and emit one-hot conditioning so the aggregate curve has an identifiable
    domain. Probabilities use softmax(endpoint dS/dn / tau), upstream EMA and
    optional running averaging. All observation coordinates restart on rollback.
    No source, learner, store, or backend is owned or called by this optimizer.
    """

    required_capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.CONDITIONABLE}
    )
    config_schema: ClassVar[type[BaseModel]] = EpiSelectOptimizerConfig

    def __init__(self, config: EpiSelectOptimizerConfig) -> None:
        self._config = EpiSelectOptimizerConfig.model_validate(config.model_dump())
        canonical = json.dumps(
            self._config.model_dump(mode="json"), sort_keys=True, allow_nan=False
        )
        self._fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
        size = len(self._config.domains)
        self._counts = [0] * size
        self._fits: list[dict[str, float] | None] = [None] * size
        self._probabilities = [1.0 / size] * size
        self._average = list(self._probabilities)
        self._last_metrics: dict[str, float] = {}

    @classmethod
    def from_config(cls, params: BaseModel) -> EpiSelectOptimizer:
        """Construct from validated EpiSelect parameters without backend imports."""
        if not isinstance(params, EpiSelectOptimizerConfig):
            raise TypeError(
                "EpiSelectOptimizer.from_config requires EpiSelectOptimizerConfig"
            )
        return cls(params)

    def fit_curve(self, losses: tuple[float, ...] | list[float]) -> dict[str, float]:
        """Fit entropy + amplitude*n**(-exponent) and forecast endpoint dS/dn.

        Variable projection solves nonnegative amplitude/entropy analytically for
        each exponent. A coarse bounded grid brackets the best exponent, then a
        deterministic golden-section search refines it. Normalized losses and
        relative token coordinates avoid squaring huge values or ill-scaled
        coefficients. Flat/increasing or unrepresentable curves fail loudly.
        """
        config = self._config
        if type(losses) not in (list, tuple) or len(losses) < config.min_points:
            raise ValueError(
                f"train_loss_curve requires at least {config.min_points} points"
            )
        values = [_number(item, "train_loss_curve loss") for item in losses]
        if any(value <= 0 for value in values):
            raise ValueError("train_loss_curve losses must be positive")
        observed = config.initial_tokens + (len(values) - 1) * config.tokens_per_step
        target = observed + config.forecast_tokens
        if target > _MAX_EXACT:
            raise ValueError("Curve token coordinates exceed exact float integer range")
        scale = max(values)
        y = np.asarray(values, dtype=np.float64) / scale
        centered_y = y - y.mean()
        if float(np.ptp(y)) <= 64 * np.finfo(np.float64).eps:
            raise ValueError(
                "train_loss_curve is flat/degenerate; parameters are unidentifiable"
            )
        trend = float(
            np.dot(np.arange(len(y), dtype=np.float64) - (len(y) - 1) / 2, centered_y)
        )
        if trend >= 0:
            raise ValueError("train_loss_curve must have an overall decreasing trend")
        tokens = np.asarray(
            [
                config.initial_tokens + i * config.tokens_per_step
                for i in range(len(values))
            ],
            dtype=np.float64,
        )
        log_relative = np.log(tokens / config.initial_tokens)

        def profile(alpha: float) -> tuple[float, float, float]:
            x = np.exp(-alpha * log_relative)
            centered_x = x - x.mean()
            denominator = float(np.dot(centered_x, centered_x))
            if denominator <= 0 or not math.isfinite(denominator):
                raise ValueError("Curve exponent bounds produce degenerate coordinates")
            amplitude = float(np.dot(centered_x, centered_y)) / denominator
            entropy = float(y.mean()) - amplitude * float(x.mean())
            if amplitude <= 0:
                amplitude, entropy = 0.0, float(y.mean())
            elif entropy < 0:
                entropy = 0.0
                amplitude = float(np.dot(x, y) / np.dot(x, x))
            residual = y - (entropy + amplitude * x)
            return float(np.mean(residual * residual)), entropy, amplitude

        grid = np.linspace(config.alpha_min, config.alpha_max, 65)
        candidates = [(profile(float(alpha))[0], float(alpha)) for alpha in grid]
        best_index = min(range(len(candidates)), key=lambda index: candidates[index])
        left, right = (
            float(grid[max(0, best_index - 1)]),
            float(grid[min(len(grid) - 1, best_index + 1)]),
        )
        ratio = (math.sqrt(5.0) - 1.0) / 2.0
        a, b = right - ratio * (right - left), left + ratio * (right - left)
        fa, fb = profile(a)[0], profile(b)[0]
        for _ in range(80):
            if fa <= fb:
                right, b, fb = b, a, fa
                a = right - ratio * (right - left)
                fa = profile(a)[0]
            else:
                left, a, fa = a, b, fb
                b = left + ratio * (right - left)
                fb = profile(b)[0]
        candidates.extend([(fa, a), (fb, b)])
        _, exponent = min(candidates)
        error, entropy, amplitude = profile(exponent)
        if amplitude <= 64 * np.finfo(np.float64).eps:
            raise ValueError("train_loss_curve has degenerate reducible loss")
        try:
            amplitude = math.exp(
                math.log(amplitude)
                + math.log(scale)
                + exponent * math.log(config.initial_tokens)
            )
        except OverflowError as exc:
            raise ValueError("Curve amplitude is not representable") from exc
        amplitude = _number(amplitude, "Curve amplitude")
        return {
            "entropy": _number(entropy * scale, "Curve entropy"),
            "amplitude": amplitude,
            "exponent": exponent,
            "rmse": _number(math.sqrt(error) * scale, "Curve RMSE"),
            "observed_tokens": float(observed),
            "forecast_tokens": float(target),
            "marginal_gain": _gain(amplitude, exponent, float(target)),
        }

    def domain_weights(self) -> dict[str, float]:
        """Return detached batch-selection probabilities in configured domain order."""
        return dict(zip(self._config.domains, self._probabilities, strict=True))

    def ask(self, ctx: LoopContext) -> GenerationSpec:
        """Select a pure-domain probe without changing state or global RNG streams."""
        if type(ctx.step) is not int or ctx.step < 0 or type(ctx.seed) is not int:
            raise ValueError(
                "LoopContext requires a nonnegative integer step and integer seed"
            )
        round_ = sum(self._counts)
        if round_ >= _MAX_EXACT:
            raise ValueError("EpiSelect observations exceed exact count range")
        if 0 in self._counts:
            index = self._counts.index(0)
        else:
            index = random.Random(ctx.seed).choices(
                range(len(self._counts)), weights=self._probabilities, k=1
            )[0]
        return GenerationSpec(
            id=f"episelect-{round_}-{ctx.step}-{ctx.seed}-{index}",
            n=self._config.batch_size,
            conditioning={
                "weights": {
                    name: float(i == index)
                    for i, name in enumerate(self._config.domains)
                }
            },
            evals={"generated": EvalRequest(include_generated=True)},
            metadata={
                "domain_index": index,
                "round": round_,
                "step": ctx.step,
                "seed": ctx.seed,
            },
        )

    def tell(
        self, spec: GenerationSpec, generated_ids: tuple[str, ...], signal: SignalResult
    ) -> None:
        """Validate and fit one attributed curve, then atomically publish new state."""
        metadata = spec.metadata
        if (
            type(metadata) is not dict
            or set(metadata) != {"domain_index", "round", "step", "seed"}
            or any(type(value) is not int for value in metadata.values())
            or metadata["round"] != sum(self._counts)
            or type(spec.n) is not int
        ):
            raise ValueError("EpiSelect spec metadata or round is malformed/stale")
        if type(spec.id) is not str:
            raise ValueError("EpiSelect GenerationSpec.id must be a plain string")
        conditioning = spec.conditioning
        if (
            type(conditioning) is not dict
            or set(conditioning) != {"weights"}
            or type(conditioning["weights"]) is not dict
            or set(conditioning["weights"]) != set(self._config.domains)
        ):
            raise ValueError("EpiSelect conditioning requires every domain weight")
        for value in conditioning["weights"].values():
            _number(value, "EpiSelect conditioning weight")
        expected = self.ask(LoopContext(metadata["step"], metadata["seed"]))
        if spec != expected:
            raise ValueError(
                "EpiSelect GenerationSpec does not match the current request"
            )
        if (
            type(generated_ids) is not tuple
            or len(generated_ids) != spec.n
            or any(type(item) is not str or not item.strip() for item in generated_ids)
            or len(set(generated_ids)) != len(generated_ids)
        ):
            raise ValueError(
                "generated_ids must be an aligned tuple of unique nonblank IDs"
            )
        _number(signal.value, "Signal reward")
        if (
            type(signal.diagnostics) is not dict
            or type(signal.diagnostics.get("train_loss_curve")) is not list
        ):
            raise ValueError("Signal diagnostics require a train_loss_curve list")
        curve = signal.diagnostics["train_loss_curve"]
        assert isinstance(curve, list)
        fit = self.fit_curve(curve)
        index = metadata["domain_index"]
        fits = list(self._fits)
        fits[index] = fit
        counts = list(self._counts)
        counts[index] += 1
        probabilities, average = list(self._probabilities), list(self._average)
        if all(item is not None for item in fits):
            gains = [item["marginal_gain"] for item in fits if item is not None]
            maximum = max(gains)
            # Subtract before dividing: tiny positive tau may legitimately
            # underflow losing arms to zero; the explicit floor retains support.
            scores = [math.exp((gain - maximum) / self._config.tau) for gain in gains]
            total = math.fsum(scores)
            mixed = [
                max(
                    self._config.ema * old + (1 - self._config.ema) * score / total,
                    1e-8,
                )
                for old, score in zip(average, scores, strict=True)
            ]
            normalization = math.fsum(mixed)
            probabilities = [value / normalization for value in mixed]
            rounds = sum(counts)
            average = (
                [
                    old * (1 - 1 / rounds) + new / rounds
                    for old, new in zip(average, probabilities, strict=True)
                ]
                if self._config.do_global_avg
                else list(probabilities)
            )
        metrics = {
            "domain_index": float(index),
            "round": float(sum(counts)),
            **fit,
            **{
                f"weight/{name}": weight
                for name, weight in zip(
                    self._config.domains, probabilities, strict=True
                )
            },
        }
        self._counts, self._fits = counts, fits
        self._probabilities, self._average = probabilities, average
        self._last_metrics = metrics

    def last_metrics(self) -> dict[str, float]:
        """Return detached fit and probability telemetry after successful tell."""
        return dict(self._last_metrics)

    def state_dict(self) -> dict[str, Any]:
        """Return detached plain v1 state with configuration-bound domain fits."""
        return {
            "version": 1,
            "config_fingerprint": self._fingerprint,
            "counts": list(self._counts),
            "fits": deepcopy(self._fits),
            "probabilities": list(self._probabilities),
            "average_probabilities": list(self._average),
        }

    def _checked_fit(self, value: Any) -> dict[str, float]:
        if type(value) is not dict or set(value) != _FIT_KEYS:
            raise ValueError(
                "EpiSelect state fit requires exact parameter/forecast keys"
            )
        fit = {key: _number(item, f"State fit {key}") for key, item in value.items()}
        config = self._config
        observed = fit["observed_tokens"]
        if (
            fit["entropy"] < 0
            or fit["amplitude"] <= 0
            or fit["rmse"] < 0
            or not config.alpha_min <= fit["exponent"] <= config.alpha_max
            or not observed.is_integer()
            or observed
            < config.initial_tokens + (config.min_points - 1) * config.tokens_per_step
            or (int(observed) - config.initial_tokens) % config.tokens_per_step != 0
            or fit["forecast_tokens"] != int(observed) + config.forecast_tokens
            or fit["forecast_tokens"] > _MAX_EXACT
        ):
            raise ValueError(
                "EpiSelect state fit parameters or token coordinates are invalid"
            )
        if fit["marginal_gain"] != _gain(
            fit["amplitude"], fit["exponent"], fit["forecast_tokens"]
        ):
            raise ValueError("EpiSelect state marginal_gain does not match its fit")
        return fit

    def _checked_probabilities(self, value: Any) -> list[float]:
        if type(value) is not list or len(value) != len(self._counts):
            raise ValueError("State probabilities require one value per domain")
        checked = [_number(item, "State probability") for item in value]
        # Clipping then normalizing can move a floored value just below 1e-8.
        # This conservative bound also holds for convex running averages.
        minimum = 1e-8 / (1.0 + len(checked) * 1e-8)
        if any(item < minimum or item > 1 for item in checked) or not math.isclose(
            math.fsum(checked), 1.0, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(
                "State probabilities must respect the floor and sum to one"
            )
        return checked

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Validate every field and derived forecast before changing live state."""
        if type(state) is not dict or set(state) != {
            "version",
            "config_fingerprint",
            "counts",
            "fits",
            "probabilities",
            "average_probabilities",
        }:
            raise ValueError("EpiSelect state requires exact v1 control-state keys")
        if type(state["version"]) is not int or state["version"] != 1:
            raise ValueError("EpiSelect state requires integer version=1")
        if (
            type(state["config_fingerprint"]) is not str
            or state["config_fingerprint"] != self._fingerprint
        ):
            raise ValueError(
                "EpiSelect state config_fingerprint does not match configuration"
            )
        counts, saved_fits = state["counts"], state["fits"]
        size = len(self._counts)
        if (
            type(counts) is not list
            or len(counts) != size
            or any(type(count) is not int or count < 0 for count in counts)
            or sum(counts) > _MAX_EXACT
        ):
            raise ValueError(
                "EpiSelect state counts require bounded nonnegative integers per domain"
            )
        if type(saved_fits) is not list or len(saved_fits) != size:
            raise ValueError("EpiSelect state fits require one entry per domain")
        fits: list[dict[str, float] | None] = []
        for count, value in zip(counts, saved_fits, strict=True):
            if (count == 0) != (value is None):
                raise ValueError("EpiSelect state count and fit presence disagree")
            fits.append(None if value is None else self._checked_fit(value))
        probabilities = self._checked_probabilities(state["probabilities"])
        average = self._checked_probabilities(state["average_probabilities"])
        if not self._config.do_global_avg and average != probabilities:
            raise ValueError(
                "State average must equal probabilities without global averaging"
            )
        if 0 in counts:
            first_untried = counts.index(0)
            if counts != [1] * first_untried + [0] * (size - first_untried):
                raise ValueError(
                    "EpiSelect state warmup counts must follow domain order"
                )
            uniform = [1.0 / size] * size
            if probabilities != uniform or average != uniform:
                raise ValueError("EpiSelect state warmup probabilities must be uniform")
        self._counts, self._fits = list(counts), fits
        self._probabilities, self._average = probabilities, average
        self._last_metrics = {}
