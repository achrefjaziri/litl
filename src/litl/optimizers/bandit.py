"""Discrete UCB conditioning with detached, framework-free control state."""

from __future__ import annotations

import hashlib
import json
import math
import random
from copy import deepcopy
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

from litl.core.interfaces import (
    Capability,
    EvalRequest,
    GenerationSpec,
    LoopContext,
    SignalResult,
)

__all__ = ["UCBBanditOptimizer", "UCBBanditOptimizerConfig"]

# Telemetry represents counts as floats, so every accepted count must be exact.
_MAX_ROUNDS = 2**53 - 1


def _finite_number(value: object, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite number")
    assert isinstance(value, (int, float))
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _validate_json(value: Any, path: str) -> None:
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float:
        _finite_number(value, path)
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _validate_json(item, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError(f"{path} requires string JSON mapping keys")
            _validate_json(item, f"{path}.{key}")
        return
    raise ValueError(f"{path} must contain only plain finite JSON values")


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class UCBBanditOptimizerConfig(BaseModel):
    """Finite distinct conditioning arms and local UCB algorithm defaults.

    Arms contain only plain JSON values. Nested values remain mutable Pydantic
    containers; the optimizer copies them before retaining configuration.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    arms: tuple[dict[str, Any], ...]
    batch_size: int = Field(default=32, gt=0, strict=True)
    exploration: float = Field(default=2.0, ge=0, strict=True)
    include_generated: bool = Field(default=True, strict=True)

    @field_validator("arms", mode="before")
    @classmethod
    def validate_arms(cls, value: Any) -> Any:
        """Reject non-JSON, empty and duplicate arm configurations."""
        if type(value) not in (list, tuple) or not value:
            raise ValueError("arms must be a nonempty sequence of JSON mappings")
        fingerprints: set[str] = set()
        for index, arm in enumerate(value):
            if type(arm) is not dict:
                raise ValueError(f"arms[{index}] must be a JSON mapping")
            _validate_json(arm, f"arms[{index}]")
            fingerprint = _canonical(arm)
            if fingerprint in fingerprints:
                raise ValueError(
                    "arms must contain distinct conditioning configurations"
                )
            fingerprints.add(fingerprint)
        return deepcopy(value)


class UCBBanditOptimizer:
    """Maximize reward over discrete conditioning arms without source training.

    Ask is read-only: untried arms are selected in order, then UCB maxima use
    local seeded tie-breaking. Tell rejects stale rounds and malformed inputs
    before mutation. Total observations are bounded by 2**53-1 to preserve exact
    finite count telemetry. This optimizer owns no learner, source or store.
    """

    required_capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.CONDITIONABLE}
    )
    config_schema: ClassVar[type[BaseModel]] = UCBBanditOptimizerConfig

    def __init__(self, config: UCBBanditOptimizerConfig) -> None:
        # Revalidation also rejects invalid mutations of shallowly frozen configs.
        self._config = UCBBanditOptimizerConfig.model_validate(config.model_dump())
        self._fingerprint = hashlib.sha256(
            _canonical(self._config.model_dump(mode="json")).encode("utf-8")
        ).hexdigest()
        self._counts = [0] * len(self._config.arms)
        self._means = [0.0] * len(self._config.arms)
        self._last_metrics: dict[str, float] = {}

    @classmethod
    def from_config(cls, params: BaseModel) -> UCBBanditOptimizer:
        """Construct from validated UCB parameters, rejecting other schemas."""
        if not isinstance(params, UCBBanditOptimizerConfig):
            raise TypeError(
                "UCBBanditOptimizer.from_config requires UCBBanditOptimizerConfig"
            )
        return cls(params)

    def _candidates(self) -> list[int]:
        for index, count in enumerate(self._counts):
            if count == 0:
                return [index]
        log_total = math.log(sum(self._counts))
        scores = [
            _finite_number(
                mean
                + math.sqrt(self._config.exploration) * math.sqrt(log_total / count),
                f"Arm {index} UCB score",
            )
            for index, (count, mean) in enumerate(
                zip(self._counts, self._means, strict=True)
            )
        ]
        maximum = max(scores)
        return [index for index, score in enumerate(scores) if score == maximum]

    def _evals(self) -> dict[str, EvalRequest]:
        return (
            {"generated": EvalRequest(include_generated=True)}
            if self._config.include_generated
            else {}
        )

    def ask(self, ctx: LoopContext) -> GenerationSpec:
        """Return a detached request without changing control state or global RNGs."""
        if type(ctx.step) is not int or ctx.step < 0:
            raise ValueError("LoopContext.step must be a nonnegative integer")
        if type(ctx.seed) is not int:
            raise ValueError("LoopContext.seed must be an integer")
        round_ = sum(self._counts)
        if round_ >= _MAX_ROUNDS:
            raise ValueError(f"UCB observations cannot exceed {_MAX_ROUNDS}")
        arm = random.Random(ctx.seed).choice(self._candidates())
        return GenerationSpec(
            id=f"ucb-bandit-{round_}-{ctx.step}-{ctx.seed}-{arm}",
            n=self._config.batch_size,
            conditioning=deepcopy(self._config.arms[arm]),
            evals=self._evals(),
            metadata={"arm_index": arm, "round": round_},
        )

    def tell(
        self,
        spec: GenerationSpec,
        generated_ids: tuple[str, ...],
        signal: SignalResult,
    ) -> None:
        """Atomically record an aligned finite reward; never update source weights."""
        if type(spec.id) is not str or not spec.id.strip():
            raise ValueError("GenerationSpec.id must be a nonblank string")
        if type(spec.n) is not int or spec.n != self._config.batch_size:
            raise ValueError("GenerationSpec.n must match configured batch_size")
        if type(spec.metadata) is not dict or set(spec.metadata) != {
            "arm_index",
            "round",
        }:
            raise ValueError("GenerationSpec metadata requires arm_index and round")
        arm, round_ = spec.metadata["arm_index"], spec.metadata["round"]
        if type(arm) is not int or not 0 <= arm < len(self._counts):
            raise ValueError("GenerationSpec arm_index is out of bounds")
        if type(round_) is not int or round_ != sum(self._counts):
            raise ValueError(
                "GenerationSpec round is stale or does not match UCB state"
            )
        if round_ >= _MAX_ROUNDS:
            raise ValueError(f"UCB observations cannot exceed {_MAX_ROUNDS}")
        if arm not in self._candidates():
            raise ValueError("GenerationSpec arm_index is not a current UCB candidate")
        if type(spec.conditioning) is not dict:
            raise ValueError("GenerationSpec conditioning must be a JSON mapping")
        _validate_json(spec.conditioning, "GenerationSpec conditioning")
        if _canonical(spec.conditioning) != _canonical(self._config.arms[arm]):
            raise ValueError("GenerationSpec conditioning does not match its arm")
        if type(spec.evals) is not dict or spec.evals != self._evals():
            raise ValueError("GenerationSpec evals do not match include_generated")
        if (
            type(generated_ids) is not tuple
            or len(generated_ids) != spec.n
            or any(type(item) is not str or not item.strip() for item in generated_ids)
        ):
            raise ValueError("generated_ids must be an aligned tuple of nonblank IDs")
        if len(set(generated_ids)) != len(generated_ids):
            raise ValueError("generated_ids must be unique")
        reward = _finite_number(signal.value, "Signal reward")
        count = self._counts[arm] + 1
        mean = _finite_number(
            self._means[arm] * ((count - 1) / count) + reward / count,
            "Updated mean reward",
        )
        metrics = {
            "arm_index": float(arm),
            "count": float(count),
            "mean_reward": mean,
            "reward": reward,
        }
        self._counts[arm] = count
        self._means[arm] = mean
        self._last_metrics = metrics

    def last_metrics(self) -> dict[str, float]:
        """Return detached finite scalar telemetry for the last successful tell."""
        return dict(self._last_metrics)

    def state_dict(self) -> dict[str, Any]:
        """Return detached v1 control state without payloads or backend values."""
        return {
            "version": 1,
            "config_fingerprint": self._fingerprint,
            "counts": list(self._counts),
            "means": list(self._means),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Validate complete state, configuration and numeric bounds before mutation."""
        if type(state) is not dict or set(state) != {
            "version",
            "config_fingerprint",
            "counts",
            "means",
        }:
            raise ValueError(
                "UCB state requires version, config_fingerprint, counts and means keys"
            )
        if type(state["version"]) is not int or state["version"] != 1:
            raise ValueError("UCB state requires integer version=1")
        if (
            type(state["config_fingerprint"]) is not str
            or state["config_fingerprint"] != self._fingerprint
        ):
            raise ValueError(
                "UCB state config_fingerprint does not match configuration"
            )
        counts, saved_means = state["counts"], state["means"]
        arm_count = len(self._config.arms)
        if (
            type(counts) is not list
            or len(counts) != arm_count
            or any(type(count) is not int or count < 0 for count in counts)
        ):
            raise ValueError("UCB state counts require one nonnegative integer per arm")
        if sum(counts) > _MAX_ROUNDS:
            raise ValueError(f"UCB state observations cannot exceed {_MAX_ROUNDS}")
        if type(saved_means) is not list or len(saved_means) != arm_count:
            raise ValueError("UCB state means require one finite number per arm")
        means = [_finite_number(value, "UCB state mean") for value in saved_means]
        if any(
            count == 0 and mean != 0.0
            for count, mean in zip(counts, means, strict=True)
        ):
            raise ValueError("UCB state untried arms must have zero means")
        self._counts = list(counts)
        self._means = means
        self._last_metrics = {}
