"""Stateful evaluation loss reduction and training-curve area.

This implements LADDER's sum of named evaluation loss drops. It does not claim
upstream EpiGen fidelity: upstream includes the current batch in its reward,
whereas the driver supplies replay batches only. Empty replay has zero reward.
Training AUC uses trapezoids with unit spacing, not an upstream hyperparameter.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

from litl.core.interfaces import (
    ArtifactRequest,
    LoopContext,
    ProbeArtifacts,
    SignalResult,
)

__all__ = ["EpiplexitySignal", "EpiplexitySignalConfig"]


def _finite(value: object, name: str) -> float:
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


class EpiplexitySignalConfig(BaseModel):
    """Optionally select evaluation names; None sums every available loss drop."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    # Resolved recipes serialize tuples as JSON lists; item types remain strict.
    eval_keys: tuple[str, ...] | None = Field(default=None, strict=False)

    @field_validator("eval_keys")
    @classmethod
    def validate_eval_keys(
        cls, value: tuple[str, ...] | None
    ) -> tuple[str, ...] | None:
        """Require a nonempty selection of unique, nonblank evaluation names."""
        if value is not None and (
            not value
            or any(not key.strip() for key in value)
            or len(set(value)) != len(value)
        ):
            raise ValueError("eval_keys must contain unique, nonblank evaluation names")
        return value


class EpiplexitySignal:
    """Pure loss-drop signal requiring the driver's stateful learner verb."""

    config_schema: ClassVar[type[BaseModel]] = EpiplexitySignalConfig
    requires_stateful_probe: ClassVar[bool] = True

    def __init__(self, config: EpiplexitySignalConfig) -> None:
        self._config = config

    @classmethod
    def from_config(cls, params: BaseModel) -> EpiplexitySignal:
        """Construct from the validated signal schema, rejecting other schemas."""
        if not isinstance(params, EpiplexitySignalConfig):
            raise TypeError(
                "EpiplexitySignal.from_config requires EpiplexitySignalConfig"
            )
        return cls(params)

    def artifact_request(self) -> ArtifactRequest:
        """Request paired evaluation losses and every inner training loss."""
        return ArtifactRequest(
            pre_eval_losses=True, post_eval_losses=True, train_loss_curve=True
        )

    def compute(self, artifacts: ProbeArtifacts, ctx: LoopContext) -> SignalResult:
        """Return signed loss reduction and unit-spaced trapezoidal curve AUC.

        Matching empty evaluation maps or absent selected names yield zero
        reward. A single training loss spans no interval and has zero AUC.
        Diagnostics copy the complete training curve into a plain list. Missing
        curves, mismatched maps, and non-finite inputs or results raise ValueError
        without mutating inputs.
        """
        pre, post = artifacts.pre_eval_losses, artifacts.post_eval_losses
        if not isinstance(pre, dict) or not isinstance(post, dict):
            raise ValueError("Pre/post evaluation losses must be named mappings")
        if pre.keys() != post.keys():
            raise ValueError("Pre/post evaluation losses must have matching keys")
        if any(not isinstance(key, str) for key in pre):
            raise ValueError("Evaluation loss keys must be strings")
        curve = artifacts.train_loss_curve
        if type(curve) is not tuple or not curve:
            raise ValueError("train_loss_curve must be a nonempty tuple of losses")
        losses = tuple(_finite(value, "Training loss") for value in curve)
        drops = []
        for key in pre:
            before = _finite(pre[key], f"Pre-evaluation loss {key!r}")
            after = _finite(post[key], f"Post-evaluation loss {key!r}")
            if self._config.eval_keys is None or key in self._config.eval_keys:
                drops.append(before - after)
        reduction = _finite(sum(drops, 0.0), "Loss reduction")
        auc = _finite(
            sum((left / 2 + right / 2 for left, right in pairwise(losses)), 0.0),
            "Training loss AUC",
        )
        return SignalResult(
            value=reduction,
            components={"loss_reduction": reduction, "train_loss_auc": auc},
            diagnostics={"train_loss_curve": list(losses)},
        )
