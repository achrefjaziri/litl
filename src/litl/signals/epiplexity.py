"""Loss-drop signals with key-sum or equally weighted batch-mean reduction.

The default sums token-weighted named-group drops. Batch pooling gives each
selected batch one vote; the optimizer controls replay/current-batch inclusion.
Training AUC uses trapezoids with unit spacing. Paired upstream verification is
separate from these local reduction contracts.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from litl.core.errors import RecipeValidationError
from litl.core.interfaces import (
    ArtifactRequest,
    BatchLoss,
    LoopContext,
    ProbeArtifacts,
    SignalResult,
    token_weighted_mean,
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


def _group_mean(batches: tuple[BatchLoss, ...], name: str) -> float:
    if type(batches) is not tuple or any(
        not isinstance(batch, BatchLoss) for batch in batches
    ):
        raise ValueError(f"{name} must be a tuple of BatchLoss records")
    if not batches:
        return 0.0
    return _finite(token_weighted_mean(batches), name)


class EpiplexitySignalConfig(BaseModel):
    """Select evaluation names and reduction; None selects all available groups."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    # Resolved recipes serialize tuples as JSON lists; item types remain strict.
    eval_keys: tuple[str, ...] | None = Field(default=None, strict=False)
    reduction: Literal["key_sum", "batch_mean_pooled"] = "key_sum"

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
    """Pure loss-drop signal independent of learner persistence."""

    config_schema: ClassVar[type[BaseModel]] = EpiplexitySignalConfig

    def __init__(self, config: EpiplexitySignalConfig) -> None:
        self._config = config

    @property
    def eval_keys(self) -> tuple[str, ...] | None:
        """Return selected group names for validation before learner execution."""
        return self._config.eval_keys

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

        Matching empty evaluation maps or present empty groups yield zero
        reward. Absent explicitly selected names raise RecipeValidationError,
        listing missing and available evaluation keys. A single training
        loss spans no interval and has zero AUC.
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
        if self._config.eval_keys is not None:
            missing = set(self._config.eval_keys) - pre.keys()
            if missing:
                raise RecipeValidationError(
                    f"Missing selected evaluation keys: {sorted(missing)!r}; "
                    f"available evaluation keys: {sorted(pre)!r}"
                )
        curve = artifacts.train_loss_curve
        if type(curve) is not tuple or not curve:
            raise ValueError("train_loss_curve must be a nonempty tuple of losses")
        losses = tuple(_finite(value, "Training loss") for value in curve)
        drops = []
        pre_means: list[float] = []
        post_means: list[float] = []
        for key in pre:
            before = _group_mean(pre[key], f"Pre-evaluation loss {key!r}")
            after = _group_mean(post[key], f"Post-evaluation loss {key!r}")
            if len(pre[key]) != len(post[key]):
                raise ValueError(f"Pre/post batch counts must match for {key!r}")
            if self._config.eval_keys is None or key in self._config.eval_keys:
                drops.append(before - after)
                pre_means.extend(batch.mean for batch in pre[key])
                post_means.extend(batch.mean for batch in post[key])
        if self._config.reduction == "batch_mean_pooled":
            value = (
                sum(pre_means) / len(pre_means) - sum(post_means) / len(post_means)
                if pre_means
                else 0.0
            )
        else:
            value = sum(drops, 0.0)
        reduction = _finite(value, "Loss reduction")
        auc = _finite(
            sum((left / 2 + right / 2 for left, right in pairwise(losses)), 0.0),
            "Training loss AUC",
        )
        return SignalResult(
            value=reduction,
            components={"loss_reduction": reduction, "train_loss_auc": auc},
            diagnostics={"train_loss_curve": list(losses)},
        )
