"""REINFORCE with a scalar EMA baseline and an ID-only FIFO replay buffer.

No framework or store is imported or owned here. EpiGen commit
473ee8cc8eca16db28e16a4a06f362bfda18dff6 initializes its baseline to zero and
computes advantages before updating it. Buffer sizes here count individual IDs;
upstream samples whole batches and provides no bounded-capacity default.
"""

from __future__ import annotations

import math
import random
from collections import deque
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from litl.core.interfaces import (
    Capability,
    EvalRequest,
    GenerationSpec,
    LoopContext,
    SignalResult,
    UpdateDirective,
)

__all__ = ["ReinforceOptimizer", "ReinforceOptimizerConfig"]


def _finite_float(value: object, name: str) -> float:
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


class ReinforceOptimizerConfig(BaseModel):
    """Frozen optimizer parameters with explicit replay sizes measured in IDs.

    batch_size and ema_decay use pinned EpiGen defaults. Replay counts are
    required because upstream uses unbounded storage and samples whole batches.
    Zero capacity or sample size disables replay sampling; nobuffer also avoids
    retaining IDs. frozengen skips source updates while preserving bookkeeping.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    batch_size: int = Field(default=32, gt=0, strict=True)
    ema_decay: float = Field(default=0.99, ge=0, le=1, strict=True)
    buffer_size: int = Field(ge=0, strict=True)
    buffer_sample_size: int = Field(ge=0, strict=True)
    frozengen: bool = Field(default=False, strict=True)
    nobuffer: bool = Field(default=False, strict=True)


class ReinforceOptimizer:
    """Choose replay IDs and broadcast a batch advantage to generated IDs.

    Args:
        config: Validated batch, EMA, replay, and ablation parameters.
    """

    required_capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.TRAINABLE}
    )
    config_schema: ClassVar[type[BaseModel]] = ReinforceOptimizerConfig

    def __init__(self, config: ReinforceOptimizerConfig) -> None:
        self._config = config
        self._baseline = 0.0
        capacity = 0 if config.nobuffer else config.buffer_size
        self._buffer: deque[str] = deque(maxlen=capacity)

    @classmethod
    def from_config(cls, params: BaseModel) -> ReinforceOptimizer:
        """Construct an independent optimizer from validated recipe parameters.

        Raises:
            TypeError: params is not a ReinforceOptimizerConfig.
        """
        if not isinstance(params, ReinforceOptimizerConfig):
            raise TypeError(
                "ReinforceOptimizer.from_config requires ReinforceOptimizerConfig"
            )
        return cls(params)

    def ask(self, ctx: LoopContext) -> GenerationSpec:
        """Sample stored IDs without replacement using only the context seed.

        Repeated calls with identical state and context return identical specs
        without changing control state or global Python/NumPy RNG streams.

        Raises:
            ValueError: The step is not a nonnegative integer or seed is not an int.
        """
        if type(ctx.step) is not int or ctx.step < 0:
            raise ValueError("LoopContext.step must be a nonnegative integer")
        if type(ctx.seed) is not int:
            raise ValueError("LoopContext.seed must be an integer")
        count = min(self._config.buffer_sample_size, len(self._buffer))
        ids = tuple(random.Random(ctx.seed).sample(list(self._buffer), count))
        return GenerationSpec(
            id=f"reinforce-{ctx.step}-{ctx.seed}",
            n=self._config.batch_size,
            evals={"buffer": EvalRequest(batches=(ids,) if ids else ())},
        )

    def tell(
        self,
        spec: GenerationSpec,
        generated_ids: tuple[str, ...],
        signal: SignalResult,
    ) -> UpdateDirective | None:
        """Compute reward minus old baseline, update the EMA, and append IDs.

        All generated IDs receive the same advantage in their original order.
        frozengen returns None after updating control state. Inputs are validated
        before any mutation; only the driver resolves IDs and updates the source.
        Directive metadata records the old baseline, advantage, and retained
        buffer size after appending the generated IDs, each as a plain float.

        Raises:
            ValueError: IDs are empty, invalid, duplicated, or already in replay;
                reward/derived values are nonfinite.
        """
        if (
            type(generated_ids) is not tuple
            or not generated_ids
            or any(type(item) is not str or not item.strip() for item in generated_ids)
        ):
            raise ValueError("generated_ids must be a nonempty tuple of nonblank IDs")
        if len(set(generated_ids)) != len(generated_ids):
            raise ValueError("generated_ids must be unique; duplicate IDs received")
        if set(generated_ids).intersection(self._buffer):
            raise ValueError("generated_ids contains IDs already in the replay buffer")
        reward = _finite_float(signal.value, "Signal reward")
        old_baseline = self._baseline
        advantage = _finite_float(reward - old_baseline, "Advantage")
        decay = self._config.ema_decay
        baseline = _finite_float(
            decay * old_baseline + (1.0 - decay) * reward, "EMA baseline"
        )
        self._baseline = baseline
        self._buffer.extend(generated_ids)
        if self._config.frozengen:
            return None
        return UpdateDirective(
            example_ids=generated_ids,
            advantages=(advantage,) * len(generated_ids),
            metadata={
                "baseline": old_baseline,
                "advantage": advantage,
                "buffer_size": float(len(self._buffer)),
            },
        )

    def state_dict(self) -> dict[str, Any]:
        """Return detached JSON-safe version, baseline, and FIFO-ordered IDs."""
        return {
            "version": 1,
            "baseline": self._baseline,
            "buffer_ids": list(self._buffer),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Validate and restore control state without retaining caller containers.

        Raises:
            ValueError: Keys/version, finite baseline, IDs, or capacity are invalid.
                Rejected state leaves the optimizer unchanged.
        """
        if type(state) is not dict or set(state) != {
            "version",
            "baseline",
            "buffer_ids",
        }:
            raise ValueError(
                "Optimizer state requires exactly version, baseline, buffer_ids keys"
            )
        if type(state["version"]) is not int or state["version"] != 1:
            raise ValueError("Optimizer state requires integer version=1")
        baseline = _finite_float(state["baseline"], "State baseline")
        ids = state["buffer_ids"]
        if type(ids) is not list or any(
            type(item) is not str or not item.strip() for item in ids
        ):
            raise ValueError("State buffer_ids must be a list of nonblank string IDs")
        if len(set(ids)) != len(ids):
            raise ValueError("State buffer_ids must be unique; duplicate IDs received")
        capacity = 0 if self._config.nobuffer else self._config.buffer_size
        if len(ids) > capacity:
            raise ValueError("State buffer_ids exceeds configured replay capacity")
        buffer = deque(ids, maxlen=capacity)
        self._baseline = baseline
        self._buffer = buffer
