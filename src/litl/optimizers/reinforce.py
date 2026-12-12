"""REINFORCE with a scalar EMA baseline and an ID-only FIFO replay buffer.

No framework or store is imported or owned here. EpiGen commit
473ee8cc8eca16db28e16a4a06f362bfda18dff6 initializes its baseline to zero and
computes advantages before updating it. Replay counts follow replay_unit: individual
IDs by default, whole batches optionally. None capacity is unbounded.
"""

from __future__ import annotations

import math
import random
from collections import deque
from typing import Any, ClassVar, Literal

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
    """Frozen parameters with explicit replay sizes measured in replay_unit.

    batch_size and ema_decay use pinned EpiGen defaults. Replay counts are
    required because upstream uses unbounded storage and samples whole batches.
    Zero capacity or sample size disables replay sampling; nobuffer also avoids
    retaining IDs. frozengen skips source updates while preserving bookkeeping.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    batch_size: int = Field(default=32, gt=0, strict=True)
    ema_decay: float = Field(default=0.99, ge=0, le=1, strict=True)
    buffer_size: int | None = Field(ge=0, strict=True)
    replay_unit: Literal["example", "batch"] = "example"
    include_generated: bool = Field(default=False, strict=True)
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
        self._buffer: deque[tuple[str, ...]] = deque(maxlen=capacity)
        self._last_metrics: dict[str, float] = {}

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
        batches = tuple(random.Random(ctx.seed).sample(list(self._buffer), count))
        if self._config.replay_unit == "example" and batches:
            batches = (tuple(item for batch in batches for item in batch),)
        return GenerationSpec(
            id=f"reinforce-{ctx.step}-{ctx.seed}",
            n=self._config.batch_size,
            evals={
                "buffer": EvalRequest(
                    batches=batches, include_generated=self._config.include_generated
                )
            },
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
        if set(generated_ids).intersection(
            item for batch in self._buffer for item in batch
        ):
            raise ValueError("generated_ids contains IDs already in the replay buffer")
        reward = _finite_float(signal.value, "Signal reward")
        old_baseline = self._baseline
        advantage = _finite_float(reward - old_baseline, "Advantage")
        decay = self._config.ema_decay
        baseline = _finite_float(
            decay * old_baseline + (1.0 - decay) * reward, "EMA baseline"
        )
        self._baseline = baseline
        if self._config.replay_unit == "batch":
            self._buffer.append(generated_ids)
        else:
            self._buffer.extend((item,) for item in generated_ids)
        self._last_metrics = {
            "baseline": old_baseline,
            "advantage": advantage,
            "buffer_size": float(len(self._buffer)),
        }
        if self._config.frozengen:
            return None
        return UpdateDirective(
            example_ids=generated_ids,
            advantages=(advantage,) * len(generated_ids),
            metadata=self.last_metrics(),
        )

    def last_metrics(self) -> dict[str, float]:
        """Return a detached view of the last successful tell, including frozen runs."""
        return dict(self._last_metrics)

    def state_dict(self) -> dict[str, Any]:
        """Return JSON-safe v2 state with FIFO replay in the configured unit."""
        return {
            "version": 2,
            "replay_unit": self._config.replay_unit,
            "baseline": self._baseline,
            "buffer": (
                [list(batch) for batch in self._buffer]
                if self._config.replay_unit == "batch"
                else [batch[0] for batch in self._buffer]
            ),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Validate version, unit, capacity and unique IDs before any mutation."""
        if type(state) is not dict or set(state) != {
            "version",
            "replay_unit",
            "baseline",
            "buffer",
        }:
            raise ValueError(
                "Optimizer state requires version, replay_unit, baseline, buffer keys"
            )
        if type(state["version"]) is not int or state["version"] != 2:
            raise ValueError("Optimizer state requires integer version=2")
        if state["replay_unit"] != self._config.replay_unit:
            raise ValueError("State replay_unit does not match configured replay_unit")
        baseline = _finite_float(state["baseline"], "State baseline")
        saved = state["buffer"]
        if type(saved) is not list:
            raise ValueError("State buffer must be a list")
        rows = (
            saved if self._config.replay_unit == "batch" else [[item] for item in saved]
        )
        if any(
            type(batch) is not list
            or not batch
            or any(type(item) is not str or not item.strip() for item in batch)
            for batch in rows
        ):
            raise ValueError(
                "State buffer requires nonempty batches of nonblank string IDs"
            )
        ids = [item for batch in rows for item in batch]
        if len(set(ids)) != len(ids):
            raise ValueError("State buffer IDs must be unique; duplicate IDs received")
        capacity = 0 if self._config.nobuffer else self._config.buffer_size
        if capacity is not None and len(rows) > capacity:
            raise ValueError("State buffer exceeds configured replay capacity")
        buffer = deque((tuple(batch) for batch in rows), maxlen=capacity)
        self._baseline = baseline
        self._buffer = buffer
        self._last_metrics = {}
