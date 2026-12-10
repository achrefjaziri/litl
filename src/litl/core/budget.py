"""Validated cumulative compute accounting with explicit unknown FLOPs."""

import math
import time
from collections.abc import Callable
from typing import Any

from litl.core.config import BudgetConfig
from litl.core.errors import RecipeValidationError

__all__ = [
    "ComputeBudgetTracker",
    "estimate_forward_flops",
    "estimate_train_flops",
]


def _nonnegative_int(value: int, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _nonnegative_float(value: float, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    return float(value)


def _flops(value: float | None, name: str) -> float | None:
    return None if value is None else _nonnegative_float(value, name)


def _add_flops(old: float | None, new: float | None) -> float | None:
    return None if old is None or new is None else old + new


def estimate_forward_flops(num_params: int, num_tokens: int) -> float:
    """Estimate forward/generation operations as 2 * parameters * tokens.

    Raises:
        ValueError: Either count is negative or not an integer (including bool).
    """
    return (
        2.0
        * _nonnegative_int(num_params, "num_params")
        * _nonnegative_int(num_tokens, "num_tokens")
    )


def estimate_train_flops(num_params: int, num_tokens: int) -> float:
    """Estimate training operations as 6 * parameters * tokens.

    Raises:
        ValueError: Either count is negative or not an integer (including bool).
    """
    return (
        6.0
        * _nonnegative_int(num_params, "num_params")
        * _nonnegative_int(num_tokens, "num_tokens")
    )


class ComputeBudgetTracker:
    """Driver-owned cumulative compute and elapsed seconds, excluding resume downtime.

    Slot FLOPs start at known 0.0; once a slot reports None it remains unknown and
    so does the total. Wall time adds the restored offset to the larger of elapsed
    clock time and summed reported step durations. Clock origins are never saved.
    Bounds are checked between completed steps, so a step may cross a cap.
    """

    def __init__(
        self, budget: BudgetConfig, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        """Start zero counters with a monotonic seconds clock and configured bounds."""
        self.budget = budget
        self.clock = clock
        self.steps = 0
        self.learner_steps = 0
        self.generated_tokens = 0
        self.source_gen_flops: float | None = 0.0
        self.source_train_flops: float | None = 0.0
        self.learner_flops: float | None = 0.0
        self._wall_offset = 0.0
        self._step_seconds = 0.0
        self._origin = clock()

    @property
    def wall_clock_seconds(self) -> float:
        """Return tracked elapsed seconds, excluding downtime before restoration.

        Raises:
            ValueError: The clock produces a negative or non-finite elapsed duration.
        """
        elapsed = _nonnegative_float(self.clock() - self._origin, "elapsed seconds")
        return self._wall_offset + max(self._step_seconds, elapsed)

    @property
    def total_flops(self) -> float | None:
        """Return cumulative operations, or None if any slot reported unknown."""
        return _add_flops(
            _add_flops(self.source_gen_flops, self.source_train_flops),
            self.learner_flops,
        )

    def _require_known_flops(self) -> None:
        if self.budget.max_total_flops is not None and self.total_flops is None:
            raise RecipeValidationError(
                "max_total_flops requires known FLOPs in every slot; "
                "a source or learner reported unknown FLOPs (None)"
            )

    def record_step(
        self,
        *,
        source_gen_flops: float | None,
        source_train_flops: float | None,
        learner_flops: float | None,
        generated_tokens: int,
        learner_steps: int,
        step_wall_clock_seconds: float,
    ) -> None:
        # Validate the entire record before changing counters.
        """Validate and add one completed step's accounting atomically in memory.

        Counts are nonnegative integers; durations/FLOPs are finite and nonnegative.
        None is permitted only for unknown FLOPs and propagates permanently per slot.
        Rejected records leave counters unchanged, including under a FLOPs cap.

        Raises:
            ValueError: A count, duration, FLOPs value, or resulting float total is
            invalid.
            RecipeValidationError: A configured FLOPs cap would have an unknown total.
        """
        generation = _flops(source_gen_flops, "source_gen_flops")
        training = _flops(source_train_flops, "source_train_flops")
        learner = _flops(learner_flops, "learner_flops")
        tokens = _nonnegative_int(generated_tokens, "generated_tokens")
        steps = _nonnegative_int(learner_steps, "learner_steps")
        seconds = _nonnegative_float(step_wall_clock_seconds, "step_wall_clock_seconds")
        generation = _flops(
            _add_flops(self.source_gen_flops, generation), "source_gen_flops total"
        )
        training = _flops(
            _add_flops(self.source_train_flops, training), "source_train_flops total"
        )
        learner = _flops(_add_flops(self.learner_flops, learner), "learner_flops total")
        total = _flops(
            _add_flops(_add_flops(generation, training), learner), "total_flops"
        )
        if self.budget.max_total_flops is not None and total is None:
            raise RecipeValidationError(
                "max_total_flops requires known FLOPs in every slot; "
                "a source or learner reported unknown FLOPs (None)"
            )
        duration = _nonnegative_float(self._step_seconds + seconds, "wall seconds")
        self.source_gen_flops, self.source_train_flops = generation, training
        self.learner_flops = learner
        self.generated_tokens += tokens
        self.learner_steps += steps
        self.steps += 1
        self._step_seconds = duration

    def exhaustion_reason(self) -> str | None:
        """Return the first reached bound name, or None while budget remains.

        Precedence is max_steps, max_total_flops, then max_wall_clock_seconds.

        Raises:
            RecipeValidationError: A FLOPs cap is configured with unknown total compute.
            ValueError: An evaluated wall clock produces an invalid elapsed duration.
        """
        self._require_known_flops()
        if self.budget.max_steps is not None and self.steps >= self.budget.max_steps:
            return "max_steps"
        total = self.total_flops
        if (
            self.budget.max_total_flops is not None
            and total is not None
            and total >= self.budget.max_total_flops
        ):
            return "max_total_flops"
        if (
            self.budget.max_wall_clock_seconds is not None
            and self.wall_clock_seconds >= self.budget.max_wall_clock_seconds
        ):
            return "max_wall_clock_seconds"
        return None

    def is_exhausted(self) -> bool:
        """Check whether any bound has been reached or crossed.

        Raises:
            RecipeValidationError: A FLOPs cap is configured with unknown total compute.
            ValueError: An evaluated wall clock produces an invalid elapsed duration.
        """
        return self.exhaustion_reason() is not None

    def state_dict(self) -> dict[str, Any]:
        """Return JSON-safe counters and elapsed seconds, preserving None versus 0.0.

        Clock origin and budget configuration are not serialized; loading uses the
        receiving tracker's configured bounds and a fresh clock origin.

        Raises:
            ValueError: The clock produces an invalid elapsed duration.
        """
        return {
            "version": 1,
            "steps": self.steps,
            "learner_steps": self.learner_steps,
            "generated_tokens": self.generated_tokens,
            "wall_clock_seconds": self.wall_clock_seconds,
            "source_gen_flops": self.source_gen_flops,
            "source_train_flops": self.source_train_flops,
            "learner_flops": self.learner_flops,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Validate and restore counters, rebasing elapsed time on the current clock.

        Raises:
            ValueError: Version, fields, counts, or finite nonnegative totals are
            invalid.
            RecipeValidationError: Unknown FLOPs would be restored under a FLOPs cap.
        """
        expected = {
            "version",
            "steps",
            "learner_steps",
            "generated_tokens",
            "wall_clock_seconds",
            "source_gen_flops",
            "source_train_flops",
            "learner_flops",
        }
        if (
            set(state) != expected
            or type(state["version"]) is not int
            or state["version"] != 1
        ):
            raise ValueError(
                "Budget state requires version=1 and all accounting fields"
            )
        steps = _nonnegative_int(state["steps"], "steps")
        learner_steps = _nonnegative_int(state["learner_steps"], "learner_steps")
        tokens = _nonnegative_int(state["generated_tokens"], "generated_tokens")
        seconds = _nonnegative_float(state["wall_clock_seconds"], "wall_clock_seconds")
        generation = _flops(state["source_gen_flops"], "source_gen_flops")
        training = _flops(state["source_train_flops"], "source_train_flops")
        learner = _flops(state["learner_flops"], "learner_flops")
        total = _flops(
            _add_flops(_add_flops(generation, training), learner), "total_flops"
        )
        if self.budget.max_total_flops is not None and total is None:
            raise RecipeValidationError(
                "Cannot restore unknown FLOPs under max_total_flops"
            )
        self.steps, self.learner_steps, self.generated_tokens = (
            steps,
            learner_steps,
            tokens,
        )
        self.source_gen_flops, self.source_train_flops = generation, training
        self.learner_flops = learner
        self._wall_offset, self._step_seconds = seconds, 0.0
        self._origin = self.clock()
