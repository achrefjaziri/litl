"""Framework-independent records and structural plugin contracts.

Records are shallowly frozen: their fields cannot be reassigned, and mutable
payloads belong to each instance. Consumers, particularly observers, must treat
payloads as read-only. Metadata and plugin state must contain only plain Python,
NumPy, or Pydantic values; framework tensors stay within their owning plugin.

Optional plugin flags are deliberately absent from protocols. Callers read
is_deterministic, cache_version, and requires_stateful_probe with getattr and an
explicit default. Capability compatibility uses required <= available sets;
individual capabilities have no implied hierarchy.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar, Protocol, runtime_checkable

from pydantic import BaseModel


class Capability(StrEnum):
    """Independent source operations, combined by set inclusion."""

    FILTERABLE = "filterable"
    CONDITIONABLE = "conditionable"
    TRAINABLE = "trainable"


class ProbeMode(StrEnum):
    """Whether learner state persists between probes."""

    STATELESS = "stateless"
    STATEFUL = "stateful"


@dataclass(frozen=True)
class SamplingParams:
    """Sampling settings recorded for exact log-probability recomputation."""

    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0


@dataclass(frozen=True)
class Provenance:
    """Origin and random seed of an example, with optional sampling settings."""

    source: str
    seed: int
    sampling_params: SamplingParams | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Example:
    """A modality-agnostic payload with provenance and descriptive metadata.

    Payloads hold text, chat messages, or non-text data using plain Python,
    NumPy, or Pydantic values. Framework tensors remain inside plugins.
    """

    id: str
    payload: dict[str, Any]
    provenance: Provenance
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GenerationResult:
    """Generated examples and measured compute; None means unknown FLOPs."""

    examples: tuple[Example, ...]
    generated_tokens: int = 0
    flops: float | None = None
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class UpdateResult:
    """Source weight-update accounting without framework-owned tensors."""

    flops: float | None = None
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Trajectory:
    """An ordered sequence of examples and their associated rewards."""

    examples: tuple[Example, ...]
    rewards: tuple[float, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.examples) != len(self.rewards):
            raise ValueError(
                f"Trajectory examples ({len(self.examples)}) and "
                f"rewards ({len(self.rewards)}) must have equal lengths"
            )


@dataclass(frozen=True)
class CheckpointRef:
    """A checkpoint location, without exposing framework-owned state."""

    path: Path
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetRef:
    """A persisted dataset location and optional named split."""

    path: Path
    split: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GenerationSpec:
    """An optimizer request; only the driver resolves evaluation example IDs."""

    id: str
    n: int
    conditioning: dict[str, Any] | None = None
    eval_example_ids: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class UpdateDirective:
    """An optimizer's ordered example IDs and corresponding advantages."""

    example_ids: tuple[str, ...]
    advantages: tuple[float, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.example_ids) != len(self.advantages):
            raise ValueError(
                f"UpdateDirective example_ids ({len(self.example_ids)}) and "
                f"advantages ({len(self.advantages)}) must have equal lengths"
            )


@dataclass(frozen=True)
class WeightUpdate:
    """A directive resolved by the driver into examples for a trainable source."""

    examples: tuple[Example, ...]
    advantages: tuple[float, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.examples) != len(self.advantages):
            raise ValueError(
                f"WeightUpdate examples ({len(self.examples)}) and "
                f"advantages ({len(self.advantages)}) must have equal lengths"
            )


@dataclass(frozen=True)
class LoopContext:
    """Loop information supplied to plugins without driver-owned resources."""

    step: int
    seed: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HookSpec:
    """A lazy hook factory identified for caching by name, version, and config."""

    name: str
    version: str
    config_hash: str
    factory: Callable[..., object]


@dataclass(frozen=True)
class ArtifactRequest:
    """Measurements and read-only hooks requested by a signal."""

    pre_eval_losses: bool = False
    post_eval_losses: bool = False
    train_loss_curve: bool = False
    hooks: tuple[HookSpec, ...] = ()


@dataclass(frozen=True)
class ProbeArtifacts:
    """Detached probe results with explicit evaluation timing."""

    pre_eval_losses: dict[str, float] = field(default_factory=dict)
    post_eval_losses: dict[str, float] = field(default_factory=dict)
    train_loss_curve: tuple[float, ...] = ()
    hook_results: dict[str, Any] = field(default_factory=dict)
    flops: float | None = None
    learner_steps: int = 0


@dataclass(frozen=True)
class SignalResult:
    """A scalar optimization signal, its components, and scalar/vector diagnostics."""

    value: float
    components: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, float | list[float]] = field(default_factory=dict)


@dataclass(frozen=True)
class StepEvent:
    """A completed loop step; None denotes unknown compute, never zero compute."""

    step: int
    spec_id: str
    signal: SignalResult
    generated_ids: tuple[str, ...] = ()
    source_gen_flops: float | None = None
    source_train_flops: float | None = None
    learner_flops: float | None = None
    generated_tokens: int = 0
    learner_steps: int = 0
    wall_clock_seconds: float = 0.0
    schema_version: int = 1
    conditioning: dict[str, Any] | None = None
    pre_eval_losses: dict[str, float] = field(default_factory=dict)
    post_eval_losses: dict[str, float] = field(default_factory=dict)
    source_metrics: dict[str, float] = field(default_factory=dict)
    optimizer_metrics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class EvalEvent:
    """Evaluation metrics with nullable cumulative compute and elapsed time."""

    step: int
    metrics: dict[str, float]
    cumulative_flops: float | None = None
    wall_clock_seconds: float = 0.0
    schema_version: int = 1


@runtime_checkable
class Source(Protocol):
    """Generate examples without owning the loop or its example store."""

    capabilities: ClassVar[frozenset[Capability]]
    config_schema: ClassVar[type[BaseModel]]

    def generate(self, spec: GenerationSpec, *, seed: int) -> GenerationResult: ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state: dict[str, Any]) -> None: ...


@runtime_checkable
class TrainableSource(Source, Protocol):
    """A source that can update weights using driver-resolved examples."""

    def update_weights(self, update: WeightUpdate) -> UpdateResult: ...

    def snapshot(self, output_dir: Path) -> CheckpointRef: ...

    def restore(self, checkpoint: CheckpointRef) -> None: ...


@runtime_checkable
class Learner(Protocol):
    """Probe examples and expose checkpoint references instead of raw tensors."""

    mode: ClassVar[ProbeMode]
    config_schema: ClassVar[type[BaseModel]]

    def probe(
        self,
        examples: tuple[Example, ...],
        *,
        eval_batches: dict[str, tuple[Example, ...]],
        request: ArtifactRequest,
        steps: int,
        seed: int,
    ) -> ProbeArtifacts: ...

    def snapshot(self, output_dir: Path) -> CheckpointRef: ...

    def restore(self, checkpoint: CheckpointRef) -> None: ...


@runtime_checkable
class Signal(Protocol):
    """Request artifacts and compute a signal without mutating learner state."""

    config_schema: ClassVar[type[BaseModel]]

    def artifact_request(self) -> ArtifactRequest: ...

    def compute(self, artifacts: ProbeArtifacts, ctx: LoopContext) -> SignalResult: ...


@runtime_checkable
class Optimizer(Protocol):
    """Ask for generation and return ID-based updates through the driver."""

    required_capabilities: ClassVar[frozenset[Capability]]
    config_schema: ClassVar[type[BaseModel]]

    def ask(self, ctx: LoopContext) -> GenerationSpec: ...

    def tell(
        self,
        spec: GenerationSpec,
        generated_ids: tuple[str, ...],
        signal: SignalResult,
    ) -> UpdateDirective | None: ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state: dict[str, Any]) -> None: ...


@runtime_checkable
class RLEnvironment(Protocol):
    """An environment exchanging plain observations, actions, and rewards."""

    config_schema: ClassVar[type[BaseModel]]

    def reset(self, *, seed: int) -> dict[str, Any]: ...

    def step(
        self, action: dict[str, Any]
    ) -> tuple[dict[str, Any], float, bool, dict[str, Any]]: ...


@runtime_checkable
class Trainer(Protocol):
    """Train from either a persisted dataset or an interactive environment."""

    config_schema: ClassVar[type[BaseModel]]

    def train(
        self, target: DatasetRef | RLEnvironment, output_dir: Path
    ) -> CheckpointRef: ...


@runtime_checkable
class Evaluator(Protocol):
    """Evaluate a checkpoint and return named scalar metrics."""

    config_schema: ClassVar[type[BaseModel]]

    def evaluate(self, checkpoint: CheckpointRef) -> dict[str, float]: ...


@runtime_checkable
class Observer(Protocol):
    """Consume run data read-only without owning or controlling the loop."""

    config_schema: ClassVar[type[BaseModel]]

    def on_run_start(self, manifest: dict[str, Any]) -> None: ...

    def on_step(self, event: StepEvent) -> None: ...

    def on_eval(self, event: EvalEvent) -> None: ...

    def on_run_end(self, summary: dict[str, Any]) -> None: ...
