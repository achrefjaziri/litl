"""Framework-independent records and structural plugin contracts.

Records are shallowly frozen; consumers must treat nested payloads as read-only.
Boundaries accept plain Python, NumPy, or Pydantic values, never framework tensors.
Persisted payloads, control state, and hook results must round-trip through
dumps_plain/loads_plain: convert Pydantic models to plain containers, avoid
object-containing NumPy dtypes (arrays and scalars), and define persisted enums
in importable modules, not __main__. Framework weights belong in snapshot()/restore()
files; state_dict()/load_state_dict() own plain control state. Learner snapshots
also include their control state for driver-owned checkpoint restoration.

For mypy --strict, annotate plugin class metadata explicitly:
    capabilities: ClassVar[frozenset[Capability]]
    config_schema: ClassVar[type[BaseModel]]

Optional class flags are deliberately absent from protocols. Callers use
getattr(plugin, "is_deterministic", True) and getattr(plugin, "cache_version", "1")
with explicit defaults. A false determinism flag bypasses cache reuse; version
changes invalidate keys. Capability checks
use required <= available sets, with no hierarchy among operations.

FLOPs are counts of floating-point operations: None means unknown, while 0.0
means known zero work. Unknown compute propagates to totals and is invalid under
a total-FLOPs cap. Durations use seconds; steps and token counts are nonnegative.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar, Protocol, runtime_checkable

from pydantic import BaseModel

__all__ = [
    "ArtifactRequest",
    "BatchLoss",
    "Capability",
    "CheckpointRef",
    "DatasetRef",
    "EvalEvent",
    "EvalRequest",
    "EvalResult",
    "Evaluator",
    "Example",
    "GenerationResult",
    "GenerationSpec",
    "HookSpec",
    "Learner",
    "LearnerPlan",
    "LoopContext",
    "Observer",
    "Optimizer",
    "ProbeArtifacts",
    "Provenance",
    "RLEnvironment",
    "RollbackOptimizerInit",
    "SamplingParams",
    "Signal",
    "SignalResult",
    "Source",
    "StepEvent",
    "TrainableSource",
    "Trainer",
    "Trajectory",
    "UpdateDirective",
    "UpdateResult",
    "WeightUpdate",
    "token_weighted_mean",
]


class Capability(StrEnum):
    """Independent source operations, combined by set inclusion.

    FILTERABLE, CONDITIONABLE, and TRAINABLE imply no other capability. Optimizer
    requirements must be a subset of the source's declared operations.
    """

    FILTERABLE = "filterable"
    CONDITIONABLE = "conditionable"
    TRAINABLE = "trainable"


class LearnerPlan(StrEnum):
    """Driver-owned measurement and persistent-update routing."""

    ROLLBACK = "rollback"
    PERSISTENT = "persistent"
    MEASURE_THEN_PERSIST = "measure_then_persist"


class RollbackOptimizerInit(StrEnum):
    """Use carried optimizer moments or a fresh optimizer for a rollback probe."""

    CARRY = "carry"
    FRESH = "fresh"


@dataclass(frozen=True)
class BatchLoss:
    """Exact loss sum and positive valid-target count for one evaluation batch."""

    loss_sum: float
    n_tokens: int

    def __post_init__(self) -> None:
        if type(self.loss_sum) not in (int, float):
            raise ValueError("loss_sum must be a finite number, not bool")
        try:
            finite = math.isfinite(self.loss_sum)
        except OverflowError as exc:
            raise ValueError("loss_sum must be finite") from exc
        if not finite:
            raise ValueError("loss_sum must be finite")
        if type(self.n_tokens) is not int or self.n_tokens <= 0:
            raise ValueError("n_tokens must be a positive integer")

    @property
    def mean(self) -> float:
        """Return the token-weighted batch mean."""
        return self.loss_sum / self.n_tokens


def token_weighted_mean(batches: Sequence[BatchLoss]) -> float:
    """Reduce a group by total loss divided by its total valid-target count.

    Raises:
        ValueError: batches is not a nonempty sequence of BatchLoss records.
    """
    if (
        not isinstance(batches, Sequence)
        or not batches
        or any(not isinstance(batch, BatchLoss) for batch in batches)
    ):
        raise ValueError("batches must be a nonempty sequence of BatchLoss records")
    return sum(batch.loss_sum for batch in batches) / sum(
        batch.n_tokens for batch in batches
    )


@dataclass(frozen=True)
class EvalRequest:
    """Ordered stored-ID batches, optionally followed by the generated batch."""

    batches: tuple[tuple[str, ...], ...] = ()
    include_generated: bool = False

    def __post_init__(self) -> None:
        if type(self.batches) is not tuple or any(
            type(batch) is not tuple or any(type(item) is not str for item in batch)
            for batch in self.batches
        ):
            raise ValueError("batches must be a tuple of tuples of string IDs")
        if type(self.include_generated) is not bool:
            raise ValueError("include_generated must be bool")


@dataclass(frozen=True)
class SamplingParams:
    """Recorded sampling policy for exact log-probability recomputation.

    Temperature rescales logits; top_p is nucleus mass and top_k is a token cap
    (0 disables the cap). Plugins validate supported ranges and truncation rules;
    this record itself does not validate values.
    """

    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0


@dataclass(frozen=True)
class Provenance:
    """Example origin, generation seed, and optional recorded sampling policy.

    sampling_params=None means no sampling policy was recorded, not default
    sampling. Metadata contains detached, serializable provenance details.
    """

    source: str
    seed: int
    sampling_params: SamplingParams | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Example:
    """A stable ID and modality-specific payload owned by the source.

    Payload conventions include {"text": "..."}, {"messages": [{"role": "user",
    "content": "..."}]}, or {"values": numpy_array, "timestamps": [...]}. These are
    conventions, not enforced schemas; source and learner must agree on keys and
    units. Convert tensors to detached plain/NumPy values before returning.
    IDs are unique within the current store view. Consumers must not mutate
    payload, provenance, or metadata despite the shallowly frozen container.
    """

    id: str
    payload: dict[str, Any]
    provenance: Provenance
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GenerationResult:
    """Generated examples plus per-call token and compute accounting.

    FLOPs None means unknown; 0.0 means known zero operations. generated_tokens
    counts generated tokens, not examples. Metrics contain finite scalar values.
    """

    examples: tuple[Example, ...]
    generated_tokens: int = 0
    flops: float | None = None
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class UpdateResult:
    """Per-update source compute and detached scalar diagnostics.

    FLOPs None means unknown, never zero. The driver reports 0.0 explicitly when
    no update directive is issued; update implementations report their own cost.
    """

    flops: float | None = None
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Trajectory:
    """Ordered examples paired one-to-one with rewards.

    Raises:
        ValueError: Example and reward lengths differ.
    """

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
    """A path to plugin-owned on-disk state with plain metadata.

    Snapshots created by LoopDriver must exist within its staging directory;
    references are stored relative to the committed checkpoint. Framework weights
    remain on disk rather than crossing slot boundaries.
    """

    path: Path
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetRef:
    """A persisted dataset path, optional split, and detached metadata.

    split=None leaves split selection to the consuming trainer. The record does
    not open or validate the dataset.
    """

    path: Path
    split: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GenerationSpec:
    """Optimizer request for n examples and optional conditioning.

    Only LoopDriver resolves evals, preserving named groups and batch boundaries.
    Optimizers pass IDs rather than store handles.
    conditioning=None requests the source's unconditioned behavior.
    """

    id: str
    n: int
    conditioning: dict[str, Any] | None = None
    evals: dict[str, EvalRequest] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class UpdateDirective:
    """Ordered stored IDs and per-example advantages returned by an optimizer.

    Only LoopDriver resolves these IDs into a WeightUpdate. Returning None from
    tell(), rather than an empty directive, skips a source update.

    Raises:
        ValueError: ID and advantage lengths differ.
    """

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
    """Driver-resolved examples paired with advantages for source training.

    Contains no store handle or framework tensors; source plugins consume the
    examples without performing ID lookups themselves.

    Raises:
        ValueError: Example and advantage lengths differ.
    """

    examples: tuple[Example, ...]
    advantages: tuple[float, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    seed: int | None = None

    def __post_init__(self) -> None:
        if self.seed is not None and type(self.seed) is not int:
            raise ValueError("WeightUpdate seed must be a plain integer or None")
        if len(self.examples) != len(self.advantages):
            raise ValueError(
                f"WeightUpdate examples ({len(self.examples)}) and "
                f"advantages ({len(self.advantages)}) must have equal lengths"
            )


@dataclass(frozen=True)
class LoopContext:
    """Zero-based step and deterministic step seed, without driver resources.

    LoopDriver uses recipe.loop.seed + step. Metadata must remain read-only to
    consumers and contain detached values.
    """

    step: int
    seed: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HookSpec:
    """Lazy, read-only research hook identified by name, version, and config_hash.

    The calling convention is factory() -> callback(ctx). For the HF learner,
    see litl.learners.hf.ProbeHookContext and litl.learners.hf.TorchProbeHook.
    A callback returns a detached finite Python float, stored at
    ProbeArtifacts.hook_results[spec.name] (hook_results[name] for name=spec.name).
    Arbitrary derivative hooks keep ProbeArtifacts.flops = None because their
    compute cost is unknown, even when train_flops and eval_flops are known.

    The factory is not hashed; changing hook semantics requires a new identity.
    Learners give hooks a dedicated torch.Generator stream. Derivative hooks use
    torch.autograd.grad(..., create_graph=True), never backward(); retain_graph=True
    is permitted only for subsequent derivatives. Detach diagnostics and explicitly
    free all hook graph references and probe tensors before probe() exits, including
    on exceptions. Remove handles in finally. Preserve parameter .grad tensors and
    post-step weights bit-identically on CPU (within tolerance on GPU). No raw
    framework tensors may appear in returned hook_results.
    """

    name: str
    version: str
    config_hash: str
    factory: Callable[..., object]


@dataclass(frozen=True)
class ArtifactRequest:
    """Signal-selected measurements and read-only hooks for a learner probe.

    Pre/post losses refer to evaluation before/after probe training; the curve
    contains per-training-step losses. False flags avoid unrequested measurements.
    Hook identity participates in cache keys; hooks must satisfy HookSpec isolation.
    """

    pre_eval_losses: bool = False
    post_eval_losses: bool = False
    train_loss_curve: bool = False
    hooks: tuple[HookSpec, ...] = ()


@dataclass(frozen=True)
class EvalResult:
    """Detached evaluation losses and nullable forward FLOPs.

    per_example_losses follows input order. For causal models, loss is the
    token-weighted batch mean, not the unweighted mean of example losses.
    None FLOPs means unknown; 0.0 means known zero work.
    """

    loss: float
    per_example_losses: tuple[float, ...]
    flops: float | None


@dataclass(frozen=True)
class ProbeArtifacts:
    """Detached probe measurements with explicit evaluation timing and compute.

    Loss mappings preserve named groups and ordered per-batch sums/token counts;
    empty groups are (). train_loss_curve follows training order. learner_steps
    counts updates, not examples. FLOPs None means unknown;
    0.0 means known zero work. hook_results must hold no live tensors or graphs.
    train_flops and eval_flops describe model work independently of total flops;
    unknown hook work keeps the total unknown even when both components are known.
    """

    pre_eval_losses: dict[str, tuple[BatchLoss, ...]] = field(default_factory=dict)
    post_eval_losses: dict[str, tuple[BatchLoss, ...]] = field(default_factory=dict)
    train_loss_curve: tuple[float, ...] = ()
    hook_results: dict[str, Any] = field(default_factory=dict)
    flops: float | None = None
    learner_steps: int = 0
    train_flops: float | None = None
    eval_flops: float | None = None


@dataclass(frozen=True)
class SignalResult:
    """Scalar optimization value with detached components and diagnostics.

    Values are finite; diagnostics contain scalars or one-dimensional float lists,
    not tensors. Consumers must not mutate the nested mappings.
    """

    value: float
    components: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, float | list[float]] = field(default_factory=dict)


@dataclass(frozen=True)
class StepEvent:
    """Read-only telemetry for one completed, zero-based step.

    Compute, tokens, learner_steps, and wall_clock_seconds describe this step,
    not cumulative totals. FLOPs None means unknown, 0.0 means known zero work;
    observers preserve None as null. schema_version identifies the record format.
    learner_steps counts both phases; persistent_learner_steps counts retained
    updates only. Split FLOPs are 0.0 for a phase that did not execute.
    """

    step: int
    spec_id: str
    signal: SignalResult
    generated_ids: tuple[str, ...] = ()
    source_gen_flops: float | None = None
    source_train_flops: float | None = None
    learner_flops: float | None = None
    measure_learner_flops: float | None = None
    update_learner_flops: float | None = None
    persistent_learner_steps: int = 0
    generated_tokens: int = 0
    learner_steps: int = 0
    wall_clock_seconds: float = 0.0
    schema_version: int = 2
    conditioning: dict[str, Any] | None = None
    pre_eval_losses: dict[str, tuple[BatchLoss, ...]] = field(default_factory=dict)
    post_eval_losses: dict[str, tuple[BatchLoss, ...]] = field(default_factory=dict)
    source_metrics: dict[str, float] = field(default_factory=dict)
    optimizer_metrics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class EvalEvent:
    """Read-only evaluation telemetry indexed by completed steps.

    step matches the checkpoint count: join EvalEvent.step to StepEvent.step + 1,
    since StepEvent.step is zero-based (step 9 joins evaluation/checkpoint 10).
    A standalone checkpoint without recorded training state uses step 0.

    cumulative_flops is the run total or None when unknown; 0.0 is known zero.
    wall_clock_seconds is elapsed run time in seconds. Metrics are finite scalars.
    """

    step: int
    metrics: dict[str, float]
    cumulative_flops: float | None = None
    wall_clock_seconds: float = 0.0
    schema_version: int = 1


@runtime_checkable
class Source(Protocol):
    """Generate examples only when called by LoopDriver; never own its store.

    Declare capabilities and a Pydantic config_schema on the implementation class.
    Use plain control state for reproducibility; trainable weights use snapshots.
    Optional determinism/version flags follow this module's getattr conventions.
    """

    capabilities: ClassVar[frozenset[Capability]]
    config_schema: ClassVar[type[BaseModel]]

    def generate(self, spec: GenerationSpec, *, seed: int) -> GenerationResult:
        """Generate a batch for the supplied seed without resolving store IDs.

        Returns:
            Examples with unique IDs/provenance and per-call token/FLOPs accounting.
            FLOPs None means unknown, while 0.0 means known zero work.
        """
        ...

    def state_dict(self) -> dict[str, Any]:
        """Return plain, JSON-safe control state sufficient to resume generation.

        Values must round-trip through dumps_plain/loads_plain; keep weights on disk.
        The driver serializes this mapping separately from TrainableSource.snapshot().
        """
        ...

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore control state previously returned by state_dict().

        Reject malformed state loudly. Framework weights are restored separately by
        the driver through TrainableSource.restore(), after control state loading.
        """
        ...


@runtime_checkable
class TrainableSource(Source, Protocol):
    """Source with driver-owned update calls and on-disk weight snapshots.

    Declare TRAINABLE in capabilities. snapshot()/restore() own framework weights
    and backend state on disk; state_dict()/load_state_dict() own plain control
    state. LoopDriver and TrainableSourceContractTests restore control state
    alongside the weight snapshot, loading control state first.
    """

    def update_weights(self, update: WeightUpdate) -> UpdateResult:
        """Apply driver-resolved examples and advantages; return per-call compute.

        Never resolve IDs or mutate caller-owned examples. None FLOPs means unknown,
        not a free update. Fail loudly on unsupported sampling or update contracts.
        """
        ...

    def snapshot(self, output_dir: Path) -> CheckpointRef:
        """Write restorable weights/backend state inside output_dir.

        Returns:
            A reference to an existing path within output_dir; metadata is plain.
            Do not put tensors in state_dict() or consume training RNG streams.
        """
        ...

    def restore(self, checkpoint: CheckpointRef) -> None:
        """Restore weights/backend state from a snapshot reference.

        Control state is restored separately through load_state_dict(). Fail loudly
        for missing or incompatible files. LoopDriver restores global RNG streams
        after all slot restore calls and observer startup.
        """
        ...


@runtime_checkable
class Learner(Protocol):
    """Evaluate, probe, or train with detached outputs and plugin-owned weights.

    evaluate() preserves training state. probe() always rolls back weights,
    optimizer, and control state, including on failure. train_step() persists
    updates. LoopConfig.learner_plan chooses the driver's verb. Honor requested
    measurements and HookSpec cleanup, even on failure. Do not retain store
    handles, expose tensors, or advance unrelated global RNG streams.
    """

    config_schema: ClassVar[type[BaseModel]]

    def evaluate(self, examples: tuple[Example, ...]) -> EvalResult:
        """Measure losses without changing learner state, module modes, or RNG."""
        ...

    def probe(
        self,
        examples: tuple[Example, ...],
        *,
        eval_batches: dict[str, tuple[tuple[Example, ...], ...]],
        request: ArtifactRequest,
        steps: int,
        seed: int,
        optimizer_init: RollbackOptimizerInit = RollbackOptimizerInit.CARRY,
    ) -> ProbeArtifacts:
        """Temporarily train for steps updates and always restore the starting state.

        Args:
            examples: Training batch resolved by the driver.
            eval_batches: Named, read-only evaluation batches, including any buffer.
            request: Measurement flags and isolated read-only hooks.
            steps: Number of learner updates, not a token count.
            seed: Seed for reproducible probe-local randomness.
            optimizer_init: Carry moments or use an isolated fresh optimizer.

        Returns:
            Detached measurements, actual update count, and FLOPs (None if unknown).
            All hook graphs and handles must be released before returning or raising.
        """
        ...

    def train_step(
        self,
        examples: tuple[Example, ...],
        *,
        eval_batches: dict[str, tuple[tuple[Example, ...], ...]],
        request: ArtifactRequest,
        steps: int,
        seed: int,
    ) -> ProbeArtifacts:
        """Persist updates and return the same measurements as probe().

        Run requested hooks before the final inner update. Clean up gradients,
        module modes, hooks, and graphs on every exit. Prior successful updates
        may remain if a later update fails; use probe() for guaranteed rollback.
        """
        ...

    def state_dict(self) -> dict[str, Any]:
        """Return persistable plain control state, with framework state in snapshots."""
        ...

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore validated plain control state without replacing framework weights."""
        ...

    def snapshot(self, output_dir: Path) -> CheckpointRef:
        """Persist weights and backend state needed to reproduce the next probe.

        Return an existing path inside output_dir; never expose framework tensors
        in the reference. Snapshot I/O must not change the training trajectory.
        """
        ...

    def restore(self, checkpoint: CheckpointRef) -> None:
        """Restore a prior snapshot, rejecting missing or incompatible state.

        LoopDriver restores global RNG streams last, after this method and all other
        checkpoint/startup I/O. Learner control state belongs in its snapshot.
        """
        ...


@runtime_checkable
class Signal(Protocol):
    """Pure measurement-to-reward mapping with no ownership of learner state.

    Declare config_schema. artifact_request() declares all required measurements;
    learner persistence is independent of the signal.
    """

    config_schema: ClassVar[type[BaseModel]]

    def artifact_request(self) -> ArtifactRequest:
        """Declare measurements and isolated hooks required to compute the signal."""
        ...

    def compute(self, artifacts: ProbeArtifacts, ctx: LoopContext) -> SignalResult:
        """Compute a finite scalar signal without mutating artifacts or context.

        Return only detached components/diagnostics. Equal inputs must yield equal
        outputs; missing required artifacts should fail loudly.
        """
        ...


@runtime_checkable
class Optimizer(Protocol):
    """Choose generation requests and ID-based updates without owning execution.

    Declare required_capabilities as an independent subset of source capabilities.
    Store replay-buffer IDs in plain control state, never duplicated payloads or
    store handles. Only LoopDriver generates, resolves IDs, and updates weights.
    """

    required_capabilities: ClassVar[frozenset[Capability]]
    config_schema: ClassVar[type[BaseModel]]

    def ask(self, ctx: LoopContext) -> GenerationSpec:
        """Choose the next generation spec from context and optimizer control state."""
        ...

    def tell(
        self,
        spec: GenerationSpec,
        generated_ids: tuple[str, ...],
        signal: SignalResult,
    ) -> UpdateDirective | None:
        """Consume the signal and persisted IDs in generation order.

        Returns:
            An ID-based update directive, or None to skip source training (known
            source_train_flops=0.0). Never call source operations or resolve IDs here.
        """
        ...

    def state_dict(self) -> dict[str, Any]:
        """Return plain, JSON-safe optimizer control state, including buffer IDs.

        No framework tensors or duplicated example payloads; use detached values
        supported by the plain codec for reproducible checkpoint restoration.
        """
        ...

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore control state and buffer IDs; reject malformed state loudly."""
        ...


@runtime_checkable
class RLEnvironment(Protocol):
    """Interactive plain-value observations/actions for environment-based training.

    Framework tensors remain inside the environment implementation. Declare a
    Pydantic config_schema and use explicit seeds for reset reproducibility.
    """

    config_schema: ClassVar[type[BaseModel]]

    def reset(self, *, seed: int) -> dict[str, Any]:
        """Reset the episode with the supplied seed and return a plain observation."""
        ...

    def step(
        self, action: dict[str, Any]
    ) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """Apply an action without exposing framework state.

        Returns:
            Next observation, scalar reward, episode-done flag, and plain info mapping.
        """
        ...


@runtime_checkable
class Trainer(Protocol):
    """Train from a persisted dataset or an interactive environment.

    Declare config_schema and reject unsupported target kinds loudly. Framework
    weights stay in checkpoint files, not boundary values.
    """

    config_schema: ClassVar[type[BaseModel]]

    def train(
        self, target: DatasetRef | RLEnvironment, output_dir: Path
    ) -> CheckpointRef:
        """Train on target, writing a restorable checkpoint beneath output_dir."""
        ...


@runtime_checkable
class Evaluator(Protocol):
    """Read a checkpoint and report named scalar metrics without changing weights.

    Declare config_schema; evaluation internals may use frameworks, but outputs
    contain only finite Python floats.
    """

    config_schema: ClassVar[type[BaseModel]]

    def evaluate(self, checkpoint: CheckpointRef) -> dict[str, float]:
        """Evaluate checkpoint files; return detached metrics or fail on bad input."""
        ...


@runtime_checkable
class Observer(Protocol):
    """Consume telemetry read-only; never control or perturb loop execution.

    Callbacks must preserve input values and random streams. Declare config_schema;
    resource cleanup belongs in on_run_end(), including exceptional run exits.
    """

    config_schema: ClassVar[type[BaseModel]]

    def on_run_start(self, manifest: dict[str, Any]) -> None:
        """Initialize telemetry from the manifest before stepping or resuming."""
        ...

    def on_step(self, event: StepEvent) -> None:
        """Consume one completed step, preserving None versus 0.0 FLOPs."""
        ...

    def on_eval(self, event: EvalEvent) -> None:
        """Consume evaluation metrics, preserving unknown cumulative FLOPs as None."""
        ...

    def on_run_end(self, summary: dict[str, Any]) -> None:
        """Release resources on success or error without mutating the summary."""
        ...
