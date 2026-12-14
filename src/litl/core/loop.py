"""Driver-owned slot execution, deterministic caching, and atomic checkpoints."""

import hashlib
import importlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from litl.core.budget import ComputeBudgetTracker
from litl.core.cache import (
    CachedGeneration,
    ContentAddressedCache,
    chain_trajectory_key,
    make_cache_key,
)
from litl.core.config import RecipeConfig, _assert_finite
from litl.core.errors import CapabilityMismatchError, RecipeValidationError
from litl.core.interfaces import (
    ArtifactRequest,
    CheckpointRef,
    Example,
    GenerationResult,
    GenerationSpec,
    Learner,
    LearnerPlan,
    LoopContext,
    Observer,
    Optimizer,
    ProbeArtifacts,
    Signal,
    Source,
    StepEvent,
    TrainableSource,
    UpdateResult,
    WeightUpdate,
)
from litl.core.observers import JsonlObserver
from litl.core.store import (
    ExampleStore,
    _atomic_write_bytes,
    _json_text,
    dumps_plain,
    loads_plain,
)

__all__ = [
    "LoopDriver",
    "RunSummary",
]


@dataclass(frozen=True)
class RunSummary:
    """Frozen cumulative run accounting and the last committed checkpoint path.

    completed_steps counts finished steps; learner_steps counts learner updates.
    Wall time is seconds excluding resume downtime. FLOPs None means unknown and
    0.0 means known zero. last_checkpoint=None means none was committed/restored;
    it may lag completed_steps. stop_reason names a budget bound or "error".
    """

    completed_steps: int
    stop_reason: str
    total_flops: float | None
    source_gen_flops: float | None
    source_train_flops: float | None
    learner_flops: float | None
    generated_tokens: int
    learner_steps: int
    wall_clock_seconds: float
    last_checkpoint: Path | None


def _hash(value: Any) -> str:
    return hashlib.sha256(dumps_plain(value, canonical=True).encode()).hexdigest()


def _example_content(example: Example) -> str:
    """Compare complete stored values without copying NumPy array padding."""
    provenance = example.provenance
    return dumps_plain(
        (
            example.id,
            example.payload,
            example.metadata,
            provenance.source,
            provenance.seed,
            None
            if provenance.sampling_params is None
            else asdict(provenance.sampling_params),
            provenance.metadata,
        ),
        canonical=True,
    )


def _recipe_differences(before: Any, after: Any, prefix: str = "") -> list[str]:
    """Describe changed JSON recipe fields with stable, actionable dot paths."""
    if isinstance(before, dict) and isinstance(after, dict):
        changes = []
        for key in sorted(before.keys() | after.keys()):
            path = f"{prefix}.{key}" if prefix else key
            if key not in before:
                changes.append(f"{path}: <missing> -> {after[key]!r}")
            elif key not in after:
                changes.append(f"{path}: {before[key]!r} -> <missing>")
            else:
                changes.extend(_recipe_differences(before[key], after[key], path))
        return changes
    if (
        isinstance(before, list)
        and isinstance(after, list)
        and len(before) == len(after)
    ):
        return [
            change
            for index, (old, new) in enumerate(zip(before, after, strict=True))
            for change in _recipe_differences(old, new, f"{prefix}.{index}")
        ]
    return (
        []
        if _json_text(before) == _json_text(after)
        else [f"{prefix}: {before!r} -> {after!r}"]
    )


def _capture_rng() -> dict[str, Any]:
    state = {"random": random.getstate(), "numpy": np.random.get_state(), "torch": None}
    if importlib.util.find_spec("torch") is not None:
        torch = importlib.import_module("torch")
        state["torch"] = torch.get_rng_state().numpy().copy()
    return state


def _restore_rng(state: dict[str, Any]) -> None:
    # Import and reconstruct optional framework state before restoring any stream.
    torch = None
    tensor = None
    if state["torch"] is not None:
        if importlib.util.find_spec("torch") is None:
            raise RecipeValidationError(
                "Checkpoint contains Torch RNG state; install torch to resume"
            )
        torch = importlib.import_module("torch")
        tensor = torch.from_numpy(state["torch"].copy())
    random.setstate(state["random"])
    np.random.set_state(state["numpy"])
    if torch is not None:
        torch.set_rng_state(tensor)


def _relative_snapshot(reference: CheckpointRef, staging: Path) -> dict[str, Any]:
    path = reference.path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"Slot snapshot did not write its checkpoint: {path}")
    if not path.is_relative_to(staging.resolve()):
        raise ValueError(
            f"Slot snapshot must stay inside checkpoint staging directory: {path}"
        )
    return {
        "path": path.relative_to(staging.resolve()).as_posix(),
        "metadata": dumps_plain(reference.metadata),
    }


def _snapshot_ref(state: dict[str, Any], checkpoint: Path) -> CheckpointRef:
    path = (checkpoint / state["path"]).resolve()
    if not path.is_relative_to(checkpoint.resolve()):
        raise ValueError("Slot snapshot path escapes its checkpoint directory")
    if not path.exists():
        raise FileNotFoundError(f"Missing slot checkpoint: {path}")
    return CheckpointRef(path, metadata=loads_plain(state["metadata"]))


class LoopDriver:
    """Sole owner of store ID resolution, source generation, and source updates.

    The exact per-step sequence (step is zero-based) is:
        1. Build LoopContext with seed=recipe.loop.seed + step.
        2. Call optimizer.ask(ctx).
        3. Resolve grouped evaluation requests, rejecting fixed-name collisions.
        4. Resolve generation cache, or source.generate then store.put_batch.
        5. Request signal artifacts; train_step or probe according to loop.learner_plan.
        6. Call signal.compute(artifacts, ctx).
        7. Call optimizer.tell(spec, generated_ids, signal).
        8. Resolve a directive into WeightUpdate and update a TrainableSource;
           None skips training and records known 0.0 source-training FLOPs.
        9. Record compute, tokens, learner steps, and elapsed seconds in budget.
        10. Emit StepEvent copies and periodic samples to built-in observers.
        11. Atomically checkpoint at the configured completed-step interval.

    Generation cache hits require all IDs in the current store view and replay
    cached post-generation source control state when available. Deterministic
    rollback probes may reuse artifacts; persistent updates always execute and
    chain trajectory_key. Two-phase plans measure first, then persist without
    evaluations or hooks, accounting for both sets of updates. Successful source
    updates independently chain
    source_trajectory_key, even with rollback probing. Both keys participate in
    generation configuration, preventing stale reuse across shared-cache runs.

    Cache keys and resume fingerprints resolve recipe params against runtime
    slot config_schema defaults, including for direct Python callers. Arbitrary
    mutated instance attributes are not introspected. Non-finite recipe values
    raise RecipeValidationError before run output is written.

    Checkpoints stage in sibling step_XXXXXX.tmp directories and commit by
    os.replace, with finally cleanup. state.json captures completed steps, both
    trajectory keys, resolved recipe fingerprint/hash, budget/store view,
    plain source/optimizer control state, Python/NumPy/optional Torch CPU RNG,
    and relative learner/source snapshots.
    Framework weights stay on disk; source snapshots exist only for trainable
    sources. Source load_state_dict() restores plain control state alongside
    restore() for on-disk weights, as in TrainableSourceContractTests. Snapshot
    I/O is bracketed by RNG capture/restoration.

    Resume preflights recipe compatibility, state/shard validity, and future
    checkpoint conflicts before mutation. It then restores views, control state,
    snapshots, and keys, rewinds JsonlObserver telemetry, calls on_run_start, and
    restores RNG last before further stepping. Store shards remain outside
    checkpoints and must remain available in the owning run's store. Only budget
    changes may continue a run: resume_fingerprint() excludes budget, while seed,
    slot, and plugin-parameter changes require a new run. Missing recipe
    fingerprints and conflicting future step_* checkpoints fail preflight.

    The CLI owns provenance: manifest.json remains the initial run manifest;
    continuations append to resume_history.jsonl and pass the original manifest
    to run(). A different --out without the owning store fails before creation.
    """

    def __init__(
        self,
        recipe: RecipeConfig,
        source: Source,
        learner: Learner,
        signal: Signal,
        optimizer: Optimizer,
        store: ExampleStore,
        cache: ContentAddressedCache,
        budget: ComputeBudgetTracker,
        run_dir: Path,
        observers: Sequence[Observer] = (),
        eval_batches: Mapping[
            str, tuple[Example, ...] | tuple[tuple[Example, ...], ...]
        ]
        | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Bind driver-owned components, evaluation batches, and a seconds clock.

        Observers are read-only consumers; fixed eval batches are copied as a mapping
        and extended by any optimizer-requested buffer. No stepping or I/O occurs here.
        """
        self.recipe = recipe
        self.source, self.learner = source, learner
        self.signal, self.optimizer = signal, optimizer
        self.store, self.cache, self.budget = store, cache, budget
        self.run_dir = Path(run_dir)
        self.observers = tuple(observers)
        self.eval_batches: dict[str, tuple[tuple[Example, ...], ...]] = {}
        for name, batches in (eval_batches or {}).items():
            if type(batches) is not tuple:
                raise ValueError(f"Fixed evaluation {name!r} must contain tuples")
            if all(isinstance(item, Example) for item in batches):
                # Preserve the flat fixed-batch API while accepting grouped input.
                flat = cast(tuple[Example, ...], batches)
                self.eval_batches[name] = (flat,) if flat else ()
            elif all(
                type(batch) is tuple
                and all(isinstance(item, Example) for item in batch)
                for batch in batches
            ):
                self.eval_batches[name] = cast(tuple[tuple[Example, ...], ...], batches)
            else:
                raise ValueError(f"Fixed evaluation {name!r} requires Example batches")
        self.clock = clock
        self.trajectory_key: str | None = None
        self.source_trajectory_key: str | None = None
        self.last_checkpoint: Path | None = None

    def _summary(self, reason: str) -> RunSummary:
        return RunSummary(
            completed_steps=self.budget.steps,
            stop_reason=reason,
            total_flops=self.budget.total_flops,
            source_gen_flops=self.budget.source_gen_flops,
            source_train_flops=self.budget.source_train_flops,
            learner_flops=self.budget.learner_flops,
            generated_tokens=self.budget.generated_tokens,
            learner_steps=self.budget.learner_steps,
            wall_clock_seconds=self.budget.wall_clock_seconds,
            last_checkpoint=self.last_checkpoint,
        )

    def _resolved_recipe(self) -> RecipeConfig:
        """Resolve source/learner/signal/optimizer schema defaults from recipe params.

        Direct Python callers get the same cache/resume identity protection;
        arbitrary instance attributes and mutations are not introspected.
        """
        data = self.recipe.model_dump(mode="python")
        try:
            _assert_finite(data, "recipe")
            for name, slot in (
                ("source", self.source),
                ("learner", self.learner),
                ("signal", self.signal),
                ("optimizer", self.optimizer),
            ):
                params = type(slot).config_schema.model_validate(data[name]["params"])
                _assert_finite(params, f"{name}.params")
                data[name]["params"] = params.model_dump(mode="json")
            return RecipeConfig.model_validate(data)
        except ValueError as exc:
            raise RecipeValidationError(f"Invalid runtime recipe: {exc}") from exc

    def run(
        self, *, resume_from: Path | None = None, manifest: dict[str, Any] | None = None
    ) -> RunSummary:
        """Execute until a budget is exhausted, optionally resuming a checkpoint.

        After preflight succeeds, observer startup precedes stepping and every
        observer's on_run_end runs in finally with a success/error summary.
        Rejected preflight calls no observers. Resume RNG restoration happens
        after all startup I/O. Plugin and observer errors propagate without fallback.

        Args:
            resume_from: Committed checkpoint directory, or None for current state.
            manifest: Read-only startup metadata; observers receive independent copies.

        Returns:
            Cumulative summary with the reached bound and last checkpoint, if any.

        Raises:
            CapabilityMismatchError: A directive or checkpoint needs a trainable source.
            RecipeValidationError: Resume state/recipe is incompatible, future
                checkpoints conflict, required files/Torch are absent, or unknown
                FLOPs meet a cap.
            ValueError: Runtime snapshot paths or accounting are invalid.
            KeyError: A requested store ID or required state field is missing.
            FileNotFoundError: Checkpoint files or referenced store shards are absent.
            FileExistsError: A scheduled checkpoint destination already exists.
        """
        # Rejected resumes must not create output or invoke observer cleanup.
        if resume_from is not None:
            self.preflight_resume(resume_from)
        else:
            self._resolved_recipe()
        summary: RunSummary | None = None
        try:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            rng = (
                self._load_checkpoint(resume_from) if resume_from is not None else None
            )
            for observer in self.observers:
                observer.on_run_start(
                    deepcopy(manifest) if manifest is not None else {}
                )
            if rng is not None:
                # All restoration, rewind, and observer startup I/O is complete.
                _restore_rng(rng)
            while not self.budget.is_exhausted():
                self._step(self.budget.steps)
            reason = self.budget.exhaustion_reason()
            assert reason is not None
            summary = self._summary(reason)
            return summary
        finally:
            if summary is None:
                summary = self._summary("error")
            # ExitStack still invokes every observer if one cleanup callback fails.
            with ExitStack() as cleanup:
                for observer in reversed(self.observers):
                    cleanup.callback(observer.on_run_end, asdict(summary))

    def _generate(
        self, spec: GenerationSpec, seed: int
    ) -> tuple[GenerationResult, tuple[str, ...]]:
        deterministic = getattr(self.source, "is_deterministic", True)
        key = make_cache_key(
            component_type=self.recipe.source.type,
            cache_version=getattr(self.source, "cache_version", "1"),
            canonical_config={
                "source": self._resolved_recipe().source.model_dump(mode="json"),
                "state": self.source.state_dict(),
                "trajectory_key": self.trajectory_key,
                "source_trajectory_key": self.source_trajectory_key,
            },
            input_hashes=(_hash(asdict(spec)),),
            seed=seed,
        )
        cached = self.cache.get_generation(key, is_deterministic=deterministic)
        if cached is not None and all(
            self.store.has_id(item) for item in cached.example_ids
        ):
            examples = self.store.get_by_ids(cached.example_ids)
            if cached.post_source_state is not None:
                self.source.load_state_dict(deepcopy(cached.post_source_state))
            return GenerationResult(
                examples, cached.generated_tokens, cached.flops, cached.metrics
            ), cached.example_ids
        result = self.source.generate(spec, seed=seed)
        generated_ids = tuple(example.id for example in result.examples)
        if any(type(item) is not str for item in generated_ids):
            raise TypeError("Example.id must be a string")
        if len(set(generated_ids)) != len(generated_ids):
            raise ValueError("Duplicate example IDs within generated batch")
        existing_ids = tuple(item for item in generated_ids if self.store.has_id(item))
        existing = (
            {example.id: example for example in self.store.get_by_ids(existing_ids)}
            if existing_ids
            else {}
        )
        for example in result.examples:
            if example.id in existing and _example_content(example) != _example_content(
                existing[example.id]
            ):
                raise ValueError(f"Conflicting generated example ID: {example.id!r}")
        # A cache bypass still executes generation and charges its logical work.
        # Identical stable IDs may already exist in a shared store from another run.
        self.store.put_batch(
            tuple(example for example in result.examples if example.id not in existing)
        )
        self.cache.put_generation(
            key,
            CachedGeneration(
                generated_ids,
                result.generated_tokens,
                result.flops,
                result.metrics,
                post_source_state=self.source.state_dict(),
            ),
            is_deterministic=deterministic,
        )
        return result, generated_ids

    def _learner_config(
        self,
        eval_batches: dict[str, tuple[tuple[Example, ...], ...]],
        request: ArtifactRequest,
    ) -> dict[str, Any]:
        return {
            "schema_version": 2,
            "learner": self._resolved_recipe().learner.model_dump(mode="json"),
            "steps": self.recipe.loop.probe_steps,
            "learner_plan": self.recipe.loop.learner_plan.value,
            "rollback_optimizer": self.recipe.loop.rollback_optimizer.value,
            "eval_hash": _hash(
                {
                    name: [[asdict(item) for item in batch] for batch in batches]
                    for name, batches in eval_batches.items()
                }
            ),
            "pre_eval_losses": request.pre_eval_losses,
            "post_eval_losses": request.post_eval_losses,
            "train_loss_curve": request.train_loss_curve,
        }

    def _persist(
        self,
        examples: tuple[Example, ...],
        eval_batches: dict[str, tuple[tuple[Example, ...], ...]],
        seed: int,
        request: ArtifactRequest,
    ) -> ProbeArtifacts:
        artifacts = self.learner.train_step(
            examples,
            eval_batches=eval_batches,
            request=request,
            steps=self.recipe.loop.probe_steps,
            seed=seed,
        )
        self.trajectory_key = chain_trajectory_key(
            self.trajectory_key,
            batch_hash=_hash([asdict(example) for example in examples]),
            learner_config_hash=_hash(self._learner_config(eval_batches, request)),
            cache_version=getattr(self.learner, "cache_version", "1"),
            seed=seed,
            hook_specs=request.hooks,
        )
        return artifacts

    def _probe(
        self,
        examples: tuple[Example, ...],
        eval_batches: dict[str, tuple[tuple[Example, ...], ...]],
        seed: int,
        request: ArtifactRequest,
    ) -> ProbeArtifacts:
        if self.recipe.loop.learner_plan is LearnerPlan.PERSISTENT:
            return self._persist(examples, eval_batches, seed, request)
        cacheable = self.recipe.loop.learner_plan is LearnerPlan.ROLLBACK
        deterministic = getattr(self.learner, "is_deterministic", True)
        key = make_cache_key(
            component_type=self.recipe.learner.type,
            cache_version=getattr(self.learner, "cache_version", "1"),
            canonical_config=self._learner_config(eval_batches, request),
            input_hashes=(_hash([asdict(example) for example in examples]),),
            seed=seed,
            hook_specs=request.hooks,
        )
        if cacheable:
            cached = self.cache.get_probe(key, is_deterministic=deterministic)
            if cached is not None:
                return cached
        artifacts = self.learner.probe(
            examples,
            eval_batches=eval_batches,
            steps=self.recipe.loop.probe_steps,
            seed=seed,
            request=request,
            optimizer_init=self.recipe.loop.rollback_optimizer,
        )
        if cacheable:
            self.cache.put_probe(key, artifacts, is_deterministic=deterministic)
        return artifacts

    def _step(self, step: int) -> None:
        started = self.clock()
        seed = self.recipe.loop.seed + step
        ctx = LoopContext(step=step, seed=seed)
        spec = self.optimizer.ask(ctx)
        collisions = self.eval_batches.keys() & spec.evals.keys()
        if collisions:
            raise ValueError(f"Evaluation group keys collide: {sorted(collisions)!r}")
        selected = getattr(self.signal, "eval_keys", None)
        available = self.eval_batches.keys() | spec.evals.keys()
        if selected is not None and (missing := set(selected) - available):
            raise RecipeValidationError(
                f"Missing selected evaluation keys: {sorted(missing)!r}; "
                f"available evaluation keys: {sorted(available)!r}"
            )
        eval_batches = dict(self.eval_batches)
        for name, evaluation in spec.evals.items():
            eval_batches[name] = tuple(
                self.store.get_by_ids(ids) for ids in evaluation.batches
            )
        result, generated_ids = self._generate(spec, seed)
        for name, evaluation in spec.evals.items():
            if evaluation.include_generated:
                eval_batches[name] += (result.examples,)
        plan = self.recipe.loop.learner_plan
        measure_seed = seed
        if plan is LearnerPlan.MEASURE_THEN_PERSIST:
            measure_seed = int(_hash((seed, "learner_measure"))[:16], 16)
        artifacts = self._probe(
            result.examples, eval_batches, measure_seed, self.signal.artifact_request()
        )
        measure_flops = 0.0 if plan is LearnerPlan.PERSISTENT else artifacts.flops
        update_flops = artifacts.flops if plan is LearnerPlan.PERSISTENT else 0.0
        persistent_steps = (
            artifacts.learner_steps if plan is LearnerPlan.PERSISTENT else 0
        )
        learner_steps = artifacts.learner_steps
        if plan is LearnerPlan.MEASURE_THEN_PERSIST:
            # Domain-separated deterministic 64-bit streams, guaranteed distinct.
            update_seed = measure_seed ^ (1 << 63)
            update_artifacts = self._persist(
                result.examples, {}, update_seed, ArtifactRequest()
            )
            update_flops = update_artifacts.flops
            persistent_steps = update_artifacts.learner_steps
            learner_steps += update_artifacts.learner_steps
        learner_flops = (
            None
            if measure_flops is None or update_flops is None
            else measure_flops + update_flops
        )
        signal = self.signal.compute(artifacts, ctx)
        directive = self.optimizer.tell(spec, generated_ids, signal)
        update_result = UpdateResult(flops=0.0)
        optimizer_metrics: dict[str, float] = {}
        metadata = directive.metadata if directive is not None else {}
        if directive is None:
            last_metrics = getattr(self.optimizer, "last_metrics", None)
            if last_metrics is not None:
                metadata = last_metrics()
        for key, value in metadata.items():
            if type(value) is not float:
                continue
            if not isinstance(key, str):
                raise ValueError(f"Optimizer metric key must be a string: {key!r}")
            if not math.isfinite(value):
                raise ValueError(
                    f"Optimizer metric {key!r} must be finite; got {value!r}"
                )
            optimizer_metrics[key] = value
        if directive is not None:
            if not isinstance(self.source, TrainableSource):
                raise CapabilityMismatchError(
                    "Optimizer returned an update directive for a non-trainable source"
                )
            source_seed = int(
                _hash((self.recipe.loop.seed, step, "source_update"))[:16], 16
            )
            used_seeds = {seed, measure_seed, measure_seed ^ (1 << 63)}
            while source_seed in used_seeds:
                source_seed = (source_seed + 1) % 2**64
            update = WeightUpdate(
                self.store.get_by_ids(directive.example_ids),
                directive.advantages,
                directive.metadata,
                seed=source_seed,
            )
            update_result = self.source.update_weights(update)
            self.source_trajectory_key = chain_trajectory_key(
                self.source_trajectory_key,
                batch_hash=_hash(
                    {
                        "example_ids": directive.example_ids,
                        "advantages": directive.advantages,
                        "metadata": directive.metadata,
                    }
                ),
                learner_config_hash=_hash(
                    self._resolved_recipe().source.model_dump(mode="json")
                ),
                cache_version=getattr(self.source, "cache_version", "1"),
                seed=source_seed,
            )
        elapsed = self.clock() - started
        self.budget.record_step(
            source_gen_flops=result.flops,
            source_train_flops=update_result.flops,
            learner_flops=learner_flops,
            generated_tokens=result.generated_tokens,
            learner_steps=learner_steps,
            step_wall_clock_seconds=elapsed,
        )
        event = StepEvent(
            step=step,
            spec_id=spec.id,
            signal=signal,
            generated_ids=generated_ids,
            source_gen_flops=result.flops,
            source_train_flops=update_result.flops,
            learner_flops=learner_flops,
            generated_tokens=result.generated_tokens,
            learner_steps=learner_steps,
            wall_clock_seconds=elapsed,
            measure_learner_flops=measure_flops,
            update_learner_flops=update_flops,
            persistent_learner_steps=persistent_steps,
            conditioning=spec.conditioning,
            pre_eval_losses=artifacts.pre_eval_losses,
            post_eval_losses=artifacts.post_eval_losses,
            source_metrics=result.metrics | update_result.metrics,
            optimizer_metrics=optimizer_metrics,
        )
        for observer in self.observers:
            observer.on_step(deepcopy(event))
        interval = self.recipe.loop.sample_log_every
        if interval is not None and (step + 1) % interval == 0:
            for observer in self.observers:
                if isinstance(observer, JsonlObserver):
                    observer.record_samples(step, result.examples, signal)
        if (step + 1) % self.recipe.loop.checkpoint_every == 0:
            self.last_checkpoint = self._save_checkpoint()

    def _save_checkpoint(self) -> Path:
        resolved = self._resolved_recipe()
        parent = self.run_dir / "checkpoints"
        parent.mkdir(parents=True, exist_ok=True)
        destination = parent / f"step_{self.budget.steps:06d}"
        staging = destination.with_name(destination.name + ".tmp")
        if destination.exists():
            raise FileExistsError(f"Checkpoint already exists: {destination}")
        rng = _capture_rng()
        try:
            if staging.exists():
                shutil.rmtree(staging)
            staging.mkdir()
            state = {
                "version": 2,
                "recipe_fingerprint": resolved.resume_fingerprint(),
                "recipe_canonical_hash": resolved.canonical_hash(),
                "completed_steps": self.budget.steps,
                "trajectory_key": self.trajectory_key,
                "source_trajectory_key": self.source_trajectory_key,
                "budget": self.budget.state_dict(),
                "store": self.store.state_dict(),
                "source_state": dumps_plain(self.source.state_dict()),
                "optimizer_state": dumps_plain(self.optimizer.state_dict()),
                "rng": dumps_plain(rng),
                "learner_snapshot": _relative_snapshot(
                    self.learner.snapshot(staging / "learner"), staging
                ),
                "source_snapshot": None,
            }
            if isinstance(self.source, TrainableSource):
                state["source_snapshot"] = _relative_snapshot(
                    self.source.snapshot(staging / "source"), staging
                )
            _atomic_write_bytes(staging / "state.json", _json_text(state).encode())
            os.replace(staging, destination)
            return destination
        finally:
            try:
                if staging.exists():
                    shutil.rmtree(staging)
            finally:
                # Snapshot serialization must not advance the training streams.
                _restore_rng(rng)

    def preflight_resume(self, checkpoint: Path) -> None:
        """Validate a continuation without changing slots, storage, or telemetry.

        The resolved resume_fingerprint() excludes only budget; seed, slot, or
        plugin-parameter changes require a new run. Checkpoints missing a recipe
        fingerprint are rejected. Referenced shards must exist in the owning
        run's store, and future step_* directories reject an older checkpoint
        before telemetry rewind. Neither this check nor CLI preflight creates a
        different --out destination lacking those shards.

        Raises:
            RecipeValidationError: State is malformed, the recipe is incompatible,
                shards/snapshots are missing, or future checkpoints conflict.
            CapabilityMismatchError: Trainable-source snapshot capability differs.
        """
        resolved = self._resolved_recipe()
        try:
            state = json.loads((checkpoint / "state.json").read_text())
            if type(state) is not dict or type(state.get("version")) is not int:
                raise ValueError("Loop checkpoint requires version=2")
            if state["version"] != 2:
                raise ValueError("Loop checkpoint requires version=2")
            _json_text(state)  # Reject non-standard NaN/Infinity JSON constants.
            completed = state["completed_steps"]
            if type(completed) is not int or completed < 0:
                raise ValueError(
                    "Checkpoint completed_steps must be a non-negative integer"
                )
            for name in ("trajectory_key", "source_trajectory_key"):
                if state[name] is not None and type(state[name]) is not str:
                    raise ValueError(f"Checkpoint {name} must be a string or None")
            for name in ("recipe_fingerprint", "recipe_canonical_hash"):
                if (
                    type(state.get(name)) is not str
                    or re.fullmatch(r"[0-9a-f]{64}", state[name]) is None
                ):
                    raise ValueError(f"Checkpoint requires a SHA-256 {name}")
            if state["recipe_fingerprint"] != resolved.resume_fingerprint():
                details = ""
                manifest_path = self.run_dir / "manifest.json"
                if manifest_path.is_file():
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if (
                        type(manifest) is not dict
                        or manifest.get("schema_version") != 1
                    ):
                        raise ValueError("original manifest requires schema_version=1")
                    _json_text(manifest)
                    original = RecipeConfig.model_validate(manifest.get("recipe"))
                    if manifest.get("canonical_hash") != original.canonical_hash():
                        raise ValueError("original manifest recipe/hash do not match")
                    if original.resume_fingerprint() != state["recipe_fingerprint"]:
                        raise ValueError("original manifest does not match checkpoint")
                    changes = _recipe_differences(
                        original.model_dump(mode="json", exclude={"budget"}),
                        resolved.model_dump(mode="json", exclude={"budget"}),
                    )
                    details = "; differences: " + "; ".join(changes)
                raise RecipeValidationError(
                    "Checkpoint recipe does not match the current resolved recipe; "
                    "non-budget changes require a new run" + details
                )
            if isinstance(self.source, TrainableSource) != (
                state["source_snapshot"] is not None
            ):
                raise CapabilityMismatchError(
                    "Checkpoint trainable source does not match the current source"
                )
            # Validate on a disposable tracker, never on the live budget.
            if type(state["budget"]) is not dict:
                raise ValueError("Checkpoint budget must be a mapping")
            checked_budget = ComputeBudgetTracker(resolved.budget, clock=lambda: 0.0)
            checked_budget.load_state_dict(state["budget"])
            if checked_budget.steps != completed:
                raise ValueError(
                    "Checkpoint completed_steps disagrees with budget steps"
                )
            for name in ("source_state", "optimizer_state", "rng"):
                if (
                    type(state[name]) is not str
                    or type(loads_plain(state[name])) is not dict
                ):
                    raise ValueError(f"Checkpoint {name} must encode a plain mapping")
            rng = loads_plain(state["rng"])
            if set(rng) != {"random", "numpy", "torch"}:
                raise ValueError("Checkpoint RNG requires random, numpy, and torch")
            random.Random().setstate(rng["random"])
            np.random.RandomState(0).set_state(rng["numpy"])
            if rng["torch"] is not None:
                tensor_state = rng["torch"]
                if (
                    type(tensor_state) is not np.ndarray
                    or tensor_state.dtype != np.dtype("uint8")
                    or tensor_state.ndim != 1
                ):
                    raise ValueError("Checkpoint Torch RNG must be a uint8 vector")
                if importlib.util.find_spec("torch") is None:
                    raise RecipeValidationError(
                        "Checkpoint contains Torch RNG state; install torch to resume"
                    )
                torch = importlib.import_module("torch")
                try:
                    torch.Generator(device="cpu").set_state(
                        torch.from_numpy(tensor_state.copy())
                    )
                except RuntimeError as exc:
                    raise RecipeValidationError(
                        f"Invalid checkpoint Torch RNG state: {exc}"
                    ) from exc
            for name in ("learner_snapshot", "source_snapshot"):
                snapshot = state[name]
                if name == "source_snapshot" and snapshot is None:
                    continue
                if type(snapshot) is not dict or type(snapshot.get("path")) is not str:
                    raise ValueError(f"Checkpoint {name} must contain a snapshot path")
                reference = _snapshot_ref(snapshot, checkpoint)
                if type(reference.metadata) is not dict:
                    raise ValueError(f"Checkpoint {name} metadata must be a mapping")
            try:
                self.store._validate_state(state["store"])
            except FileNotFoundError as exc:
                raise RecipeValidationError(
                    "Checkpoints are bound to their owning run directory's store; "
                    f"{exc}"
                ) from exc
            conflicts = sorted(
                candidate.name
                for candidate in (self.run_dir / "checkpoints").glob("step_*")
                if candidate.is_dir()
                and (match := re.fullmatch(r"step_(\d{6,})", candidate.name))
                and int(match.group(1)) > completed
            )
            if conflicts:
                raise RecipeValidationError(
                    "Cannot rewind over conflicting future checkpoints: "
                    + ", ".join(conflicts)
                    + "; resume the latest checkpoint or start a new run"
                )
        except (KeyError, TypeError, ValueError, FileNotFoundError) as exc:
            raise RecipeValidationError(
                f"Invalid checkpoint {checkpoint}: {exc}"
            ) from exc

    def _load_checkpoint(self, checkpoint: Path) -> dict[str, Any]:
        self.preflight_resume(checkpoint)
        state = json.loads((checkpoint / "state.json").read_text())
        completed = state["completed_steps"]
        trajectory = state["trajectory_key"]
        source_trajectory = state["source_trajectory_key"]
        learner_ref = _snapshot_ref(state["learner_snapshot"], checkpoint)
        source_snapshot = state["source_snapshot"]
        source_ref = (
            None
            if source_snapshot is None
            else _snapshot_ref(source_snapshot, checkpoint)
        )
        if isinstance(self.source, TrainableSource) != (source_ref is not None):
            raise CapabilityMismatchError(
                "Checkpoint trainable source does not match the current source"
            )
        self.store.load_state_dict(state["store"])
        self.budget.load_state_dict(state["budget"])
        self.source.load_state_dict(loads_plain(state["source_state"]))
        self.optimizer.load_state_dict(loads_plain(state["optimizer_state"]))
        self.learner.restore(learner_ref)
        if isinstance(self.source, TrainableSource) and source_ref is not None:
            self.source.restore(source_ref)
        self.trajectory_key = trajectory
        self.source_trajectory_key = source_trajectory
        self.last_checkpoint = checkpoint
        for observer in self.observers:
            if isinstance(observer, JsonlObserver):
                observer.rewind(completed)
        rng: dict[str, Any] = loads_plain(state["rng"])
        return rng
