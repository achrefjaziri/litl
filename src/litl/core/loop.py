"""Driver-owned slot execution, deterministic caching, and atomic checkpoints."""

import hashlib
import importlib
import importlib.util
import json
import os
import random
import shutil
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from litl.core.budget import ComputeBudgetTracker
from litl.core.cache import (
    CachedGeneration,
    ContentAddressedCache,
    chain_trajectory_key,
    make_cache_key,
)
from litl.core.config import RecipeConfig
from litl.core.errors import CapabilityMismatchError, RecipeValidationError
from litl.core.interfaces import (
    ArtifactRequest,
    CheckpointRef,
    Example,
    GenerationResult,
    GenerationSpec,
    Learner,
    LoopContext,
    Observer,
    Optimizer,
    ProbeArtifacts,
    ProbeMode,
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
        3. Resolve eval_example_ids and merge with fixed eval_batches["buffer"].
        4. Resolve generation cache, or source.generate then store.put_batch.
        5. Request signal artifacts and probe the learner (or reuse stateless cache).
        6. Call signal.compute(artifacts, ctx).
        7. Call optimizer.tell(spec, generated_ids, signal).
        8. Resolve a directive into WeightUpdate and update a TrainableSource;
           None skips training and records known 0.0 source-training FLOPs.
        9. Record compute, tokens, learner steps, and elapsed seconds in budget.
        10. Emit StepEvent copies and periodic samples to built-in observers.
        11. Atomically checkpoint at the configured completed-step interval.

    Generation cache hits require all IDs in the current store view. Deterministic
    STATELESS probes may reuse artifacts; STATEFUL probes always run and chain
    trajectory_key. Successful source updates independently chain
    source_trajectory_key, even with stateless learners. Both keys participate in
    generation configuration, preventing stale reuse across shared-cache runs.

    Checkpoints stage in sibling step_XXXXXX.tmp directories and commit by
    os.replace, with finally cleanup. state.json captures completed steps, both
    trajectory keys, budget/store view, plain source/optimizer control state,
    Python/NumPy/optional Torch CPU RNG, and relative learner/source snapshots.
    Framework weights stay on disk; source snapshots exist only for trainable
    sources. Snapshot I/O is bracketed by RNG capture/restoration.

    Resume restores views, control state, snapshots, and keys, rewinds JsonlObserver
    telemetry, calls on_run_start, then restores RNG last before further stepping.
    Store shards remain outside checkpoints and must remain available.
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
        eval_batches: dict[str, tuple[Example, ...]] | None = None,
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
        self.eval_batches = dict(eval_batches) if eval_batches is not None else {}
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

    def run(
        self, *, resume_from: Path | None = None, manifest: dict[str, Any] | None = None
    ) -> RunSummary:
        """Execute until a budget is exhausted, optionally resuming a checkpoint.

        Observer startup precedes stepping; every observer's on_run_end runs in finally
        with a success/error summary. Resume RNG restoration happens after all startup
        I/O. Plugin, observer, and unexpected errors propagate without fallback.

        Args:
            resume_from: Committed checkpoint directory, or None for current state.
            manifest: Read-only startup metadata; observers receive independent copies.

        Returns:
            Cumulative summary with the reached bound and last checkpoint, if any.

        Raises:
            CapabilityMismatchError: A directive or checkpoint needs a trainable source.
            RecipeValidationError: Unknown FLOPs meet a cap, or required Torch is
                absent.
            ValueError: Checkpoint state, snapshot paths, or accounting are invalid.
            KeyError: A requested store ID or required state field is missing.
            FileNotFoundError: Checkpoint files or referenced store shards are absent.
            FileExistsError: A scheduled checkpoint destination already exists.
        """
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
                "source": self.recipe.source.model_dump(mode="json"),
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
            return GenerationResult(
                examples, cached.generated_tokens, cached.flops, cached.metrics
            ), cached.example_ids
        result = self.source.generate(spec, seed=seed)
        generated_ids = self.store.put_batch(result.examples)
        self.cache.put_generation(
            key,
            CachedGeneration(
                generated_ids, result.generated_tokens, result.flops, result.metrics
            ),
            is_deterministic=deterministic,
        )
        return result, generated_ids

    def _probe(
        self,
        examples: tuple[Example, ...],
        eval_batches: dict[str, tuple[Example, ...]],
        seed: int,
        request: ArtifactRequest,
    ) -> ProbeArtifacts:
        batch_hash = _hash([asdict(example) for example in examples])
        eval_hash = _hash(
            {
                name: [asdict(item) for item in batch]
                for name, batch in eval_batches.items()
            }
        )
        config = {
            "learner": self.recipe.learner.model_dump(mode="json"),
            "steps": self.recipe.loop.probe_steps,
            "mode": self.learner.mode.value,
            "eval_hash": eval_hash,
            "pre_eval_losses": request.pre_eval_losses,
            "post_eval_losses": request.post_eval_losses,
            "train_loss_curve": request.train_loss_curve,
        }
        version = getattr(self.learner, "cache_version", "1")
        if self.learner.mode == ProbeMode.STATEFUL:
            # Cached artifacts cannot substitute for a persistent weight transition.
            artifacts = self.learner.probe(
                examples,
                eval_batches=eval_batches,
                steps=self.recipe.loop.probe_steps,
                seed=seed,
                request=request,
            )
            self.trajectory_key = chain_trajectory_key(
                self.trajectory_key,
                batch_hash=batch_hash,
                learner_config_hash=_hash(config),
                cache_version=version,
                seed=seed,
                hook_specs=request.hooks,
            )
            return artifacts
        deterministic = getattr(self.learner, "is_deterministic", True)
        key = make_cache_key(
            component_type=self.recipe.learner.type,
            cache_version=version,
            canonical_config=config,
            input_hashes=(batch_hash,),
            seed=seed,
            hook_specs=request.hooks,
        )
        cached = self.cache.get_probe(key, is_deterministic=deterministic)
        if cached is not None:
            return cached
        artifacts = self.learner.probe(
            examples,
            eval_batches=eval_batches,
            steps=self.recipe.loop.probe_steps,
            seed=seed,
            request=request,
        )
        self.cache.put_probe(key, artifacts, is_deterministic=deterministic)
        return artifacts

    def _step(self, step: int) -> None:
        started = self.clock()
        seed = self.recipe.loop.seed + step
        ctx = LoopContext(step=step, seed=seed)
        spec = self.optimizer.ask(ctx)
        eval_batches = dict(self.eval_batches)
        if spec.eval_example_ids:
            buffer = self.store.get_by_ids(spec.eval_example_ids)
            eval_batches["buffer"] = eval_batches.get("buffer", ()) + buffer
        result, generated_ids = self._generate(spec, seed)
        artifacts = self._probe(
            result.examples, eval_batches, seed, self.signal.artifact_request()
        )
        signal = self.signal.compute(artifacts, ctx)
        directive = self.optimizer.tell(spec, generated_ids, signal)
        update_result = UpdateResult(flops=0.0)
        if directive is not None:
            if not isinstance(self.source, TrainableSource):
                raise CapabilityMismatchError(
                    "Optimizer returned an update directive for a non-trainable source"
                )
            update = WeightUpdate(
                self.store.get_by_ids(directive.example_ids),
                directive.advantages,
                directive.metadata,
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
                learner_config_hash=_hash(self.recipe.source.model_dump(mode="json")),
                cache_version=getattr(self.source, "cache_version", "1"),
                seed=seed,
            )
        elapsed = self.clock() - started
        self.budget.record_step(
            source_gen_flops=result.flops,
            source_train_flops=update_result.flops,
            learner_flops=artifacts.flops,
            generated_tokens=result.generated_tokens,
            learner_steps=artifacts.learner_steps,
            step_wall_clock_seconds=elapsed,
        )
        event = StepEvent(
            step=step,
            spec_id=spec.id,
            signal=signal,
            generated_ids=generated_ids,
            source_gen_flops=result.flops,
            source_train_flops=update_result.flops,
            learner_flops=artifacts.flops,
            generated_tokens=result.generated_tokens,
            learner_steps=artifacts.learner_steps,
            wall_clock_seconds=elapsed,
            conditioning=spec.conditioning,
            pre_eval_losses=artifacts.pre_eval_losses,
            post_eval_losses=artifacts.post_eval_losses,
            source_metrics=result.metrics | update_result.metrics,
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
                "version": 1,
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

    def _load_checkpoint(self, checkpoint: Path) -> dict[str, Any]:
        state = json.loads((checkpoint / "state.json").read_text())
        if not isinstance(state, dict) or state.get("version") != 1:
            raise ValueError("Loop checkpoint requires version=1")
        completed = state["completed_steps"]
        if type(completed) is not int or completed < 0:
            raise ValueError(
                "Checkpoint completed_steps must be a non-negative integer"
            )
        if state["budget"]["steps"] != completed:
            raise ValueError("Checkpoint completed_steps disagrees with budget steps")
        trajectory = state["trajectory_key"]
        if trajectory is not None and not isinstance(trajectory, str):
            raise ValueError("Checkpoint trajectory_key must be a string or None")
        source_trajectory = state["source_trajectory_key"]
        if source_trajectory is not None and not isinstance(source_trajectory, str):
            raise ValueError(
                "Checkpoint source_trajectory_key must be a string or None"
            )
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
