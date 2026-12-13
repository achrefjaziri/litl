"""Lightweight argparse entry point; runtime dependencies load after parsing."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

if TYPE_CHECKING:
    from pydantic import BaseModel

    from litl.core.registry import PluginRegistry


__all__ = [
    "main",
]


def _instantiate(cls: type[Any], params: BaseModel) -> Any:
    factory = getattr(cls, "from_config", None)
    if factory is not None:
        return factory(params)
    return cls(**{name: getattr(params, name) for name in type(params).model_fields})


def _resume_checkpoint(path: Path) -> Path:
    if (path / "state.json").is_file():
        return path
    candidates = []
    for candidate in (path / "checkpoints").glob("step_*"):
        match = re.fullmatch(r"step_(\d+)", candidate.name)
        if match and candidate.is_dir() and (candidate / "state.json").is_file():
            candidates.append((int(match.group(1)), candidate))
    if not candidates:
        raise FileNotFoundError(
            f"No completed checkpoints found in resume directory: {path}"
        )
    return max(candidates)[1]


def _search(args: argparse.Namespace, registry: PluginRegistry) -> int:
    from litl.core.budget import ComputeBudgetTracker
    from litl.core.cache import ContentAddressedCache
    from litl.core.config import RecipeConfig, load_recipe
    from litl.core.errors import RecipeValidationError
    from litl.core.interfaces import Learner, Observer, Optimizer, Signal, Source
    from litl.core.loop import LoopDriver, _recipe_differences
    from litl.core.manifest import _git_state, write_manifest
    from litl.core.observers import JsonlObserver
    from litl.core.registry import SlotKind
    from litl.core.store import ExampleStore, _json_text

    validated = load_recipe(args.recipe, overrides=args.overrides, registry=registry)
    recipe = validated.resolved_recipe()
    checkpoint = _resume_checkpoint(args.resume) if args.resume is not None else None
    run_dir: Path = (
        args.out
        if args.out is not None
        else checkpoint.parent.parent
        if checkpoint is not None
        else Path("runs") / uuid4().hex
    )
    if checkpoint is None and run_dir.exists():
        if not run_dir.is_dir() or any(run_dir.iterdir()):
            raise RecipeValidationError(
                f"Output path {str(run_dir)!r} must be a missing or empty directory; "
                "choose a new --out directory or pass --resume"
            )
    source: Source = _instantiate(
        registry.get(SlotKind.SOURCE, recipe.source.type), validated.source_params
    )
    learner: Learner = _instantiate(
        registry.get(SlotKind.LEARNER, recipe.learner.type), validated.learner_params
    )
    signal: Signal = _instantiate(
        registry.get(SlotKind.SIGNAL, recipe.signal.type), validated.signal_params
    )
    optimizer: Optimizer = _instantiate(
        registry.get(SlotKind.OPTIMIZER, recipe.optimizer.type),
        validated.optimizer_params,
    )
    try:
        store = ExampleStore(run_dir / "store", initialize=False)
    except FileNotFoundError as exc:
        if checkpoint is None:
            raise
        raise RecipeValidationError(
            f"Checkpoints are bound to their owning run directory's store; {exc}"
        ) from exc
    driver = LoopDriver(
        recipe=recipe,
        source=source,
        learner=learner,
        signal=signal,
        optimizer=optimizer,
        store=store,
        cache=ContentAddressedCache(run_dir / "cache", initialize=False),
        budget=ComputeBudgetTracker(recipe.budget),
        run_dir=run_dir,
    )
    manifest: dict[str, Any]
    resume_record: str | None = None
    if checkpoint is not None:
        driver.preflight_resume(checkpoint)
        manifest_path = run_dir / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if type(manifest) is not dict or manifest.get("schema_version") != 1:
                raise ValueError("original manifest requires schema_version=1")
            _json_text(manifest)
            original_recipe = RecipeConfig.model_validate(manifest.get("recipe"))
            if manifest.get("canonical_hash") != original_recipe.canonical_hash():
                raise ValueError("original manifest recipe/hash do not match")
            if original_recipe.resume_fingerprint() != recipe.resume_fingerprint():
                differences = _recipe_differences(
                    original_recipe.model_dump(mode="json", exclude={"budget"}),
                    recipe.model_dump(mode="json", exclude={"budget"}),
                )
                raise ValueError(
                    "original manifest has an incompatible recipe; differences: "
                    + "; ".join(differences)
                )
        except (FileNotFoundError, TypeError, ValueError) as exc:
            raise RecipeValidationError(
                f"Cannot resume without a valid original manifest at {manifest_path}: "
                f"{exc}"
            ) from exc
        args.last_checkpoint = checkpoint
        resume_record = _json_text(
            {
                "resumed_from": str(checkpoint),
                "canonical_hash": recipe.canonical_hash(),
                "budget": recipe.budget.model_dump(mode="json"),
                "git": _git_state(Path.cwd()),
            }
        )

    # Construct observers and enable storage only after resume checks pass.
    observers: list[Observer] = [
        JsonlObserver(run_dir, sample_log_every=recipe.loop.sample_log_every)
    ]
    for slot, params in zip(recipe.observers, validated.observer_params, strict=True):
        observers.append(
            _instantiate(registry.get(SlotKind.OBSERVER, slot.type), params)
        )
    driver.observers = tuple(observers)
    driver.store = ExampleStore(run_dir / "store")
    driver.cache = ContentAddressedCache(run_dir / "cache")
    if checkpoint is None:
        manifest = write_manifest(run_dir, recipe)
    else:
        assert resume_record is not None
        with (run_dir / "resume_history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(resume_record + "\n")
    try:
        summary = driver.run(resume_from=checkpoint, manifest=manifest)
    finally:
        # main() owns the CLI interruption message; the driver owns checkpoints.
        args.last_checkpoint = driver.last_checkpoint or checkpoint
    message = (
        f"litl: completed {summary.completed_steps} steps; "
        f"stop_reason={summary.stop_reason}; run={run_dir}; "
        f"last_checkpoint={summary.last_checkpoint}"
    )
    print(" ".join(message.splitlines()))
    return 0


def _eval_targets(target: Path) -> list[tuple[Path, int, float | None, float]]:
    """Resolve completed checkpoints and their recorded training budgets."""
    import math

    from litl.core.errors import RecipeValidationError

    if not target.is_dir():
        raise FileNotFoundError(f"Evaluation target is not a directory: {target}")
    if (target / "checkpoints").is_dir():
        candidates = sorted(
            (
                path
                for path in (target / "checkpoints").iterdir()
                if re.fullmatch(r"step_\d{6,}", path.name)
                and path.is_dir()
                and (path / "state.json").is_file()
            ),
            key=lambda path: int(path.name.removeprefix("step_")),
        )
        if not candidates:
            raise FileNotFoundError(f"No completed checkpoints in {target}")
    else:
        candidates = [target]
    results: list[tuple[Path, int, float | None, float]] = []
    for path in candidates:
        state_path = path / "state.json"
        if path.name == "hf" and path.parent.name == "learner":
            state_path = path.parent.parent / "state.json"
        if not state_path.is_file():
            results.append((path, 0, None, 0.0))
            continue
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if not isinstance(state, dict) or state.get("version") != 2:
                raise ValueError("requires checkpoint state version 2")
            step = state.get("completed_steps")
            if type(step) is not int or step < 0:
                raise ValueError("completed_steps must be a nonnegative integer")
            match = re.fullmatch(r"step_(\d{6,})", state_path.parent.name)
            if match and int(match[1]) != step:
                raise ValueError("completed_steps disagrees with checkpoint directory")
            budget = state.get("budget")
            if not isinstance(budget, dict):
                raise ValueError("requires a recorded budget mapping")
            flops: float | None = 0.0
            for name in ("source_gen_flops", "source_train_flops", "learner_flops"):
                if name not in budget:
                    raise ValueError(f"budget is missing {name}")
                value = budget[name]
                if value is not None and (
                    type(value) not in (int, float)
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ValueError(
                        f"budget {name} must be finite, nonnegative or null"
                    )
                flops = None if flops is None or value is None else flops + value
            seconds = budget.get("wall_clock_seconds")
            if (
                not isinstance(seconds, (int, float))
                or isinstance(seconds, bool)
                or not math.isfinite(seconds)
                or seconds < 0
            ):
                raise ValueError("budget wall_clock_seconds must be finite/nonnegative")
            if flops is not None and not math.isfinite(flops):
                raise ValueError("summed checkpoint FLOPs must be finite")
            results.append((path, step, flops, float(seconds)))
        except ValueError as exc:
            raise RecipeValidationError(
                f"Invalid checkpoint state {state_path}: {exc}"
            ) from exc
    return results


def _eval(args: argparse.Namespace, registry: PluginRegistry) -> int:
    """Validate parameters, then atomically publish events and provenance files."""
    import hashlib
    import math
    import os
    import tempfile
    from dataclasses import asdict

    import yaml

    from litl.core.config import _apply_override, _assert_finite
    from litl.core.errors import RecipeValidationError
    from litl.core.interfaces import CheckpointRef, EvalEvent, Evaluator
    from litl.core.registry import SlotKind
    from litl.core.store import _atomic_file, _json_text

    try:
        data = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise RecipeValidationError(
            f"Invalid evaluator YAML at {args.config}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise RecipeValidationError("Evaluator config must be a flat parameter mapping")
    for override in args.overrides:
        _apply_override(data, override)
    plugin = registry.get(SlotKind.EVALUATOR, args.type)
    try:
        _assert_finite(data, "evaluator")
        params = plugin.config_schema.model_validate(data)
        _assert_finite(params, "evaluator")
    except ValueError as exc:
        raise RecipeValidationError(f"Invalid evaluator config: {exc}") from exc
    targets = _eval_targets(args.target)
    provenance: dict[str, Any] | None = None
    if args.out is not None:
        resolved_config = params.model_dump(mode="json")
        dataset_sha256 = None
        dataset_path = resolved_config.get("dataset_path")
        if isinstance(dataset_path, str) and Path(dataset_path).is_file():
            with Path(dataset_path).open("rb") as dataset:
                dataset_sha256 = hashlib.file_digest(dataset, "sha256").hexdigest()
        provenance = {
            "schema_version": 1,
            "target": str(args.target),
            "evaluator_type": args.type,
            "resolved_config": resolved_config,
            "config_sha256": hashlib.sha256(
                _json_text(resolved_config).encode("utf-8")
            ).hexdigest(),
            "dataset_sha256": dataset_sha256,
            "checkpoints": [
                {"path": str(path), "step": step} for path, step, _, _ in targets
            ],
        }
    evaluator: Evaluator = _instantiate(plugin, params)
    stream = sys.stdout
    temporary: Path | None = None
    try:
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            stream = tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=args.out.parent,
                prefix=f".{args.out.name}.",
                suffix=".tmp",
                delete=False,
            )
            temporary = Path(stream.name)
        for path, step, flops, seconds in targets:
            try:
                metrics = evaluator.evaluate(CheckpointRef(path))
                if type(metrics) is not dict or any(
                    type(key) is not str
                    or type(value) is not float
                    or not math.isfinite(value)
                    for key, value in metrics.items()
                ):
                    raise ValueError(
                        "Evaluator metrics must be a finite Python float dict"
                    )
            except ValueError as exc:
                raise RecipeValidationError(f"Cannot evaluate {path}: {exc}") from exc
            event = EvalEvent(
                step=step,
                metrics=metrics,
                cumulative_flops=flops,
                wall_clock_seconds=seconds,
            )
            stream.write(
                json.dumps({"event_type": "eval", **asdict(event)}, allow_nan=False)
                + "\n"
            )
            stream.flush()
        if temporary is not None:
            os.fsync(stream.fileno())
            stream.close()
            assert provenance is not None
            sidecar = args.out.with_name(args.out.name + ".provenance.json")
            with _atomic_file(sidecar) as staged_provenance:
                staged_provenance.write_text(_json_text(provenance), encoding="utf-8")
                # Both complete files are staged before either name is published.
                # Each replacement is atomic; the pair is not a filesystem transaction.
                os.replace(temporary, args.out)
    finally:
        if temporary is not None:
            try:
                stream.close()
            finally:
                temporary.unlink(missing_ok=True)
    return 0


def main(
    argv: Sequence[str] | None = None, *, registry: PluginRegistry | None = None
) -> int:
    """Run/resume a search recipe or evaluate saved checkpoints.

    Uses typed plugin parameters (from_config when present, otherwise keyword
    fields) and always attaches built-in JSONL telemetry. --resume accepts a
    checkpoint or the latest completed checkpoint under a run directory. Without
    --out, resume writes to the checkpoint's owning run; new runs use runs/<uuid>.
    Core and runtime dependencies load only after successful argument parsing.

    Manifests use schema-resolved plugin defaults. Non-finite recipe values fail
    validation with RecipeValidationError before any run output is written.
    Resume permits budget-only changes; seed, slot, or parameter changes require
    a new run. Preflight rejects missing recipe fingerprints, missing owning
    store shards (including a different --out), and conflicting future step_*
    checkpoints before creating output or rewinding telemetry.

    Fresh --out paths must be missing or empty directories; reject existing data
    before constructing slots or writing files.
    manifest.json is immutable after initial creation. Continuations append
    resumed_from, canonical_hash, budget, and git state to resume_history.jsonl
    and pass the original manifest to observers.

    Args:
        argv: Arguments excluding the executable; None reads sys.argv[1:].
        registry: Plugin registry for recipe validation and construction; None
            resolves the default registry after argument parsing.

    Returns:
        0 on success; 1 after printing LitlError or FileNotFoundError on one
        stderr line; 130 on KeyboardInterrupt with the last search checkpoint.
        Unexpected exceptions are not caught.

    Raises:
        SystemExit: argparse handles --help (0) and invalid command syntax (2).
    """
    parser = argparse.ArgumentParser(
        prog="litl", description="Learner-in-the-loop synthetic data search"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    search = commands.add_parser("search", help="Run or resume a search recipe")
    search.add_argument("recipe", type=Path, help="Recipe YAML file")
    search.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="k=v",
        help="Override a recipe field (repeatable)",
    )
    search.add_argument("--out", type=Path, help="Output run directory")
    search.add_argument(
        "--resume", type=Path, help="Checkpoint directory or owning run directory"
    )
    evaluate = commands.add_parser("eval", help="Evaluate saved learner checkpoints")
    evaluate.add_argument("target", type=Path, help="Run or checkpoint directory")
    evaluate.add_argument(
        "--config", type=Path, required=True, help="Evaluator YAML parameters"
    )
    evaluate.add_argument("--type", default="hf_perplexity", help="Evaluator plugin")
    evaluate.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="k=v",
        help="Override an evaluator parameter (repeatable)",
    )
    evaluate.add_argument(
        "--out", type=Path, help="Atomic JSONL output (default: stdout)"
    )
    args = parser.parse_args(argv)
    args.last_checkpoint = None
    from litl.core.errors import LitlError
    from litl.core.registry import default_registry

    if registry is None:
        registry = default_registry
    try:
        if args.command == "eval":
            return _eval(args, registry)
        return _search(args, registry)
    except (LitlError, FileNotFoundError) as exc:
        message = " ".join(str(exc).splitlines())
        print(f"litl: {message}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        message = (
            f"litl: interrupted; last committed checkpoint: {args.last_checkpoint}"
            if args.command == "search"
            else "litl: evaluation interrupted"
        )
        print(" ".join(message.splitlines()), file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
