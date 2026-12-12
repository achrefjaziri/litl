"""Lightweight argparse entry point; runtime dependencies load only for search."""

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
    from litl.core.loop import LoopDriver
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
                raise ValueError("original manifest has an incompatible recipe")
        except (FileNotFoundError, TypeError, ValueError) as exc:
            raise RecipeValidationError(
                f"Cannot resume without a valid original manifest at {manifest_path}: "
                f"{exc}"
            ) from exc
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
    driver.run(resume_from=checkpoint, manifest=manifest)
    return 0


def main(
    argv: Sequence[str] | None = None, *, registry: PluginRegistry | None = None
) -> int:
    """Parse search arguments and run/resume a validated recipe.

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
        stderr line.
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
    args = parser.parse_args(argv)
    from litl.core.errors import LitlError
    from litl.core.registry import default_registry

    if registry is None:
        registry = default_registry
    try:
        return _search(args, registry)
    except (LitlError, FileNotFoundError) as exc:
        message = " ".join(str(exc).splitlines())
        print(f"litl: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
