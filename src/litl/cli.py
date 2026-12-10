"""Lightweight argparse entry point; runtime dependencies load only for search."""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from litl.core.errors import LitlError
from litl.core.registry import PluginRegistry, SlotKind, default_registry

if TYPE_CHECKING:
    from pydantic import BaseModel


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
    from litl.core.config import load_recipe
    from litl.core.interfaces import Learner, Observer, Optimizer, Signal, Source
    from litl.core.loop import LoopDriver
    from litl.core.manifest import write_manifest
    from litl.core.observers import JsonlObserver
    from litl.core.store import ExampleStore

    validated = load_recipe(args.recipe, overrides=args.overrides, registry=registry)
    recipe = validated.recipe
    checkpoint = _resume_checkpoint(args.resume) if args.resume is not None else None
    run_dir: Path = (
        args.out
        if args.out is not None
        else checkpoint.parent.parent
        if checkpoint is not None
        else Path("runs") / uuid4().hex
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
    observers: list[Observer] = [
        JsonlObserver(run_dir, sample_log_every=recipe.loop.sample_log_every)
    ]
    for slot, params in zip(recipe.observers, validated.observer_params, strict=True):
        observers.append(
            _instantiate(registry.get(SlotKind.OBSERVER, slot.type), params)
        )
    store = ExampleStore(run_dir / "store")
    cache = ContentAddressedCache(run_dir / "cache")
    budget = ComputeBudgetTracker(recipe.budget)
    manifest = write_manifest(run_dir, recipe)
    driver = LoopDriver(
        recipe=recipe,
        source=source,
        learner=learner,
        signal=signal,
        optimizer=optimizer,
        store=store,
        cache=cache,
        budget=budget,
        run_dir=run_dir,
        observers=observers,
    )
    driver.run(resume_from=checkpoint, manifest=manifest)
    return 0


def main(
    argv: Sequence[str] | None = None, *, registry: PluginRegistry = default_registry
) -> int:
    """Parse search arguments and run/resume a validated recipe.

    Uses typed plugin parameters (from_config when present, otherwise keyword
    fields) and always attaches built-in JSONL telemetry. --resume accepts a
    checkpoint or the latest completed checkpoint under a run directory. Without
    --out, resume writes to the checkpoint's owning run; new runs use runs/<uuid>.
    Runtime storage/execution dependencies load only after argument parsing.

    Args:
        argv: Arguments excluding the executable; None reads sys.argv[1:].
        registry: Plugin registry for recipe validation and construction.

    Returns:
        0 on success; 1 after printing LitlError or FileNotFoundError to stderr.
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
    try:
        return _search(args, registry)
    except (LitlError, FileNotFoundError) as exc:
        print(f"litl: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
