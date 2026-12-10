"""Atomic run provenance without loading plugins or optional frameworks."""

from __future__ import annotations

import math
import os
import platform
import shutil
import subprocess
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

from litl import __version__
from litl.core.registry import SlotKind

if TYPE_CHECKING:
    from litl.core.config import RecipeConfig


__all__ = [
    "write_manifest",
]


def _git_state(directory: Path) -> dict[str, Any]:
    unavailable = {"available": False, "sha": None, "dirty": None, "diff": None}
    executable = shutil.which("git")
    if executable is None:
        return unavailable
    environment = dict(os.environ, LC_ALL="C")

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [executable, *args],
            cwd=directory,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

    probe = git("rev-parse", "--is-inside-work-tree")
    if probe.returncode == 128 and "not a git repository" in probe.stderr:
        return unavailable
    probe.check_returncode()
    if probe.stdout.strip() == "false":
        # A bare repository has no working tree or working-tree diff to record.
        return unavailable

    head = git("rev-parse", "--verify", "--quiet", "HEAD")
    if head.returncode == 1:
        sha = None  # An initialized repository can have an unborn HEAD.
    else:
        head.check_returncode()
        sha = head.stdout.strip()
    status = git("status", "--porcelain", "--untracked-files=normal")
    status.check_returncode()
    diff_args = ("diff", "--no-ext-diff", "--no-textconv", "--binary")
    diff = git(*diff_args, "HEAD", "--") if sha is not None else git(*diff_args, "--")
    diff.check_returncode()
    diff_text = diff.stdout
    if sha is None:
        staged = git(*diff_args, "--cached", "--")
        staged.check_returncode()
        diff_text += staged.stdout
    return {
        "available": True,
        "sha": sha,
        "dirty": bool(status.stdout),
        "diff": diff_text,
    }


def _plugins() -> dict[str, list[dict[str, str | None]]]:
    result: dict[str, list[dict[str, str | None]]] = {}
    for kind in SlotKind:
        entries = metadata.entry_points(group=kind.entrypoint_group)
        result[kind.value] = [
            {
                "name": entry.name,
                "value": entry.value,
                "package": entry.dist.metadata["Name"]
                if entry.dist is not None
                else None,
                "version": entry.dist.version if entry.dist is not None else None,
            }
            for entry in sorted(entries, key=lambda item: (item.name, item.value))
        ]
    return result


def _require_finite(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Manifest recipe must contain only finite numeric values")
    if isinstance(value, dict):
        for key, item in value.items():
            _require_finite(key)
            _require_finite(item)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            _require_finite(item)


def write_manifest(
    run_dir: Path, recipe: RecipeConfig, *, git_dir: Path | None = None
) -> dict[str, Any]:
    """Atomically write manifest.json and return the recorded provenance mapping.

    Records schema version 1, resolved recipe/hash/seed, Python/litl versions, git
    state, and sorted installed entry-point metadata without calling ep.load().
    Unavailable git/worktrees have explicit null sha/dirty/diff. Untracked files
    mark a tree dirty but are not included in git diff contents.

    Args:
        run_dir: Output directory, created if needed; assumes a single writer.
        recipe: Resolved configuration, with only finite numeric values.
        git_dir: Working tree to inspect; None uses the current directory.

    Returns:
        JSON-compatible manifest identical to the atomically replaced file.

    Raises:
        ValueError: Recipe numbers are non-finite or JSON cannot represent a value.
        TypeError: A value is not JSON serializable.
        subprocess.CalledProcessError: Git fails for reasons other than an absent
            working tree or unborn HEAD.
        OSError: Git execution or file replacement fails; .tmp files are cleaned.
    """
    from litl.core.store import _atomic_write_bytes, _json_text

    # Pydantic JSON mode can replace NaN/Infinity with null before allow_nan=False
    # sees them. Reject those values while their original numeric types remain.
    _require_finite(recipe.model_dump(mode="python"))
    manifest = {
        "schema_version": 1,
        "recipe": recipe.model_dump(mode="json"),
        "canonical_hash": recipe.canonical_hash(),
        "seed": recipe.loop.seed,
        "python_version": platform.python_version(),
        "litl_version": __version__,
        "git": _git_state(git_dir if git_dir is not None else Path.cwd()),
        "plugins": _plugins(),
    }
    data = _json_text(manifest).encode("utf-8")
    run_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_bytes(run_dir / "manifest.json", data)
    return manifest
