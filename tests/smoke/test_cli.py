"""Step 7 Pass A: fixture, executor, manifest, and CLI acceptance contracts.

Target modules are imported inside tests. CLI errors from LitlError and
FileNotFoundError must print to stderr and return 1; argparse syntax errors use
SystemExit(2), and help exits 0. No production Step 7 code is supplied here.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import tomllib
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from copy import deepcopy
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, ClassVar

import pytest
import yaml
from pydantic import BaseModel, ConfigDict, Field

from litl.core.config import RecipeConfig
from litl.core.interfaces import (
    ArtifactRequest,
    Capability,
    CheckpointRef,
    EvalEvent,
    Example,
    GenerationResult,
    GenerationSpec,
    LoopContext,
    ProbeArtifacts,
    Provenance,
    SignalResult,
    StepEvent,
    UpdateDirective,
)
from litl.core.registry import PluginRegistry, SlotKind
from litl.core.store import ExampleStore, loads_plain

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "tests" / "fixtures" / "smoke_corpus.parquet"
DOMAINS = ("math", "code", "science", "general")


def _expected_rows() -> list[dict[str, Any]]:
    rows = []
    for index in range(200):
        domain = DOMAINS[index % 4]
        text = {
            "math": f"Math example {index}: {index} plus 3 equals {index + 3}.",
            "code": f"Code example {index}: value = {index}; result = value + 1.",
            "science": (
                f"Science example {index}: water freezes at zero degrees Celsius."
            ),
            "general": (
                f"General example {index}: careful practice builds useful skills."
            ),
        }[domain]
        rows.append(
            {
                "id": f"doc-{index:03d}",
                "domain": domain,
                "text": text,
                "token_count": len(text.split()),
            }
        )
    return rows


def test_committed_smoke_corpus_schema_balance_and_exact_content() -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    assert CORPUS.is_file()
    table = pq.read_table(CORPUS)
    columns: list[tuple[str, pa.DataType]] = [
        ("id", pa.string()),
        ("domain", pa.string()),
        ("text", pa.string()),
        ("token_count", pa.int64()),
    ]
    assert table.schema == pa.schema(columns)
    assert table.num_rows == 200
    rows = table.to_pylist()
    assert rows == _expected_rows()
    assert len({row["id"] for row in rows}) == 200
    assert [row["id"] for row in rows] == [f"doc-{i:03d}" for i in range(200)]
    assert Counter(row["domain"] for row in rows) == dict.fromkeys(DOMAINS, 50)
    assert all(row["text"].strip() and row["text"].encode("utf-8") for row in rows)
    assert all(
        type(row["token_count"]) is int and row["token_count"] > 0 for row in rows
    )
    assert pq.read_table(CORPUS).to_pylist() == rows


def test_executor_protocol_has_no_defaults_and_matches_duck_types() -> None:
    module = importlib.import_module("litl.core.executor")
    executor = module.LocalExecutor()
    assert isinstance(executor, module.Executor)
    tree = ast.parse(inspect.getsource(module))
    protocol = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Executor"
    )
    assert not any(
        isinstance(node, ast.Assign)
        or (isinstance(node, ast.AnnAssign) and node.value is not None)
        for node in protocol.body
    )
    assert {
        node.name for node in protocol.body if isinstance(node, ast.FunctionDef)
    } >= {"submit", "map", "barrier"}

    class DuckExecutor:
        def submit(
            self, fn: Callable[..., Any], *args: Any, **kwargs: Any
        ) -> Future[Any]:
            result: Future[Any] = Future()
            result.set_result(fn(*args, **kwargs))
            return result

        def map(self, fn: Callable[[Any], Any], items: Sequence[Any]) -> list[Any]:
            return [fn(item) for item in items]

        def barrier(self) -> None:
            pass

    assert isinstance(DuckExecutor(), module.Executor)


def test_executor_submit_runs_synchronously_in_caller_and_returns_future() -> None:
    module = importlib.import_module("litl.core.executor")
    calls: list[tuple[int, int]] = []

    def work(value: int, *, offset: int) -> int:
        calls.append((os.getpid(), threading.get_ident()))
        return value + offset

    executor = module.LocalExecutor()
    executor.barrier()
    future = executor.submit(work, 7, offset=3)
    assert isinstance(future, Future) and future.done()
    assert calls == [(os.getpid(), threading.get_ident())]
    assert future.result(timeout=0) == 10
    assert future.exception() is None
    assert executor.barrier() is None


def test_executor_submit_captures_exception_until_result() -> None:
    module = importlib.import_module("litl.core.executor")
    error = ValueError("submit failure")

    def fail() -> None:
        raise error

    future = module.LocalExecutor().submit(fail)
    assert isinstance(future, Future) and future.done()
    assert future.exception() is error
    with pytest.raises(ValueError, match="submit failure") as caught:
        future.result()
    assert caught.value is error


def test_executor_map_preserves_order_and_handles_empty_iterable() -> None:
    module = importlib.import_module("litl.core.executor")
    seen: list[int] = []

    def work(value: int) -> str:
        seen.append(value)
        return f"value-{value}"

    executor = module.LocalExecutor()
    result = executor.map(work, iter([3, 1, 4]))
    assert type(result) is list
    assert result == ["value-3", "value-1", "value-4"]
    assert seen == [3, 1, 4]
    assert executor.map(work, []) == []


def test_executor_map_propagates_failure_loudly() -> None:
    module = importlib.import_module("litl.core.executor")
    error = RuntimeError("map failure")
    seen: list[int] = []

    def work(value: int) -> int:
        seen.append(value)
        if value == 2:
            raise error
        return value

    with pytest.raises(RuntimeError, match="map failure") as caught:
        module.LocalExecutor().map(work, [1, 2, 3])
    assert caught.value is error
    assert seen == [1, 2]


def _recipe_data(*, observers: bool = False) -> dict[str, Any]:
    return {
        "name": "cli-smoke",
        "loop": {
            "probe_steps": 2,
            "seed": 7,
            "checkpoint_every": 2,
            "sample_log_every": 2,
        },
        "budget": {"max_steps": 5},
        "source": {"type": "corpus", "params": {"corpus": str(CORPUS)}},
        "learner": {"type": "stateful", "params": {"settings": {"delta": 0.125}}},
        "signal": {"type": "gain", "params": {"scale": 2.0}},
        "optimizer": {"type": "sequential", "params": {"batch_size": 2}},
        "observers": [
            {
                "type": "record",
                "params": {"label": label, "options": {"prefix": label + ":"}},
            }
            for label in ("first", "second")
        ]
        if observers
        else [],
    }


def _empty_entry_points(monkeypatch: pytest.MonkeyPatch) -> None:
    def entry_points(**params: str) -> metadata.EntryPoints:
        return metadata.EntryPoints(())

    monkeypatch.setattr(metadata, "entry_points", entry_points)


def _watch_manifest_replace(
    monkeypatch: pytest.MonkeyPatch, *, error: OSError | None = None
) -> list[tuple[Path, Path]]:
    original = os.replace
    replacements: list[tuple[Path, Path]] = []

    def replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        source, destination = Path(src), Path(dst)
        if destination.name == "manifest.json":
            assert source.is_file() and source.name.endswith(".tmp")
            assert source.parent == destination.parent
            assert json.loads(source.read_text())["schema_version"] == 1
            replacements.append((source, destination))
            if error is not None:
                raise error
        original(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", replace)
    for name in ("litl.core.manifest", "litl.core.store"):
        module = sys.modules.get(name)
        if module is not None:
            for attribute, value in tuple(vars(module).items()):
                if value is original:
                    monkeypatch.setattr(module, attribute, replace)
    return replacements


def _git(directory: Path, *args: str) -> str:
    result = subprocess.run(
        [
            "git",
            "-C",
            str(directory),
            "-c",
            "user.name=Smoke Test",
            "-c",
            "user.email=smoke@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return result.stdout.strip()


def _strict_json(path: Path) -> dict[str, Any]:
    def reject(value: str) -> Any:
        raise AssertionError(f"Invalid JSON constant: {value}")

    value: dict[str, Any] = json.loads(path.read_text(), parse_constant=reject)
    return value


@pytest.mark.parametrize("git_state", ["clean", "dirty", "non-git"])
def test_manifest_atomic_schema_and_real_git_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git_state: str
) -> None:
    module = importlib.import_module("litl.core.manifest")
    _empty_entry_points(monkeypatch)
    git_dir = tmp_path / "repository"
    git_dir.mkdir()
    sha = None
    if git_state != "non-git":
        _git(git_dir, "init", "--quiet")
        (git_dir / "tracked.txt").write_text("original text\n")
        _git(git_dir, "add", "tracked.txt")
        _git(git_dir, "commit", "--quiet", "-m", "fixture")
        sha = _git(git_dir, "rev-parse", "HEAD")
        if git_state == "dirty":
            (git_dir / "tracked.txt").write_text("modified reproducibility text\n")
    recipe = RecipeConfig.model_validate(_recipe_data())
    run_dir = tmp_path / "output" / "run"
    replacements = _watch_manifest_replace(monkeypatch)
    manifest = module.write_manifest(run_dir, recipe, git_dir=git_dir)
    assert type(manifest) is dict
    assert _strict_json(run_dir / "manifest.json") == manifest
    assert {
        "schema_version",
        "recipe",
        "canonical_hash",
        "seed",
        "python_version",
        "litl_version",
        "git",
        "plugins",
    } <= manifest.keys()
    assert manifest["schema_version"] == 1
    assert manifest["recipe"] == recipe.model_dump(mode="json")
    assert manifest["canonical_hash"] == recipe.canonical_hash()
    assert manifest["seed"] == recipe.loop.seed
    for field in ("python_version", "litl_version"):
        assert isinstance(manifest[field], str) and manifest[field]
    assert manifest["plugins"] == {kind.value: [] for kind in SlotKind}
    git = manifest["git"]
    if git_state == "non-git":
        assert git == {"available": False, "sha": None, "dirty": None, "diff": None}
    else:
        assert git["available"] is True
        assert git["sha"] == sha and re.fullmatch(r"[0-9a-f]{40}", git["sha"])
        assert git["dirty"] is (git_state == "dirty")
        if git_state == "dirty":
            assert "modified reproducibility text" in git["diff"]
        else:
            assert git["diff"] in (None, "")
    assert len(replacements) == 1
    assert replacements[0][1] == run_dir / "manifest.json"
    assert not list(run_dir.rglob("*.tmp"))


@dataclass(frozen=True)
class DistributionInfo:
    name: str = "smoke-plugins"
    version: str = "1.2.3"

    @property
    def metadata(self) -> dict[str, str]:
        return {"Name": self.name, "Version": self.version}


@dataclass(frozen=True)
class UnloadedEntryPoint:
    name: str
    value: str
    group: str
    dist: DistributionInfo | None

    def load(self) -> Any:
        raise AssertionError("Manifest discovery must never load a plugin")


class EntryPoints(list[UnloadedEntryPoint]):
    def select(self, **params: str) -> EntryPoints:
        return EntryPoints(
            ep
            for ep in self
            if all(getattr(ep, key) == value for key, value in params.items())
        )


def test_manifest_sorts_plugin_metadata_without_loading_plugins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module("litl.core.manifest")
    entries = EntryPoints(
        UnloadedEntryPoint(
            name,
            f"smoke.{kind.value}:{name}",
            kind.entrypoint_group,
            DistributionInfo() if name == "alpha" else None,
        )
        for kind in reversed(tuple(SlotKind))
        for name in ("zeta", "alpha")
    )
    entries.append(
        UnloadedEntryPoint("unrelated", "unrelated:Plugin", "other.plugins", None)
    )
    queried: list[dict[str, str]] = []

    def entry_points(**params: str) -> EntryPoints:
        queried.append(params)
        return entries.select(**params)

    monkeypatch.setattr(metadata, "entry_points", entry_points)
    manifest = module.write_manifest(
        tmp_path / "run", RecipeConfig.model_validate(_recipe_data()), git_dir=tmp_path
    )
    assert queried
    assert set(manifest["plugins"]) == {kind.value for kind in SlotKind}
    for kind in SlotKind:
        assert manifest["plugins"][kind.value] == [
            {
                "name": "alpha",
                "value": f"smoke.{kind.value}:alpha",
                "package": "smoke-plugins",
                "version": "1.2.3",
            },
            {
                "name": "zeta",
                "value": f"smoke.{kind.value}:zeta",
                "package": None,
                "version": None,
            },
        ]


def test_manifest_rejects_nan_and_preserves_previous_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module("litl.core.manifest")
    _empty_entry_points(monkeypatch)
    data = _recipe_data()
    module.write_manifest(tmp_path, RecipeConfig.model_validate(data), git_dir=tmp_path)
    before = (tmp_path / "manifest.json").read_bytes()
    recipe = RecipeConfig.model_validate(data)
    recipe.source.params["bad"] = float("nan")
    with pytest.raises(ValueError):
        module.write_manifest(tmp_path, recipe, git_dir=tmp_path)
    assert (tmp_path / "manifest.json").read_bytes() == before
    assert not list(tmp_path.rglob("*.tmp"))


def test_manifest_failed_replace_cleans_staging_and_keeps_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module("litl.core.manifest")
    _empty_entry_points(monkeypatch)
    recipe = RecipeConfig.model_validate(_recipe_data())
    module.write_manifest(tmp_path, recipe, git_dir=tmp_path)
    before = (tmp_path / "manifest.json").read_bytes()
    error = OSError("manifest replace failed")
    _watch_manifest_replace(monkeypatch, error=error)
    with pytest.raises(OSError, match="manifest replace failed") as caught:
        module.write_manifest(tmp_path, recipe, git_dir=tmp_path)
    assert caught.value is error
    assert (tmp_path / "manifest.json").read_bytes() == before
    assert not list(tmp_path.rglob("*.tmp"))


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceParams(Params):
    corpus: Path


class ProbeSettings(Params):
    delta: float = Field(gt=0)


class LearnerParams(Params):
    settings: ProbeSettings


class SignalParams(Params):
    scale: float = Field(gt=0)


class OptimizerParams(Params):
    batch_size: int = Field(gt=0)


class ObserverOptions(Params):
    prefix: str


class ObserverParams(Params):
    label: str
    options: ObserverOptions


class CorpusSource:
    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.CONDITIONABLE}
    )
    config_schema: ClassVar[type[BaseModel]] = SourceParams

    def __init__(self, corpus: Path) -> None:
        import pyarrow.parquet as pq

        assert isinstance(corpus, Path), "CLI must pass typed parameter values"
        self.rows = pq.read_table(corpus).to_pylist()
        self.cursor = 0

    def generate(self, spec: GenerationSpec, *, seed: int) -> GenerationResult:
        selected = [
            self.rows[(self.cursor + seed + i) % len(self.rows)] for i in range(spec.n)
        ]
        self.cursor += spec.n
        examples = tuple(
            Example(
                row["id"],
                {"corpus_id": row["id"], "domain": row["domain"], "text": row["text"]},
                Provenance("smoke-corpus", seed),
            )
            for row in selected
        )
        tokens = sum(row["token_count"] for row in selected)
        return GenerationResult(examples, generated_tokens=tokens, flops=32.0 * tokens)

    def state_dict(self) -> dict[str, Any]:
        return {"cursor": self.cursor}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.cursor = state["cursor"]


def _group_losses(groups: dict[str, Any], mean: float) -> Any:
    batch_loss = importlib.import_module("litl.core.interfaces").BatchLoss
    return {
        name: tuple(batch_loss(mean * len(batch), len(batch)) for batch in batches)
        for name, batches in groups.items()
    }


class StatefulLearner:
    config_schema: ClassVar[type[BaseModel]] = LearnerParams
    factory_params: ClassVar[list[LearnerParams]] = []
    restored_paths: ClassVar[list[Path]] = []

    def __init__(self, *, step_size: float) -> None:
        self.step_size = step_size
        self.weight = 4.0
        self.completed_steps = 0

    @classmethod
    def from_config(cls, params: LearnerParams) -> StatefulLearner:
        assert isinstance(params, LearnerParams)
        assert isinstance(params.settings, ProbeSettings)
        cls.factory_params.append(params)
        return cls(step_size=params.settings.delta)

    def probe(
        self,
        examples: tuple[Example, ...],
        *,
        eval_batches: dict[str, Any],
        request: ArtifactRequest,
        steps: int,
        seed: int,
        optimizer_init: Any = "carry",
    ) -> ProbeArtifacts:
        weight, control = self.weight, self.state_dict()
        try:
            return self.train_step(
                examples,
                eval_batches=eval_batches,
                request=request,
                steps=steps,
                seed=seed,
            )
        finally:
            self.weight = weight
            self.load_state_dict(control)

    def evaluate(self, examples: tuple[Example, ...]) -> Any:
        interfaces = importlib.import_module("litl.core.interfaces")
        result_type = getattr(interfaces, "EvalResult", None)
        assert result_type is not None, "EvalResult must be a core record"
        return result_type(
            loss=self.weight,
            per_example_losses=tuple(self.weight for _ in examples),
            flops=0.0,
        )

    def train_step(
        self,
        examples: tuple[Example, ...],
        *,
        eval_batches: dict[str, Any],
        request: ArtifactRequest,
        steps: int,
        seed: int,
    ) -> ProbeArtifacts:
        assert request.train_loss_curve
        before = self.weight
        self.weight -= self.step_size * steps
        self.completed_steps += steps
        return ProbeArtifacts(
            pre_eval_losses=_group_losses(eval_batches, before),
            post_eval_losses=_group_losses(eval_batches, self.weight),
            train_loss_curve=(before, self.weight),
            flops=96.0 * len(examples) * steps,
            learner_steps=steps,
        )

    def state_dict(self) -> dict[str, Any]:
        return {"completed_steps": self.completed_steps}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.completed_steps = state["completed_steps"]

    def snapshot(self, output_dir: Path) -> CheckpointRef:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "weights.json").write_text(json.dumps({"weight": self.weight}))
        (output_dir / "control.json").write_text(json.dumps(self.state_dict()))
        return CheckpointRef(output_dir)

    def restore(self, checkpoint: CheckpointRef) -> None:
        self.weight = json.loads((checkpoint.path / "weights.json").read_text())[
            "weight"
        ]
        self.restored_paths.append(checkpoint.path)
        self.load_state_dict(json.loads((checkpoint.path / "control.json").read_text()))


class GainSignal:
    config_schema: ClassVar[type[BaseModel]] = SignalParams

    def __init__(self, scale: float) -> None:
        self.scale = scale

    def artifact_request(self) -> ArtifactRequest:
        return ArtifactRequest(
            pre_eval_losses=True, post_eval_losses=True, train_loss_curve=True
        )

    def compute(self, artifacts: ProbeArtifacts, ctx: LoopContext) -> SignalResult:
        gain = self.scale * (
            artifacts.train_loss_curve[0] - artifacts.train_loss_curve[-1]
        )
        return SignalResult(gain, {"gain": gain})


class SequentialOptimizer:
    required_capabilities: ClassVar[frozenset[Capability]] = frozenset()
    config_schema: ClassVar[type[BaseModel]] = OptimizerParams

    def __init__(self, batch_size: int) -> None:
        self.batch_size = batch_size
        self.buffer: tuple[str, ...] = ()
        self.reward = 0.0

    def ask(self, ctx: LoopContext) -> GenerationSpec:
        result = importlib.import_module("litl.core.interfaces").GenerationSpec(
            f"spec-{ctx.step}",
            n=self.batch_size,
            evals={
                "buffer": importlib.import_module("litl.core.interfaces").EvalRequest(
                    batches=(self.buffer,) if self.buffer else (),
                )
            },
        )
        assert isinstance(result, GenerationSpec)
        return result

    def tell(
        self, spec: GenerationSpec, generated_ids: tuple[str, ...], signal: SignalResult
    ) -> UpdateDirective | None:
        self.buffer = generated_ids
        self.reward += signal.value
        return None

    def state_dict(self) -> dict[str, Any]:
        return {"buffer": list(self.buffer), "reward": self.reward}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.buffer, self.reward = tuple(state["buffer"]), state["reward"]


class RecordingObserver:
    config_schema: ClassVar[type[BaseModel]] = ObserverParams
    instances: ClassVar[list[RecordingObserver]] = []

    def __init__(self, label: str, options: ObserverOptions) -> None:
        assert isinstance(options, ObserverOptions), (
            "Do not flatten nested config models"
        )
        self.label, self.options = label, options
        self.starts: list[dict[str, Any]] = []
        self.events: list[StepEvent] = []
        self.ends: list[dict[str, Any]] = []
        self.instances.append(self)

    def on_run_start(self, manifest: dict[str, Any]) -> None:
        self.starts.append(deepcopy(manifest))

    def on_step(self, event: StepEvent) -> None:
        self.events.append(deepcopy(event))

    def on_eval(self, event: EvalEvent) -> None:
        pass

    def on_run_end(self, summary: dict[str, Any]) -> None:
        self.ends.append(deepcopy(summary))


def _registry(monkeypatch: pytest.MonkeyPatch) -> PluginRegistry:
    _empty_entry_points(monkeypatch)
    monkeypatch.setattr(RecordingObserver, "instances", [])
    monkeypatch.setattr(StatefulLearner, "factory_params", [])
    monkeypatch.setattr(StatefulLearner, "restored_paths", [])
    registry = PluginRegistry()
    for kind, name, cls in (
        (SlotKind.SOURCE, "corpus", CorpusSource),
        (SlotKind.LEARNER, "stateful", StatefulLearner),
        (SlotKind.SIGNAL, "gain", GainSignal),
        (SlotKind.OPTIMIZER, "sequential", SequentialOptimizer),
        (SlotKind.OBSERVER, "record", RecordingObserver),
    ):
        registry.register(kind, name, cls)
    return registry


def _fixed_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the real driver and budget, replacing only constructor clock inputs."""
    from litl.core.budget import ComputeBudgetTracker
    from litl.core.loop import LoopDriver

    driver_init = LoopDriver.__init__
    budget_init = ComputeBudgetTracker.__init__

    def init_driver(self: LoopDriver, *args: Any, **kwargs: Any) -> None:
        kwargs["clock"] = lambda: 0.0
        driver_init(self, *args, **kwargs)

    def init_budget(self: ComputeBudgetTracker, *args: Any, **kwargs: Any) -> None:
        kwargs["clock"] = lambda: 0.0
        budget_init(self, *args, **kwargs)

    monkeypatch.setattr(LoopDriver, "__init__", init_driver)
    monkeypatch.setattr(ComputeBudgetTracker, "__init__", init_budget)


def _write_recipe(tmp_path: Path, *, observers: bool = False) -> Path:
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(_recipe_data(observers=observers)))
    return recipe


def _step_records(run_dir: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()
    ]
    return [row for row in rows if row["event_type"] == "step"]


def _step_bytes(run_dir: Path) -> list[bytes]:
    return [
        line
        for line in (run_dir / "events.jsonl").read_bytes().splitlines()
        if json.loads(line)["event_type"] == "step"
    ]


@pytest.mark.parametrize("configured_observers", [False, True])
def test_cli_five_step_search_writes_artifacts_and_instantiates_typed_plugins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, configured_observers: bool
) -> None:
    cli = importlib.import_module("litl.cli")
    import pyarrow as pa
    import pyarrow.parquet as pq

    registry = _registry(monkeypatch)
    _fixed_clock(monkeypatch)
    recipe_path = _write_recipe(tmp_path, observers=configured_observers)
    run_dir = tmp_path / "run"
    assert (
        cli.main(
            [
                "search",
                str(recipe_path),
                "--out",
                str(run_dir),
                "--set",
                "loop.seed=11",
            ],
            registry=registry,
        )
        == 0
    )
    expected_data = _recipe_data(observers=configured_observers)
    expected_data["loop"]["seed"] = 11
    recipe = RecipeConfig.model_validate(expected_data)
    manifest = _strict_json(run_dir / "manifest.json")
    assert manifest["recipe"] == recipe.model_dump(mode="json")
    assert manifest["seed"] == 11
    assert manifest["recipe"]["loop"]["learner_plan"] == "persistent"
    assert manifest["canonical_hash"] == recipe.canonical_hash()
    events = _step_records(run_dir)
    assert [row["step"] for row in events] == list(range(5))
    assert all(row["source_train_flops"] == 0.0 for row in events)
    assert all(row["signal"]["value"] == 0.5 for row in events)
    store = ExampleStore(run_dir / "store")
    assert len(store) == 10
    assert (run_dir / "cache" / "index.json").is_file()
    corpus = {row["id"]: row for row in _expected_rows()}
    sample_table = pq.read_table(run_dir / "samples.parquet")
    assert "text" in sample_table.column_names, "Samples need a plain text column"
    assert sample_table.schema.field("text").type == pa.string()
    assert sample_table.schema.field("text").nullable
    samples = sample_table.to_pylist()
    assert [row["step"] for row in samples] == [1, 1, 3, 3]
    for row in samples:
        assert row["example_id"] in events[row["step"]]["generated_ids"]
        payload = loads_plain(row["payload"])
        original = corpus[payload["corpus_id"]]
        assert payload["text"] == original["text"]
        assert row["text"] == original["text"]
        assert payload["domain"] == original["domain"]
        assert row["example_id"] == original["id"]
        assert row["source"] == "smoke-corpus"
        assert store.get_by_ids((row["example_id"],))[0].payload == payload
    for completed in (2, 4):
        checkpoint = run_dir / "checkpoints" / f"step_{completed:06d}"
        assert _strict_json(checkpoint / "state.json")["completed_steps"] == completed
    assert not list(run_dir.rglob("*.tmp"))
    assert len(StatefulLearner.factory_params) == 1
    assert StatefulLearner.factory_params[0].settings.delta == 0.125
    assert [item.label for item in RecordingObserver.instances] == (
        ["first", "second"] if configured_observers else []
    )
    for observer in RecordingObserver.instances:
        assert observer.options.prefix == observer.label + ":"
        assert observer.starts == [manifest]
        assert [event.step for event in observer.events] == list(range(5))
        assert len(observer.ends) == 1 and observer.ends[0]["completed_steps"] == 5


@pytest.mark.usefixtures("deterministic_cpu")
@pytest.mark.parametrize("resume_kind", ["checkpoint", "run-directory"])
def test_cli_resume_rewinds_to_checkpoint_and_matches_uninterrupted_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resume_kind: str
) -> None:
    cli = importlib.import_module("litl.cli")
    import pyarrow.parquet as pq

    registry = _registry(monkeypatch)
    _fixed_clock(monkeypatch)
    recipe = _write_recipe(tmp_path)
    reference, resumed = tmp_path / "reference", tmp_path / "resumed"
    assert (
        cli.main(
            ["search", str(recipe), "--out", str(reference), "--set", "loop.seed=11"],
            registry=registry,
        )
        == 0
    )
    assert (
        cli.main(
            [
                "search",
                str(recipe),
                "--out",
                str(resumed),
                "--set",
                "budget.max_steps=3",
                "--set",
                "loop.seed=11",
            ],
            registry=registry,
        )
        == 0
    )
    assert [row["step"] for row in _step_records(resumed)] == [0, 1, 2]
    checkpoint = resumed / "checkpoints" / "step_000002"
    assert checkpoint.is_dir()
    original_manifest = (resumed / "manifest.json").read_bytes()
    resumed_git = {"available": True, "sha": "a" * 40, "dirty": True, "diff": "change"}
    monkeypatch.setattr("litl.core.manifest._git_state", lambda directory: resumed_git)
    resume = checkpoint if resume_kind == "checkpoint" else resumed
    assert (
        cli.main(
            [
                "search",
                str(recipe),
                "--resume",
                str(resume),
                "--set",
                "budget.max_steps=5",
                "--set",
                "loop.seed=11",
            ],
            registry=registry,
        )
        == 0
    )
    assert [row["step"] for row in _step_records(resumed)] == list(range(5))
    assert _step_bytes(resumed) == _step_bytes(reference)
    assert (
        pq.read_table(resumed / "samples.parquet").to_pylist()
        == pq.read_table(reference / "samples.parquet").to_pylist()
    )
    assert (resumed / "manifest.json").read_bytes() == original_manifest
    assert _strict_json(resumed / "manifest.json")["recipe"]["budget"]["max_steps"] == 3
    history = [
        json.loads(line)
        for line in (resumed / "resume_history.jsonl").read_text().splitlines()
    ]
    assert history == [
        {
            "resumed_from": str(checkpoint),
            "canonical_hash": _strict_json(reference / "manifest.json")[
                "canonical_hash"
            ],
            "budget": _strict_json(reference / "manifest.json")["recipe"]["budget"],
            "git": resumed_git,
        }
    ]
    assert checkpoint in StatefulLearner.restored_paths[-1].parents
    assert not list(resumed.rglob("*.tmp"))


def test_cli_run_directory_resume_selects_latest_completed_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = importlib.import_module("litl.cli")
    registry = _registry(monkeypatch)
    _fixed_clock(monkeypatch)
    recipe = _write_recipe(tmp_path)
    run_dir = tmp_path / "run"
    assert (
        cli.main(
            ["search", str(recipe), "--out", str(run_dir), "--set", "loop.seed=11"],
            registry=registry,
        )
        == 0
    )
    before = _step_bytes(run_dir)
    assert (
        cli.main(
            ["search", str(recipe), "--resume", str(run_dir), "--set", "loop.seed=11"],
            registry=registry,
        )
        == 0
    )
    assert (
        run_dir / "checkpoints" / "step_000004"
        in StatefulLearner.restored_paths[-1].parents
    )
    assert _step_bytes(run_dir) == before


@pytest.mark.parametrize(
    "failure,expected",
    [
        ("missing-recipe", "missing.yaml"),
        ("invalid-value", "probe_steps"),
        ("invalid-override", "override"),
        ("unknown-plugin", "missing-source"),
        ("missing-checkpoint", "checkpoint"),
    ],
)
def test_cli_errors_return_one_and_explain_on_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure: str,
    expected: str,
) -> None:
    cli = importlib.import_module("litl.cli")
    registry = _registry(monkeypatch)
    recipe = _write_recipe(tmp_path)
    args = ["search", str(recipe), "--out", str(tmp_path / "output")]
    if failure == "missing-recipe":
        args[1] = str(tmp_path / "missing.yaml")
    elif failure == "invalid-value":
        args.extend(["--set", "loop.probe_steps=0"])
    elif failure == "invalid-override":
        args.extend(["--set", "not-an-override"])
    elif failure == "unknown-plugin":
        data = _recipe_data()
        data["source"]["type"] = "missing-source"
        recipe.write_text(yaml.safe_dump(data))
    else:
        empty = tmp_path / "empty-run"
        empty.mkdir()
        args.extend(["--resume", str(empty)])
    assert cli.main(args, registry=registry) == 1
    error = capsys.readouterr().err
    assert expected in error.lower()
    assert "Traceback" not in error


def test_cli_eval_key_typo_is_one_line_and_precedes_learner_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from litl.signals.epiplexity import EpiplexitySignal

    cli = importlib.import_module("litl.cli")
    registry = _registry(monkeypatch)
    registry.register(SlotKind.SIGNAL, "epiplexity", EpiplexitySignal)
    data = _recipe_data()
    data["signal"] = {"type": "epiplexity"}
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(data), encoding="utf-8")
    output = tmp_path / "run"
    training_calls: list[int] = []
    original_train = StatefulLearner.train_step

    def train(self: StatefulLearner, *args: Any, **kwargs: Any) -> ProbeArtifacts:
        training_calls.append(self.completed_steps)
        return original_train(self, *args, **kwargs)

    monkeypatch.setattr(StatefulLearner, "train_step", train)
    try:
        status = cli.main(
            [
                "search",
                str(recipe),
                "--out",
                str(output),
                "--set",
                'signal.params.eval_keys=["buffr"]',
            ],
            registry=registry,
        )
    except ValueError as error:
        pytest.fail(
            f"eval_keys typo escaped the CLI domain-error handler: {error}",
            pytrace=False,
        )
    assert status == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("litl:")
    assert len(captured.err.splitlines()) == 1
    assert "Traceback" not in captured.err
    assert "buffr" in captured.err and "buffer" in captured.err
    # SequentialOptimizer announces its buffer group before any learner work.
    assert training_calls == []
    assert not list(output.rglob("*.tmp"))
    assert not list((output / "checkpoints").glob("step_*"))


def test_cli_search_success_prints_one_line_with_steps_run_and_last_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli = importlib.import_module("litl.cli")
    registry = _registry(monkeypatch)
    recipe = _write_recipe(tmp_path)
    output = tmp_path / "run"
    assert (
        cli.main(["search", str(recipe), "--out", str(output)], registry=registry) == 0
    )
    captured = capsys.readouterr()
    assert captured.err == ""
    assert len(captured.out.splitlines()) == 1
    assert re.search(
        r"(?i)(\b5\s+(?:completed\s+)?steps?\b|"
        r"\b(?:completed(?:[ _-]steps?)?|steps?)\s*[:=]?\s*5\b)",
        captured.out,
    )
    assert str(output) in captured.out
    assert str(output / "checkpoints" / "step_000004") in captured.out


@pytest.mark.parametrize("interrupt_after", [0, 3])
def test_cli_search_keyboard_interrupt_returns_130_and_names_committed_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    interrupt_after: int,
) -> None:
    cli = importlib.import_module("litl.cli")
    registry = _registry(monkeypatch)
    recipe = _write_recipe(tmp_path)
    output = tmp_path / "run"
    calls = 0
    original_train = StatefulLearner.train_step

    def train(self: StatefulLearner, *args: Any, **kwargs: Any) -> ProbeArtifacts:
        nonlocal calls
        if calls == interrupt_after:
            raise KeyboardInterrupt
        calls += 1
        return original_train(self, *args, **kwargs)

    monkeypatch.setattr(StatefulLearner, "train_step", train)
    try:
        status = cli.main(
            ["search", str(recipe), "--out", str(output)], registry=registry
        )
    except KeyboardInterrupt:
        pytest.fail(
            "litl search must handle KeyboardInterrupt and return 130", pytrace=False
        )
    assert status == 130
    captured = capsys.readouterr()
    assert captured.out == ""
    assert len(captured.err.splitlines()) == 1
    assert "Traceback" not in captured.err
    assert "interrupt" in captured.err.lower()
    if interrupt_after:
        checkpoint = output / "checkpoints" / "step_000002"
        assert (checkpoint / "state.json").is_file()
        assert str(checkpoint) in captured.err
        assert "step_000004" not in captured.err
    else:
        assert re.search(r"(?i)(none|no\b.*checkpoint)", captured.err)
    assert not list(output.rglob("*.tmp"))


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
@pytest.mark.parametrize("via_override", [False, True])
@pytest.mark.parametrize(
    "field",
    ["budget.max_total_flops", "signal.params.scale", "learner.params.settings.delta"],
)
def test_cli_non_finite_values_fail_before_creating_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    value: float,
    via_override: bool,
    field: str,
) -> None:
    cli = importlib.import_module("litl.cli")
    registry = _registry(monkeypatch)
    recipe = _write_recipe(tmp_path, observers=True)
    output = tmp_path / "uncreated"
    args = ["search", str(recipe), "--out", str(output)]
    if via_override:
        encoded = yaml.safe_dump(value).splitlines()[0]
        args.extend(["--set", f"{field}={encoded}"])
    else:
        data = _recipe_data(observers=True)
        target = data
        parts = field.split(".")
        for part in parts[:-1]:
            target = target[part]
        target[parts[-1]] = value
        recipe.write_text(yaml.safe_dump(data))
    assert cli.main(args, registry=registry) == 1
    assert "Non-finite float" in capsys.readouterr().err
    assert not output.exists()
    assert not RecordingObserver.instances
    assert not StatefulLearner.factory_params


def test_cli_manifest_records_resolved_plugin_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = importlib.import_module("litl.cli")
    registry = _registry(monkeypatch)
    _fixed_clock(monkeypatch)

    class DefaultSignalParams(SignalParams):
        scale: float = 3.0

    monkeypatch.setattr(GainSignal, "config_schema", DefaultSignalParams)
    data = _recipe_data()
    data["signal"]["params"] = {}
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(data))
    output = tmp_path / "run"
    assert (
        cli.main(["search", str(recipe), "--out", str(output)], registry=registry) == 0
    )
    manifest = _strict_json(output / "manifest.json")
    assert manifest["recipe"]["signal"]["params"] == {"scale": 3.0}
    resolved = RecipeConfig.model_validate(manifest["recipe"])
    assert manifest["canonical_hash"] == resolved.canonical_hash()
    checkpoint = _strict_json(output / "checkpoints" / "step_000004" / "state.json")
    assert checkpoint["recipe_fingerprint"] == resolved.resume_fingerprint()
    assert checkpoint["recipe_canonical_hash"] == manifest["canonical_hash"]
    assert all(row["signal"]["value"] == 0.75 for row in _step_records(output))
    assert yaml.safe_load(recipe.read_text())["signal"]["params"] == {}
    assert not (output / "resume_history.jsonl").exists()


def _run_files(directory: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize(
    "failure,expected",
    [
        ("seed", "non-budget changes require a new run"),
        ("params", "non-budget changes require a new run"),
        ("older-checkpoint", "step_000004"),
        ("different-output", "owning run directory's store"),
        ("missing-store-shard", "owning run directory's store"),
        ("missing-manifest", "valid original manifest"),
        ("invalid-manifest", "valid original manifest"),
    ],
)
def test_cli_resume_preflight_rejects_without_touching_run_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure: str,
    expected: str,
) -> None:
    cli = importlib.import_module("litl.cli")
    registry = _registry(monkeypatch)
    _fixed_clock(monkeypatch)
    recipe = _write_recipe(tmp_path, observers=True)
    output = tmp_path / "run"
    assert (
        cli.main(["search", str(recipe), "--out", str(output)], registry=registry) == 0
    )
    manifest = output / "manifest.json"
    if failure == "missing-manifest":
        manifest.unlink()
    elif failure == "invalid-manifest":
        manifest.write_text('{"schema_version": 1, "recipe": null}')
    elif failure == "missing-store-shard":
        state = _strict_json(output / "checkpoints" / "step_000004" / "state.json")
        location = next(iter(state["store"]["ids"].values()))
        (output / "store" / location["shard"]).unlink()
    before = _run_files(output)
    observers_before = len(RecordingObserver.instances)
    checkpoint = (
        output
        / "checkpoints"
        / ("step_000002" if failure == "older-checkpoint" else "step_000004")
    )
    args = ["search", str(recipe), "--resume", str(checkpoint)]
    if failure == "seed":
        args.extend(["--set", "loop.seed=999"])
    elif failure == "params":
        args.extend(["--set", "signal.params.scale=9.0"])
    elif failure == "different-output":
        args.extend(["--out", str(tmp_path / "different")])
    assert cli.main(args, registry=registry) == 1
    error = capsys.readouterr().err
    assert expected in error
    assert "Traceback" not in error
    assert error.startswith("litl:") and len(error.splitlines()) == 1
    assert _run_files(output) == before
    assert len(RecordingObserver.instances) == observers_before
    assert not (tmp_path / "different").exists()
    assert not StatefulLearner.restored_paths
    if failure == "seed":
        assert "loop.seed" in error
    elif failure == "params":
        assert "signal.params.scale" in error


def test_cli_resume_appends_history_and_passes_original_manifest_to_observers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = importlib.import_module("litl.cli")
    registry = _registry(monkeypatch)
    _fixed_clock(monkeypatch)
    recipe = _write_recipe(tmp_path, observers=True)
    output = tmp_path / "run"
    assert (
        cli.main(["search", str(recipe), "--out", str(output)], registry=registry) == 0
    )
    original = (output / "manifest.json").read_bytes()
    for max_steps in (7, 9):
        assert (
            cli.main(
                [
                    "search",
                    str(recipe),
                    "--resume",
                    str(output),
                    "--set",
                    f"budget.max_steps={max_steps}",
                ],
                registry=registry,
            )
            == 0
        )
        assert (output / "manifest.json").read_bytes() == original
        for observer in RecordingObserver.instances[-2:]:
            assert observer.starts == [json.loads(original)]
    history = [
        json.loads(line)
        for line in (output / "resume_history.jsonl").read_text().splitlines()
    ]
    assert [entry["budget"]["max_steps"] for entry in history] == [7, 9]
    assert [Path(entry["resumed_from"]).name for entry in history] == [
        "step_000004",
        "step_000006",
    ]


def test_cli_invalid_arguments_follow_argparse_exit_convention(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli = importlib.import_module("litl.cli")
    with pytest.raises(SystemExit) as caught:
        cli.main(["search"])
    assert caught.value.code == 2
    assert "usage:" in capsys.readouterr().err.lower()


def test_cli_console_script_registration() -> None:
    importlib.import_module("litl.cli")
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert config["project"]["scripts"]["litl"] == "litl.cli:main"


def _offline_hf_environment() -> dict[str, str]:
    return {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }


@pytest.fixture(scope="module")
def local_hf_cli_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    model = tmp_path_factory.mktemp("cli-hf-model") / "model"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "examples/prepare_smoke_model.py"),
            "--out",
            str(model),
        ],
        cwd=ROOT,
        env=_offline_hf_environment(),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (model / "config.json").is_file()
    return model


@pytest.mark.torch
@pytest.mark.parametrize("slot", ["source", "learner"])
def test_cli_missing_local_hf_model_is_concise_and_leaves_no_output(
    tmp_path: Path, local_hf_cli_model: Path, slot: str
) -> None:
    missing = tmp_path / "missing_model"
    output = tmp_path / "run"
    assert not missing.exists()
    executable = shutil.which("litl")
    assert executable is not None, "Install the litl console script"
    result = subprocess.run(
        [
            executable,
            "search",
            str(ROOT / "recipes/epigen_smoke.yaml"),
            "--set",
            f"source.params.model={local_hf_cli_model}",
            "--set",
            f"learner.params.model={local_hf_cli_model}",
            "--set",
            f"{slot}.params.model={missing}",
            "--out",
            str(output),
        ],
        cwd=ROOT,
        env=_offline_hf_environment(),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert not output.exists(), "Invalid model paths must fail before creating --out"
    assert "Traceback (most recent call last):" not in result.stderr
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    message = lines[0]
    assert message.startswith("litl:") and str(missing) in message
    assert "local" in message.lower() and "model" in message.lower()
    assert re.search(r"missing|not (?:found|exist)|does not exist", message.lower())
    assert "HFValidationError" not in message and "repo id" not in message.lower()


@pytest.mark.parametrize("invocation", ["console", "module"])
def test_cli_help_exits_zero_and_shows_usage(invocation: str) -> None:
    importlib.import_module("litl.cli")
    if invocation == "console":
        executable = shutil.which("litl")
        assert executable is not None, "Install the litl console script"
        command = [executable, "--help"]
    else:
        command = [sys.executable, "-m", "litl.cli", "--help"]
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=30, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "usage:" in result.stdout.lower() and "search" in result.stdout


@pytest.mark.parametrize(
    "module", ["litl.cli", "litl.core.executor", "litl.core.manifest"]
)
def test_step_seven_imports_never_import_torch(module: str) -> None:
    importlib.import_module(module)
    script = f"""
import importlib
import importlib.abc
import sys

class NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise AssertionError('Unexpected Torch import: ' + fullname)
        return None

sys.meta_path.insert(0, NoTorch())
importlib.import_module({module!r})
assert not any(name == 'torch' or name.startswith('torch.') for name in sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("arguments", [["--help"], ["search", "--help"]])
def test_cli_help_without_optional_ml_backends(arguments: list[str]) -> None:
    script = f"""
import importlib.abc
import importlib.util
import sys

blocked = {{"torch", "transformers"}}
attempted = []
original_find_spec = importlib.util.find_spec

class NoBackend(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in blocked:
            attempted.append(fullname)
            raise AssertionError("Unexpected backend import: " + fullname)
        return None

def absent_backends(name, package=None):
    if name.split(".")[0] in blocked:
        return None
    return original_find_spec(name, package)

sys.meta_path.insert(0, NoBackend())
importlib.util.find_spec = absent_backends
from litl.cli import main

try:
    main({arguments!r})
except SystemExit as error:
    assert error.code == 0
else:
    raise AssertionError("CLI help must exit successfully")
assert attempted == []
assert not any(name.split(".")[0] in blocked for name in sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "usage:" in result.stdout.lower()


@pytest.mark.parametrize(
    "arguments,expected_exit",
    [
        pytest.param(None, None, id="import"),
        pytest.param(["--help"], 0, id="root-help"),
        pytest.param(["search", "--help"], 0, id="search-help"),
        pytest.param(["search"], 2, id="invalid-syntax"),
    ],
)
def test_cli_import_and_argument_parsing_do_not_load_runtime(
    arguments: list[str] | None, expected_exit: int | None
) -> None:
    """Help and parser errors must finish before core/plugin dependencies load."""
    script = f"""
import importlib.abc
import sys

blocked = (
    "litl.core", "pydantic", "pyarrow", "numpy", "torch", "transformers",
    "safetensors",
)
attempted = []

def is_blocked(name):
    return any(name == root or name.startswith(root + ".") for root in blocked)

assert not any(is_blocked(name) for name in sys.modules)

class NoRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if is_blocked(fullname):
            attempted.append(fullname)
            raise AssertionError("Unexpected CLI runtime import: " + fullname)
        return None

sys.meta_path.insert(0, NoRuntime())
from litl.cli import main

arguments = {arguments!r}
if arguments is not None:
    try:
        main(arguments)
    except SystemExit as error:
        assert error.code == {expected_exit!r}, error.code
    else:
        raise AssertionError("Argument parsing must exit before runtime loading")

assert attempted == []
assert not any(is_blocked(name) for name in sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if arguments is not None:
        output = result.stdout if expected_exit == 0 else result.stderr
        assert "usage:" in output.lower()


def test_hf_recipe_validation_and_inspection_without_optional_ml_backends(
    tmp_path: Path,
) -> None:
    """Use a schema-only signal to isolate existing HF/REINFORCE lazy loading."""
    recipe_path = tmp_path / "schema-inspection.yaml"
    recipe_path.write_text(
        yaml.safe_dump(
            {
                "name": "schema-inspection",
                "loop": {},
                "budget": {"max_steps": 4},
                "source": {"type": "hf", "params": {"model": "unused-local-model"}},
                "learner": {"type": "hf", "params": {"model": "unused-local-model"}},
                "signal": {"type": "test-schema-only"},
                "optimizer": {
                    "type": "reinforce",
                    "params": {
                        "batch_size": 2,
                        "buffer_size": 4,
                        "buffer_sample_size": 2,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    script = f"""
import importlib.abc
import importlib.machinery
import importlib.util
import sys
from pathlib import Path
from typing import ClassVar

blocked = {{"torch", "transformers"}}
attempted = []
missing = set(blocked)
original_find_spec = importlib.util.find_spec

class NoBackend(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in blocked:
            attempted.append(fullname)
            raise AssertionError("Unexpected backend import: " + fullname)
        return None

def backend_specs(name, package=None):
    if name in missing:
        return None
    if name in blocked:
        return importlib.machinery.ModuleSpec(name, loader=None)
    return original_find_spec(name, package)

sys.meta_path.insert(0, NoBackend())
importlib.util.find_spec = backend_specs
from pydantic import BaseModel, ConfigDict
from litl.core.config import load_recipe
from litl.core.registry import PluginRegistry, SlotKind
from litl.learners.hf import HFLearner, HFLearnerConfig
from litl.optimizers.reinforce import ReinforceOptimizer, ReinforceOptimizerConfig
from litl.sources.hf import HFSource, HFSourceConfig

class EmptyParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

class SchemaOnlySignal:
    config_schema: ClassVar[type[BaseModel]] = EmptyParams

    def __init__(self):
        raise AssertionError("Recipe validation must not construct any slot")

registry = PluginRegistry()
registry.register(SlotKind.SIGNAL, "test-schema-only", SchemaOnlySignal)
assert registry.get(SlotKind.SOURCE, "hf") is HFSource
assert registry.get(SlotKind.LEARNER, "hf") is HFLearner
assert registry.get(SlotKind.OPTIMIZER, "reinforce") is ReinforceOptimizer
validated = load_recipe(Path({str(recipe_path)!r}), registry=registry)
assert isinstance(validated.source_params, HFSourceConfig)
assert isinstance(validated.learner_params, HFLearnerConfig)
assert isinstance(validated.optimizer_params, ReinforceOptimizerConfig)
resolved = validated.resolved_recipe()
assert resolved.source.params["device"] == "cpu"
assert resolved.learner.params["device"] == "cpu"
assert resolved.optimizer.params["ema_decay"] == 0.99
assert len(resolved.canonical_hash()) == 64
assert len(resolved.resume_fingerprint()) == 64
assert attempted == []
assert not any(name.split(".")[0] in blocked for name in sys.modules)

# Each dependency is absent independently; construction must explain the extra.
for missing_dependency in sorted(blocked):
    missing = {{missing_dependency}}
    for slot, params in (
        (HFSource, validated.source_params),
        (HFLearner, validated.learner_params),
    ):
        try:
            slot.from_config(params)
        except ImportError as error:
            assert "requires " + missing_dependency in str(error)
            assert "install litl[torch]" in str(error)
        else:
            raise AssertionError(slot.__name__ + " must reject a missing backend")
assert attempted == []
assert not any(name.split(".")[0] in blocked for name in sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("target_kind", ["nonempty_directory", "file"])
def test_cli_fresh_out_rejects_existing_data_without_overwriting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    target_kind: str,
) -> None:
    from litl.core.errors import RecipeValidationError

    cli = importlib.import_module("litl.cli")
    registry = _registry(monkeypatch)
    recipe = _write_recipe(tmp_path)
    output = tmp_path / "existing-output"
    if target_kind == "file":
        output.write_bytes(b"existing output file\x00\xff")
        before = {output.name: output.read_bytes()}
    else:
        output.mkdir()
        (output / "manifest.json").write_bytes(b'{"sentinel": "original manifest"}\n')
        (output / "events.jsonl").write_bytes(b'{"sentinel": "original event"}\n')
        store = ExampleStore(output / "store")
        store.put_batch(
            (Example("saved", {"text": "keep"}, Provenance("fixture", 17)),)
        )
        before = _run_files(output)
        assert {"manifest.json", "events.jsonl", "store/index.json"} <= before.keys()
        assert any(name.endswith(".parquet") for name in before)
    search = cli._search
    errors: list[RecipeValidationError] = []

    def observe_error(*args: Any, **kwargs: Any) -> Any:
        try:
            return search(*args, **kwargs)
        except RecipeValidationError as error:
            errors.append(error)
            raise

    monkeypatch.setattr(cli, "_search", observe_error)
    try:
        assert (
            cli.main(["search", str(recipe), "--out", str(output)], registry=registry)
            == 1
        )
        captured = capsys.readouterr()
        assert captured.out == ""
        assert len(captured.err.splitlines()) == 1 and "Traceback" not in captured.err
        assert len(errors) == 1
        assert str(output) in captured.err
        assert re.search(
            r"(?i)(empty|exists|existing|directory|overwrite)", captured.err
        )
    finally:
        after = (
            {output.name: output.read_bytes()}
            if output.is_file()
            else _run_files(output)
        )
        assert after == before


@pytest.mark.parametrize("existing_empty", [False, True])
def test_cli_fresh_out_accepts_missing_or_empty_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    existing_empty: bool,
) -> None:
    cli = importlib.import_module("litl.cli")
    registry = _registry(monkeypatch)
    # Keep the recipe outside the output, including when output is pytest's tmp_path.
    recipes = tmp_path.parent / (tmp_path.name + "-recipes")
    recipes.mkdir()
    recipe = _write_recipe(recipes)
    output = tmp_path if existing_empty else tmp_path / "new-output"
    if existing_empty:
        assert list(output.iterdir()) == []
    else:
        assert not output.exists()
    assert (
        cli.main(["search", str(recipe), "--out", str(output)], registry=registry) == 0
    )
    assert capsys.readouterr().err == ""
    assert (output / "manifest.json").is_file()
    assert (output / "store" / "index.json").is_file()
    assert len(_step_records(output)) == 5


@pytest.mark.parametrize(
    "arguments,expected_exit,diagnostic",
    [
        (["eval", "--help"], 0, "--config"),
        (["eval"], 2, "required"),
        (["eval", "checkpoint", "--config"], 2, "expected one argument"),
        (
            [
                "eval",
                "checkpoint",
                "--config",
                "eval.yaml",
                "--out",
                "out.jsonl",
                "--unknown-option",
            ],
            2,
            "unrecognized arguments",
        ),
    ],
)
def test_cli_eval_argument_parsing_is_stdlib_only(
    arguments: list[str], expected_exit: int, diagnostic: str
) -> None:
    # Block runtime imports even when caught, and audit every newly loaded module.
    script = f"""
import importlib.abc
import sys

attempted = []
initial = set(sys.modules)
allowed = sys.stdlib_module_names | {{"litl"}}
blocked = (
    "litl.core", "pydantic", "numpy", "pyarrow", "torch", "transformers",
    "safetensors", "datasets",
)

def forbidden(name):
    return name == "litl.core" or name.startswith("litl.core.") or (
        name.split(".")[0] not in allowed
    )

class StdlibOnly(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == root or fullname.startswith(root + ".") for root in blocked):
            attempted.append(fullname)
            raise AssertionError("Unexpected CLI runtime import: " + fullname)
        return None

sys.meta_path.insert(0, StdlibOnly())
from litl.cli import main
try:
    main({arguments!r})
except SystemExit as error:
    assert error.code == {expected_exit}, error.code
else:
    raise AssertionError("Parsing must finish before runtime loading")
assert attempted == []
assert not any(forbidden(name) for name in set(sys.modules) - initial)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    output = result.stdout if expected_exit == 0 else result.stderr
    assert "usage:" in output.lower()
    # Unknown subcommand errors must not masquerade as eval syntax coverage.
    assert diagnostic in output.lower()
    if expected_exit == 0:
        assert "--out" in output and "--set" in output


def test_cli_eval_rejects_leakage_before_backend_import_or_output(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    output = tmp_path / "eval.jsonl"
    config = tmp_path / "eval.yaml"
    config.write_text("dataset_source: fineweb\n", encoding="utf-8")
    arguments = [
        "eval",
        str(checkpoint),
        "--config",
        str(config),
        "--out",
        str(output),
        "--set",
        "eval_offset=100",
        "--set",
        "real_train_tokens=500",
    ]
    script = f"""
import importlib.abc
import sys
from pathlib import Path

blocked = {{"torch", "transformers", "safetensors", "datasets"}}
attempted = []
assert not any(name.split(".")[0] in blocked for name in sys.modules)
class NoBackend(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in blocked:
            attempted.append(fullname)
            raise AssertionError("Unexpected backend import: " + fullname)
        return None
sys.meta_path.insert(0, NoBackend())
from litl.cli import main
from litl.core.errors import RecipeValidationError

# Observe the handled domain error without depending on a private CLI helper.
errors = []
def trace(frame, event, arg):
    if event == "exception" and isinstance(arg[1], RecipeValidationError):
        errors.append(arg[1])
    return trace
sys.settrace(trace)
try:
    status = main({arguments!r})
finally:
    sys.settrace(None)
assert status == 1, status
assert any("eval_offset" in str(error) and "real_train_tokens" in str(error)
           for error in errors), "Leakage must be a RecipeValidationError"
assert attempted == []
assert not any(name.split(".")[0] in blocked for name in sys.modules)
assert not Path({str(output)!r}).exists()
raise SystemExit(status)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=_offline_hf_environment(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert result.stdout == ""
    assert not output.exists()
    assert not output.with_name(output.name + ".provenance.json").exists()
    assert list(checkpoint.iterdir()) == []
    assert "Traceback" not in result.stderr
    assert len(result.stderr.strip().splitlines()) == 1
    assert result.stderr.startswith("litl:")
    assert "eval_offset" in result.stderr and "real_train_tokens" in result.stderr


def _eval_cli(arguments: list[str]) -> subprocess.CompletedProcess[str]:
    executable = shutil.which("litl")
    assert executable is not None, "Install the litl console script"
    # A fresh process imports optional backends only for marked callers.
    return subprocess.run(
        [executable, *arguments],
        cwd=ROOT,
        env=_offline_hf_environment(),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


def _write_local_eval_config(tmp_path: Path, model: Path) -> Path:
    data = tmp_path / "heldout.txt"
    data.write_text(
        " ".join(f"t{3 + index % 61}" for index in range(80)), encoding="utf-8"
    )
    config = tmp_path / "local_eval.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "dataset_source": "local_text",
                "dataset_path": str(data),
                "tokenizer": str(model),
                "eval_tokens": 40,
                "seq_len": 8,
                "eval_offset": 8,
                "real_train_tokens": 8,
                "eval_micro_batch": 2,
                "device": "cpu",
                "dtype": "float32",
            }
        ),
        encoding="utf-8",
    )
    return config


@pytest.mark.parametrize("target_kind", ["run", "checkpoint", "standalone"])
def test_cli_eval_writes_atomic_provenance_with_resolved_config_and_local_hashes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target_kind: str,
) -> None:
    from litl.evaluators.hf import (
        HFPerplexityEvaluator,
        HFPerplexityEvaluatorConfig,
    )

    cli = importlib.import_module("litl.cli")
    registry = _registry(monkeypatch)
    registry.register(SlotKind.EVALUATOR, "hf_perplexity", HFPerplexityEvaluator)
    run = tmp_path / "run"
    recipe = _write_recipe(tmp_path)
    assert cli.main(["search", str(recipe), "--out", str(run)], registry=registry) == 0
    checkpoints = [run / "checkpoints" / f"step_{step:06d}" for step in (2, 4)]
    model = tmp_path / "standalone"
    model.mkdir()
    if target_kind == "run":
        target, expected_paths, expected_steps = run, checkpoints, [2, 4]
    elif target_kind == "checkpoint":
        target, expected_paths, expected_steps = checkpoints[1], checkpoints[1:], [4]
    else:
        target, expected_paths, expected_steps = model, [model], [0]
    before = _run_files(target)
    config = _write_local_eval_config(tmp_path, model)
    output = tmp_path / "results" / "eval.jsonl"
    sidecar = output.with_name(output.name + ".provenance.json")
    evaluated: list[Path] = []

    def evaluate(
        self: HFPerplexityEvaluator, checkpoint: CheckpointRef
    ) -> dict[str, float]:
        # Exercise the actual CLI/config path without loading optional ML backends.
        assert not output.exists() and not sidecar.exists()
        evaluated.append(checkpoint.path)
        return {"loss": 0.5}

    monkeypatch.setattr(HFPerplexityEvaluator, "evaluate", evaluate)
    original_replace = os.replace
    replacements: list[Path] = []

    def replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        source, destination = Path(src), Path(dst)
        if destination in (output, sidecar):
            assert source.is_file() and source != destination
            assert source.parent == destination.parent
            assert evaluated == expected_paths
            if destination == sidecar:
                assert _strict_json(source)["schema_version"] == 1
            replacements.append(destination)
        original_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", replace)
    assert (
        cli.main(
            [
                "eval",
                str(target),
                "--config",
                str(config),
                "--out",
                str(output),
                "--set",
                "eval_micro_batch=3",
            ],
            registry=registry,
        )
        == 0
    )
    assert output.is_file()
    events = [json.loads(line) for line in output.read_text().splitlines()]
    assert [event["step"] for event in events] == expected_steps
    assert sidecar.is_file(), "litl eval needs an adjacent provenance sidecar"
    provenance = _strict_json(sidecar)
    assert provenance["schema_version"] == 1
    assert provenance["target"] == str(target)
    assert provenance["evaluator_type"] == "hf_perplexity"
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["eval_micro_batch"] = 3
    resolved = HFPerplexityEvaluatorConfig.model_validate(data).model_dump(mode="json")
    assert provenance["resolved_config"] == resolved
    canonical = json.dumps(resolved, sort_keys=True, separators=(",", ":"))
    assert provenance["config_sha256"] == hashlib.sha256(canonical.encode()).hexdigest()
    assert (
        provenance["dataset_sha256"]
        == hashlib.sha256(Path(resolved["dataset_path"]).read_bytes()).hexdigest()
    )
    assert provenance["checkpoints"] == [
        {"path": str(path), "step": step}
        for path, step in zip(expected_paths, expected_steps, strict=True)
    ]
    assert sorted(replacements) == sorted([output, sidecar])
    assert {path.name for path in output.parent.iterdir()} == {
        output.name,
        sidecar.name,
    }
    assert _run_files(target) == before


@pytest.mark.parametrize(
    "override,diagnostic",
    [("eval_tokens=0", "eval_tokens"), ("eval_offset=0", "real_train_tokens")],
)
def test_cli_eval_invalid_config_leaves_no_output_or_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    override: str,
    diagnostic: str,
) -> None:
    from litl.evaluators.hf import HFPerplexityEvaluator

    cli = importlib.import_module("litl.cli")
    registry = _registry(monkeypatch)
    registry.register(SlotKind.EVALUATOR, "hf_perplexity", HFPerplexityEvaluator)
    target = tmp_path / "checkpoint"
    target.mkdir()
    config = _write_local_eval_config(tmp_path, target)
    output = tmp_path / "results" / "eval.jsonl"

    def unexpected_evaluation(
        self: HFPerplexityEvaluator, checkpoint: CheckpointRef
    ) -> dict[str, float]:
        pytest.fail("Invalid evaluator config must fail before model evaluation")

    monkeypatch.setattr(HFPerplexityEvaluator, "evaluate", unexpected_evaluation)
    assert (
        cli.main(
            [
                "eval",
                str(target),
                "--config",
                str(config),
                "--out",
                str(output),
                "--set",
                override,
            ],
            registry=registry,
        )
        == 1
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("litl:")
    assert len(captured.err.splitlines()) == 1
    assert diagnostic in captured.err and "Traceback" not in captured.err
    assert not output.exists()
    assert not output.with_name(output.name + ".provenance.json").exists()
    assert not output.parent.exists()


def _read_eval_events(path: Path) -> list[EvalEvent]:
    import math

    def reject_constant(value: str) -> Any:
        raise AssertionError(f"Non-finite JSON constant: {value}")

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines, "Evaluation must emit at least one JSON line"
    events = []
    for line in lines:
        record = json.loads(line, parse_constant=reject_constant)
        assert record.pop("event_type") == "eval"
        event = EvalEvent(**record)
        assert event.schema_version == 1
        assert type(event.step) is int and event.step >= 0
        assert type(event.wall_clock_seconds) is float
        assert math.isfinite(event.wall_clock_seconds) and event.wall_clock_seconds >= 0
        assert event.cumulative_flops is None or (
            type(event.cumulative_flops) is float
            and math.isfinite(event.cumulative_flops)
            and event.cumulative_flops >= 0
        )
        assert {
            "loss",
            "perplexity",
            "eval_tokens",
            "num_chunks",
        } <= event.metrics.keys()
        assert all(
            type(value) is float and math.isfinite(value)
            for value in event.metrics.values()
        )
        assert event.metrics["perplexity"] == pytest.approx(
            math.exp(event.metrics["loss"]), abs=1e-6, rel=0
        )
        assert event.metrics["eval_tokens"] == 40.0
        assert event.metrics["num_chunks"] == 5.0
        events.append(event)
    return events


@pytest.mark.torch
def test_cli_eval_run_orders_checkpoints_and_preserves_recorded_budget(
    tmp_path: Path, epigen_tiny_model: Path
) -> None:
    recipe = yaml.safe_load((ROOT / "recipes/epigen_smoke.yaml").read_text())
    for slot in ("source", "learner"):
        recipe[slot]["params"].update(model=str(epigen_tiny_model), device="cpu")
    recipe["source"]["params"]["max_new_tokens"] = 8
    recipe["optimizer"]["params"]["batch_size"] = 2
    recipe["loop"].update(checkpoint_every=2, probe_steps=1)
    recipe["budget"] = {"max_steps": 4}
    search_config = tmp_path / "search.yaml"
    search_config.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    run = tmp_path / "run"
    search = _eval_cli(["search", str(search_config), "--out", str(run)])
    assert search.returncode == 0, search.stdout + search.stderr
    checkpoints = [run / "checkpoints" / f"step_{step:06d}" for step in (2, 4)]
    assert all((checkpoint / "state.json").is_file() for checkpoint in checkpoints)
    states = [_strict_json(checkpoint / "state.json") for checkpoint in checkpoints]
    # Reverse directory insertion order: evaluation must sort completed steps.
    moved = checkpoints[0].with_name("reorder.tmp")
    checkpoints[0].rename(moved)
    moved.rename(checkpoints[0])
    before = _run_files(run)
    config = _write_local_eval_config(tmp_path, epigen_tiny_model)
    output = tmp_path / "eval_out.jsonl"
    result = _eval_cli(
        ["eval", str(run), "--config", str(config), "--out", str(output)]
    )
    assert result.returncode == 0, result.stdout + result.stderr
    events = _read_eval_events(output)
    assert [event.step for event in events] == [2, 4]
    for event, state in zip(events, states, strict=True):
        budget = state["budget"]
        assert event.step == state["completed_steps"]
        assert event.cumulative_flops == (
            budget["source_gen_flops"]
            + budget["source_train_flops"]
            + budget["learner_flops"]
        )
        assert event.wall_clock_seconds == budget["wall_clock_seconds"]
    assert _run_files(run) == before


@pytest.mark.torch
def test_cli_eval_standalone_pretrained_matches_litl_snapshot(
    tmp_path: Path, epigen_tiny_model: Path
) -> None:
    from litl.learners.hf import HFLearner, HFLearnerConfig

    snapshot = HFLearner(HFLearnerConfig(model=str(epigen_tiny_model))).snapshot(
        tmp_path / "snapshot"
    )
    config = _write_local_eval_config(tmp_path, epigen_tiny_model)
    before_model = _run_files(epigen_tiny_model)
    before_snapshot = _run_files(snapshot.path)
    results = []
    for name, checkpoint in (
        ("single", epigen_tiny_model),
        ("snapshot", snapshot.path),
    ):
        output = tmp_path / f"{name}_eval.jsonl"
        result = _eval_cli(
            ["eval", str(checkpoint), "--config", str(config), "--out", str(output)]
        )
        assert result.returncode == 0, result.stdout + result.stderr
        events = _read_eval_events(output)
        assert len(events) == 1
        results.append(events[0])
    for key in ("loss", "perplexity", "eval_tokens", "num_chunks"):
        assert results[0].metrics[key] == pytest.approx(
            results[1].metrics[key], abs=1e-6, rel=0
        )
    assert _run_files(epigen_tiny_model) == before_model
    assert _run_files(snapshot.path) == before_snapshot
