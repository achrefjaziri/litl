"""Offline Step 13 integration with rollback, checkpoints, and lazy discovery."""

from __future__ import annotations

import importlib
import json
import random
import socket
import subprocess
import sys
import textwrap
import tomllib
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import BaseModel, ConfigDict

from litl.core.budget import ComputeBudgetTracker
from litl.core.cache import ContentAddressedCache
from litl.core.config import BudgetConfig, LoopConfig, RecipeConfig, SlotConfig
from litl.core.interfaces import (
    ArtifactRequest,
    BatchLoss,
    CheckpointRef,
    EvalEvent,
    EvalResult,
    Example,
    Learner,
    LearnerPlan,
    Optimizer,
    ProbeArtifacts,
    RollbackOptimizerInit,
    Source,
    StepEvent,
    token_weighted_mean,
)
from litl.core.loop import LoopDriver
from litl.core.registry import PluginRegistry, SlotKind
from litl.core.store import ExampleStore, dumps_plain, loads_plain
from litl.signals.epiplexity import EpiplexitySignal, EpiplexitySignalConfig


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def deny_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Step 13 tests must never access the network")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket, "create_connection", deny_network)


@pytest.fixture
def domains(tmp_path: Path) -> dict[str, str]:
    paths = {}
    for name, rows in {
        "science": ["t3 t4 t5", "t3 t6 t7 t8"],
        "history": ["t9 t10 t11", "t12 t13 t14 t15 t16"],
    }.items():
        path = tmp_path / f"{name}.parquet"
        pq.write_table(pa.table({"text": rows, "id": ["first", "second"]}), path)
        paths[name] = str(path)
    return paths


def _plugins(domains: dict[str, str]) -> tuple[Source, Optimizer, dict[str, Any]]:
    # Runtime lookup makes Pass A collection and strict typing succeed before the
    # production modules exist. Missing implementations fail at test execution.
    source_module = importlib.import_module("litl.sources.mixture")
    optimizer_module = importlib.import_module("litl.optimizers.bandit")
    params: dict[str, Any] = {
        "arms": [
            {"weights": {"science": 1.0, "history": 0.0}},
            {"weights": {"science": 0.0, "history": 1.0}},
        ],
        "batch_size": 2,
        "exploration": 2.0,
        "include_generated": True,
    }
    source = source_module.MixtureSource(
        source_module.MixtureSourceConfig(domains=domains)
    )
    optimizer = optimizer_module.UCBBanditOptimizer(
        optimizer_module.UCBBanditOptimizerConfig(**params)
    )
    return cast(Source, source), cast(Optimizer, optimizer), params


class _EmptyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class _RollbackLearner:
    """Plain deterministic learner exposing real grouped loss and snapshot APIs."""

    config_schema: ClassVar[type[BaseModel]] = _EmptyConfig

    def __init__(self) -> None:
        self.weight = 2.0
        self.completed_steps = 0
        self.probes: list[RollbackOptimizerInit] = []

    def evaluate(self, examples: tuple[Example, ...]) -> EvalResult:
        return EvalResult(self.weight, tuple(self.weight for _ in examples), 0.0)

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
        original_weight, original_steps = self.weight, self.completed_steps
        self.probes.append(optimizer_init)
        try:
            return self.train_step(
                examples,
                eval_batches=eval_batches,
                request=request,
                steps=steps,
                seed=seed,
            )
        finally:
            self.weight, self.completed_steps = original_weight, original_steps

    def train_step(
        self,
        examples: tuple[Example, ...],
        *,
        eval_batches: dict[str, tuple[tuple[Example, ...], ...]],
        request: ArtifactRequest,
        steps: int,
        seed: int,
    ) -> ProbeArtifacts:
        def losses() -> dict[str, tuple[BatchLoss, ...]]:
            return {
                name: tuple(
                    BatchLoss(
                        self.weight
                        * (
                            count := sum(
                                len(str(example.payload["text"]).split()) - 1
                                for example in batch
                            )
                        ),
                        count,
                    )
                    for batch in batches
                )
                for name, batches in eval_batches.items()
            }

        pre = losses()
        reward = 0.25 if str(examples[0].payload["text"]).startswith("t3 ") else 0.5
        curve = []
        for _ in range(steps):
            curve.append(self.weight)
            self.weight -= reward / steps
            self.completed_steps += 1
        return ProbeArtifacts(
            pre_eval_losses=pre if request.pre_eval_losses else {},
            post_eval_losses=losses() if request.post_eval_losses else {},
            train_loss_curve=tuple(curve) if request.train_loss_curve else (),
            learner_steps=steps,
            train_flops=24.0,
            eval_flops=6.0,
            flops=30.0,
        )

    def state_dict(self) -> dict[str, Any]:
        return {"completed_steps": self.completed_steps}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.completed_steps = state["completed_steps"]

    def snapshot(self, output_dir: Path) -> CheckpointRef:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "learner.json").write_text(
            dumps_plain({"weight": self.weight, "control": self.state_dict()})
        )
        return CheckpointRef(output_dir)

    def restore(self, checkpoint: CheckpointRef) -> None:
        saved = loads_plain((checkpoint.path / "learner.json").read_text())
        self.weight = saved["weight"]
        self.load_state_dict(saved["control"])


class _Recorder:
    config_schema: ClassVar[type[BaseModel]] = _EmptyConfig

    def __init__(self) -> None:
        self.events: list[StepEvent] = []

    def on_run_start(self, manifest: dict[str, Any]) -> None:
        pass

    def on_step(self, event: StepEvent) -> None:
        self.events.append(deepcopy(event))

    def on_eval(self, event: EvalEvent) -> None:
        pass

    def on_run_end(self, summary: dict[str, Any]) -> None:
        pass


@dataclass
class _Harness:
    driver: LoopDriver
    source: Source
    optimizer: Optimizer
    learner: Learner
    recorder: _Recorder


def _harness(
    root: Path,
    domains: dict[str, str],
    optimizer_init: RollbackOptimizerInit,
    *,
    max_steps: int = 4,
    checkpoint_every: int = 2,
    storage_root: Path | None = None,
    learner: Learner | None = None,
    learner_params: dict[str, Any] | None = None,
) -> _Harness:
    source, optimizer, optimizer_params = _plugins(domains)
    learner = _RollbackLearner() if learner is None else learner
    recorder = _Recorder()
    budget = BudgetConfig(max_steps=max_steps)
    recipe = RecipeConfig(
        name="step-13-offline",
        source=SlotConfig(type="mixture", params={"domains": domains}),
        optimizer=SlotConfig(type="ucb_bandit", params=optimizer_params),
        learner=SlotConfig(type="local-test", params=learner_params or {}),
        signal=SlotConfig(type="epiplexity", params={"eval_keys": ["generated"]}),
        loop=LoopConfig(
            learner_plan=LearnerPlan.ROLLBACK,
            rollback_optimizer=optimizer_init,
            seed=17,
            probe_steps=2,
            checkpoint_every=checkpoint_every,
            sample_log_every=None,
        ),
        budget=budget,
    )
    storage_root = root if storage_root is None else storage_root
    driver = LoopDriver(
        recipe,
        source,
        learner,
        EpiplexitySignal(EpiplexitySignalConfig(eval_keys=("generated",))),
        optimizer,
        ExampleStore(storage_root / "store"),
        ContentAddressedCache(storage_root / "cache"),
        ComputeBudgetTracker(budget, clock=lambda: 0.0),
        root,
        observers=(recorder,),
        clock=lambda: 0.0,
    )
    return _Harness(driver, source, optimizer, learner, recorder)


@pytest.mark.parametrize("optimizer_init", list(RollbackOptimizerInit))
def test_rollback_checkpoint_resume_is_exact(
    tmp_path: Path, domains: dict[str, str], optimizer_init: RollbackOptimizerInit
) -> None:
    reference = _harness(tmp_path / "reference", domains, optimizer_init)
    full_summary = reference.driver.run()
    partial = _harness(tmp_path / "resumed", domains, optimizer_init, max_steps=2)
    checkpoint = partial.driver.run().last_checkpoint
    assert checkpoint is not None
    saved = json.loads((checkpoint / "state.json").read_text())
    assert saved["version"] == 2
    assert saved["source_snapshot"] is None
    assert loads_plain(saved["source_state"]) == partial.source.state_dict()
    assert loads_plain(saved["optimizer_state"]) == partial.optimizer.state_dict()
    resumed = _harness(tmp_path / "resumed", domains, optimizer_init)
    summary = resumed.driver.run(resume_from=checkpoint)
    assert summary.completed_steps == full_summary.completed_steps == 4
    assert summary.total_flops == full_summary.total_flops == 120.0
    assert summary.source_gen_flops == summary.source_train_flops == 0.0
    assert summary.generated_tokens == 0
    assert summary.learner_steps == 8
    assert resumed.source.state_dict() == reference.source.state_dict()
    assert resumed.source.state_dict()["generation_count"] == 4
    assert resumed.optimizer.state_dict() == reference.optimizer.state_dict()
    assert sum(resumed.optimizer.state_dict()["counts"]) == 4
    assert (
        partial.recorder.events + resumed.recorder.events == reference.recorder.events
    )
    all_ids = [
        item for event in reference.recorder.events for item in event.generated_ids
    ]
    assert len(set(all_ids)) == len(all_ids) == 8
    for harness in (reference, partial, resumed):
        assert isinstance(harness.learner, _RollbackLearner)
        assert harness.learner.weight == 2.0
        assert harness.learner.state_dict() == {"completed_steps": 0}
        assert all(value is optimizer_init for value in harness.learner.probes)
    for event in reference.recorder.events:
        assert event.schema_version == 2
        assert event.learner_steps == 2
        assert event.persistent_learner_steps == 0
        assert event.measure_learner_flops == event.learner_flops == 30.0
        assert event.update_learner_flops == 0.0
        assert event.source_gen_flops == event.source_train_flops == 0.0
        assert event.generated_tokens == 0
        assert event.optimizer_metrics
        assert event.signal.value == pytest.approx(
            token_weighted_mean(event.pre_eval_losses["generated"])
            - token_weighted_mean(event.post_eval_losses["generated"])
        )


@pytest.mark.parametrize("optimizer_init", list(RollbackOptimizerInit))
def test_warm_caches_restore_source_state_and_charge_logical_work(
    tmp_path: Path,
    domains: dict[str, str],
    optimizer_init: RollbackOptimizerInit,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = tmp_path / "shared"
    first = _harness(
        tmp_path / "first",
        domains,
        optimizer_init,
        checkpoint_every=100,
        storage_root=storage,
    )
    first_summary = first.driver.run()
    second = _harness(
        tmp_path / "second",
        domains,
        optimizer_init,
        checkpoint_every=100,
        storage_root=storage,
    )

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("A warm rollback run must reuse generation/probe caches")

    monkeypatch.setattr(second.source, "generate", forbidden)
    monkeypatch.setattr(second.learner, "probe", forbidden)
    second_summary = second.driver.run()
    assert second_summary == first_summary
    assert second.recorder.events == first.recorder.events
    assert second.source.state_dict() == first.source.state_dict()
    assert second.optimizer.state_dict() == first.optimizer.state_dict()
    assert second.source.state_dict()["generation_count"] == 4
    assert second_summary.total_flops == 120.0
    assert second_summary.learner_steps == 8
    assert isinstance(second.learner, _RollbackLearner)
    assert second.learner.probes == []
    assert second.learner.weight == 2.0


@pytest.mark.parametrize(
    ("kind", "name", "target"),
    [
        (SlotKind.SOURCE, "mixture", "litl.sources.mixture:MixtureSource"),
        (SlotKind.OPTIMIZER, "ucb_bandit", "litl.optimizers.bandit:UCBBanditOptimizer"),
    ],
)
def test_entrypoints_use_live_package_layout(
    kind: SlotKind, name: str, target: str
) -> None:
    project = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())
    assert project["project"]["entry-points"][kind.entrypoint_group][name] == target
    cls = PluginRegistry().get(kind, name)
    assert f"{cls.__module__}:{cls.__name__}" == target


def test_import_schema_discovery_and_sampling_block_all_backends(
    domains: dict[str, str],
) -> None:
    script = textwrap.dedent(
        """
        import importlib.abc
        import json
        import socket
        import sys

        forbidden = {"torch", "transformers", "safetensors", "datasets"}
        assert forbidden.isdisjoint(sys.modules)
        class BlockBackends(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.partition(".")[0] in forbidden:
                    raise AssertionError("Unexpected backend import: " + fullname)
        sys.meta_path.insert(0, BlockBackends())
        def deny_network(*args, **kwargs):
            raise AssertionError("Offline Step 13 test attempted network access")
        socket.socket.connect = deny_network
        socket.create_connection = deny_network
        from litl.sources.mixture import MixtureSource, MixtureSourceConfig
        from litl.optimizers.bandit import UCBBanditOptimizer, UCBBanditOptimizerConfig
        from litl.core.interfaces import LoopContext, SignalResult
        from litl.core.registry import PluginRegistry, SlotKind
        from litl.core.store import dumps_plain, loads_plain
        source_config = MixtureSourceConfig(domains=json.loads(sys.argv[1]))
        optimizer_config = UCBBanditOptimizerConfig(
            arms=[{"weights": {"science": 1.0, "history": 0.0}}], batch_size=2
        )
        for config in (source_config, optimizer_config):
            assert config.model_config["extra"] == "forbid"
            assert config.model_config["frozen"] is True
            assert config.model_config["allow_inf_nan"] is False
        registry = PluginRegistry()
        assert registry.get(SlotKind.SOURCE, "mixture") is MixtureSource
        assert registry.get(SlotKind.OPTIMIZER, "ucb_bandit") is UCBBanditOptimizer
        source = MixtureSource.from_config(source_config)
        optimizer = UCBBanditOptimizer.from_config(optimizer_config)
        spec = optimizer.ask(LoopContext(step=0, seed=17))
        result = source.generate(spec, seed=17)
        assert len(result.examples) == 2
        assert result.flops == 0.0 and result.generated_tokens == 0
        assert optimizer.tell(spec, tuple(x.id for x in result.examples),
                              SignalResult(0.5)) is None
        for plugin in (source, optimizer):
            saved = plugin.state_dict()
            plugin.load_state_dict(loads_plain(dumps_plain(saved)))
            assert plugin.state_dict() == saved
        assert forbidden.isdisjoint(sys.modules)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, json.dumps(domains)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.torch
@pytest.mark.parametrize("optimizer_init", list(RollbackOptimizerInit))
def test_local_hf_rollback_preserves_weights_gradients_and_global_rng(
    tmp_path: Path,
    domains: dict[str, str],
    epigen_tiny_model: Path,
    optimizer_init: RollbackOptimizerInit,
) -> None:
    torch = importlib.import_module("torch")
    hf = importlib.import_module("litl.learners.hf")
    params = {"model": str(epigen_tiny_model), "device": "cpu", "lr": 0.001}
    learner = hf.HFLearner(hf.HFLearnerConfig(**params))
    for parameter in learner._model.parameters():
        parameter.grad = torch.full_like(parameter, 0.125)
    weights = {
        name: tensor.detach().cpu().numpy().tobytes()
        for name, tensor in learner._model.state_dict().items()
    }
    gradients = [
        p.grad.detach().cpu().numpy().tobytes() for p in learner._model.parameters()
    ]
    optimizer_state = deepcopy(learner._optimizer.state_dict())
    control = deepcopy(learner.state_dict())
    python_rng = random.getstate()
    numpy_rng = dumps_plain(np.random.get_state())
    torch_rng = torch.get_rng_state().clone()
    harness = _harness(
        tmp_path / "hf-loop",
        domains,
        optimizer_init,
        max_steps=2,
        learner=learner,
        learner_params=params,
    )
    summary = harness.driver.run()
    assert summary.completed_steps == 2
    assert summary.learner_steps == 4
    assert summary.total_flops is not None and summary.total_flops > 0.0
    assert summary.source_gen_flops == summary.source_train_flops == 0.0
    assert summary.last_checkpoint is not None
    assert harness.source.state_dict()["generation_count"] == 2
    assert harness.optimizer.state_dict()["counts"] == [1, 1]
    assert learner.state_dict() == control
    assert learner._optimizer.state_dict() == optimizer_state
    assert {
        name: tensor.detach().cpu().numpy().tobytes()
        for name, tensor in learner._model.state_dict().items()
    } == weights
    assert [
        p.grad.detach().cpu().numpy().tobytes() for p in learner._model.parameters()
    ] == gradients
    assert random.getstate() == python_rng
    assert dumps_plain(np.random.get_state()) == numpy_rng
    assert torch.equal(torch.get_rng_state(), torch_rng)
    assert all(np.isfinite(event.signal.value) for event in harness.recorder.events)
