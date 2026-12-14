"""Offline Step 14 rollback integration with the existing mixture/UCB contracts."""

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
from dataclasses import dataclass, replace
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
from litl.core.errors import RecipeValidationError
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
    Provenance,
    RollbackOptimizerInit,
    Source,
    StepEvent,
    token_weighted_mean,
)
from litl.core.loop import LoopDriver
from litl.core.registry import PluginRegistry, SlotKind
from litl.core.store import ExampleStore, dumps_plain, loads_plain
from litl.signals.epiplexity import EpiplexitySignal, EpiplexitySignalConfig

_PROBE_STEPS = 8


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def deny_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Step 14 integration must never access the network")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket, "create_connection", deny_network)


@pytest.fixture
def domains(tmp_path: Path) -> dict[str, str]:
    paths = {}
    for domain, rows in {
        "science": ["t3 t4 t5", "t3 t6 t7 t8"],
        "history": ["t9 t10 t11", "t12 t13 t14 t15 t16"],
    }.items():
        path = tmp_path / f"{domain}.parquet"
        pq.write_table(pa.table({"text": rows, "id": ["first", "second"]}), path)
        paths[domain] = str(path)
    return paths


def _plugins(
    domains: dict[str, str], optimizer_name: str
) -> tuple[Source, Optimizer, dict[str, Any]]:
    # Runtime lookup allows Pass A collection and strict typing to succeed while
    # the absent implementation fails at execution rather than test collection.
    mixture = importlib.import_module("litl.sources.mixture")
    if optimizer_name == "episelect":
        episelect = importlib.import_module("litl.optimizers.episelect")
        params: dict[str, Any] = {
            "domains": list(domains),
            "initial_tokens": 1,
            "tokens_per_step": 1,
            "forecast_tokens": 8,
            "batch_size": 2,
            "ema": 0.0,
        }
        optimizer = episelect.EpiSelectOptimizer(
            episelect.EpiSelectOptimizerConfig(**params)
        )
    else:
        assert optimizer_name == "ucb_bandit"
        bandit = importlib.import_module("litl.optimizers.bandit")
        params = {
            "arms": [
                {"weights": {name: float(name == selected) for name in domains}}
                for selected in domains
            ],
            "batch_size": 2,
            "exploration": 0.0,
        }
        optimizer = bandit.UCBBanditOptimizer(bandit.UCBBanditOptimizerConfig(**params))
    source = mixture.MixtureSource(mixture.MixtureSourceConfig(domains=domains))
    return cast(Source, source), cast(Optimizer, optimizer), params


class _EmptyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class _CurveLearner:
    """Deterministic plain learner with identifiable per-domain power-law curves."""

    config_schema: ClassVar[type[BaseModel]] = _EmptyConfig

    def __init__(self, *, flops: float | None = 30.0) -> None:
        self.weight = 10.0
        self.completed_steps = 0
        self.flops = flops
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
                            targets := sum(
                                len(str(example.payload["text"]).split()) - 1
                                for example in batch
                            )
                        ),
                        targets,
                    )
                    for batch in batches
                )
                for name, batches in eval_batches.items()
            }

        observed_domains = {
            example.provenance.metadata["domain"] for example in examples
        }
        assert len(observed_domains) == 1, "A per-domain probe must use one domain"
        science = observed_domains == {"science"}
        entropy, amplitude, exponent = (0.75, 4.0, 0.6) if science else (3.0, 0.25, 0.1)
        curve = tuple(
            entropy + amplitude * (1.0 + index) ** -exponent for index in range(steps)
        )
        before = losses()
        self.weight -= curve[0] - curve[-1]
        self.completed_steps += steps
        return ProbeArtifacts(
            pre_eval_losses=before if request.pre_eval_losses else {},
            post_eval_losses=losses() if request.post_eval_losses else {},
            train_loss_curve=curve if request.train_loss_curve else (),
            learner_steps=steps,
            train_flops=24.0,
            eval_flops=6.0,
            flops=self.flops,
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
    optimizer_name: str,
    optimizer_init: RollbackOptimizerInit,
    *,
    max_steps: int = 4,
    checkpoint_every: int = 2,
    storage_root: Path | None = None,
    learner: Learner | None = None,
    learner_params: dict[str, Any] | None = None,
    max_total_flops: float | None = None,
) -> _Harness:
    source, optimizer, optimizer_params = _plugins(domains, optimizer_name)
    learner = _CurveLearner() if learner is None else learner
    recorder = _Recorder()
    budget = BudgetConfig(max_steps=max_steps, max_total_flops=max_total_flops)
    recipe = RecipeConfig(
        name="step-14-offline",
        source=SlotConfig(type="mixture", params={"domains": domains}),
        optimizer=SlotConfig(type=optimizer_name, params=optimizer_params),
        learner=SlotConfig(type="local-test", params=learner_params or {}),
        signal=SlotConfig(type="epiplexity"),
        loop=LoopConfig(
            learner_plan=LearnerPlan.ROLLBACK,
            rollback_optimizer=optimizer_init,
            seed=17,
            probe_steps=_PROBE_STEPS,
            checkpoint_every=checkpoint_every,
            sample_log_every=None,
        ),
        budget=budget,
    )
    storage_root = root if storage_root is None else storage_root
    heldout = (
        Example("heldout-1", {"text": "t3 t4 t5"}, Provenance("fixture", 0)),
        Example("heldout-2", {"text": "t9 t10 t11 t12"}, Provenance("fixture", 0)),
    )
    driver = LoopDriver(
        recipe,
        source,
        learner,
        EpiplexitySignal(EpiplexitySignalConfig()),
        optimizer,
        ExampleStore(storage_root / "store"),
        ContentAddressedCache(storage_root / "cache"),
        ComputeBudgetTracker(budget, clock=lambda: 0.0),
        root,
        observers=(recorder,),
        eval_batches={"heldout": heldout},
        clock=lambda: 0.0,
    )
    return _Harness(driver, source, optimizer, learner, recorder)


@pytest.mark.parametrize("optimizer_name", ["episelect", "ucb_bandit"])
@pytest.mark.parametrize("optimizer_init", list(RollbackOptimizerInit))
def test_rollback_checkpoint_resume_is_bitwise_exact(
    tmp_path: Path,
    domains: dict[str, str],
    optimizer_name: str,
    optimizer_init: RollbackOptimizerInit,
) -> None:
    reference = _harness(
        tmp_path / "reference", domains, optimizer_name, optimizer_init
    )
    full_summary = reference.driver.run()
    partial = _harness(
        tmp_path / "resumed", domains, optimizer_name, optimizer_init, max_steps=2
    )
    checkpoint = partial.driver.run().last_checkpoint
    assert checkpoint is not None
    saved = json.loads((checkpoint / "state.json").read_text())
    assert saved["version"] == 2
    assert saved["source_snapshot"] is None
    assert loads_plain(saved["source_state"]) == partial.source.state_dict()
    assert loads_plain(saved["optimizer_state"]) == partial.optimizer.state_dict()
    resumed = _harness(tmp_path / "resumed", domains, optimizer_name, optimizer_init)
    summary = resumed.driver.run(resume_from=checkpoint)
    assert replace(summary, last_checkpoint=None) == replace(
        full_summary, last_checkpoint=None
    )
    assert summary.completed_steps == 4
    assert summary.total_flops == 120.0
    assert summary.source_gen_flops == summary.source_train_flops == 0.0
    assert summary.generated_tokens == 0
    assert summary.learner_steps == 4 * _PROBE_STEPS
    assert resumed.source.state_dict() == reference.source.state_dict()
    assert resumed.source.state_dict()["generation_count"] == 4
    assert resumed.optimizer.state_dict() == reference.optimizer.state_dict()
    assert (
        partial.recorder.events + resumed.recorder.events == reference.recorder.events
    )
    ids = [item for event in reference.recorder.events for item in event.generated_ids]
    assert len(set(ids)) == len(ids) == 8
    for harness in (reference, partial, resumed):
        assert isinstance(harness.learner, _CurveLearner)
        assert harness.learner.weight.hex() == (10.0).hex()
        assert harness.learner.state_dict() == {"completed_steps": 0}
        assert all(value is optimizer_init for value in harness.learner.probes)
    for event in reference.recorder.events:
        assert event.schema_version == 2
        assert event.learner_steps == _PROBE_STEPS
        assert event.persistent_learner_steps == 0
        assert event.measure_learner_flops == event.learner_flops == 30.0
        assert event.update_learner_flops == 0.0
        assert event.source_gen_flops == event.source_train_flops == 0.0
        assert event.generated_tokens == 0
        assert event.optimizer_metrics
        assert len(cast(list[float], event.signal.diagnostics["train_loss_curve"])) == (
            _PROBE_STEPS
        )
        assert event.signal.value == pytest.approx(
            sum(
                token_weighted_mean(event.pre_eval_losses[name])
                - token_weighted_mean(event.post_eval_losses[name])
                for name in event.pre_eval_losses
            )
        )
        assert event.conditioning is not None
        weights = event.conditioning["weights"]
        assert sorted(weights.values()) == [0.0, 1.0]
    if optimizer_name == "episelect":
        learned_weights = cast(Any, reference.optimizer).domain_weights()
        assert learned_weights["science"] > learned_weights["history"]


@pytest.mark.parametrize("optimizer_name", ["episelect", "ucb_bandit"])
@pytest.mark.parametrize("optimizer_init", list(RollbackOptimizerInit))
@pytest.mark.parametrize("flops", [30.0, None])
def test_identical_arms_and_seeds_hit_rollback_caches(
    tmp_path: Path,
    domains: dict[str, str],
    optimizer_name: str,
    optimizer_init: RollbackOptimizerInit,
    flops: float | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = tmp_path / "shared"
    first = _harness(
        tmp_path / "first",
        domains,
        optimizer_name,
        optimizer_init,
        checkpoint_every=100,
        storage_root=storage,
        learner=_CurveLearner(flops=flops),
    )
    first_summary = first.driver.run()
    second = _harness(
        tmp_path / "second",
        domains,
        optimizer_name,
        optimizer_init,
        checkpoint_every=100,
        storage_root=storage,
        learner=_CurveLearner(flops=flops),
    )

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Identical rollback runs must reuse both caches")

    monkeypatch.setattr(second.source, "generate", forbidden)
    monkeypatch.setattr(second.learner, "probe", forbidden)
    second_summary = second.driver.run()
    assert second_summary == first_summary
    assert second.recorder.events == first.recorder.events
    assert second.source.state_dict() == first.source.state_dict()
    assert second.optimizer.state_dict() == first.optimizer.state_dict()
    assert second.source.state_dict()["generation_count"] == 4
    assert second_summary.total_flops == (120.0 if flops is not None else None)
    assert second_summary.learner_steps == 4 * _PROBE_STEPS
    assert second_summary.source_gen_flops == second_summary.source_train_flops == 0.0
    assert all(event.learner_flops == flops for event in second.recorder.events)
    assert isinstance(second.learner, _CurveLearner)
    assert second.learner.probes == []
    assert second.learner.weight == 10.0


def test_unknown_probe_flops_reject_compute_cap(
    tmp_path: Path, domains: dict[str, str]
) -> None:
    harness = _harness(
        tmp_path / "unknown-flops",
        domains,
        "episelect",
        RollbackOptimizerInit.CARRY,
        learner=_CurveLearner(flops=None),
        max_total_flops=100.0,
    )
    with pytest.raises(RecipeValidationError, match="[Uu]nknown|FLOPs|flops"):
        harness.driver.run()
    assert harness.driver.budget.steps == 0
    assert harness.recorder.events == []


def test_episelect_entrypoint_uses_live_package_layout() -> None:
    project = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())
    target = "litl.optimizers.episelect:EpiSelectOptimizer"
    assert project["project"]["entry-points"]["litl.optimizers"]["episelect"] == target
    cls = PluginRegistry().get(SlotKind.OPTIMIZER, "episelect")
    assert f"{cls.__module__}:{cls.__name__}" == target


def test_import_schema_recipe_discovery_and_sampling_block_backends(
    tmp_path: Path, domains: dict[str, str]
) -> None:
    script = textwrap.dedent(
        """
        import importlib.abc
        import json
        import socket
        import sys
        from pathlib import Path

        forbidden = {"torch", "transformers", "safetensors", "datasets"}
        assert forbidden.isdisjoint(sys.modules)
        class BlockBackends(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.partition(".")[0] in forbidden:
                    raise AssertionError("Unexpected backend import: " + fullname)
        sys.meta_path.insert(0, BlockBackends())
        def deny_network(*args, **kwargs):
            raise AssertionError("Offline Step 14 test attempted network access")
        socket.socket.connect = deny_network
        socket.create_connection = deny_network
        from litl.optimizers.episelect import (
            EpiSelectOptimizer, EpiSelectOptimizerConfig,
        )
        from litl.sources.mixture import MixtureSource, MixtureSourceConfig
        from litl.signals.epiplexity import EpiplexitySignal, EpiplexitySignalConfig
        from litl.core.config import load_recipe
        from litl.core.interfaces import LoopContext, ProbeArtifacts
        from litl.core.registry import PluginRegistry, SlotKind
        from litl.core.store import dumps_plain, loads_plain
        domains = json.loads(sys.argv[1])
        params = dict(domains=list(domains), initial_tokens=1, tokens_per_step=1,
                      forecast_tokens=8, batch_size=2)
        config = EpiSelectOptimizerConfig(**params)
        assert config.model_config["extra"] == "forbid"
        assert config.model_config["frozen"] is True
        assert config.model_config["allow_inf_nan"] is False
        registry = PluginRegistry()
        assert registry.get(SlotKind.OPTIMIZER, "episelect") is EpiSelectOptimizer
        recipe_path = Path(sys.argv[2]) / "episelect-offline.yaml"
        # JSON is a YAML subset. Schema validation must not open model/corpus paths.
        recipe_path.write_text(json.dumps({
            "name": "step14-import-isolation",
            "source": {"type": "mixture", "params": {"domains": domains}},
            "learner": {"type": "hf", "params": {"model": "absent-local-model"}},
            "signal": {"type": "epiplexity"},
            "optimizer": {"type": "episelect", "params": params},
            "loop": {"learner_plan": "rollback", "probe_steps": 8},
            "budget": {"max_steps": 2},
        }))
        validated = load_recipe(recipe_path)
        assert validated.recipe.optimizer.type == "episelect"
        assert validated.resolved_recipe().loop.probe_steps == 8
        optimizer = EpiSelectOptimizer.from_config(config)
        source = MixtureSource.from_config(MixtureSourceConfig(domains=domains))
        signal = EpiplexitySignal(EpiplexitySignalConfig())
        ctx = LoopContext(step=0, seed=17)
        spec = optimizer.ask(ctx)
        result = source.generate(spec, seed=17)
        curve = tuple(0.75 + 4.0 * (index + 1) ** -0.6 for index in range(8))
        reward = signal.compute(ProbeArtifacts(train_loss_curve=curve), ctx)
        ids = tuple(x.id for x in result.examples)
        assert optimizer.tell(spec, ids, reward) is None
        assert result.flops == 0.0 and result.generated_tokens == 0
        state = optimizer.state_dict()
        optimizer.load_state_dict(loads_plain(dumps_plain(state)))
        assert optimizer.state_dict() == state
        assert forbidden.isdisjoint(sys.modules)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, json.dumps(domains), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _backend_state(value: Any) -> Any:
    """Detach backend state recursively before comparing through the plain codec."""
    if isinstance(value, dict):
        return {key: _backend_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_backend_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_backend_state(item) for item in value)
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().copy()
    return value


@pytest.mark.torch
@pytest.mark.parametrize("optimizer_name", ["episelect", "ucb_bandit"])
@pytest.mark.parametrize("optimizer_init", list(RollbackOptimizerInit))
def test_tiny_local_hf_checkpoint_resume_preserves_cpu_bits_and_rng(
    tmp_path: Path,
    domains: dict[str, str],
    epigen_tiny_model: Path,
    optimizer_name: str,
    optimizer_init: RollbackOptimizerInit,
) -> None:
    torch = importlib.import_module("torch")
    hf = importlib.import_module("litl.learners.hf")
    params = {"model": str(epigen_tiny_model), "device": "cpu", "lr": 0.01}

    def new_learner(*, seed_gradients: bool = False) -> Any:
        learner = hf.HFLearner(hf.HFLearnerConfig(**params))
        if seed_gradients:
            for parameter in learner._model.parameters():
                parameter.grad = torch.full_like(parameter, 0.125)
        return learner

    def capture(learner: Any) -> str:
        return dumps_plain(
            _backend_state(
                {
                    "weights": learner._model.state_dict(),
                    "optimizer": learner._optimizer.state_dict(),
                    "control": learner.state_dict(),
                    "gradients": [p.grad for p in learner._model.parameters()],
                    "modes": [m.training for m in learner._model.modules()],
                }
            )
        )

    original = new_learner(seed_gradients=True)
    before = capture(original)
    python_rng = random.getstate()
    numpy_rng = dumps_plain(np.random.get_state())
    torch_rng = torch.get_rng_state().clone()
    reference = _harness(
        tmp_path / "hf-reference",
        domains,
        optimizer_name,
        optimizer_init,
        learner=original,
        learner_params=params,
    )
    full_summary = reference.driver.run()
    assert capture(original) == before
    assert random.getstate() == python_rng
    assert dumps_plain(np.random.get_state()) == numpy_rng
    assert torch.equal(torch.get_rng_state(), torch_rng)
    # Probes preserve caller gradients above. Checkpoints contain weights,
    # optimizer and control state, so resume starts at a clean-gradient boundary.
    for parameter in original._model.parameters():
        parameter.grad = None
    before = capture(original)
    partial_learner = new_learner()
    partial = _harness(
        tmp_path / "hf-resumed",
        domains,
        optimizer_name,
        optimizer_init,
        max_steps=2,
        learner=partial_learner,
        learner_params=params,
    )
    checkpoint = partial.driver.run().last_checkpoint
    assert checkpoint is not None
    assert capture(partial_learner) == before
    resumed_learner = new_learner()
    resumed = _harness(
        tmp_path / "hf-resumed",
        domains,
        optimizer_name,
        optimizer_init,
        learner=resumed_learner,
        learner_params=params,
    )
    summary = resumed.driver.run(resume_from=checkpoint)
    assert replace(summary, last_checkpoint=None) == replace(
        full_summary, last_checkpoint=None
    )
    assert capture(resumed_learner) == before
    assert resumed.optimizer.state_dict() == reference.optimizer.state_dict()
    assert resumed.source.state_dict() == reference.source.state_dict()
    assert (
        partial.recorder.events + resumed.recorder.events == reference.recorder.events
    )
    assert summary.completed_steps == 4
    assert summary.learner_steps == 4 * _PROBE_STEPS
    assert summary.source_gen_flops == summary.source_train_flops == 0.0
    assert summary.total_flops is not None and summary.total_flops > 0.0
    assert all(np.isfinite(event.signal.value) for event in reference.recorder.events)
    assert random.getstate() == python_rng
    assert dumps_plain(np.random.get_state()) == numpy_rng
    assert torch.equal(torch.get_rng_state(), torch_rng)
