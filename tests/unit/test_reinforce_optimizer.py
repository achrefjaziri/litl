"""Step 10 Pass A: framework-free REINFORCE contracts and driver integration.

Targets the requested litl.optimizers.reinforce path, superseding LADDER's old
plugins path. EpiGen 473ee8cc8eca16db28e16a4a06f362bfda18dff6 uses batch_size=32,
beta=0.99, and a zero initial baseline; advantages precede the EMA update.
Its unbounded buffer samples 16 whole batches. Here both buffer sizes are
explicit required ID counts, avoiding an invented cap or a batch/ID conversion.
Commit 3 adds whole-batch replay while retaining the example replay default.
"""

from __future__ import annotations

import importlib
import json
import math
import random
import subprocess
import sys
import tomllib
from copy import deepcopy
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, ClassVar, cast, get_type_hints

import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from litl.core.budget import ComputeBudgetTracker
from litl.core.cache import ContentAddressedCache
from litl.core.config import (
    BudgetConfig,
    LoopConfig,
    RecipeConfig,
    SlotConfig,
    validate_recipe,
)
from litl.core.errors import CapabilityMismatchError
from litl.core.interfaces import (
    ArtifactRequest,
    Capability,
    CheckpointRef,
    EvalEvent,
    EvalResult,
    Example,
    GenerationResult,
    GenerationSpec,
    LoopContext,
    Optimizer,
    ProbeArtifacts,
    Provenance,
    SignalResult,
    StepEvent,
    UpdateDirective,
    UpdateResult,
    WeightUpdate,
)
from litl.core.loop import LoopDriver
from litl.core.registry import PluginRegistry, SlotKind
from litl.core.store import ExampleStore, dumps_plain, loads_plain
from litl.testing import OptimizerContractTests

ROOT = Path(__file__).resolve().parents[2]
PARAMS = {
    "batch_size": 2,
    "ema_decay": 0.5,
    "buffer_size": 3,
    "buffer_sample_size": 2,
}


def _replay_ids(spec: Any) -> tuple[str, ...]:
    request_type = importlib.import_module("litl.core.interfaces").EvalRequest
    batches = spec.evals["buffer"].batches
    ids: tuple[str, ...] = batches[0] if batches else ()
    assert spec.evals == {"buffer": request_type(batches=(ids,) if ids else ())}
    return ids


def _group_losses(groups: dict[str, Any], mean: float) -> Any:
    batch_loss = importlib.import_module("litl.core.interfaces").BatchLoss
    return {
        name: tuple(batch_loss(mean * len(batch), len(batch)) for batch in batches)
        for name, batches in groups.items()
    }


def _optimizer(**overrides: Any) -> Optimizer:
    # Deferred until test execution: missing production code must not break collection.
    module = importlib.import_module("litl.optimizers.reinforce")
    config = module.ReinforceOptimizerConfig.model_validate(PARAMS | overrides)
    return cast(Optimizer, module.ReinforceOptimizer.from_config(config))


def _tell(
    optimizer: Optimizer, step: int, reward: float, ids: tuple[str, ...]
) -> UpdateDirective | None:
    spec = optimizer.ask(LoopContext(step=step, seed=17 + step))
    return optimizer.tell(spec, ids, SignalResult(reward))


def test_schema_metadata_and_factory() -> None:
    module = importlib.import_module("litl.optimizers.reinforce")
    cls, schema = module.ReinforceOptimizer, module.ReinforceOptimizerConfig
    assert set(module.__all__) == {"ReinforceOptimizer", "ReinforceOptimizerConfig"}
    hints = get_type_hints(cls)
    assert hints["required_capabilities"] == ClassVar[frozenset[Capability]]
    assert hints["config_schema"] == ClassVar[type[BaseModel]]
    assert cls.required_capabilities == frozenset({Capability.TRAINABLE})
    assert cls.config_schema is schema
    assert set(schema.model_fields) == {
        "batch_size",
        "ema_decay",
        "buffer_size",
        "buffer_sample_size",
        "frozengen",
        "nobuffer",
        "replay_unit",
        "include_generated",
    }
    assert schema.model_config["extra"] == "forbid"
    assert schema.model_config["frozen"] is True
    assert schema.model_config["allow_inf_nan"] is False
    assert schema.model_fields["buffer_size"].is_required()
    assert schema.model_fields["buffer_sample_size"].is_required()
    config = schema(buffer_size=64, buffer_sample_size=16)
    assert config.model_dump() == {
        "batch_size": 32,
        "ema_decay": 0.99,
        "buffer_size": 64,
        "buffer_sample_size": 16,
        "frozengen": False,
        "nobuffer": False,
        "replay_unit": "example",
        "include_generated": False,
    }
    assert isinstance(cls(config), Optimizer)
    assert isinstance(cls.from_config(config), Optimizer)
    with pytest.raises(ValidationError, match="frozen"):
        config.batch_size = 99
    with pytest.raises(TypeError, match="ReinforceOptimizerConfig"):
        cls.from_config(_Config())


@pytest.mark.parametrize(
    "overrides",
    [
        {"batch_size": 0},
        {"batch_size": -1},
        {"batch_size": True},
        {"batch_size": 1.5},
        {"batch_size": "2"},
        {"buffer_size": -1},
        {"buffer_size": True},
        {"buffer_size": 1.5},
        {"buffer_sample_size": -1},
        {"buffer_sample_size": True},
        {"buffer_sample_size": 1.5},
        {"ema_decay": -0.01},
        {"ema_decay": 1.01},
        {"ema_decay": float("nan")},
        {"ema_decay": float("inf")},
        {"ema_decay": -float("inf")},
        {"ema_decay": True},
        {"conditioning": {}},
        {"normalize_advantage": True},
        {"lr": 0.1},
        {"frozengen": "false"},
        {"nobuffer": 1},
    ],
)
def test_config_rejects_invalid_or_speculative_fields(
    overrides: dict[str, Any],
) -> None:
    module = importlib.import_module("litl.optimizers.reinforce")
    with pytest.raises(ValidationError):
        module.ReinforceOptimizerConfig.model_validate(PARAMS | overrides)


def test_import_and_schema_do_not_load_frameworks() -> None:
    importlib.import_module("litl.optimizers.reinforce")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "\n".join(
                [
                    "import sys",
                    "from litl.optimizers.reinforce import ReinforceOptimizerConfig",
                    "ReinforceOptimizerConfig(buffer_size=8, buffer_sample_size=2)",
                    "assert 'torch' not in sys.modules",
                    "assert 'transformers' not in sys.modules",
                ]
            ),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_packaging_and_installed_entrypoint() -> None:
    module = importlib.import_module("litl.optimizers.reinforce")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    target = "litl.optimizers.reinforce:ReinforceOptimizer"
    assert project["project"]["entry-points"]["litl.optimizers"]["reinforce"] == target
    entries = [
        ep
        for ep in metadata.entry_points(group="litl.optimizers")
        if ep.name == "reinforce"
    ]
    assert len(entries) == 1
    assert entries[0].value == target
    assert entries[0].load() is module.ReinforceOptimizer
    assert PluginRegistry().get(SlotKind.OPTIMIZER, "reinforce") is (
        module.ReinforceOptimizer
    )


@pytest.mark.parametrize("trainable", [False, True])
def test_recipe_capability_validation(trainable: bool) -> None:
    importlib.import_module("litl.optimizers.reinforce")
    registry = PluginRegistry()
    registry.register(SlotKind.SOURCE, "reinforce-test-fixed", _NontrainableSource)
    registry.register(SlotKind.LEARNER, "reinforce-test-learner", _Learner)
    registry.register(SlotKind.SIGNAL, "reinforce-test-signal", _Signal)
    data = _recipe(3).model_dump(mode="python")
    data["source"] = (
        {"type": "hf", "params": {"model": "offline-validation-only"}}
        if trainable
        else {"type": "reinforce-test-fixed"}
    )
    recipe = RecipeConfig.model_validate(data)
    if trainable:
        validated = validate_recipe(recipe, registry)
        assert validated.optimizer_params.model_dump() == (
            PARAMS
            | {
                "frozengen": False,
                "nobuffer": False,
                "replay_unit": "example",
                "include_generated": False,
            }
        )
    else:
        with pytest.raises(CapabilityMismatchError, match="trainable"):
            validate_recipe(recipe, registry)


def test_hand_computed_ema_uses_old_baseline_including_first_step() -> None:
    optimizer = _optimizer()
    assert optimizer.state_dict()["baseline"] == 0.0
    # reward, pre-update advantage, post-update baseline, with decay=1/2.
    reference = [(4.0, 4.0, 2.0), (2.0, 0.0, 2.0), (-2.0, -4.0, 0.0), (6.0, 6.0, 3.0)]
    for step, (reward, advantage, baseline) in enumerate(reference):
        ids = (f"{step}-a", f"{step}-b")
        spec = optimizer.ask(LoopContext(step, 100 + step))
        signal = SignalResult(reward, {"untouched": 7.0})
        before = deepcopy((spec, signal))
        directive = optimizer.tell(spec, ids, signal)
        assert isinstance(directive, UpdateDirective)
        assert directive.example_ids == ids
        assert directive.advantages == (advantage, advantage)
        assert all(type(a) is float and math.isfinite(a) for a in directive.advantages)
        assert optimizer.state_dict()["baseline"] == baseline
        assert (spec, signal) == before


def test_directive_metadata_records_exact_baseline_advantage_and_buffer_size() -> None:
    optimizer = _optimizer()
    # reward, old baseline, advantage, updated baseline, retained buffer size.
    reference = [
        (0.0, 0.0, 0.0, 0.0, 2.0),
        (4.0, 0.0, 4.0, 2.0, 3.0),
        (2.0, 2.0, 0.0, 2.0, 3.0),
        (-2.0, 2.0, -4.0, 0.0, 3.0),
    ]
    buffer_ids: list[str] = []
    for step, (reward, baseline, advantage, updated, size) in enumerate(reference):
        ids = (f"{step}-a", f"{step}-b")
        directive = _tell(optimizer, step, reward, ids)
        assert directive is not None
        assert directive.metadata == {
            "baseline": baseline,
            "advantage": advantage,
            "buffer_size": size,
        }
        assert all(
            type(value) is float and math.isfinite(value)
            for value in directive.metadata.values()
        )
        assert directive.example_ids == ids
        assert directive.advantages == (advantage,) * len(ids)
        buffer_ids = (buffer_ids + list(ids))[-3:]
        assert optimizer.state_dict() == {
            "version": 2,
            "replay_unit": "example",
            "baseline": updated,
            "buffer": buffer_ids,
        }


def test_directive_metadata_is_detached_from_later_tells_and_optimizer_state() -> None:
    optimizer = _optimizer()
    first = _tell(optimizer, 0, 4.0, ("a", "b"))
    assert first is not None
    original_metadata = deepcopy(first.metadata)
    assert original_metadata == {
        "baseline": 0.0,
        "advantage": 4.0,
        "buffer_size": 2.0,
    }
    restored = _optimizer()
    restored.load_state_dict(deepcopy(optimizer.state_dict()))

    second = _tell(optimizer, 1, 2.0, ("c", "d"))
    assert second is not None
    assert first.metadata == original_metadata
    assert first.metadata is not second.metadata
    assert second == _tell(restored, 1, 2.0, ("c", "d"))
    state = deepcopy(optimizer.state_dict())
    first.metadata["baseline"] = 999.0
    second.metadata["buffer_size"] = -1.0
    assert optimizer.state_dict() == state
    assert _tell(optimizer, 2, -2.0, ("e",)) == _tell(restored, 2, -2.0, ("e",))


@pytest.mark.parametrize(
    "overrides,expected_size",
    [
        ({"buffer_size": 0}, 0.0),
        ({"nobuffer": True}, 0.0),
        ({"buffer_sample_size": 0}, 2.0),
    ],
)
def test_directive_metadata_reports_retained_buffer_size_when_replay_is_disabled(
    overrides: dict[str, Any], expected_size: float
) -> None:
    optimizer = _optimizer(**overrides)
    directive = _tell(optimizer, 0, 2.0, ("a", "b"))
    assert directive is not None
    assert directive.metadata == {
        "baseline": 0.0,
        "advantage": 2.0,
        "buffer_size": expected_size,
    }
    assert type(directive.metadata["buffer_size"]) is float
    assert _replay_ids(optimizer.ask(LoopContext(1, 18))) == ()


@pytest.mark.parametrize("decay,expected", [(0.0, (4.0, -2.0)), (1.0, (4.0, 2.0))])
def test_ema_decay_endpoints(decay: float, expected: tuple[float, ...]) -> None:
    optimizer = _optimizer(ema_decay=decay)
    for step, (reward, advantage) in enumerate(zip((4.0, 2.0), expected, strict=True)):
        directive = _tell(optimizer, step, reward, (f"id-{step}",))
        assert directive is not None
        assert directive.advantages == (advantage,)


@pytest.mark.parametrize("reward", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("frozen", [False, True])
def test_nonfinite_rewards_fail_without_mutation(reward: float, frozen: bool) -> None:
    optimizer = _optimizer(frozengen=frozen)
    _tell(optimizer, 0, 2.0, ("existing",))
    spec = optimizer.ask(LoopContext(1, 18))
    before = deepcopy(optimizer.state_dict())
    with pytest.raises(ValueError, match="(?i)(finite|signal|reward)"):
        optimizer.tell(spec, ("new",), SignalResult(reward))
    assert optimizer.state_dict() == before


@pytest.mark.parametrize("ids", [(), ("",), (" ",), (123,), "not-a-tuple"])
def test_invalid_generated_ids_fail_without_mutation(ids: Any) -> None:
    optimizer = _optimizer()
    spec = optimizer.ask(LoopContext(0, 17))
    before = deepcopy(optimizer.state_dict())
    with pytest.raises(ValueError, match="(?i)(ids|identifier|empty|tuple)"):
        optimizer.tell(spec, ids, SignalResult(1.0))
    assert optimizer.state_dict() == before


def test_advantage_overflow_fails_without_mutation() -> None:
    optimizer = _optimizer(ema_decay=0.0)
    _tell(optimizer, 0, -1e308, ("a",))
    before = deepcopy(optimizer.state_dict())
    with pytest.raises(ValueError, match="(?i)(finite|advantage|overflow)"):
        _tell(optimizer, 1, 1e308, ("b",))
    assert optimizer.state_dict() == before


def test_fifo_sampling_is_local_deterministic_and_does_not_mutate_state() -> None:
    optimizer = _optimizer()
    first = optimizer.ask(LoopContext(0, 17))
    assert isinstance(first, GenerationSpec)
    assert type(first.id) is str and first.id
    assert first.n == 2 and first.conditioning is None
    assert _replay_ids(first) == ()
    _tell(optimizer, 0, 4.0, ("a", "b"))
    assert set(_replay_ids(optimizer.ask(LoopContext(1, 18)))) == {"a", "b"}
    _tell(optimizer, 1, 2.0, ("c", "d"))
    assert optimizer.state_dict()["buffer"] == ["b", "c", "d"]
    before = deepcopy(optimizer.state_dict())
    rng_before = dumps_plain((random.getstate(), np.random.get_state()))
    for seed in range(10):
        ctx = LoopContext(2, seed)
        expected = tuple(random.Random(seed).sample(["b", "c", "d"], 2))
        spec = optimizer.ask(ctx)
        assert spec.n == 2 and _replay_ids(spec) == expected
        assert optimizer.ask(ctx) == spec
    assert dumps_plain((random.getstate(), np.random.get_state())) == rng_before
    assert optimizer.state_dict() == before
    # A single batch larger than capacity still retains only the newest IDs.
    _tell(optimizer, 2, 1.0, ("e", "f", "g", "h"))
    assert optimizer.state_dict()["buffer"] == ["f", "g", "h"]
    assert optimizer.ask(LoopContext(3, 17)).id != first.id


def test_sampling_caps_at_available_ids() -> None:
    optimizer = _optimizer(buffer_sample_size=20)
    _tell(optimizer, 0, 1.0, ("a", "b"))
    spec = optimizer.ask(LoopContext(1, 19))
    assert _replay_ids(spec) == tuple(random.Random(19).sample(["a", "b"], 2))


@pytest.mark.parametrize(
    "overrides", [{"buffer_size": 0}, {"buffer_sample_size": 0}, {"nobuffer": True}]
)
def test_buffer_disable_modes(overrides: dict[str, Any]) -> None:
    optimizer = _optimizer(**overrides)
    for step in range(3):
        spec = optimizer.ask(LoopContext(step, 17 + step))
        assert _replay_ids(spec) == ()
        assert optimizer.tell(spec, (f"id-{step}",), SignalResult(2.0)) is not None
    if overrides.get("buffer_size") == 0 or overrides.get("nobuffer"):
        assert optimizer.state_dict()["buffer"] == []


def test_frozengen_updates_control_state_but_returns_no_directive() -> None:
    optimizer = _optimizer(frozengen=True)
    assert _tell(optimizer, 0, 4.0, ("a", "b")) is None
    assert optimizer.state_dict()["baseline"] == 2.0
    assert optimizer.state_dict()["buffer"] == ["a", "b"]
    assert set(_replay_ids(optimizer.ask(LoopContext(1, 18)))) == {"a", "b"}
    assert _tell(optimizer, 1, 2.0, ("c",)) is None
    assert optimizer.state_dict()["baseline"] == 2.0


def test_state_is_json_only_detached_and_restores_exact_continuation() -> None:
    optimizer = _optimizer()
    _tell(optimizer, 0, 4.0, ("a", "b"))
    state = optimizer.state_dict()
    assert state == {
        "version": 2,
        "replay_unit": "example",
        "baseline": 2.0,
        "buffer": ["a", "b"],
    }
    assert json.loads(json.dumps(state, allow_nan=False)) == state
    decoded = loads_plain(dumps_plain(state))
    assert decoded == state
    restored = _optimizer()
    restored.load_state_dict(decoded)
    state["buffer"].append("not-owned")
    decoded["buffer"].clear()
    assert restored.state_dict() == optimizer.state_dict()
    for step, reward in enumerate((2.0, -2.0, 6.0), start=1):
        ids = (f"{step}-a", f"{step}-b")
        assert restored.ask(LoopContext(step, step)) == optimizer.ask(
            LoopContext(step, step)
        )
        assert _tell(restored, step, reward, ids) == _tell(optimizer, step, reward, ids)
        assert dumps_plain(restored.state_dict()) == dumps_plain(optimizer.state_dict())


@pytest.mark.parametrize(
    "change",
    [
        {"version": 1},
        {"version": True},
        {"version": 1.0},
        {"version": "1"},
        {"baseline": None},
        {"baseline": True},
        {"baseline": "2.0"},
        {"baseline": float("nan")},
        {"baseline": float("inf")},
        {"baseline": -float("inf")},
        {"buffer": "abc"},
        {"buffer": ("a",)},
        {"buffer": [1]},
        {"buffer": [""]},
        {"buffer": [" "]},
        {"buffer": ["a", "b", "c", "d"]},
        {"buffer": [{"id": "a", "payload": {"text": "forbidden"}}]},
        {"unexpected": 1},
    ],
)
def test_malformed_state_rejected_atomically(change: dict[str, Any]) -> None:
    optimizer = _optimizer()
    _tell(optimizer, 0, 4.0, ("a", "b"))
    before = deepcopy(optimizer.state_dict())
    with pytest.raises(
        ValueError, match="(?i)(state|version|baseline|buffer|ids|keys)"
    ):
        optimizer.load_state_dict(before | change)
    assert optimizer.state_dict() == before


@pytest.mark.parametrize("key", ["version", "baseline", "buffer", "replay_unit"])
def test_missing_state_fields_rejected(key: str) -> None:
    optimizer = _optimizer()
    before = optimizer.state_dict()
    invalid = deepcopy(before)
    assert key in invalid, f"Optimizer state must declare {key}"
    del invalid[key]
    with pytest.raises(ValueError, match="(?i)(state|keys|missing)"):
        optimizer.load_state_dict(invalid)
    assert optimizer.state_dict() == before


@pytest.mark.parametrize("invalid", [None, [], "state", 7])
def test_nonmapping_state_rejected(invalid: Any) -> None:
    optimizer = _optimizer()
    with pytest.raises(ValueError, match="(?i)(state|mapping|dict)"):
        optimizer.load_state_dict(invalid)


class TestReinforceOptimizerContracts(OptimizerContractTests):
    def make_optimizer(self) -> Optimizer:
        return _optimizer()

    def make_loop_context(self) -> LoopContext:
        return LoopContext(0, 17)

    def make_signal_result(self) -> SignalResult:
        return SignalResult(2.0)


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class _NontrainableSource:
    config_schema: ClassVar[type[BaseModel]] = _Config
    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.CONDITIONABLE}
    )


class _Source:
    config_schema: ClassVar[type[BaseModel]] = _Config
    capabilities: ClassVar[frozenset[Capability]] = frozenset({Capability.TRAINABLE})

    def __init__(self) -> None:
        self.cursor = 0
        self.weight = 1.0
        self.specs: list[GenerationSpec] = []
        self.updates: list[WeightUpdate] = []

    def generate(self, spec: GenerationSpec, *, seed: int) -> GenerationResult:
        self.specs.append(spec)
        examples = tuple(
            Example(
                f"example-{self.cursor + i}",
                {"value": self.weight + i},
                Provenance("reinforce-test-source", seed),
            )
            for i in range(spec.n)
        )
        self.cursor += spec.n
        return GenerationResult(examples, generated_tokens=spec.n, flops=8.0)

    def update_weights(self, update: WeightUpdate) -> UpdateResult:
        self.updates.append(deepcopy(update))
        self.weight += sum(update.advantages) / 8.0
        return UpdateResult(flops=16.0, metrics={"weight": self.weight})

    def state_dict(self) -> dict[str, Any]:
        return {"cursor": self.cursor}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.cursor = state["cursor"]

    def snapshot(self, output_dir: Path) -> CheckpointRef:
        output_dir.mkdir(parents=True)
        path = output_dir / "weight.json"
        path.write_text(dumps_plain(self.weight))
        return CheckpointRef(path)

    def restore(self, checkpoint: CheckpointRef) -> None:
        self.weight = loads_plain(checkpoint.path.read_text())


class _Learner:
    config_schema: ClassVar[type[BaseModel]] = _Config

    def __init__(self) -> None:
        self.weight = 0.0
        self.batches: list[dict[str, Any]] = []

    def evaluate(self, examples: tuple[Example, ...]) -> EvalResult:
        return EvalResult(self.weight, tuple(self.weight for _ in examples), 0.0)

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
        raise AssertionError("Stateful integration must call train_step")

    def train_step(
        self,
        examples: tuple[Example, ...],
        *,
        eval_batches: dict[str, Any],
        request: ArtifactRequest,
        steps: int,
        seed: int,
    ) -> ProbeArtifacts:
        assert request.pre_eval_losses and request.post_eval_losses
        self.batches.append(deepcopy(eval_batches))
        self.weight += sum(float(e.payload["value"]) for e in examples) / 16.0
        return ProbeArtifacts(
            pre_eval_losses=_group_losses(eval_batches, self.weight + 1.0),
            post_eval_losses=_group_losses(eval_batches, self.weight),
            train_loss_curve=(self.weight,),
            flops=24.0,
            learner_steps=steps,
        )

    def state_dict(self) -> dict[str, Any]:
        return {"weight": self.weight}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.weight = state["weight"]

    def snapshot(self, output_dir: Path) -> CheckpointRef:
        output_dir.mkdir(parents=True)
        path = output_dir / "learner.json"
        path.write_text(dumps_plain(self.state_dict()))
        return CheckpointRef(path)

    def restore(self, checkpoint: CheckpointRef) -> None:
        self.load_state_dict(loads_plain(checkpoint.path.read_text()))


class _Signal:
    config_schema: ClassVar[type[BaseModel]] = _Config

    def artifact_request(self) -> ArtifactRequest:
        return ArtifactRequest(pre_eval_losses=True, post_eval_losses=True)

    def compute(self, artifacts: ProbeArtifacts, ctx: LoopContext) -> SignalResult:
        return SignalResult((4.0, 2.0, -2.0)[ctx.step])


class _Observer:
    config_schema: ClassVar[type[BaseModel]] = _Config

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


def _recipe(steps: int) -> RecipeConfig:
    return RecipeConfig(
        name="reinforce-integration",
        loop=LoopConfig.model_validate({"seed": 17, "checkpoint_every": 1}),
        budget=BudgetConfig(max_steps=steps),
        source=SlotConfig(type="reinforce-test-source"),
        learner=SlotConfig(type="reinforce-test-learner"),
        signal=SlotConfig(type="reinforce-test-signal"),
        optimizer=SlotConfig(type="reinforce", params=dict(PARAMS)),
    )


@dataclass
class _Run:
    driver: LoopDriver
    source: _Source
    learner: _Learner
    observer: _Observer


def _run(root: Path, steps: int) -> _Run:
    optimizer = _optimizer()
    source, learner, observer = _Source(), _Learner(), _Observer()
    recipe = _recipe(steps)
    driver = LoopDriver(
        recipe,
        source,
        learner,
        _Signal(),
        optimizer,
        ExampleStore(root / "store"),
        ContentAddressedCache(root / "cache"),
        ComputeBudgetTracker(recipe.budget, clock=lambda: 0.0),
        root,
        observers=(observer,),
        clock=lambda: 0.0,
    )
    return _Run(driver, source, learner, observer)


def test_three_step_driver_resolves_buffer_updates_and_resumes_bit_exactly(
    tmp_path: Path,
    deterministic_cpu: None,
) -> None:
    full = _run(tmp_path / "full", 3)
    assert full.driver.run().completed_steps == 3
    assert len(full.source.updates) == 3
    assert full.learner.batches[0] == {"buffer": ()}
    assert _replay_ids(full.source.specs[0]) == ()
    for step, (spec, batches, update, event) in enumerate(
        zip(
            full.source.specs,
            full.learner.batches,
            full.source.updates,
            full.observer.events,
            strict=True,
        )
    ):
        assert tuple(e.id for e in update.examples) == event.generated_ids
        assert update.examples == full.driver.store.get_by_ids(event.generated_ids)
        assert update.advantages == ((4.0, 0.0, -4.0)[step],) * 2
        assert event.source_train_flops == 16.0
        assert event.optimizer_metrics == {
            "baseline": (0.0, 2.0, 2.0)[step],
            "advantage": (4.0, 0.0, -4.0)[step],
            "buffer_size": (2.0, 3.0, 3.0)[step],
        }
        if step:
            assert tuple(e.id for e in batches["buffer"][0]) == _replay_ids(spec)
            assert batches["buffer"][0] == full.driver.store.get_by_ids(
                _replay_ids(spec)
            )
            assert len(batches["buffer"]) == 1
            assert len(batches["buffer"][0]) == 2

    interrupted = _run(tmp_path / "resumed", 1)
    checkpoint = interrupted.driver.run().last_checkpoint
    assert checkpoint is not None
    restored = _run(tmp_path / "resumed", 3)
    assert restored.driver.run(resume_from=checkpoint).completed_steps == 3
    expected_events = [asdict(e) for e in full.observer.events[1:]]
    actual_events = [asdict(e) for e in restored.observer.events]
    assert dumps_plain(actual_events, canonical=True) == dumps_plain(
        expected_events,
        canonical=True,
    )
    assert restored.source.specs == full.source.specs[1:]
    assert restored.source.updates == full.source.updates[1:]
    assert restored.learner.batches == full.learner.batches[1:]
    assert restored.source.weight.hex() == full.source.weight.hex()
    assert restored.learner.weight.hex() == full.learner.weight.hex()
    assert restored.source.state_dict() == full.source.state_dict()
    assert restored.driver.optimizer.state_dict() == full.driver.optimizer.state_dict()
    assert restored.driver.budget.state_dict() == full.driver.budget.state_dict()
    assert restored.driver.trajectory_key == full.driver.trajectory_key
    assert restored.driver.source_trajectory_key == full.driver.source_trajectory_key


@pytest.mark.parametrize("ids", [("new", "new"), ("new", "existing")])
@pytest.mark.parametrize("frozengen", [False, True])
def test_duplicate_tell_ids_rejected_atomically(
    ids: tuple[str, ...], frozengen: bool
) -> None:
    optimizer = _optimizer(frozengen=frozengen)
    _tell(optimizer, 0, 4.0, ("existing",))
    before = deepcopy(optimizer.state_dict())
    try:
        with pytest.raises(ValueError, match="(?i)(duplicate|already|unique)"):
            _tell(optimizer, 1, 10.0, ids)
    finally:
        assert optimizer.state_dict() == before


def test_duplicate_snapshot_buffer_ids_rejected_atomically() -> None:
    optimizer = _optimizer()
    _tell(optimizer, 0, 4.0, ("existing",))
    before = deepcopy(optimizer.state_dict())
    try:
        with pytest.raises(ValueError, match="(?i)(duplicate|unique)"):
            optimizer.load_state_dict(
                before | {"baseline": 99.0, "buffer": ["duplicate", "duplicate"]}
            )
    finally:
        assert optimizer.state_dict() == before


@pytest.mark.parametrize("capacity", [None, 0, 2])
@pytest.mark.parametrize("nobuffer", [False, True])
def test_batch_replay_fifo_capacity_and_seeded_sampling(
    capacity: int | None,
    nobuffer: bool,
) -> None:
    optimizer = _optimizer(
        replay_unit="batch",
        buffer_size=capacity,
        buffer_sample_size=2,
        include_generated=True,
        nobuffer=nobuffer,
    )
    history = [("a", "b"), ("c",), ("d", "e", "f"), ("g", "h")]
    retained: list[tuple[str, ...]] = []
    request_type = importlib.import_module("litl.core.interfaces").EvalRequest
    for step, batch in enumerate(history):
        directive = _tell(optimizer, step, float(step + 1), batch)
        retained.append(batch)
        if nobuffer or capacity == 0:
            retained = []
        elif capacity is not None:
            retained = retained[-capacity:]
        assert directive is not None
        assert directive.metadata["buffer_size"] == float(len(retained))
        state = deepcopy(optimizer.state_dict())
        assert state["version"] == 2
        assert state["replay_unit"] == "batch"
        global_rng = random.getstate()
        for seed in (0, 17, 91):
            spec = optimizer.ask(LoopContext(step + 1, seed))
            sampled = tuple(random.Random(seed).sample(retained, min(2, len(retained))))
            assert spec.evals == {
                "buffer": request_type(batches=sampled, include_generated=True)
            }
            assert len(set(sampled)) == len(sampled)
        assert random.getstate() == global_rng
        assert optimizer.state_dict() == state
        restored = _optimizer(
            replay_unit="batch",
            buffer_size=capacity,
            buffer_sample_size=2,
            include_generated=True,
            nobuffer=nobuffer,
        )
        restored.load_state_dict(loads_plain(dumps_plain(state)))
        assert restored.state_dict() == state
        assert restored.ask(LoopContext(step + 1, 91)) == spec


@pytest.mark.parametrize("unit", ["example", "batch"])
def test_nobuffer_includes_current_batch_every_step(unit: str) -> None:
    optimizer = _optimizer(
        replay_unit=unit, nobuffer=True, include_generated=True, buffer_size=None
    )
    request_type = importlib.import_module("litl.core.interfaces").EvalRequest
    for step in range(3):
        spec = optimizer.ask(LoopContext(step, 17))
        assert spec.evals == {
            "buffer": request_type(batches=(), include_generated=True)
        }
        directive = optimizer.tell(spec, (f"a-{step}",), SignalResult(2.0))
        assert directive is not None and directive.metadata["buffer_size"] == 0.0


@pytest.mark.parametrize("ids", [("x", "x"), ("x", "a"), ("c", "x")])
@pytest.mark.parametrize("frozen", [False, True])
def test_batch_replay_duplicate_tell_is_atomic(
    ids: tuple[str, ...], frozen: bool
) -> None:
    optimizer = _optimizer(replay_unit="batch", buffer_size=None, frozengen=frozen)
    _tell(optimizer, 0, 4.0, ("a", "b"))
    _tell(optimizer, 1, 2.0, ("c", "d"))
    before = deepcopy(optimizer.state_dict())
    with pytest.raises(ValueError, match="(?i)(duplicate|unique|already|replay)"):
        _tell(optimizer, 2, 100.0, ids)
    assert optimizer.state_dict() == before


@pytest.mark.parametrize("corruption", ["within_batch", "across_batches", "unit"])
def test_batch_replay_v2_rejects_corrupt_state_atomically(corruption: str) -> None:
    optimizer = _optimizer(replay_unit="batch", buffer_size=None)
    _tell(optimizer, 0, 4.0, ("a", "b"))
    _tell(optimizer, 1, 2.0, ("c", "d"))
    before = deepcopy(optimizer.state_dict())
    assert before["version"] == 2 and before["replay_unit"] == "batch"
    # Mutate IDs through the plain codec without prescribing a private buffer field.
    encoded = dumps_plain(before)
    if corruption == "unit":
        invalid = deepcopy(before) | {"replay_unit": "example"}
    else:
        old = '"b"' if corruption == "within_batch" else '"c"'
        assert old in encoded
        invalid = loads_plain(encoded.replace(old, '"a"'))
    invalid["baseline"] = 999.0
    with pytest.raises(ValueError, match="(?i)(duplicate|unique|replay_unit|unit)"):
        optimizer.load_state_dict(invalid)
    assert optimizer.state_dict() == before


@pytest.mark.parametrize("unit", ["example", "batch"])
def test_replay_schema_unbounded_and_invalid_values(unit: str) -> None:
    schema = importlib.import_module(
        "litl.optimizers.reinforce"
    ).ReinforceOptimizerConfig
    values = PARAMS | {
        "replay_unit": unit,
        "buffer_size": None,
        "include_generated": True,
    }
    assert schema.model_validate(values).model_dump() == values | {
        "frozengen": False,
        "nobuffer": False,
    }
    for key, value in (
        ("buffer_size", -1),
        ("buffer_size", True),
        ("replay_unit", "token"),
        ("include_generated", 1),
    ):
        with pytest.raises(ValidationError, match=key):
            schema.model_validate(values | {key: value})


def test_frozen_optimizer_metrics_hook_is_read_only_and_detached() -> None:
    optimizer = _optimizer(frozengen=True)
    assert _tell(optimizer, 0, 4.0, ("a", "b")) is None
    metrics = getattr(optimizer, "last_metrics", None)
    assert callable(metrics), (
        "Optional last_metrics() hook must expose frozen telemetry"
    )
    before = deepcopy(optimizer.state_dict())
    first = metrics()
    assert first == {"baseline": 0.0, "advantage": 4.0, "buffer_size": 2.0}
    assert all(type(v) is float and math.isfinite(v) for v in first.values())
    first["baseline"] = 99.0
    assert metrics()["baseline"] == 0.0
    assert optimizer.state_dict() == before
    assert _tell(optimizer, 1, 2.0, ("c", "d")) is None
    assert metrics() == {"baseline": 2.0, "advantage": 0.0, "buffer_size": 3.0}


@pytest.mark.parametrize("sample_size", [0, 1, 16])
@pytest.mark.parametrize("include_generated", [False, True])
def test_batch_replay_sample_size_counts_batches_and_preserves_inclusion_flag(
    sample_size: int,
    include_generated: bool,
) -> None:
    optimizer = _optimizer(
        replay_unit="batch",
        buffer_size=None,
        buffer_sample_size=sample_size,
        include_generated=include_generated,
    )
    request_type = importlib.import_module("litl.core.interfaces").EvalRequest
    assert optimizer.ask(LoopContext(0, 17)).evals == {
        "buffer": request_type(batches=(), include_generated=include_generated)
    }
    batches = [("a", "b"), ("c", "d", "e"), ("f",)]
    for step, batch in enumerate(batches):
        _tell(optimizer, step, 1.0, batch)
    expected = tuple(random.Random(17).sample(batches, min(sample_size, len(batches))))
    assert optimizer.ask(LoopContext(3, 17)).evals == {
        "buffer": request_type(batches=expected, include_generated=include_generated)
    }
