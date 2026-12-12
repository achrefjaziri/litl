"""Step 3 contracts; config imports happen at runtime for a collectable red pass."""

import copy
import dataclasses
import hashlib
import importlib
import inspect
import json
import re
import subprocess
import sys
import textwrap
from importlib import metadata
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, get_type_hints

import pytest
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from litl.core.errors import (
    CapabilityMismatchError,
    PluginNotFoundError,
    RecipeValidationError,
)
from litl.core.interfaces import Capability
from litl.core.registry import PluginRegistry, SlotKind, default_registry


def _config() -> ModuleType:
    return importlib.import_module("litl.core.config")


class PluginParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceParams(PluginParams):
    model: str
    options: dict[str, Any] = Field(default_factory=dict)


class LearnerParams(PluginParams):
    width: int = Field(gt=0)


class SignalParams(PluginParams):
    scale: float = Field(gt=0)


class OptimizerParams(PluginParams):
    lr: float = Field(gt=0)
    flag: bool = False


class TrainerParams(PluginParams):
    epochs: int = Field(gt=0)


class EvaluatorParams(PluginParams):
    split: Literal["validation", "test"]


class FlushObserverParams(PluginParams):
    flush: bool


class PeriodicObserverParams(PluginParams):
    every: int = Field(gt=0)


class SchemaOnlyPlugin:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("Recipe validation must not instantiate plugins")


class SourcePlugin(SchemaOnlyPlugin):
    config_schema = SourceParams
    capabilities = frozenset({Capability.CONDITIONABLE})


class LearnerPlugin(SchemaOnlyPlugin):
    config_schema = LearnerParams


class SignalPlugin(SchemaOnlyPlugin):
    # Deliberately omit requires_stateful_probe, including on the base class.
    config_schema = SignalParams


class OptimizerPlugin(SchemaOnlyPlugin):
    config_schema = OptimizerParams
    required_capabilities = frozenset({Capability.CONDITIONABLE})


class TrainerPlugin(SchemaOnlyPlugin):
    config_schema = TrainerParams


class EvaluatorPlugin(SchemaOnlyPlugin):
    config_schema = EvaluatorParams


class FlushObserverPlugin(SchemaOnlyPlugin):
    config_schema = FlushObserverParams


class PeriodicObserverPlugin(SchemaOnlyPlugin):
    config_schema = PeriodicObserverParams


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> PluginRegistry:
    def entry_points(*, group: str) -> metadata.EntryPoints:
        return metadata.EntryPoints(())

    monkeypatch.setattr(metadata, "entry_points", entry_points)
    result = PluginRegistry()
    for kind, name, cls in (
        (SlotKind.SOURCE, "source", SourcePlugin),
        (SlotKind.LEARNER, "learner", LearnerPlugin),
        (SlotKind.SIGNAL, "signal", SignalPlugin),
        (SlotKind.OPTIMIZER, "optimizer", OptimizerPlugin),
        (SlotKind.TRAINER, "trainer", TrainerPlugin),
        (SlotKind.EVALUATOR, "evaluator", EvaluatorPlugin),
        (SlotKind.OBSERVER, "flush", FlushObserverPlugin),
        (SlotKind.OBSERVER, "periodic", PeriodicObserverPlugin),
    ):
        result.register(kind, name, cls)
    return result


@pytest.fixture
def recipe_data() -> dict[str, Any]:
    return {
        "name": "test-recipe",
        "version": "1",
        "loop": {},
        "budget": {"max_steps": 5},
        "source": {
            "type": "source",
            "params": {"model": "toy", "options": {"z": 2, "a": {"d": 4, "b": 3}}},
        },
        "learner": {"type": "learner", "params": {"width": 8}},
        "signal": {"type": "signal", "params": {"scale": 1.0}},
        "optimizer": {"type": "optimizer", "params": {"lr": 0.1}},
        "trainer": {"type": "trainer", "params": {"epochs": 2}},
        "evaluator": {"type": "evaluator", "params": {"split": "validation"}},
        "observers": [
            {"type": "flush", "params": {"flush": True}},
            {"type": "periodic", "params": {"every": 3}},
        ],
    }


SLOT_PATHS: tuple[tuple[str | int, ...], ...] = (
    ("source",),
    ("learner",),
    ("signal",),
    ("optimizer",),
    ("trainer",),
    ("evaluator",),
    ("observers", 0),
    ("observers", 1),
)


def _replace(data: dict[str, Any], path: tuple[str | int, ...], value: Any) -> None:
    target: Any = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value


def _write_yaml(tmp_path: Path, data: Any) -> Path:
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "model_name", ["RecipeConfig", "LoopConfig", "BudgetConfig", "SlotConfig"]
)
def test_models_forbid_extra_fields_and_are_frozen(
    model_name: str, recipe_data: dict[str, Any]
) -> None:
    config = _config()
    model = getattr(config, model_name)
    data = {
        "RecipeConfig": recipe_data,
        "LoopConfig": {},
        "BudgetConfig": {"max_steps": 5},
        "SlotConfig": {"type": "source"},
    }[model_name]
    assert issubclass(model, BaseModel)
    assert model.model_config["extra"] == "forbid"
    assert model.model_config["frozen"] is True
    with pytest.raises(ValidationError) as caught:
        model.model_validate({**data, "unexpected": True})
    assert any(
        error["loc"] == ("unexpected",) and error["type"] == "extra_forbidden"
        for error in caught.value.errors()
    )
    instance = model.model_validate(data)
    for name in model.model_fields:
        with pytest.raises(ValidationError) as frozen:
            setattr(instance, name, getattr(instance, name))
        assert frozen.value.errors()[0]["type"] == "frozen_instance"


def test_model_defaults_and_independent_mutable_defaults(
    recipe_data: dict[str, Any],
) -> None:
    config = _config()
    loop = config.LoopConfig()
    assert loop.model_dump() == {
        "probe_steps": 1,
        "learner_plan": "persistent",
        "rollback_optimizer": "carry",
        "checkpoint_every": 50,
        "sample_log_every": None,
        "seed": 42,
    }
    assert config.BudgetConfig(max_steps=5).model_dump() == {
        "max_steps": 5,
        "max_total_flops": None,
        "max_wall_clock_seconds": None,
    }
    first_slot = config.SlotConfig(type="source")
    second_slot = config.SlotConfig(type="source")
    assert first_slot.params == second_slot.params == {}
    first_slot.params["new"] = True
    assert second_slot.params == {}

    for key in ("version", "trainer", "evaluator", "observers"):
        recipe_data.pop(key)
    first = config.RecipeConfig.model_validate(recipe_data)
    second = config.RecipeConfig.model_validate(recipe_data)
    assert first.version == "1"
    assert first.trainer is first.evaluator is None
    assert first.observers == second.observers == []
    first.observers.append(config.SlotConfig(type="flush"))
    assert second.observers == []


def test_loop_rejects_removed_batch_size() -> None:
    with pytest.raises(ValidationError) as caught:
        _config().LoopConfig.model_validate({"batch_size": 2})
    assert any(
        error["loc"] == ("batch_size",) and error["type"] == "extra_forbidden"
        for error in caught.value.errors()
    )


@pytest.mark.parametrize(
    "field", ["name", "loop", "budget", "source", "learner", "signal", "optimizer"]
)
def test_recipe_requires_each_mandatory_field(
    recipe_data: dict[str, Any], field: str
) -> None:
    config = _config()
    recipe_data.pop(field)
    with pytest.raises(ValidationError) as caught:
        config.RecipeConfig.model_validate(recipe_data)
    assert any(
        error["loc"] == (field,) and error["type"] == "missing"
        for error in caught.value.errors()
    )


@pytest.mark.parametrize(
    "field", ["probe_steps", "checkpoint_every", "sample_log_every"]
)
@pytest.mark.parametrize("value", [0, -1])
def test_loop_rejects_nonpositive_intervals(field: str, value: int) -> None:
    config = _config()
    with pytest.raises(ValidationError):
        config.LoopConfig.model_validate({field: value})


def test_loop_accepts_positive_intervals_and_optional_sample_logging() -> None:
    config = _config()
    for sample_log_every in (None, 1):
        loop = config.LoopConfig(
            probe_steps=1,
            checkpoint_every=1,
            sample_log_every=sample_log_every,
            seed=0,
        )
        assert loop.sample_log_every == sample_log_every
        assert loop.seed == 0
    with pytest.raises(ValidationError):
        config.LoopConfig.model_validate({"batch_size": 1})
    with pytest.raises(ValidationError):
        config.SlotConfig.model_validate({})


@pytest.mark.parametrize(
    "bounds",
    [{}, {"max_steps": None, "max_total_flops": None, "max_wall_clock_seconds": None}],
)
def test_budget_requires_at_least_one_bound(bounds: dict[str, None]) -> None:
    config = _config()
    with pytest.raises(ValidationError):
        config.BudgetConfig.model_validate(bounds)


@pytest.mark.parametrize(
    "field", ["max_steps", "max_total_flops", "max_wall_clock_seconds"]
)
@pytest.mark.parametrize("value", [0, -1])
def test_budget_rejects_each_nonpositive_bound_even_with_other_valid_bounds(
    field: str, value: int
) -> None:
    config = _config()
    bounds = {"max_steps": 1, "max_total_flops": 0.5, "max_wall_clock_seconds": 0.25}
    bounds[field] = value
    with pytest.raises(ValidationError) as caught:
        config.BudgetConfig.model_validate(bounds)
    assert any(error["loc"] == (field,) for error in caught.value.errors())


@pytest.mark.parametrize(
    "bounds",
    [
        {"max_steps": 1},
        {"max_total_flops": 0.5},
        {"max_wall_clock_seconds": 0.25},
        {"max_steps": 1, "max_total_flops": 0.5},
        {"max_steps": 1, "max_wall_clock_seconds": 0.25},
        {"max_total_flops": 0.5, "max_wall_clock_seconds": 0.25},
        {"max_steps": 1, "max_total_flops": 0.5, "max_wall_clock_seconds": 0.25},
    ],
)
def test_budget_accepts_every_nonempty_combination(
    bounds: dict[str, int | float],
) -> None:
    config = _config()
    budget = config.BudgetConfig.model_validate(bounds)
    for name in ("max_steps", "max_total_flops", "max_wall_clock_seconds"):
        assert getattr(budget, name) == bounds.get(name)


def test_validate_recipe_validates_every_slot_without_instantiation(
    registry: PluginRegistry, recipe_data: dict[str, Any]
) -> None:
    config = _config()
    recipe = config.RecipeConfig.model_validate(recipe_data)
    before = recipe.model_dump()
    result = config.validate_recipe(recipe, registry=registry)
    assert isinstance(result, config.ValidatedRecipe)
    assert result.recipe == recipe
    assert result.source_params == SourceParams.model_validate(
        recipe_data["source"]["params"]
    )
    assert result.learner_params == LearnerParams(width=8)
    assert result.signal_params == SignalParams(scale=1.0)
    assert result.optimizer_params == OptimizerParams(lr=0.1, flag=False)
    assert result.trainer_params == TrainerParams(epochs=2)
    assert result.evaluator_params == EvaluatorParams(split="validation")
    assert result.observer_params == (
        FlushObserverParams(flush=True),
        PeriodicObserverParams(every=3),
    )
    assert recipe.model_dump() == before


@pytest.mark.parametrize("trainer", [False, True])
@pytest.mark.parametrize("evaluator", [False, True])
@pytest.mark.parametrize("observer_count", [0, 1, 2])
def test_optional_slots_and_observer_counts(
    registry: PluginRegistry,
    recipe_data: dict[str, Any],
    trainer: bool,
    evaluator: bool,
    observer_count: int,
) -> None:
    config = _config()
    if not trainer:
        recipe_data.pop("trainer")
    if not evaluator:
        recipe_data.pop("evaluator")
    recipe_data["observers"] = recipe_data["observers"][:observer_count]
    result = config.validate_recipe(
        config.RecipeConfig.model_validate(recipe_data), registry=registry
    )
    assert result.trainer_params == (TrainerParams(epochs=2) if trainer else None)
    assert result.evaluator_params == (
        EvaluatorParams(split="validation") if evaluator else None
    )
    assert (
        result.observer_params
        == (
            FlushObserverParams(flush=True),
            PeriodicObserverParams(every=3),
        )[:observer_count]
    )
    resolved = result.resolved_recipe()
    assert resolved.trainer == result.recipe.trainer
    assert resolved.evaluator == result.recipe.evaluator
    assert len(resolved.observers) == observer_count
    assert resolved.optimizer.params == {"lr": 0.1, "flag": False}


def test_observers_preserve_order_and_repeated_plugin_parameters(
    registry: PluginRegistry, recipe_data: dict[str, Any]
) -> None:
    config = _config()
    recipe_data["observers"] = [
        {"type": "periodic", "params": {"every": 3}},
        {"type": "flush", "params": {"flush": False}},
        {"type": "periodic", "params": {"every": 7}},
    ]
    result = config.validate_recipe(
        config.RecipeConfig.model_validate(recipe_data), registry=registry
    )
    assert result.observer_params == (
        PeriodicObserverParams(every=3),
        FlushObserverParams(flush=False),
        PeriodicObserverParams(every=7),
    )
    assert result.resolved_recipe().observers == result.recipe.observers


def test_validated_recipe_is_a_typed_frozen_dataclass_with_optional_defaults(
    registry: PluginRegistry, recipe_data: dict[str, Any]
) -> None:
    config = _config()
    validated_type = config.ValidatedRecipe
    assert dataclasses.is_dataclass(validated_type)
    assert get_type_hints(config.ValidatedRecipe) == {
        "recipe": config.RecipeConfig,
        "source_params": BaseModel,
        "learner_params": BaseModel,
        "signal_params": BaseModel,
        "optimizer_params": BaseModel,
        "trainer_params": BaseModel | None,
        "evaluator_params": BaseModel | None,
        "observer_params": tuple[BaseModel, ...],
    }
    full = config.validate_recipe(
        config.RecipeConfig.model_validate(recipe_data), registry=registry
    )
    for field in dataclasses.fields(full):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(full, field.name, getattr(full, field.name))
    minimal = config.ValidatedRecipe(
        recipe=full.recipe,
        source_params=full.source_params,
        learner_params=full.learner_params,
        signal_params=full.signal_params,
        optimizer_params=full.optimizer_params,
    )
    assert minimal.trainer_params is minimal.evaluator_params is None
    assert minimal.observer_params == ()


@pytest.mark.parametrize("slot_path", SLOT_PATHS)
def test_unknown_plugin_in_every_slot_raises_plugin_not_found(
    registry: PluginRegistry,
    recipe_data: dict[str, Any],
    slot_path: tuple[str | int, ...],
) -> None:
    config = _config()
    _replace(recipe_data, (*slot_path, "type"), "unknown-plugin")
    recipe = config.RecipeConfig.model_validate(recipe_data)
    with pytest.raises(PluginNotFoundError, match="unknown-plugin"):
        config.validate_recipe(recipe, registry=registry)


@pytest.mark.parametrize("slot_path", SLOT_PATHS)
@pytest.mark.parametrize("invalidity", ["missing", "extra", "type"])
def test_invalid_params_in_every_slot_wrap_pydantic_errors(
    registry: PluginRegistry,
    recipe_data: dict[str, Any],
    slot_path: tuple[str | int, ...],
    invalidity: str,
) -> None:
    config = _config()
    slot: Any = recipe_data
    for key in slot_path:
        slot = slot[key]
    if invalidity == "missing":
        slot["params"] = {}
    elif invalidity == "extra":
        slot["params"]["unexpected"] = True
    else:
        slot["params"] = {key: [] for key in slot["params"]}
    recipe = config.RecipeConfig.model_validate(recipe_data)
    with pytest.raises(RecipeValidationError) as caught:
        config.validate_recipe(recipe, registry=registry)
    assert isinstance(
        caught.value.__cause__ or caught.value.__context__, ValidationError
    )


@pytest.mark.parametrize(
    ("available", "required", "compatible"),
    [
        (frozenset(), frozenset(), True),
        (frozenset({Capability.TRAINABLE}), frozenset(), True),
        (
            frozenset({Capability.CONDITIONABLE}),
            frozenset({Capability.CONDITIONABLE}),
            True,
        ),
        (
            frozenset({Capability.TRAINABLE, Capability.CONDITIONABLE}),
            frozenset({Capability.CONDITIONABLE}),
            True,
        ),
        (frozenset(Capability), frozenset(Capability), True),
        (frozenset(), frozenset({Capability.FILTERABLE}), False),
        (
            frozenset({Capability.TRAINABLE}),
            frozenset({Capability.CONDITIONABLE}),
            False,
        ),
        (
            frozenset({Capability.CONDITIONABLE}),
            frozenset({Capability.TRAINABLE}),
            False,
        ),
        (
            frozenset({Capability.TRAINABLE}),
            frozenset({Capability.TRAINABLE, Capability.CONDITIONABLE}),
            False,
        ),
    ],
)
def test_capability_compatibility_is_subset_not_rank_or_overlap(
    registry: PluginRegistry,
    recipe_data: dict[str, Any],
    available: frozenset[Capability],
    required: frozenset[Capability],
    compatible: bool,
) -> None:
    config = _config()

    class Source(SourcePlugin):
        capabilities = available

    class Optimizer(OptimizerPlugin):
        required_capabilities = required

    registry.register(SlotKind.SOURCE, "source", Source, override=True)
    registry.register(SlotKind.OPTIMIZER, "optimizer", Optimizer, override=True)
    recipe = config.RecipeConfig.model_validate(recipe_data)
    if compatible:
        assert isinstance(
            config.validate_recipe(recipe, registry), config.ValidatedRecipe
        )
    else:
        with pytest.raises(CapabilityMismatchError):
            config.validate_recipe(recipe, registry)


@pytest.mark.parametrize("plan", ["rollback", "persistent", "measure_then_persist"])
def test_epiplexity_accepts_all_learner_plans(
    registry: PluginRegistry,
    recipe_data: dict[str, Any],
    plan: str,
) -> None:
    from litl.signals.epiplexity import EpiplexitySignal

    registry.register(SlotKind.SIGNAL, "epiplexity", EpiplexitySignal)
    recipe_data["signal"] = {"type": "epiplexity"}
    recipe_data["loop"]["learner_plan"] = plan
    recipe = _config().RecipeConfig.model_validate(recipe_data)
    validated = _config().validate_recipe(recipe, registry)
    assert validated.recipe.loop.learner_plan.value == plan


def test_canonical_hash_is_deterministic_for_yaml_and_nested_dict_key_order(
    tmp_path: Path, registry: PluginRegistry, recipe_data: dict[str, Any]
) -> None:
    config = _config()
    unsorted_path = _write_yaml(tmp_path, recipe_data)
    sorted_path = tmp_path / "sorted.yaml"
    sorted_path.write_text(
        yaml.safe_dump(recipe_data, sort_keys=True), encoding="utf-8"
    )
    assert unsorted_path.read_text() != sorted_path.read_text()
    first = config.load_recipe(unsorted_path, registry=registry).recipe
    second = config.load_recipe(sorted_path, registry=registry).recipe
    digest = first.canonical_hash()
    assert re.fullmatch(r"[0-9a-f]{64}", digest)
    assert digest == first.canonical_hash() == second.canonical_hash()
    assert (
        digest
        == config.RecipeConfig.model_validate(first.model_dump()).canonical_hash()
    )


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("name",), "renamed"),
        (("version",), "2"),
        (("loop", "probe_steps"), 2),
        (("loop", "checkpoint_every"), 5),
        (("loop", "sample_log_every"), 1),
        (("loop", "seed"), 7),
        (("budget", "max_steps"), 10),
        (("budget", "max_total_flops"), 100.0),
        (("budget", "max_wall_clock_seconds"), 10.0),
        (("trainer",), None),
        (("evaluator",), None),
        (("observers",), []),
        (("source", "params", "options", "a", "b"), 99),
    ]
    + [(path + ("type",), "other-plugin") for path in SLOT_PATHS]
    + [(path + ("params",), {"changed": True}) for path in SLOT_PATHS],
)
def test_canonical_hash_changes_with_every_recipe_field(
    recipe_data: dict[str, Any], path: tuple[str | int, ...], value: Any
) -> None:
    config = _config()
    original = config.RecipeConfig.model_validate(recipe_data)
    changed = copy.deepcopy(recipe_data)
    _replace(changed, path, value)
    assert (
        original.canonical_hash()
        != config.RecipeConfig.model_validate(changed).canonical_hash()
    )


def test_canonical_hash_preserves_observer_list_order(
    recipe_data: dict[str, Any],
) -> None:
    config = _config()
    first = config.RecipeConfig.model_validate(recipe_data)
    recipe_data["observers"].reverse()
    second = config.RecipeConfig.model_validate(recipe_data)
    assert first.canonical_hash() != second.canonical_hash()


def test_load_recipe_returns_validated_params_and_applies_typed_dot_overrides(
    tmp_path: Path, registry: PluginRegistry, recipe_data: dict[str, Any]
) -> None:
    config = _config()
    path = _write_yaml(tmp_path, recipe_data)
    original_text = path.read_text(encoding="utf-8")
    result = config.load_recipe(
        path,
        overrides=(
            "loop.seed=7",
            "budget.max_steps=10",
            "optimizer.params.lr=0.01",
            "optimizer.params.flag=true",
            "observers.0.params.flush=false",
        ),
        registry=registry,
    )
    assert isinstance(result, config.ValidatedRecipe)
    assert result.recipe.loop.seed == 7
    assert result.recipe.budget.max_steps == 10
    params = result.recipe.optimizer.params
    assert params["lr"] == 0.01 and type(params["lr"]) is float
    assert params["flag"] is True
    assert result.recipe.observers[0].params["flush"] is False
    assert result.optimizer_params == OptimizerParams(lr=0.01, flag=True)
    assert result.observer_params == (
        FlushObserverParams(flush=False),
        PeriodicObserverParams(every=3),
    )
    assert result.source_params == SourceParams.model_validate(
        recipe_data["source"]["params"]
    )
    assert result.learner_params == LearnerParams(width=8)
    assert result.signal_params == SignalParams(scale=1.0)
    assert result.trainer_params == TrainerParams(epochs=2)
    assert result.evaluator_params == EvaluatorParams(split="validation")
    assert path.read_text(encoding="utf-8") == original_text


@pytest.mark.parametrize(
    "override",
    [
        "loop.seed=7",
        "budget.max_steps=10",
        "optimizer.params.lr=0.01",
        "optimizer.params.flag=true",
        "observers.0.params.flush=false",
    ],
)
def test_each_dot_override_changes_canonical_hash(
    tmp_path: Path, registry: PluginRegistry, recipe_data: dict[str, Any], override: str
) -> None:
    config = _config()
    path = _write_yaml(tmp_path, recipe_data)
    original = config.load_recipe(path, registry=registry)
    changed = config.load_recipe(path, overrides=[override], registry=registry)
    assert original.recipe.canonical_hash() != changed.recipe.canonical_hash()


def test_functions_default_to_shared_registry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registry: PluginRegistry,
    recipe_data: dict[str, Any],
) -> None:
    config = _config()
    monkeypatch.setattr(default_registry, "get", registry.get)
    assert (
        inspect.signature(config.validate_recipe).parameters["registry"].default
        is default_registry
    )
    assert (
        inspect.signature(config.load_recipe).parameters["registry"].default
        is default_registry
    )
    recipe = config.RecipeConfig.model_validate(recipe_data)
    direct = config.validate_recipe(recipe)
    loaded = config.load_recipe(_write_yaml(tmp_path, recipe_data))
    assert isinstance(direct, config.ValidatedRecipe)
    assert isinstance(loaded, config.ValidatedRecipe)
    assert direct == loaded


@pytest.mark.parametrize(
    "root", ["", "null\n", "[]\n", "- a\n- b\n", "text\n", "42\n", "true\n"]
)
def test_load_recipe_rejects_nonmapping_yaml_roots(
    tmp_path: Path, registry: PluginRegistry, root: str
) -> None:
    config = _config()
    path = tmp_path / "recipe.yaml"
    path.write_text(root, encoding="utf-8")
    with pytest.raises(RecipeValidationError):
        config.load_recipe(path, registry=registry)


@pytest.mark.parametrize(
    "override",
    [
        "loop.seed",
        "=7",
        "   =7",
        "observers.2.params.flush=false",
        "observers.99.params.flush=false",
        "loop.seed=not-an-integer",
        "loop.probe_steps=0",
        "loop.unknown=7",
        "budget.max_steps=0",
        "budget.max_steps=[]",
        "budget.unknown=10",
        "optimizer.params.lr=not-a-number",
        "optimizer.params.flag=not-a-boolean",
        "optimizer.params.unknown=true",
        "optimizer.unknown=true",
        "observers.0.params.flush=not-a-boolean",
        "observers.1.params.every=0",
        "unknown=value",
    ],
)
def test_load_recipe_wraps_malformed_or_invalid_overrides(
    tmp_path: Path, registry: PluginRegistry, recipe_data: dict[str, Any], override: str
) -> None:
    config = _config()
    path = _write_yaml(tmp_path, recipe_data)
    with pytest.raises(RecipeValidationError):
        config.load_recipe(path, overrides=[override], registry=registry)


def test_load_recipe_enforces_slot_validation(
    tmp_path: Path, registry: PluginRegistry, recipe_data: dict[str, Any]
) -> None:
    config = _config()
    recipe_data["observers"][1]["params"]["every"] = 0
    with pytest.raises(RecipeValidationError) as caught:
        config.load_recipe(_write_yaml(tmp_path, recipe_data), registry=registry)
    assert isinstance(
        caught.value.__cause__ or caught.value.__context__, ValidationError
    )


@pytest.mark.parametrize("mismatch", ["capabilities", "invalid_plan"])
def test_load_recipe_enforces_slot_compatibility(
    tmp_path: Path,
    registry: PluginRegistry,
    recipe_data: dict[str, Any],
    mismatch: str,
) -> None:
    config = _config()
    expected_error: type[RecipeValidationError]
    if mismatch == "capabilities":

        class TrainableOnlySource(SourcePlugin):
            capabilities = frozenset({Capability.TRAINABLE})

        registry.register(SlotKind.SOURCE, "source", TrainableOnlySource, override=True)
        expected_error = CapabilityMismatchError
    else:
        recipe_data["loop"]["learner_plan"] = "invalid"
        expected_error = RecipeValidationError
    with pytest.raises(expected_error):
        config.load_recipe(_write_yaml(tmp_path, recipe_data), registry=registry)


def test_import_does_not_load_torch_in_a_fresh_subprocess() -> None:
    _config()
    code = textwrap.dedent(
        """
        import sys

        assert not any(
            name == "torch" or name.startswith("torch.") for name in sys.modules
        )
        import litl.core.config
        assert not any(
            name == "torch" or name.startswith("torch.") for name in sys.modules
        )
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "field", ["max_steps", "max_total_flops", "max_wall_clock_seconds"]
)
@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_budget_rejects_non_finite_bounds(field: str, value: float) -> None:
    config = _config()
    with pytest.raises(ValidationError):
        config.BudgetConfig.model_validate({"max_steps": 1, field: value})


@pytest.mark.parametrize("slot_path", SLOT_PATHS)
@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_load_recipe_rejects_nested_non_finite_values_in_every_slot(
    tmp_path: Path,
    registry: PluginRegistry,
    recipe_data: dict[str, Any],
    slot_path: tuple[str | int, ...],
    value: float,
) -> None:
    _replace(recipe_data, (*slot_path, "params"), {"nested": [{"value": value}]})
    with pytest.raises(RecipeValidationError, match="Non-finite float"):
        _config().load_recipe(_write_yaml(tmp_path, recipe_data), registry=registry)


@pytest.mark.parametrize("value", [".inf", "-.inf", ".nan"])
@pytest.mark.parametrize(
    "path", ["budget.max_total_flops", "source.params.options.nested"]
)
def test_load_recipe_rejects_non_finite_overrides(
    tmp_path: Path,
    registry: PluginRegistry,
    recipe_data: dict[str, Any],
    value: str,
    path: str,
) -> None:
    with pytest.raises(RecipeValidationError, match="Non-finite float"):
        _config().load_recipe(
            _write_yaml(tmp_path, recipe_data),
            overrides=[f"{path}={value}"],
            registry=registry,
        )


def test_validate_recipe_rechecks_mutated_nested_params(
    registry: PluginRegistry, recipe_data: dict[str, Any]
) -> None:
    config = _config()
    recipe = config.RecipeConfig.model_validate(recipe_data)
    recipe.source.params["options"]["new"] = [{"value": float("nan")}]
    with pytest.raises(RecipeValidationError, match="recipe.source.params.options.new"):
        config.validate_recipe(recipe, registry)


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_validate_recipe_rejects_non_finite_plugin_defaults(
    tmp_path: Path,
    registry: PluginRegistry,
    recipe_data: dict[str, Any],
    value: float,
) -> None:
    config = _config()

    class NonFiniteDefaults(SourceParams):
        unchecked_default: dict[str, Any] = Field(
            default_factory=lambda: {"nested": [value]}
        )

    class InvalidSource(SourcePlugin):
        config_schema = NonFiniteDefaults

    registry.register(SlotKind.SOURCE, "source", InvalidSource, override=True)
    recipe = config.RecipeConfig.model_validate(recipe_data)
    with pytest.raises(RecipeValidationError, match="source.params.unchecked_default"):
        config.validate_recipe(recipe, registry)
    with pytest.raises(RecipeValidationError, match="source.params.unchecked_default"):
        config.load_recipe(_write_yaml(tmp_path, recipe_data), registry=registry)


def test_resolved_recipe_captures_defaults_in_all_slots_without_mutating_input(
    monkeypatch: pytest.MonkeyPatch,
    registry: PluginRegistry,
    recipe_data: dict[str, Any],
) -> None:
    config = _config()

    class Defaults(PluginParams):
        scale: float = 1.0
        path: Path = Path("dataset")

    kinds = (
        SlotKind.SOURCE,
        SlotKind.LEARNER,
        SlotKind.SIGNAL,
        SlotKind.OPTIMIZER,
        SlotKind.TRAINER,
        SlotKind.EVALUATOR,
        SlotKind.OBSERVER,
        SlotKind.OBSERVER,
    )
    for path, kind in zip(SLOT_PATHS, kinds, strict=True):
        assert isinstance(path[0], str)
        slot = recipe_data[path[0]]
        if len(path) == 2:
            slot = slot[path[1]]
        slot["params"] = {}
        monkeypatch.setattr(registry.get(kind, slot["type"]), "config_schema", Defaults)
    recipe = config.RecipeConfig.model_validate(recipe_data)
    original = recipe.model_dump()
    validated = config.validate_recipe(recipe, registry)
    resolved = validated.resolved_recipe()
    assert validated.recipe == recipe
    assert recipe.model_dump() == original
    assert resolved.model_config["frozen"] is True
    assert resolved is not recipe
    dumped = resolved.model_dump(mode="json")
    for path in SLOT_PATHS:
        slot = dumped[path[0]]
        if len(path) == 2:
            slot = slot[path[1]]
        assert slot["params"] == {"scale": 1.0, "path": "dataset"}
    assert [slot.type for slot in resolved.observers] == ["flush", "periodic"]

    class ChangedDefaults(Defaults):
        scale: float = 7.0

    monkeypatch.setattr(SourcePlugin, "config_schema", ChangedDefaults)
    changed = config.validate_recipe(recipe, registry).resolved_recipe()
    assert changed.source.params == {"scale": 7.0, "path": "dataset"}
    assert resolved.canonical_hash() != changed.canonical_hash()
    assert resolved.resume_fingerprint() != changed.resume_fingerprint()
    assert validated.recipe == recipe


def test_resume_fingerprint_is_canonical_and_excludes_only_budget(
    recipe_data: dict[str, Any],
) -> None:
    config = _config()
    recipe = config.RecipeConfig.model_validate(recipe_data)
    without_budget = recipe.model_dump(mode="json", exclude={"budget"})
    expected = hashlib.sha256(
        json.dumps(
            without_budget, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()
    assert recipe.resume_fingerprint() == expected
    extended = copy.deepcopy(recipe_data)
    extended["budget"] = {
        "max_steps": 100,
        "max_total_flops": 500.0,
        "max_wall_clock_seconds": 60.0,
    }
    extension = config.RecipeConfig.model_validate(extended)
    assert extension.resume_fingerprint() == recipe.resume_fingerprint()
    assert extension.canonical_hash() != recipe.canonical_hash()
    for path, value in (
        (("loop", "seed"), 73),
        (("loop", "learner_plan"), "rollback"),
        (("loop", "rollback_optimizer"), "fresh"),
        (("source", "type"), "different"),
        (("learner", "params", "width"), 32),
        (("trainer",), None),
        (("evaluator",), None),
        (("observers",), list(reversed(recipe_data["observers"]))),
    ):
        changed = copy.deepcopy(recipe_data)
        _replace(changed, path, value)
        assert (
            config.RecipeConfig.model_validate(changed).resume_fingerprint()
            != recipe.resume_fingerprint()
        )


@pytest.mark.parametrize(
    "field,enum_name,default,values",
    [
        (
            "learner_plan",
            "LearnerPlan",
            "persistent",
            ("rollback", "persistent", "measure_then_persist"),
        ),
        ("rollback_optimizer", "RollbackOptimizerInit", "carry", ("carry", "fresh")),
    ],
)
def test_loop_plan_fields_are_typed_serialized_hashed_and_overridable(
    tmp_path: Path,
    registry: PluginRegistry,
    recipe_data: dict[str, Any],
    field: str,
    enum_name: str,
    default: str,
    values: tuple[str, ...],
) -> None:
    config = _config()
    enum_type = getattr(importlib.import_module("litl.core.interfaces"), enum_name)
    assert get_type_hints(config.LoopConfig)[field] is enum_type
    assert getattr(config.LoopConfig(), field) is enum_type(default)
    hashes, fingerprints = set(), set()
    for value in values:
        parsed = config.LoopConfig.model_validate({field: value})
        assert getattr(parsed, field) is enum_type(value)
        assert parsed.model_dump(mode="json")[field] == value
        loaded = config.load_recipe(
            _write_yaml(tmp_path, recipe_data),
            overrides=[f"loop.{field}={value}"],
            registry=registry,
        )
        assert getattr(loaded.recipe.loop, field) is enum_type(value)
        resolved = loaded.resolved_recipe()
        assert getattr(resolved.loop, field) is enum_type(value)
        hashes.add(resolved.canonical_hash())
        fingerprints.add(resolved.resume_fingerprint())
    assert len(hashes) == len(fingerprints) == len(values)


@pytest.mark.parametrize("field", ["learner_plan", "rollback_optimizer"])
@pytest.mark.parametrize("value", [None, "other", "STATEFUL", True, 1, []])
def test_loop_rejects_invalid_plan_enums(field: str, value: Any) -> None:
    with pytest.raises(ValidationError) as caught:
        _config().LoopConfig.model_validate({field: value})
    assert caught.value.errors()[0]["loc"] == (field,)
    assert caught.value.errors()[0]["type"] != "extra_forbidden"


@pytest.mark.parametrize("value", ["stateful", "stateless"])
def test_loop_rejects_removed_probe_mode(value: str) -> None:
    with pytest.raises(ValidationError, match="extra_forbidden"):
        _config().LoopConfig.model_validate({"probe_mode": value})


@pytest.mark.parametrize("mode", ["stateful", "stateless"])
def test_hf_recipe_rejects_removed_learner_mode(
    registry: PluginRegistry,
    recipe_data: dict[str, Any],
    mode: str,
) -> None:
    hf = importlib.import_module("litl.learners.hf")
    registry.register(SlotKind.LEARNER, "hf", hf.HFLearner)
    recipe_data["learner"] = {
        "type": "hf",
        "params": {"model": "offline/local", "mode": mode},
    }
    recipe = _config().RecipeConfig.model_validate(recipe_data)
    with pytest.raises(RecipeValidationError, match=r"learner.params.*hf") as caught:
        _config().validate_recipe(recipe, registry)
    assert "mode" in str(caught.value) and "extra_forbidden" in str(caught.value)
    assert isinstance(caught.value.__cause__, ValidationError)


def test_default_persistent_loop_accepts_epiplexity_without_learner_metadata(
    registry: PluginRegistry,
    recipe_data: dict[str, Any],
) -> None:
    from litl.signals.epiplexity import EpiplexitySignal

    registry.register(SlotKind.SIGNAL, "signal", EpiplexitySignal, override=True)
    recipe_data["signal"]["params"] = {}
    assert not hasattr(LearnerPlugin, "mode")
    validated = _config().validate_recipe(
        _config().RecipeConfig.model_validate(recipe_data),
        registry,
    )
    assert validated.recipe.loop.learner_plan.value == "persistent"
