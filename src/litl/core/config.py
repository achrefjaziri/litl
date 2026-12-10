"""Frozen recipes, typed YAML overrides, and class-only plugin validation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from litl.core.errors import CapabilityMismatchError, RecipeValidationError
from litl.core.interfaces import Capability, ProbeMode
from litl.core.registry import PluginRegistry, SlotKind, default_registry


class SlotConfig(BaseModel):
    """Select a plugin and its schema-specific parameters."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: str
    params: dict[str, Any] = Field(default_factory=dict)


class BudgetConfig(BaseModel):
    """Require at least one strictly positive stopping bound."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_steps: int | None = Field(default=None, gt=0)
    max_total_flops: float | None = Field(default=None, gt=0)
    max_wall_clock_seconds: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def require_bound(self) -> Self:
        if (
            self.max_steps is None
            and self.max_total_flops is None
            and self.max_wall_clock_seconds is None
        ):
            raise ValueError(
                "At least one budget bound must be set: max_steps, "
                "max_total_flops, or max_wall_clock_seconds"
            )
        return self


class LoopConfig(BaseModel):
    """Loop scheduling and reproducibility settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    batch_size: int = Field(gt=0)
    probe_steps: int = Field(default=1, gt=0)
    checkpoint_every: int = Field(default=50, gt=0)
    sample_log_every: int | None = Field(default=None, gt=0)
    seed: int = 42


class RecipeConfig(BaseModel):
    """Compose plugins without constructing their runtime instances."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    version: str = "1"
    loop: LoopConfig
    budget: BudgetConfig
    source: SlotConfig
    learner: SlotConfig
    signal: SlotConfig
    optimizer: SlotConfig
    trainer: SlotConfig | None = None
    evaluator: SlotConfig | None = None
    observers: list[SlotConfig] = Field(default_factory=list)

    def canonical_hash(self) -> str:
        """Hash all resolved fields as compact, sorted UTF-8 JSON."""
        canonical = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ValidatedRecipe:
    """Keep every plugin's validated parameters, including observers in order."""

    recipe: RecipeConfig
    source_params: BaseModel
    learner_params: BaseModel
    signal_params: BaseModel
    optimizer_params: BaseModel
    trainer_params: BaseModel | None = None
    evaluator_params: BaseModel | None = None
    observer_params: tuple[BaseModel, ...] = ()


def _validate_slot(
    slot: SlotConfig, kind: SlotKind, label: str, registry: PluginRegistry
) -> tuple[type[Any], BaseModel]:
    plugin_cls = registry.get(kind, slot.type)
    schema: type[BaseModel] = plugin_cls.config_schema
    try:
        params = schema.model_validate(slot.params)
    except ValidationError as exc:
        raise RecipeValidationError(
            f"Invalid {label}.params for plugin {slot.type!r}: {exc}"
        ) from exc
    return plugin_cls, params


def validate_recipe(
    recipe: RecipeConfig, registry: PluginRegistry = default_registry
) -> ValidatedRecipe:
    """Validate schemas and class metadata without instantiating any plugin."""
    source_cls, source_params = _validate_slot(
        recipe.source, SlotKind.SOURCE, "source", registry
    )
    learner_cls, learner_params = _validate_slot(
        recipe.learner, SlotKind.LEARNER, "learner", registry
    )
    signal_cls, signal_params = _validate_slot(
        recipe.signal, SlotKind.SIGNAL, "signal", registry
    )
    optimizer_cls, optimizer_params = _validate_slot(
        recipe.optimizer, SlotKind.OPTIMIZER, "optimizer", registry
    )
    trainer_params = (
        _validate_slot(recipe.trainer, SlotKind.TRAINER, "trainer", registry)[1]
        if recipe.trainer is not None
        else None
    )
    evaluator_params = (
        _validate_slot(recipe.evaluator, SlotKind.EVALUATOR, "evaluator", registry)[1]
        if recipe.evaluator is not None
        else None
    )
    observer_params = tuple(
        _validate_slot(slot, SlotKind.OBSERVER, f"observers.{index}", registry)[1]
        for index, slot in enumerate(recipe.observers)
    )

    available: frozenset[Capability] = source_cls.capabilities
    required: frozenset[Capability] = optimizer_cls.required_capabilities
    if not required <= available:
        missing = ", ".join(
            sorted(capability.value for capability in required - available)
        )
        raise CapabilityMismatchError(
            f"Optimizer {recipe.optimizer.type!r} requires capabilities missing "
            f"from source {recipe.source.type!r}: {missing}"
        )
    if (
        getattr(signal_cls, "requires_stateful_probe", False)
        and learner_cls.mode != ProbeMode.STATEFUL
    ):
        raise RecipeValidationError(
            f"Signal {recipe.signal.type!r} requires a stateful probe, but learner "
            f"{recipe.learner.type!r} has mode {learner_cls.mode!r}"
        )
    return ValidatedRecipe(
        recipe=recipe,
        source_params=source_params,
        learner_params=learner_params,
        signal_params=signal_params,
        optimizer_params=optimizer_params,
        trainer_params=trainer_params,
        evaluator_params=evaluator_params,
        observer_params=observer_params,
    )


def _apply_override(data: dict[str, Any], override: str) -> None:
    key, separator, raw_value = override.partition("=")
    parts = key.strip().split(".")
    if not separator or any(not part.strip() for part in parts):
        raise RecipeValidationError(
            f"Invalid override {override!r}: expected a nonempty dot.path=value"
        )
    try:
        value = yaml.safe_load(raw_value)
    except yaml.YAMLError as exc:
        raise RecipeValidationError(
            f"Invalid YAML value in override {override!r}: {exc}"
        ) from exc

    target: Any = data
    for depth, part in enumerate(parts):
        last = depth == len(parts) - 1
        if isinstance(target, dict):
            if last:
                target[part] = value
                return
            if part not in target:
                target[part] = {}
            target = target[part]
        elif isinstance(target, list):
            try:
                index = int(part)
            except ValueError as exc:
                raise RecipeValidationError(
                    f"Invalid list index {part!r} in override {override!r}: "
                    "expected a nonnegative integer"
                ) from exc
            if not 0 <= index < len(target):
                raise RecipeValidationError(
                    f"List index {index} out of range in override {override!r}: "
                    f"list has {len(target)} items"
                )
            if last:
                target[index] = value
                return
            target = target[index]
        else:
            prefix = ".".join(parts[:depth])
            raise RecipeValidationError(
                f"Cannot traverse {prefix!r} in override {override!r}: "
                f"expected a mapping or list, got {type(target).__name__}"
            )


def load_recipe(
    path: Path,
    overrides: Sequence[str] = (),
    registry: PluginRegistry = default_registry,
) -> ValidatedRecipe:
    """Load YAML, apply typed overrides in order, and validate every slot."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise RecipeValidationError(f"Invalid YAML recipe at {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise RecipeValidationError(
            f"Recipe at {path} must have a mapping root, got {type(data).__name__}"
        )
    for override in overrides:
        _apply_override(data, override)
    try:
        recipe = RecipeConfig.model_validate(data)
    except ValidationError as exc:
        raise RecipeValidationError(f"Invalid recipe at {path}: {exc}") from exc
    return validate_recipe(recipe, registry)
