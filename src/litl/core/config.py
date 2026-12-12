"""Frozen recipes, typed YAML overrides, and class-only plugin validation."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from litl.core.errors import CapabilityMismatchError, RecipeValidationError
from litl.core.interfaces import Capability, ProbeMode
from litl.core.registry import PluginRegistry, SlotKind, default_registry

__all__ = [
    "BudgetConfig",
    "LoopConfig",
    "RecipeConfig",
    "SlotConfig",
    "ValidatedRecipe",
    "load_recipe",
    "validate_recipe",
]


def _assert_finite(value: Any, path: str) -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float at {path}: {value!r}")
    elif isinstance(value, BaseModel):
        _assert_finite(value.model_dump(mode="python"), path)
    elif isinstance(value, dict):
        for key, item in value.items():
            _assert_finite(key, f"{path} mapping key")
            _assert_finite(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple, set, frozenset)):
        for index, item in enumerate(value):
            _assert_finite(item, f"{path}.{index}")


class SlotConfig(BaseModel):
    """Frozen plugin selection and schema-specific parameter mapping.

    Unknown top-level fields are forbidden. params is validated against the
    selected plugin's config_schema by validate_recipe(), not at construction.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: str
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def reject_non_finite(cls, value: Any) -> Any:
        """Reject non-finite floats even inside otherwise untyped params."""
        _assert_finite(value, "slot")
        return value


class BudgetConfig(BaseModel):
    """Frozen stopping bounds: loop steps, FLOPs, and elapsed seconds.

    At least one bound must be set; supplied bounds must be positive and finite.
    None disables that bound. The driver stops after crossing a bound, so a
    single step can overshoot a FLOPs/time limit.

    Raises:
        pydantic.ValidationError: Bounds are missing, nonpositive, non-finite, or
            fields are unknown. Recipe loaders wrap this in RecipeValidationError.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    max_steps: int | None = Field(default=None, gt=0)
    max_total_flops: float | None = Field(default=None, gt=0)
    max_wall_clock_seconds: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def require_bound(self) -> Self:
        """Validate that at least one stopping criterion is enabled.

        Raises:
            ValueError: All bounds are None (wrapped by Pydantic during construction).
        """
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
    """Frozen loop scheduling with positive probe/interval counts.

    Steps are zero-based; intervals trigger on completed steps (step + 1).
    sample_log_every=None disables sample logging. seed anchors per-step seeds.
    probe_mode selects train_step (STATEFUL, the default) or probe (STATELESS)
    and participates in recipe hashes and resume compatibility.
    Generation batch size belongs to the optimizer's configuration.

    Raises:
        pydantic.ValidationError: A count is nonpositive or fields are invalid.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    probe_steps: int = Field(default=1, gt=0)
    probe_mode: ProbeMode = ProbeMode.STATEFUL
    checkpoint_every: int = Field(default=50, gt=0)
    sample_log_every: int | None = Field(default=None, gt=0)
    seed: int = 42


class RecipeConfig(BaseModel):
    """Frozen composition of plugins without constructing runtime instances.

    Unknown fields are forbidden. Nested params and observer lists are shallowly
    mutable and should be treated as read-only after validation. Hashing includes
    all fields and recipe defaults. ValidatedRecipe.resolved_recipe() also
    includes the selected plugins' defaults. Non-finite floats are rejected
    recursively, including slot params; load_recipe() and validate_recipe()
    report these as RecipeValidationError before run output is written.
    """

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

    @model_validator(mode="before")
    @classmethod
    def reject_non_finite(cls, value: Any) -> Any:
        """Validate nested floats before serialization can mask invalid values."""
        _assert_finite(value, "recipe")
        return value

    def canonical_hash(self) -> str:
        """Return the SHA-256 hex digest of compact, sorted UTF-8 recipe JSON.

        Includes seed and ordered observers; equivalent mapping key order does
        not change the hash. Use ValidatedRecipe.resolved_recipe() to include
        defaults supplied by the selected plugins.
        """
        canonical = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def resume_fingerprint(self) -> str:
        """Hash the canonical recipe excluding only stopping-budget bounds.

        Resolve plugin defaults before fingerprinting. Budget changes may resume
        an existing trajectory; seed, probe_mode, slot, or plugin-parameter
        changes require a new run. All other fields remain part of its identity.
        """
        canonical = json.dumps(
            self.model_dump(mode="json", exclude={"budget"}),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ValidatedRecipe:
    """Recipe plus separately validated parameters for every configured slot.

    recipe preserves the original parsed RecipeConfig, without plugin defaults
    inserted. Call resolved_recipe() for schema-resolved defaults used by CLI
    manifests, cache keys, and resume fingerprints.

    observer_params preserves recipe order, including repeated observer types;
    absent trainer/evaluator slots have None parameters. Frozen fields contain
    models, not instantiated plugins.
    """

    recipe: RecipeConfig
    source_params: BaseModel
    learner_params: BaseModel
    signal_params: BaseModel
    optimizer_params: BaseModel
    trainer_params: BaseModel | None = None
    evaluator_params: BaseModel | None = None
    observer_params: tuple[BaseModel, ...] = ()

    def resolved_recipe(self) -> RecipeConfig:
        """Return a new frozen recipe containing every validated plugin default.

        Replaces each configured slot's params with its validated schema's
        model_dump(mode="json"), including defaults. The original recipe and
        parameter models remain unchanged; observers retain configured order.
        """
        data = self.recipe.model_dump(mode="json")
        for name, params in (
            ("source", self.source_params),
            ("learner", self.learner_params),
            ("signal", self.signal_params),
            ("optimizer", self.optimizer_params),
            ("trainer", self.trainer_params),
            ("evaluator", self.evaluator_params),
        ):
            if params is not None:
                data[name]["params"] = params.model_dump(mode="json")
        for slot, params in zip(data["observers"], self.observer_params, strict=True):
            slot["params"] = params.model_dump(mode="json")
        try:
            return RecipeConfig.model_validate(data)
        except ValidationError as exc:
            raise RecipeValidationError(f"Invalid resolved recipe: {exc}") from exc


def _validate_slot(
    slot: SlotConfig, kind: SlotKind, label: str, registry: PluginRegistry
) -> tuple[type[Any], BaseModel]:
    plugin_cls = registry.get(kind, slot.type)
    schema: type[BaseModel] = plugin_cls.config_schema
    try:
        params = schema.model_validate(slot.params)
        _assert_finite(params, f"{label}.params")
    except ValueError as exc:
        raise RecipeValidationError(
            f"Invalid {label}.params for plugin {slot.type!r}: {exc}"
        ) from exc
    return plugin_cls, params


def validate_recipe(
    recipe: RecipeConfig, registry: PluginRegistry = default_registry
) -> ValidatedRecipe:
    """Validate parameter schemas and class metadata without instantiating plugins.

    Checks required capability subsets and optional requires_stateful_probe.
    Rejects non-finite floats recursively in the recipe and validated plugin
    parameters, including defaults, before any run directory or manifest write.
    Registry discovery can import plugin classes; it does not construct them.

    Returns:
        ValidatedRecipe preserving recipe, with one parameter model per
        slot/observer. Call resolved_recipe() to insert plugin defaults.

    Raises:
        RecipeValidationError: Values are non-finite, parameters are invalid,
            or learner/signal mode is incompatible.
        CapabilityMismatchError: Source capabilities omit optimizer requirements.
        PluginNotFoundError: A configured plugin is not registered.
        PluginConflictError: Discovery finds conflicting registrations.
        ImportError: A discovered plugin cannot import.
    """
    try:
        _assert_finite(recipe, "recipe")
    except ValueError as exc:
        raise RecipeValidationError(f"Invalid recipe: {exc}") from exc
    source_cls, source_params = _validate_slot(
        recipe.source, SlotKind.SOURCE, "source", registry
    )
    _, learner_params = _validate_slot(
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
        and recipe.loop.probe_mode is not ProbeMode.STATEFUL
    ):
        raise RecipeValidationError(
            f"Signal {recipe.signal.type!r} requires loop.probe_mode='stateful', "
            f"got {recipe.loop.probe_mode.value!r}"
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
    """Load YAML, apply typed dot-path overrides in order, and validate all slots.

    Args:
        path: Recipe YAML file with a mapping root.
        overrides: Ordered key=value entries; values are parsed as YAML. List
            indices must be nonnegative and already exist.
        registry: Plugin class registry used for schema and compatibility checks.

    Returns:
        ValidatedRecipe whose recipe preserves the parsed input after overrides.
        Call resolved_recipe() for schema-resolved plugin defaults.

    Raises:
        FileNotFoundError: The recipe file is missing.
        RecipeValidationError: YAML, overrides, schemas, or compatibility are
            invalid, including non-finite floats (.inf, -.inf, .nan) anywhere
            in the recipe or validated plugin parameters.
        PluginNotFoundError: A configured plugin is unavailable.
        PluginConflictError: Entry-point discovery finds a duplicate.
        ImportError: A discovered plugin cannot import.
    """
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
