"""Step 1 contracts; imports stay inside tests for a collectable red TDD pass.

Only fields and signatures specified by the locked design are pinned here.
Required, otherwise unspecified record fields receive type-appropriate sample
values so these tests do not prescribe later steps' record layouts.
"""

import ast
import collections.abc
import dataclasses
import importlib
import inspect
import itertools
import re
import subprocess
import sys
import textwrap
import types
import typing
from enum import Enum, StrEnum
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

import pytest
from pydantic import BaseModel

RECORDS = (
    "BatchLoss",
    "EvalRequest",
    "SamplingParams",
    "Provenance",
    "Example",
    "Trajectory",
    "CheckpointRef",
    "DatasetRef",
    "GenerationSpec",
    "GenerationResult",
    "UpdateResult",
    "UpdateDirective",
    "WeightUpdate",
    "LoopContext",
    "HookSpec",
    "ArtifactRequest",
    "ProbeArtifacts",
    "SignalResult",
    "StepEvent",
    "EvalEvent",
)
PROTOCOL_METHODS = {
    "Source": ("generate", "state_dict", "load_state_dict"),
    "TrainableSource": (
        "generate",
        "state_dict",
        "load_state_dict",
        "update_weights",
        "snapshot",
        "restore",
    ),
    "Learner": ("probe", "snapshot", "restore"),
    "Signal": ("artifact_request", "compute"),
    "Optimizer": ("ask", "tell", "state_dict", "load_state_dict"),
    "Trainer": ("train",),
    "Evaluator": ("evaluate",),
    "RLEnvironment": ("reset", "step"),
    "Observer": ("on_run_start", "on_step", "on_eval", "on_run_end"),
}
OPTIONAL_FLAGS = {
    "is_deterministic": True,
    "cache_version": "1",
    "requires_stateful_probe": False,
}


def _interfaces() -> types.ModuleType:
    return importlib.import_module("litl.core.interfaces")


def _sample(annotation: Any) -> Any:
    """Supply required fields without locking unspecified names or defaults."""
    origin = get_origin(annotation)
    if annotation is Any or annotation is type(None):
        return None
    if origin in (typing.Union, types.UnionType):
        return _sample(get_args(annotation)[0])
    if origin is typing.Literal:
        return get_args(annotation)[0]
    if origin in (dict, list, tuple, set, frozenset):
        return origin()
    if origin is collections.abc.Callable:
        return lambda: None
    if annotation in (str, int, float, bool):
        return {str: "sample", int: 1, float: 1.0, bool: False}[annotation]
    if annotation is Path:
        return Path("sample")
    if inspect.isclass(annotation) and issubclass(annotation, Enum):
        return next(iter(annotation))
    if inspect.isclass(annotation) and dataclasses.is_dataclass(annotation):
        return _record(annotation)
    raise AssertionError(f"Add a test sample for required field type {annotation!r}")


def _record(record_type: Any, **values: Any) -> Any:
    hints = get_type_hints(record_type)
    for field in dataclasses.fields(record_type):
        if (
            field.init
            and field.name not in values
            and field.default is dataclasses.MISSING
            and field.default_factory is dataclasses.MISSING
        ):
            values[field.name] = _sample(hints[field.name])
    return record_type(**values)


@pytest.mark.parametrize(
    "name",
    (
        "LitlError",
        "RecipeValidationError",
        "CapabilityMismatchError",
        "PluginNotFoundError",
        "PluginConflictError",
        "BudgetExhaustedError",
    ),
)
def test_errors_are_catchable_as_litl_errors_and_preserve_messages(name: str) -> None:
    errors = importlib.import_module("litl.core.errors")
    error_type = getattr(errors, name)
    assert issubclass(errors.LitlError, Exception)
    assert issubclass(error_type, errors.LitlError)
    with pytest.raises(errors.LitlError, match="missing CONDITIONABLE"):
        raise error_type("missing CONDITIONABLE")


@pytest.mark.parametrize(
    ("name", "members"),
    (
        ("Capability", {"FILTERABLE", "CONDITIONABLE", "TRAINABLE"}),
        ("LearnerPlan", {"ROLLBACK", "PERSISTENT", "MEASURE_THEN_PERSIST"}),
        ("RollbackOptimizerInit", {"CARRY", "FRESH"}),
    ),
)
def test_enums_have_exact_distinct_string_members(name: str, members: set[str]) -> None:
    enum_type = getattr(_interfaces(), name)
    assert issubclass(enum_type, str)
    assert issubclass(enum_type, Enum)
    assert issubclass(enum_type, StrEnum)
    assert set(enum_type.__members__) == members
    assert len(set(enum_type)) == len(members)
    for member in enum_type:
        assert isinstance(member.value, str)
        assert str(member) == member.value
        assert enum_type(member.value) is member
    with pytest.raises(ValueError):
        enum_type("unknown-mode-or-capability")


def test_capability_compatibility_is_set_inclusion() -> None:
    capability = _interfaces().Capability
    combinations = [
        frozenset(group)
        for size in range(4)
        for group in itertools.combinations(capability, size)
    ]
    for required, available in itertools.product(combinations, repeat=2):
        assert (required <= available) == all(item in available for item in required)
    # TRAINABLE supplies no implicit CONDITIONABLE or FILTERABLE capability.
    assert not frozenset({capability.CONDITIONABLE}) <= frozenset(
        {capability.TRAINABLE}
    )
    assert not frozenset({capability.TRAINABLE}) <= frozenset(
        {capability.CONDITIONABLE}
    )


@pytest.mark.parametrize("name", RECORDS)
def test_records_are_frozen_dataclasses_rejecting_assignment_and_deletion(
    name: str,
) -> None:
    record_type = getattr(_interfaces(), name)
    assert dataclasses.is_dataclass(record_type)
    instance = _record(record_type)
    fields = dataclasses.fields(instance)
    assert fields, f"{name} must carry data"
    for field in fields:
        original = getattr(instance, field.name)
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(instance, field.name, original)
        with pytest.raises(dataclasses.FrozenInstanceError):
            delattr(instance, field.name)
        assert getattr(instance, field.name) is original


@pytest.mark.parametrize(
    ("name", "expected"),
    (
        ("BatchLoss", {"loss_sum": float, "n_tokens": int}),
        ("SamplingParams", {"temperature": float, "top_p": float, "top_k": int}),
        (
            "GenerationSpec",
            {
                "id": str,
                "n": int,
                "conditioning": dict[str, Any] | None,
                "metadata": dict[str, Any],
            },
        ),
        (
            "UpdateDirective",
            {
                "example_ids": tuple[str, ...],
                "advantages": tuple[float, ...],
                "metadata": dict[str, Any],
            },
        ),
        (
            "ProbeArtifacts",
            {
                "train_loss_curve": tuple[float, ...],
                "flops": float | None,
                "learner_steps": int,
            },
        ),
        ("SignalResult", {"diagnostics": dict[str, float | list[float]]}),
        (
            "StepEvent",
            {
                "source_gen_flops": float | None,
                "source_train_flops": float | None,
                "learner_flops": float | None,
                "generated_tokens": int,
                "conditioning": dict[str, Any] | None,
                "source_metrics": dict[str, float],
                "optimizer_metrics": dict[str, float],
            },
        ),
        ("EvalEvent", {"cumulative_flops": float | None}),
    ),
)
def test_explicit_record_field_types(name: str, expected: dict[str, Any]) -> None:
    record_type = getattr(_interfaces(), name)
    hints = get_type_hints(record_type)
    field_names = {field.name for field in dataclasses.fields(record_type)}
    for field_name, annotation in expected.items():
        assert field_name in field_names
        assert hints[field_name] == annotation


def test_sampling_defaults_and_provenance_preserve_sampling_parameters() -> None:
    api = _interfaces()
    defaults = api.SamplingParams()
    assert (defaults.temperature, defaults.top_p, defaults.top_k) == (1.0, 1.0, 0)
    sampling = api.SamplingParams(temperature=0.7, top_p=0.9, top_k=12)
    provenance = _record(api.Provenance, sampling_params=sampling)
    assert provenance.sampling_params == sampling
    assert _record(api.Provenance, sampling_params=None).sampling_params is None
    assert (
        get_type_hints(api.Provenance)["sampling_params"] == api.SamplingParams | None
    )
    example = _record(api.Example, provenance=provenance)
    assert example.provenance.sampling_params == sampling
    assert get_type_hints(api.Example)["provenance"] is api.Provenance


def test_generation_spec_defaults_and_explicit_evals() -> None:
    api = _interfaces()
    first = api.GenerationSpec(id="request-1", n=2)
    second = api.GenerationSpec(id="request-2", n=1)
    assert first.conditioning is None
    assert first.evals == {}
    first.evals["buffer"] = api.EvalRequest()
    assert second.evals == {}
    assert first.metadata == {}
    first.metadata["tag"] = "first-only"
    assert second.metadata == {}
    explicit = api.GenerationSpec(
        id="request-3",
        n=2,
        conditioning={"domain": "science"},
        evals={"buffer": api.EvalRequest(batches=(("eval-2", "eval-1"),))},
        metadata={"seed": 7},
    )
    assert explicit.id == "request-3"
    assert explicit.n == 2
    assert explicit.conditioning == {"domain": "science"}
    assert explicit.evals == {
        "buffer": api.EvalRequest(batches=(("eval-2", "eval-1"),))
    }
    assert explicit.metadata == {"seed": 7}


def test_updates_preserve_order_advantages_and_independent_metadata() -> None:
    api = _interfaces()
    examples = (_record(api.Example), _record(api.Example))
    advantages = (0.25, -0.5)
    directive = api.UpdateDirective(
        example_ids=("second", "first"), advantages=advantages
    )
    update = api.WeightUpdate(examples=examples, advantages=advantages)
    assert directive.example_ids == ("second", "first")
    assert update.examples == examples
    assert directive.advantages == update.advantages == advantages
    assert directive.metadata == update.metadata == {}
    directive.metadata["origin"] = "test"
    update.metadata["origin"] = "test"
    assert api.UpdateDirective(example_ids=(), advantages=()).metadata == {}
    assert api.WeightUpdate(examples=(), advantages=()).metadata == {}
    hints = get_type_hints(api.WeightUpdate)
    assert get_origin(hints["examples"]) is tuple
    assert get_args(hints["examples"]) == (api.Example, Ellipsis)
    assert hints["advantages"] == tuple[float, ...]
    assert hints["metadata"] == dict[str, Any]


def test_hook_spec_preserves_factory_and_cache_identity_fields() -> None:
    api = _interfaces()

    def factory() -> object:
        return object()

    hook = api.HookSpec(
        name="spectrum", version="v1", config_hash="abc", factory=factory
    )
    assert (hook.name, hook.version, hook.config_hash) == ("spectrum", "v1", "abc")
    assert hook.factory is factory


def test_probe_timing_and_scalar_or_vector_diagnostics_remain_distinct() -> None:
    api = _interfaces()
    artifacts = _record(
        api.ProbeArtifacts,
        pre_eval_losses={"eval": (api.BatchLoss(6.0, 2),)},
        post_eval_losses={"eval": (api.BatchLoss(4.0, 2),)},
        train_loss_curve=(4.0, 3.0, 2.5),
    )
    assert artifacts.pre_eval_losses == {"eval": (api.BatchLoss(6.0, 2),)}
    assert artifacts.post_eval_losses == {"eval": (api.BatchLoss(4.0, 2),)}
    assert artifacts.train_loss_curve == (4.0, 3.0, 2.5)
    result = _record(
        api.SignalResult, diagnostics={"norm": 1.5, "spectrum": [3.0, 1.0]}
    )
    assert result.diagnostics == {"norm": 1.5, "spectrum": [3.0, 1.0]}


@pytest.mark.parametrize("flops", tuple(itertools.product((None, 0.0, 12.5), repeat=3)))
def test_step_event_preserves_unknown_zero_and_known_flops(
    flops: tuple[float | None, float | None, float | None],
) -> None:
    event = _record(
        _interfaces().StepEvent,
        source_gen_flops=flops[0],
        source_train_flops=flops[1],
        learner_flops=flops[2],
    )
    assert (
        event.source_gen_flops,
        event.source_train_flops,
        event.learner_flops,
    ) == flops


@pytest.mark.parametrize("flops", (None, 0.0, 12.5))
def test_eval_event_preserves_unknown_zero_and_known_flops(flops: float | None) -> None:
    event = _record(_interfaces().EvalEvent, cumulative_flops=flops)
    assert event.cumulative_flops == flops


def _noop(*args: Any, **kwargs: Any) -> None:
    pass


def _duck_members(protocol: Any) -> dict[str, Any]:
    """Build a plain mock, including any additional protocol lifecycle methods."""
    members: dict[str, Any] = {}
    for base in reversed(protocol.__mro__):
        if base.__module__ != "litl.core.interfaces":
            continue
        for name in get_type_hints(base):
            if not name.startswith("_") and name not in OPTIONAL_FLAGS:
                members[name] = frozenset() if "capabilities" in name else None
        for name, value in vars(base).items():
            if not name.startswith("_") and callable(value):
                members[name] = _noop
    return members


@pytest.mark.parametrize("name", PROTOCOL_METHODS)
def test_protocols_accept_structural_plugins_and_reject_missing_methods(
    name: str,
) -> None:
    protocol = getattr(_interfaces(), name)
    assert protocol._is_protocol
    members = _duck_members(protocol)
    for method in PROTOCOL_METHODS[name]:
        assert callable(getattr(protocol, method))
        assert method in members
    duck_type = type("ExternalPlugin", (), members)
    assert protocol not in duck_type.__mro__
    plugin = duck_type()
    assert isinstance(plugin, protocol)
    assert not isinstance(object(), protocol)
    for method in PROTOCOL_METHODS[name]:
        incomplete = type(
            "IncompletePlugin",
            (),
            {key: value for key, value in members.items() if key != method},
        )()
        assert not isinstance(incomplete, protocol), f"{name} must require {method}"
    for flag, default in OPTIONAL_FLAGS.items():
        assert not hasattr(plugin, flag)
        assert getattr(plugin, flag, default) == default


@pytest.mark.parametrize("name", PROTOCOL_METHODS)
def test_protocols_have_no_class_level_data_defaults(name: str) -> None:
    protocol = getattr(_interfaces(), name)
    for base in protocol.__mro__:
        if base.__module__ != "litl.core.interfaces":
            continue
        tree = ast.parse(textwrap.dedent(inspect.getsource(base)))
        definition = tree.body[0]
        assert isinstance(definition, ast.ClassDef)
        for statement in definition.body:
            assert not isinstance(statement, ast.Assign), (
                f"{base.__name__} has a default"
            )
            if isinstance(statement, ast.AnnAssign):
                assert statement.value is None, (
                    f"{base.__name__} has an annotated default"
                )


def test_source_and_optimizer_declare_frozen_capability_sets() -> None:
    api = _interfaces()
    for protocol, field in (
        (api.Source, "capabilities"),
        (api.Optimizer, "required_capabilities"),
    ):
        annotation = get_type_hints(protocol)[field]
        assert get_origin(annotation) is typing.ClassVar
        (capability_set,) = get_args(annotation)
        assert get_origin(capability_set) is frozenset
        assert get_args(capability_set) == (api.Capability,)


def test_optimizer_tell_has_generated_id_handoff_and_optional_directive() -> None:
    api = _interfaces()
    signature = inspect.signature(api.Optimizer.tell)
    assert tuple(signature.parameters) == ("self", "spec", "generated_ids", "signal")
    assert get_type_hints(api.Optimizer.tell) == {
        "spec": api.GenerationSpec,
        "generated_ids": tuple[str, ...],
        "signal": api.SignalResult,
        "return": api.UpdateDirective | None,
    }
    signature.bind(object(), object(), ("generated-2", "generated-1"), object())
    with pytest.raises(TypeError):
        signature.bind(object(), object(), object())


def test_trainer_accepts_dataset_or_environment_and_path_output() -> None:
    api = _interfaces()
    signature = inspect.signature(api.Trainer.train)
    assert tuple(signature.parameters) == ("self", "target", "output_dir")
    hints = get_type_hints(api.Trainer.train)
    assert hints["target"] == api.DatasetRef | api.RLEnvironment
    assert hints["output_dir"] is Path


def test_core_interfaces_import_without_loading_torch() -> None:
    # A fresh interpreter catches even attempted imports, including lazy ones
    # accidentally forced by annotation resolution. It does not need torch.
    script = """
import importlib.abc
import sys
import typing

class RejectTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise AssertionError("core interfaces attempted a torch import")
        return None

sys.meta_path.insert(0, RejectTorch())
from litl.core import errors, interfaces
for name in (
    "UpdateDirective", "WeightUpdate", "GenerationResult",
    "UpdateResult", "ProbeArtifacts",
):
    hints = typing.get_type_hints(getattr(interfaces, name))
    assert "torch" not in repr(hints), hints
assert not any(name == "torch" or name.startswith("torch.") for name in sys.modules)
"""
    completed = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.parametrize(
    ("name", "field"),
    (
        ("Learner", "config_schema"),
        ("Observer", "config_schema"),
        ("RLEnvironment", "config_schema"),
    ),
)
def test_plugin_metadata_is_available_on_classes_without_protocol_defaults(
    name: str, field: str
) -> None:
    api = _interfaces()
    protocol = getattr(api, name)
    annotation = get_type_hints(protocol)[field]
    assert get_origin(annotation) is typing.ClassVar
    expected = type[BaseModel]
    assert get_args(annotation) == (expected,)
    assert field not in vars(protocol)
    members = _duck_members(protocol)
    value = BaseModel
    members[field] = value
    plugin_type = type("ExternalPlugin", (), members)
    plugin = plugin_type()
    assert getattr(plugin_type, field) is value
    assert getattr(plugin, field) is value
    assert field not in vars(plugin)
    assert isinstance(plugin, protocol)
    del members[field]
    assert not isinstance(type("MissingMetadata", (), members)(), protocol)


@pytest.mark.parametrize("name", ("GenerationResult", "UpdateResult", "ProbeArtifacts"))
@pytest.mark.parametrize("flops", (None, 0.0, 12.5))
def test_result_accounting_preserves_nullable_flops(
    name: str, flops: float | None
) -> None:
    record_type = getattr(_interfaces(), name)
    assert get_type_hints(record_type)["flops"] == float | None
    assert _record(record_type).flops is None
    assert _record(record_type, flops=flops).flops == flops


@pytest.mark.parametrize("name", ("GenerationResult", "UpdateResult"))
def test_source_result_metrics_defaults_are_independent(name: str) -> None:
    record_type = getattr(_interfaces(), name)
    assert get_type_hints(record_type)["metrics"] == dict[str, float]
    first, second = _record(record_type), _record(record_type)
    assert first.metrics == second.metrics == {}
    first.metrics["loss"] = 2.5
    assert second.metrics == {}
    assert _record(record_type, metrics={"loss": 0.5}).metrics == {"loss": 0.5}


def test_generation_result_preserves_examples_and_token_accounting() -> None:
    api = _interfaces()
    hints = get_type_hints(api.GenerationResult)
    assert get_origin(hints["examples"]) is tuple
    assert get_args(hints["examples"]) == (api.Example, Ellipsis)
    assert hints["generated_tokens"] is int
    assert api.GenerationResult(examples=()).generated_tokens == 0
    examples = (_record(api.Example, id="second"), _record(api.Example, id="first"))
    result = api.GenerationResult(examples=examples, generated_tokens=23)
    assert result.examples == examples
    assert result.generated_tokens == 23
    with pytest.raises(TypeError):
        api.GenerationResult()


def test_probe_artifacts_preserve_learner_step_accounting() -> None:
    api = _interfaces()
    assert api.ProbeArtifacts().learner_steps == 0
    assert api.ProbeArtifacts(learner_steps=7).learner_steps == 7


def test_source_methods_return_accounting_records() -> None:
    api = _interfaces()
    assert get_type_hints(api.Source.generate)["return"] is api.GenerationResult
    assert (
        get_type_hints(api.TrainableSource.generate)["return"] is api.GenerationResult
    )
    assert get_type_hints(api.TrainableSource.update_weights) == {
        "update": api.WeightUpdate,
        "return": api.UpdateResult,
    }


def test_probe_requires_keyword_only_steps_and_seed() -> None:
    api = _interfaces()
    signature = inspect.signature(api.Learner.probe)
    hints = get_type_hints(api.Learner.probe)
    assert hints["return"] is api.ProbeArtifacts
    for name in ("steps", "seed"):
        parameter = signature.parameters[name]
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is inspect.Parameter.empty
        assert hints[name] is int
    kwargs = {
        "eval_batches": {},
        "request": api.ArtifactRequest(),
        "steps": 3,
        "seed": 7,
    }
    bound = signature.bind(object(), (), **kwargs)
    assert bound.arguments["steps"] == 3
    assert bound.arguments["seed"] == 7
    for missing in ("steps", "seed"):
        with pytest.raises(TypeError, match=missing):
            signature.bind(
                object(), (), **{k: v for k, v in kwargs.items() if k != missing}
            )
    with pytest.raises(TypeError):
        signature.bind(
            object(), (), 3, 7, eval_batches={}, request=api.ArtifactRequest()
        )


def test_trainable_source_checkpoint_signatures() -> None:
    api = _interfaces()
    assert tuple(inspect.signature(api.TrainableSource.snapshot).parameters) == (
        "self",
        "output_dir",
    )
    assert get_type_hints(api.TrainableSource.snapshot) == {
        "output_dir": Path,
        "return": api.CheckpointRef,
    }
    assert tuple(inspect.signature(api.TrainableSource.restore).parameters) == (
        "self",
        "checkpoint",
    )
    assert get_type_hints(api.TrainableSource.restore) == {
        "checkpoint": api.CheckpointRef,
        "return": type(None),
    }


@pytest.mark.parametrize(
    ("name", "items_field", "values_field"),
    (
        ("Trajectory", "examples", "rewards"),
        ("UpdateDirective", "example_ids", "advantages"),
        ("WeightUpdate", "examples", "advantages"),
    ),
)
@pytest.mark.parametrize(
    ("item_count", "value_count"),
    ((0, 0), (1, 1), (2, 2), (0, 1), (1, 0), (1, 2), (2, 1)),
)
def test_paired_sequences_require_equal_lengths(
    name: str, items_field: str, values_field: str, item_count: int, value_count: int
) -> None:
    api = _interfaces()
    record_type = getattr(api, name)
    items = tuple(
        f"example-{index}"
        if items_field == "example_ids"
        else _record(api.Example, id=f"example-{index}")
        for index in range(item_count)
    )
    values = tuple(index - 0.5 for index in range(value_count))
    kwargs = {items_field: items, values_field: values}
    if item_count != value_count:
        with pytest.raises(ValueError, match=f"{items_field}.*{values_field}"):
            record_type(**kwargs)
    else:
        record = record_type(**kwargs)
        assert getattr(record, items_field) == items
        assert getattr(record, values_field) == values


def test_step_telemetry_defaults_are_empty_and_independent() -> None:
    api = _interfaces()
    first, second = _record(api.StepEvent), _record(api.StepEvent)
    assert first.conditioning is None
    assert second.conditioning is None
    fields = (
        "pre_eval_losses",
        "post_eval_losses",
        "source_metrics",
        "optimizer_metrics",
    )
    assert len({id(getattr(first, name)) for name in fields}) == len(fields)
    for name in fields:
        assert getattr(first, name) == getattr(second, name) == {}
        getattr(first, name)["metric"] = 1.0
        assert getattr(second, name) == {}


def test_step_telemetry_preserves_conditioning_losses_and_metrics() -> None:
    api = _interfaces()
    event = _record(
        _interfaces().StepEvent,
        conditioning={"domain": "science"},
        pre_eval_losses={"eval": (api.BatchLoss(6.0, 2),)},
        post_eval_losses={"eval": (api.BatchLoss(4.0, 2),)},
        source_metrics={"loss": 0.5},
        optimizer_metrics={"baseline": -0.25},
    )
    assert event.conditioning == {"domain": "science"}
    assert event.pre_eval_losses == {"eval": (api.BatchLoss(6.0, 2),)}
    assert event.post_eval_losses == {"eval": (api.BatchLoss(4.0, 2),)}
    assert event.source_metrics == {"loss": 0.5}
    assert event.optimizer_metrics == {"baseline": -0.25}


def test_capability_mismatch_is_a_recipe_validation_error() -> None:
    errors = importlib.import_module("litl.core.errors")
    assert issubclass(errors.CapabilityMismatchError, errors.RecipeValidationError)
    assert issubclass(errors.RecipeValidationError, errors.LitlError)
    with pytest.raises(errors.RecipeValidationError, match="missing CONDITIONABLE"):
        raise errors.CapabilityMismatchError("missing CONDITIONABLE")


@pytest.mark.parametrize(
    "payload",
    (
        {"text": "A plain text example."},
        {
            "messages": [
                {"role": "user", "content": "What is 2 + 2?"},
                {"role": "assistant", "content": "4"},
            ]
        },
        {"timestamps": [0.0, 0.1, 0.2], "values": [[1.0, 2.0], [1.5, 2.5], [2.0, 3.0]]},
    ),
    ids=("text", "chat", "time-series"),
)
def test_examples_preserve_modality_payloads_outside_metadata(
    payload: dict[str, Any],
) -> None:
    api = _interfaces()
    provenance = _record(api.Provenance)
    example = api.Example(id="example-1", payload=payload, provenance=provenance)
    assert example.id == "example-1"
    assert example.payload == payload
    assert example.provenance is provenance
    assert example.metadata == {}


def test_example_schema_requires_payload_without_text_or_token_count() -> None:
    api = _interfaces()
    assert get_type_hints(api.Example) == {
        "id": str,
        "payload": dict[str, Any],
        "provenance": api.Provenance,
        "metadata": dict[str, Any],
    }
    assert {field.name for field in dataclasses.fields(api.Example)} == {
        "id",
        "payload",
        "provenance",
        "metadata",
    }
    with pytest.raises(TypeError, match="payload"):
        api.Example(id="missing-payload", provenance=_record(api.Provenance))


def test_example_metadata_defaults_are_independent() -> None:
    api = _interfaces()
    first, second = _record(api.Example), _record(api.Example)
    assert first.metadata == second.metadata == {}
    first.metadata["tag"] = "first-only"
    assert second.metadata == {}
    assert _record(api.Example, metadata={"tag": "explicit"}).metadata == {
        "tag": "explicit"
    }


def test_step_event_preserves_generated_token_accounting() -> None:
    api = _interfaces()
    assert _record(api.StepEvent).generated_tokens == 0
    assert _record(api.StepEvent, generated_tokens=23).generated_tokens == 23


@pytest.mark.parametrize("loss_sum,n_tokens", [(9.0, 3), (0.0, 1), (-2.0, 4)])
def test_batch_loss_mean(loss_sum: float, n_tokens: int) -> None:
    record = _interfaces().BatchLoss(loss_sum, n_tokens)
    assert record.loss_sum == loss_sum
    assert record.n_tokens == n_tokens
    assert record.mean == loss_sum / n_tokens


def test_token_weighted_mean_is_public_and_reduces_group_token_counts() -> None:
    api = _interfaces()
    core = importlib.import_module("litl.core")
    helper = getattr(api, "token_weighted_mean", None)
    assert callable(helper), "interfaces must expose token_weighted_mean"
    assert "token_weighted_mean" in api.__all__
    assert "token_weighted_mean" in core.__all__
    exported = getattr(core, "token_weighted_mean", None)
    assert callable(exported)
    assert exported is helper
    hints = get_type_hints(helper)
    assert set(hints) == {"batches", "return"}
    assert get_origin(hints["batches"]) is collections.abc.Sequence
    assert get_args(hints["batches"]) == (api.BatchLoss,)
    assert hints["return"] is float
    batches = (api.BatchLoss(18.0, 2), api.BatchLoss(6.0, 6))
    for group in (batches, list(batches)):
        result = helper(group)
        assert isinstance(result, float)
        assert result == pytest.approx(24.0 / 8.0)
        assert result != sum(batch.mean for batch in batches) / len(batches)
    assert helper((api.BatchLoss(-2.0, 4),)) == -0.5


@pytest.mark.parametrize("batches", [(), []])
def test_token_weighted_mean_rejects_empty_groups(batches: Any) -> None:
    helper = getattr(_interfaces(), "token_weighted_mean", None)
    assert callable(helper), "interfaces must expose token_weighted_mean"
    with pytest.raises(ValueError):
        helper(batches)


@pytest.mark.parametrize(
    "contract",
    ["factory()", "ProbeHookContext", "TorchProbeHook", "hook_results[name]"],
)
def test_hook_spec_docs_describe_factory_context_and_result_lookup(
    contract: str,
) -> None:
    doc = _interfaces().HookSpec.__doc__
    assert doc is not None
    assert contract in doc


def test_eval_event_docs_state_completed_step_indexing() -> None:
    doc = _interfaces().EvalEvent.__doc__
    assert doc is not None
    normalized = " ".join(doc.lower().split())
    assert re.search(r"\bcompleted[- ]steps?\b", normalized), (
        "EvalEvent.step counts completed steps, matching checkpoint names"
    )
    assert "at a zero-based loop step" not in normalized, (
        "Remove the contradictory zero-based claim about EvalEvent.step"
    )


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), -float("inf"), True, False]
)
def test_batch_loss_rejects_nonfinite_or_boolean_loss(value: object) -> None:
    batch_loss = _interfaces().BatchLoss
    with pytest.raises(ValueError, match="loss_sum|finite|bool"):
        batch_loss(value, 1)


@pytest.mark.parametrize("value", [True, False, 1.0, "1", None, 0, -1])
def test_batch_loss_requires_positive_integer_tokens(value: object) -> None:
    batch_loss = _interfaces().BatchLoss
    with pytest.raises(ValueError, match="n_tokens|positive|int"):
        batch_loss(1.0, value)


def test_eval_request_defaults_and_group_order() -> None:
    api = _interfaces()
    assert api.EvalRequest().batches == ()
    assert api.EvalRequest().include_generated is False
    batches = (("b", "a"), ("c",))
    request = api.EvalRequest(batches=batches, include_generated=True)
    assert request.batches == batches and request.include_generated is True
    assert get_type_hints(api.EvalRequest) == {
        "batches": tuple[tuple[str, ...], ...],
        "include_generated": bool,
    }


@pytest.mark.parametrize(
    "batches", [[], [("a",)], ("a",), (["a"],), ((1,),), ((True,),)]
)
def test_eval_request_rejects_malformed_nested_tuples(batches: object) -> None:
    request_type = _interfaces().EvalRequest
    with pytest.raises(ValueError, match="batch|tuple|str|ID"):
        request_type(batches=batches)


def test_new_public_types_and_removed_probe_mode() -> None:
    api = _interfaces()
    assert "ProbeMode" not in api.__all__
    for name in ("BatchLoss", "EvalRequest", "LearnerPlan", "RollbackOptimizerInit"):
        assert name in api.__all__
    assert {item.value for item in api.LearnerPlan} == {
        "rollback",
        "persistent",
        "measure_then_persist",
    }
    assert {item.value for item in api.RollbackOptimizerInit} == {"carry", "fresh"}


def test_grouped_loss_annotations_and_flat_step_v2_accounting() -> None:
    api = _interfaces()
    for record in (api.ProbeArtifacts, api.StepEvent):
        hints = get_type_hints(record)
        assert hints["pre_eval_losses"] == hints["post_eval_losses"]
        annotation = hints["pre_eval_losses"]
        assert get_origin(annotation) is dict
        key, group = get_args(annotation)
        assert key is str and get_origin(group) is tuple
        assert get_args(group) == (api.BatchLoss, Ellipsis)
    annotation = get_type_hints(api.GenerationSpec)["evals"]
    assert get_origin(annotation) is dict
    assert get_args(annotation) == (str, api.EvalRequest)
    assert "eval_example_ids" not in get_type_hints(api.GenerationSpec)
    with pytest.raises(TypeError, match="eval_example_ids"):
        api.GenerationSpec("removed", 1, eval_example_ids=())
    event = api.StepEvent(
        0,
        "spec",
        api.SignalResult(1.0),
        measure_learner_flops=12.0,
        update_learner_flops=None,
        persistent_learner_steps=2,
        pre_eval_losses={"buffer": (api.BatchLoss(6.0, 2),)},
        post_eval_losses={"buffer": ()},
    )
    assert event.schema_version == 2
    assert event.measure_learner_flops == 12.0
    assert event.update_learner_flops is None
    assert event.persistent_learner_steps == 2
    assert event.pre_eval_losses["buffer"][0].mean == 3.0
    assert event.post_eval_losses == {"buffer": ()}
    hints = get_type_hints(api.StepEvent)
    assert (
        hints["measure_learner_flops"] == hints["update_learner_flops"] == float | None
    )
    assert hints["persistent_learner_steps"] is int


@pytest.mark.parametrize("seed", [None, 0, 17, 2**64 - 1])
def test_weight_update_optional_plain_integer_seed(seed: int | None) -> None:
    record = _interfaces().WeightUpdate
    assert get_type_hints(record).get("seed") == int | None
    assert record(examples=(), advantages=()).seed is None
    update = record(examples=(), advantages=(), seed=seed)
    assert update.seed == seed
    assert update.seed is None or type(update.seed) is int
    with pytest.raises(dataclasses.FrozenInstanceError):
        update.seed = 9


@pytest.mark.parametrize(
    "seed", [True, False, 1.5, "17", type("SeedInt", (int,), {})(17)]
)
def test_weight_update_rejects_non_plain_integer_seed(seed: Any) -> None:
    record = _interfaces().WeightUpdate
    assert "seed" in get_type_hints(record), "WeightUpdate must declare seed"
    with pytest.raises(ValueError, match="seed"):
        record(examples=(), advantages=(), seed=seed)
