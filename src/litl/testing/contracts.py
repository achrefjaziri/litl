"""Reusable, framework-independent pytest contracts for external plugins.

Subclass a mixin in a pytest ``Test...`` class and supply its factory methods.
Factories must provide fresh plugins and valid, nonempty inputs; capture helpers
must return detached Python/NumPy/Pydantic values. Learner tests use the caller's
``deterministic_cpu`` fixture (see the repository's tests/conftest.py).
"""

import math
import random
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import FrozenInstanceError, fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import BaseModel

from litl.core.interfaces import (
    ArtifactRequest,
    Capability,
    CheckpointRef,
    EvalEvent,
    Example,
    GenerationResult,
    GenerationSpec,
    HookSpec,
    Learner,
    LoopContext,
    Observer,
    Optimizer,
    ProbeArtifacts,
    ProbeMode,
    Provenance,
    SamplingParams,
    Signal,
    SignalResult,
    Source,
    StepEvent,
    TrainableSource,
    UpdateDirective,
    UpdateResult,
    WeightUpdate,
)


def _assert_plain(value: Any) -> None:
    """Reject framework objects without importing or probing their frameworks."""
    if value is None or type(value) in (str, bytes, bool, int, float, complex):
        return
    if isinstance(value, Path):
        return
    if isinstance(value, Enum):
        _assert_plain(value.value)
        return
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            for item in value.flat:
                _assert_plain(item)
        return
    if isinstance(value, np.generic):
        _assert_plain(value.item())
        return
    if isinstance(value, BaseModel):
        for item in value.__dict__.values():
            _assert_plain(item)
        _assert_plain(value.__pydantic_extra__)
        return
    if is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            _assert_plain(getattr(value, field.name))
        return
    if type(value) is dict:
        for key, item in value.items():
            _assert_plain(key)
            _assert_plain(item)
        return
    if type(value) in (tuple, list, set, frozenset):
        for item in value:
            _assert_plain(item)
        return
    raise AssertionError(
        f"Expected plain Python/NumPy/Pydantic value, got {type(value)}"
    )


def _assert_equal(actual: Any, expected: Any) -> None:
    """Compare nested records and arrays exactly, including floating-point bits."""
    assert type(actual) is type(expected), "Value types changed"
    if isinstance(actual, np.ndarray):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        if actual.dtype.hasobject:
            for a, b in zip(actual.flat, expected.flat, strict=True):
                _assert_equal(a, b)
        else:
            assert actual.tobytes() == expected.tobytes(), "Array bits changed"
    elif isinstance(actual, np.generic):
        assert actual.tobytes() == expected.tobytes(), "NumPy scalar bits changed"
    elif isinstance(actual, BaseModel):
        _assert_equal(actual.__dict__, expected.__dict__)
        _assert_equal(actual.__pydantic_extra__, expected.__pydantic_extra__)
    elif is_dataclass(actual) and not isinstance(actual, type):
        for field in fields(actual):
            _assert_equal(getattr(actual, field.name), getattr(expected, field.name))
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys(), "Dictionary keys changed"
        for key in actual:
            _assert_equal(actual[key], expected[key])
    elif isinstance(actual, (tuple, list)):
        assert len(actual) == len(expected), "Sequence length changed"
        for a, b in zip(actual, expected, strict=True):
            _assert_equal(a, b)
    elif isinstance(actual, float):
        assert actual.hex() == expected.hex(), "Float bits changed"
    else:
        assert actual == expected, "Values changed"


def _assert_schema(plugin: object) -> None:
    schema = getattr(type(plugin), "config_schema", None)
    assert isinstance(schema, type) and issubclass(schema, BaseModel), (
        "config_schema must be a BaseModel subclass on the plugin class"
    )


def _assert_flops(value: float | None) -> None:
    assert value is None or (
        type(value) is float and math.isfinite(value) and value >= 0
    ), "FLOPs must be None or a finite nonnegative float"


def _assert_metrics(metrics: dict[str, float]) -> None:
    assert isinstance(metrics, dict)
    assert all(
        isinstance(key, str) and type(value) is float and math.isfinite(value)
        for key, value in metrics.items()
    ), "Metrics must map strings to finite floats"


@contextmanager
def _unchanged_rng() -> Iterator[None]:
    python_state = random.getstate()
    numpy_state = deepcopy(np.random.get_state())
    try:
        yield
        _assert_equal(random.getstate(), python_state)
        _assert_equal(np.random.get_state(), numpy_state)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


class SourceContractTests:
    """Override the two factories with a fresh source and a nonempty spec."""

    def make_source(self) -> Source:
        raise NotImplementedError

    def make_generation_spec(self) -> GenerationSpec:
        raise NotImplementedError

    def test_source_structure(self) -> None:
        src = self.make_source()
        assert isinstance(src, Source)
        assert isinstance(src.capabilities, frozenset)
        assert all(isinstance(cap, Capability) for cap in src.capabilities)
        _assert_schema(src)

    def test_source_generation(self) -> None:
        result = self.make_source().generate(self.make_generation_spec(), seed=17)
        assert isinstance(result, GenerationResult)
        assert isinstance(result.examples, tuple) and result.examples
        assert type(result.generated_tokens) is int and result.generated_tokens >= 0
        _assert_flops(result.flops)
        _assert_metrics(result.metrics)
        for example in result.examples:
            assert isinstance(example, Example)
            assert isinstance(example.id, str) and example.id
            assert isinstance(example.payload, dict)
            assert all(isinstance(key, str) for key in example.payload)
            provenance = example.provenance
            assert isinstance(provenance, Provenance)
            assert isinstance(provenance.source, str) and provenance.source
            assert type(provenance.seed) is int
            params = provenance.sampling_params
            assert params is None or isinstance(params, SamplingParams)
            if params is not None:
                assert math.isfinite(params.temperature) and params.temperature > 0
                assert math.isfinite(params.top_p) and 0 < params.top_p <= 1
                assert type(params.top_k) is int and params.top_k >= 0
            _assert_plain(example)
            for field in fields(example):
                with pytest.raises(FrozenInstanceError):
                    setattr(example, field.name, getattr(example, field.name))

    def test_source_determinism(self) -> None:
        src = self.make_source()
        if not getattr(src, "is_deterministic", True):
            return
        spec = self.make_generation_spec()
        state = deepcopy(src.state_dict())
        expected = deepcopy(src.generate(spec, seed=17).examples)
        src.load_state_dict(deepcopy(state))
        _assert_equal(src.generate(spec, seed=17).examples, expected)

    def test_source_state_round_trip(self) -> None:
        src = self.make_source()
        state = deepcopy(src.state_dict())
        spec = self.make_generation_spec()
        expected = deepcopy(src.generate(spec, seed=17).examples)
        src.generate(spec, seed=29)
        src.load_state_dict(deepcopy(state))
        _assert_equal(src.state_dict(), state)
        if getattr(src, "is_deterministic", True):
            _assert_equal(src.generate(spec, seed=17).examples, expected)

    def test_source_plain_state(self) -> None:
        src = self.make_source()
        assert isinstance(src.state_dict(), dict)
        _assert_plain(src.state_dict())
        src.generate(self.make_generation_spec(), seed=17)
        _assert_plain(src.state_dict())


class TrainableSourceContractTests(SourceContractTests):
    """Add a factory for a valid, effective update of the generated examples."""

    def make_source(self) -> TrainableSource:
        raise NotImplementedError

    def make_weight_update(self, examples: tuple[Example, ...]) -> WeightUpdate:
        raise NotImplementedError

    def test_trainable_source_update(self) -> None:
        src = self.make_source()
        assert isinstance(src, TrainableSource)
        assert Capability.TRAINABLE in src.capabilities
        examples = src.generate(self.make_generation_spec(), seed=17).examples
        result = src.update_weights(self.make_weight_update(examples))
        assert isinstance(result, UpdateResult)
        _assert_flops(result.flops)
        _assert_metrics(result.metrics)
        _assert_plain(src.state_dict())

    def test_trainable_source_checkpoint(self, tmp_path: Path) -> None:
        src = self.make_source()
        spec = self.make_generation_spec()
        state = deepcopy(src.state_dict())
        checkpoint = src.snapshot(tmp_path)
        assert isinstance(checkpoint, CheckpointRef)
        expected = deepcopy(src.generate(spec, seed=17).examples)
        src.update_weights(self.make_weight_update(expected))
        src.restore(checkpoint)
        _assert_equal(src.state_dict(), state)
        if getattr(src, "is_deterministic", True):
            _assert_equal(src.generate(spec, seed=17).examples, expected)


@pytest.mark.usefixtures("deterministic_cpu")
class LearnerContractTests:
    """Supply fresh learners, nonempty inputs, hooks, and detached capture helpers.

    The isolation hook must actually run and return detached diagnostics; the
    failing hook must raise an Exception during execution. Capture helpers expose
    weights and the last parameter gradients as copied Python/NumPy values.
    Tests restore the same checkpoint before comparing hooked/unhooked probes.

    PyTorch derivative hooks must use torch.autograd.grad(..., create_graph=True),
    never .backward(). Use retain_graph=True only for further derivatives, detach
    results, and free all hook graphs/probe tensors before probe() exits, including
    exceptional exits. Remove handles in finally. These framework-independent
    checks verify observable isolation; backend tests must verify graph release.
    """

    def make_learner(self) -> Learner:
        raise NotImplementedError

    def make_probe_examples(self) -> tuple[Example, ...]:
        raise NotImplementedError

    def make_eval_batches(self) -> dict[str, tuple[Example, ...]]:
        raise NotImplementedError

    def make_isolation_hook(self) -> HookSpec:
        raise NotImplementedError

    def make_failing_hook(self) -> HookSpec:
        raise NotImplementedError

    def capture_learner_weights(self, learner: Learner) -> Any:
        raise NotImplementedError

    def capture_last_gradients(self, learner: Learner) -> Any:
        raise NotImplementedError

    def active_hook_count(self, learner: Learner) -> int:
        raise NotImplementedError

    def _probe(
        self, learner: Learner, hooks: tuple[HookSpec, ...] = ()
    ) -> ProbeArtifacts:
        return learner.probe(
            self.make_probe_examples(),
            eval_batches=self.make_eval_batches(),
            steps=2,
            seed=17,
            request=ArtifactRequest(
                pre_eval_losses=True,
                post_eval_losses=True,
                train_loss_curve=True,
                hooks=hooks,
            ),
        )

    def test_learner_structure(self) -> None:
        learner = self.make_learner()
        assert isinstance(learner, Learner)
        assert isinstance(getattr(type(learner), "mode", None), ProbeMode)
        _assert_schema(learner)

    def test_learner_probe(self) -> None:
        result = self._probe(self.make_learner())
        assert isinstance(result, ProbeArtifacts)
        names = self.make_eval_batches().keys()
        assert result.pre_eval_losses.keys() == names
        assert result.post_eval_losses.keys() == names
        _assert_metrics(result.pre_eval_losses)
        _assert_metrics(result.post_eval_losses)
        assert isinstance(result.train_loss_curve, tuple)
        assert len(result.train_loss_curve) == 2
        assert all(
            type(v) is float and math.isfinite(v) for v in result.train_loss_curve
        )
        assert type(result.learner_steps) is int and result.learner_steps == 2
        _assert_flops(result.flops)
        _assert_plain(result)

    def test_learner_stateless_reset(self) -> None:
        learner = self.make_learner()
        if learner.mode != ProbeMode.STATELESS:
            return
        weights = deepcopy(self.capture_learner_weights(learner))
        expected = deepcopy(self._probe(learner))
        _assert_equal(self.capture_learner_weights(learner), weights)
        _assert_equal(self._probe(learner), expected)
        _assert_equal(self.capture_learner_weights(learner), weights)

    def test_learner_checkpoint(self, tmp_path: Path) -> None:
        learner = self.make_learner()
        self._probe(learner)
        weights = deepcopy(self.capture_learner_weights(learner))
        checkpoint = learner.snapshot(tmp_path)
        assert isinstance(checkpoint, CheckpointRef)
        expected = deepcopy(self._probe(learner))
        post_weights = deepcopy(self.capture_learner_weights(learner))
        self._probe(learner)
        learner.restore(checkpoint)
        _assert_equal(self.capture_learner_weights(learner), weights)
        _assert_equal(self._probe(learner), expected)
        _assert_equal(self.capture_learner_weights(learner), post_weights)

    def test_learner_hook_isolation(self, tmp_path: Path) -> None:
        learner = self.make_learner()
        checkpoint = learner.snapshot(tmp_path)
        with _unchanged_rng():
            baseline = deepcopy(self._probe(learner))
        gradients = deepcopy(self.capture_last_gradients(learner))
        weights = deepcopy(self.capture_learner_weights(learner))
        assert self.active_hook_count(learner) == 0, "Probe leaked hook handles"
        learner.restore(checkpoint)
        hook = self.make_isolation_hook()
        with _unchanged_rng():
            hooked = self._probe(learner, (hook,))
        assert self.active_hook_count(learner) == 0, "Probe leaked hook handles"
        assert hook.name in hooked.hook_results, "Requested hook result is missing"
        _assert_equal(self.capture_last_gradients(learner), gradients)
        _assert_equal(self.capture_learner_weights(learner), weights)
        _assert_equal(hooked.pre_eval_losses, baseline.pre_eval_losses)
        _assert_equal(hooked.post_eval_losses, baseline.post_eval_losses)
        _assert_equal(hooked.train_loss_curve, baseline.train_loss_curve)
        _assert_plain(hooked)

    def test_learner_exceptional_cleanup(self) -> None:
        learner = self.make_learner()
        hook = self.make_failing_hook()
        caught: Exception | None = None
        try:
            self._probe(learner, (hook,))
        except Exception as error:
            # The plugin author chooses the hook's exception type. Record it to
            # verify propagation, while checking cleanup even on other failures.
            caught = error
        finally:
            assert self.active_hook_count(learner) == 0, "Failing hook leaked handles"
        assert caught is not None, (
            "The failing hook exception was swallowed or never ran"
        )


class SignalContractTests:
    """Supply a fresh signal, requested artifacts, and loop context."""

    def make_signal(self) -> Signal:
        raise NotImplementedError

    def make_probe_artifacts(self) -> ProbeArtifacts:
        raise NotImplementedError

    def make_loop_context(self) -> LoopContext:
        raise NotImplementedError

    def test_signal_structure(self) -> None:
        signal = self.make_signal()
        assert isinstance(signal, Signal)
        _assert_schema(signal)
        assert isinstance(signal.artifact_request(), ArtifactRequest)
        assert type(getattr(type(signal), "requires_stateful_probe", False)) is bool

    def test_signal_purity(self) -> None:
        signal = self.make_signal()
        artifacts, ctx = self.make_probe_artifacts(), self.make_loop_context()
        original_artifacts, original_ctx = deepcopy(artifacts), deepcopy(ctx)
        first = deepcopy(signal.compute(artifacts, ctx))
        _assert_equal(artifacts, original_artifacts)
        _assert_equal(ctx, original_ctx)
        second = signal.compute(artifacts, ctx)
        _assert_equal(artifacts, original_artifacts)
        _assert_equal(ctx, original_ctx)
        _assert_equal(second, first)
        assert isinstance(first, SignalResult)
        assert type(first.value) is float and math.isfinite(first.value)
        _assert_metrics(first.components)
        assert isinstance(first.diagnostics, dict)
        for key, value in first.diagnostics.items():
            assert isinstance(key, str)
            assert (type(value) is float and math.isfinite(value)) or (
                type(value) is list
                and all(type(item) is float and math.isfinite(item) for item in value)
            ), "Diagnostics must be finite float or list[float]"
        _assert_plain(first)


class OptimizerContractTests:
    """Supply a fresh optimizer, loop context, and a valid signal result."""

    def make_optimizer(self) -> Optimizer:
        raise NotImplementedError

    def make_loop_context(self) -> LoopContext:
        raise NotImplementedError

    def make_signal_result(self) -> SignalResult:
        raise NotImplementedError

    def test_optimizer_structure(self) -> None:
        optimizer = self.make_optimizer()
        assert isinstance(optimizer, Optimizer)
        assert isinstance(optimizer.required_capabilities, frozenset)
        assert all(
            isinstance(cap, Capability) for cap in optimizer.required_capabilities
        )
        _assert_schema(optimizer)

    def _ask_tell(
        self, optimizer: Optimizer
    ) -> tuple[GenerationSpec, UpdateDirective | None]:
        spec = optimizer.ask(self.make_loop_context())
        assert isinstance(spec, GenerationSpec)
        assert isinstance(spec.id, str) and spec.id
        assert type(spec.n) is int and spec.n > 0
        _assert_plain(spec)
        ids = tuple(f"contract-example-{i}" for i in range(spec.n))
        directive = optimizer.tell(spec, ids, self.make_signal_result())
        assert directive is None or isinstance(directive, UpdateDirective)
        if directive is not None:
            assert isinstance(directive.example_ids, tuple)
            assert all(isinstance(id_, str) for id_ in directive.example_ids)
            assert isinstance(directive.advantages, tuple)
            assert len(directive.example_ids) == len(directive.advantages)
            assert all(
                type(v) is float and math.isfinite(v) for v in directive.advantages
            )
            _assert_plain(directive)
        return spec, directive

    def test_optimizer_ask_tell(self) -> None:
        self._ask_tell(self.make_optimizer())

    def test_optimizer_state_round_trip(self) -> None:
        optimizer = self.make_optimizer()
        self._ask_tell(optimizer)
        state = deepcopy(optimizer.state_dict())
        _assert_plain(state)
        expected = deepcopy(self._ask_tell(optimizer))
        self._ask_tell(optimizer)
        optimizer.load_state_dict(deepcopy(state))
        _assert_equal(optimizer.state_dict(), state)
        _assert_equal(self._ask_tell(optimizer), expected)


class ObserverContractTests:
    """Supply a fresh observer; the suite supplies the complete event lifecycle."""

    def make_observer(self) -> Observer:
        raise NotImplementedError

    def test_observer_structure(self) -> None:
        observer = self.make_observer()
        assert isinstance(observer, Observer)
        _assert_schema(observer)

    def test_observer_non_interference(self) -> None:
        observer = self.make_observer()
        manifest = {"run_id": "contract", "seed": 17, "config": {"layers": [2, 3]}}
        summary = {"steps": 2, "metrics": {"loss": 0.5}}
        steps = tuple(
            StepEvent(
                step=i,
                spec_id=f"spec-{i}",
                signal=SignalResult(1.0, {"gain": 1.0}, {"spectrum": [1.0, 2.0]}),
                generated_ids=("example",),
                source_gen_flops=flops,
                source_train_flops=flops,
                learner_flops=flops,
                conditioning={"weights": [0.25, 0.75]},
                pre_eval_losses={"eval": 1.0},
                post_eval_losses={"eval": 0.5},
                source_metrics={"tokens": 2.0},
                optimizer_metrics={"reward": 1.0},
            )
            for i, flops in enumerate((12.0, None))
        )
        evals = tuple(
            EvalEvent(step=i, metrics={"loss": 0.5}, cumulative_flops=flops)
            for i, flops in enumerate((36.0, None))
        )
        inputs = (manifest, steps, evals, summary)
        original = deepcopy(inputs)
        try:
            with _unchanged_rng():
                observer.on_run_start(manifest)
            _assert_equal(inputs, original)
            for step, evaluation in zip(steps, evals, strict=True):
                with _unchanged_rng():
                    observer.on_step(step)
                _assert_equal(inputs, original)
                with _unchanged_rng():
                    observer.on_eval(evaluation)
                _assert_equal(inputs, original)
        finally:
            with _unchanged_rng():
                observer.on_run_end(summary)
        _assert_equal(inputs, original)
