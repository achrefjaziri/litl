"""Reusable pytest mixins for external plugins, without framework imports.

Factories must return fresh plugins and valid nonempty inputs. Capture helpers
return detached Python/NumPy/Pydantic values. Override every factory required by
your chosen mixin; inherited test methods enforce contracts with assertions.
Learner tests require the caller's deterministic_cpu fixture (pin Python/NumPy
and any installed framework RNGs, CPU threads, and deterministic algorithms).

Persisted example fields, source/optimizer control state, and hook results must
round-trip through dumps_plain/loads_plain. Convert Pydantic models to plain
containers, reject object-containing NumPy dtypes (arrays and scalars), and define
persisted enums in importable modules, not __main__.

For mypy --strict, annotate plugin class metadata explicitly:
    capabilities: ClassVar[frozenset[Capability]]
    config_schema: ClassVar[type[BaseModel]]

Example:
    A ten-line source contract module, assuming your package supplies a source::

        from litl.core import GenerationSpec, Source
        from litl.testing.contracts import SourceContractTests
        from my_plugin import MySource

        class TestMySource(SourceContractTests):
            def make_source(self) -> Source:
                return MySource()

            def make_generation_spec(self) -> GenerationSpec:
                return GenerationSpec(id="contract", n=2)

Run pytest on that module. Add TrainableSourceContractTests for weight updates
and snapshots, or the corresponding mixin for each other implemented slot.
None FLOPs means unknown; 0.0 means known zero. Hook checks enforce observable
CPU isolation; backend-specific tests must additionally verify graph release.
"""

import math
import random
from collections.abc import Callable, Iterator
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
    BatchLoss,
    Capability,
    CheckpointRef,
    EvalEvent,
    EvalResult,
    Example,
    GenerationResult,
    GenerationSpec,
    HookSpec,
    Learner,
    LoopContext,
    Observer,
    Optimizer,
    ProbeArtifacts,
    Provenance,
    RollbackOptimizerInit,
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
from litl.core.store import dumps_plain, loads_plain

__all__ = [
    "LearnerContractTests",
    "ObserverContractTests",
    "OptimizerContractTests",
    "SignalContractTests",
    "SourceContractTests",
    "TrainableSourceContractTests",
]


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
        assert not value.dtype.hasobject, (
            "Expected plain NumPy array without object references"
        )
        return
    if isinstance(value, np.generic):
        assert not value.dtype.hasobject, (
            "Expected plain NumPy scalar without object references"
        )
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


def _assert_persistable(value: Any) -> None:
    """Assert a persisted boundary survives the store/checkpoint codec exactly."""
    _assert_plain(value)
    try:
        restored = loads_plain(dumps_plain(value))
    except (TypeError, ValueError) as error:
        raise AssertionError(
            f"Persisted values must round-trip through the plain-value codec: {error}"
        ) from error
    _assert_equal(restored, value)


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
    """Verify schema, provenance, detached values, determinism, and control state.

    Override make_source and make_generation_spec with fresh source/nonempty spec
    factories. Determinism checks honor getattr(source, "is_deterministic", True).
    Failures are assertions; missing factories raise NotImplementedError.
    """

    def make_source(self) -> Source:
        """Return a fresh source with valid config and isolated mutable control state.

        Raises:
            NotImplementedError: Override this factory/helper in the test subclass.
        """
        raise NotImplementedError

    def make_generation_spec(self) -> GenerationSpec:
        """Return a valid generation request for a nonempty example batch.

        Raises:
            NotImplementedError: Override this factory/helper in the test subclass.
        """
        raise NotImplementedError

    def test_source_structure(self) -> None:
        """Assert structural conformance, capability-set types, and config_schema."""
        src = self.make_source()
        assert isinstance(src, Source)
        assert isinstance(src.capabilities, frozenset)
        assert all(isinstance(cap, Capability) for cap in src.capabilities)
        _assert_schema(src)

    def test_source_generation(self) -> None:
        """Assert frozen examples, provenance, plain payloads, and accounting."""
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
            _assert_persistable(
                (example.payload, example.metadata, provenance.metadata)
            )
            for field in fields(example):
                with pytest.raises(FrozenInstanceError):
                    setattr(example, field.name, getattr(example, field.name))

    def test_source_determinism(self) -> None:
        """Assert equal examples for equal seed/state when determinism is declared."""
        src = self.make_source()
        if not getattr(src, "is_deterministic", True):
            return
        spec = self.make_generation_spec()
        state = deepcopy(src.state_dict())
        expected = deepcopy(src.generate(spec, seed=17).examples)
        src.load_state_dict(deepcopy(state))
        _assert_equal(src.generate(spec, seed=17).examples, expected)

    def test_source_state_round_trip(self) -> None:
        """Assert restored control state reproduces deterministic generation."""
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
        """Assert control state remains detached before and after generation."""
        src = self.make_source()
        assert isinstance(src.state_dict(), dict)
        _assert_persistable(src.state_dict())
        src.generate(self.make_generation_spec(), seed=17)
        _assert_persistable(src.state_dict())


class TrainableSourceContractTests(SourceContractTests):
    """Extend source contracts with effective updates and snapshot restoration.

    Return a fresh TrainableSource and override make_weight_update to provide a
    valid effective update for supplied examples. Inherited source tests still run;
    framework tensors must stay within the plugin. snapshot()/restore() own
    on-disk weights, while state_dict()/load_state_dict() own plain control state.
    Like LoopDriver, the checkpoint test loads control state before restoring
    weights, then checks state equality and deterministic generation.
    """

    def make_source(self) -> TrainableSource:
        """Return a fresh source with valid config and isolated mutable control state.

        Raises:
            NotImplementedError: Override this factory/helper in the test subclass.
        """
        raise NotImplementedError

    def make_weight_update(self, examples: tuple[Example, ...]) -> WeightUpdate:
        """Return an effective update aligned with the supplied examples.

        Raises:
            NotImplementedError: Override this factory/helper in the test subclass.
        """
        raise NotImplementedError

    def test_trainable_source_update(self) -> None:
        """Assert TRAINABLE capability, accounting, and detached state."""
        src = self.make_source()
        assert isinstance(src, TrainableSource)
        assert Capability.TRAINABLE in src.capabilities
        examples = src.generate(self.make_generation_spec(), seed=17).examples
        result = src.update_weights(self.make_weight_update(examples))
        assert isinstance(result, UpdateResult)
        _assert_flops(result.flops)
        _assert_metrics(result.metrics)
        _assert_persistable(src.state_dict())

    def test_trainable_source_checkpoint(self, tmp_path: Path) -> None:
        """Restore control state and weights, then verify state and generation."""
        src = self.make_source()
        spec = self.make_generation_spec()
        state = deepcopy(src.state_dict())
        checkpoint = src.snapshot(tmp_path)
        assert isinstance(checkpoint, CheckpointRef)
        expected = deepcopy(src.generate(spec, seed=17).examples)
        src.update_weights(self.make_weight_update(expected))
        src.load_state_dict(deepcopy(state))
        src.restore(checkpoint)
        _assert_equal(src.state_dict(), state)
        if getattr(src, "is_deterministic", True):
            _assert_equal(src.generate(spec, seed=17).examples, expected)


@pytest.mark.usefixtures("deterministic_cpu")
class LearnerContractTests:
    """Verify all three verbs, snapshots, and observable hook isolation on one fixture.

    Override required factories/capture helpers below; provide deterministic_cpu
    in the calling test suite. Isolation hooks must execute and return detached
    results; failing hooks must raise Exception. Captures copy weights/gradients to
    plain values. Comparisons restore the same checkpoint and require exact CPU bits.

    Derivative hooks use torch.autograd.grad(..., create_graph=True), never
    backward(). Use retain_graph=True only for further derivatives, detach results,
    free graph references/probe tensors before probe() exits, and remove handles in
    finally, even on failure. These framework-independent assertions observe
    isolation; backend tests must verify graph release and dedicated generator use.
    Optionally override capture_backend_rng_state() with detached plain/NumPy state
    to enforce backend RNG preservation without importing that backend here.
    Backend authors still own autograd graph-lifetime tests.
    """

    def make_learner(self) -> Learner:
        """Return a fresh learner with reproducible weights and no active hooks.

        Raises:
            NotImplementedError: Override this factory/helper in the test subclass.
        """
        raise NotImplementedError

    def make_probe_examples(self) -> tuple[Example, ...]:
        """Return a nonempty batch compatible with the learner payload convention.

        Raises:
            NotImplementedError: Override this factory/helper in the test subclass.
        """
        raise NotImplementedError

    def make_eval_batches(self) -> dict[str, tuple[tuple[Example, ...], ...]]:
        """Return named evaluation batches compatible with the learner.

        Raises:
            NotImplementedError: Override this factory/helper in the test subclass.
        """
        raise NotImplementedError

    def make_isolation_hook(self) -> HookSpec:
        """Return a read-only hook that executes and reports detached diagnostics.

        Raises:
            NotImplementedError: Override this factory/helper in the test subclass.
        """
        raise NotImplementedError

    def make_failing_hook(self) -> HookSpec:
        """Return a hook that raises Exception during execution to exercise cleanup.

        Raises:
            NotImplementedError: Override this factory/helper in the test subclass.
        """
        raise NotImplementedError

    def capture_learner_weights(self, learner: Learner) -> Any:
        """Copy learner weights to detached plain values for bit-exact CPU comparison.

        Raises:
            NotImplementedError: Override this factory/helper in the test subclass.
        """
        raise NotImplementedError

    def capture_last_gradients(self, learner: Learner) -> Any:
        """Copy last parameter gradients to detached values without modifying buffers.

        Raises:
            NotImplementedError: Override this factory/helper in the test subclass.
        """
        raise NotImplementedError

    def active_hook_count(self, learner: Learner) -> int:
        """Return the number of registered hook handles; it must be zero after probes.

        Raises:
            NotImplementedError: Override this factory/helper in the test subclass.
        """
        raise NotImplementedError

    def capture_backend_rng_state(self) -> Any:
        """Opt into backend RNG isolation with detached plain/NumPy state.

        The default None opts out. Overrides return copies (for example bytes or
        NumPy arrays), never raw framework tensors. The baseline and hooked probe
        must each preserve this state bit-identically. Backend authors must still
        test autograd graph lifetimes separately.
        """
        return None

    def _probe(
        self,
        learner: Learner,
        hooks: tuple[HookSpec, ...] = (),
        optimizer_init: RollbackOptimizerInit = RollbackOptimizerInit.CARRY,
    ) -> ProbeArtifacts:
        return learner.probe(
            self.make_probe_examples(),
            eval_batches=self.make_eval_batches(),
            steps=2,
            seed=17,
            optimizer_init=optimizer_init,
            request=ArtifactRequest(
                pre_eval_losses=True,
                post_eval_losses=True,
                train_loss_curve=True,
                hooks=hooks,
            ),
        )

    def _train_step(
        self, learner: Learner, hooks: tuple[HookSpec, ...] = ()
    ) -> ProbeArtifacts:
        return learner.train_step(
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
        """Assert structural learner conformance and config_schema."""
        learner = self.make_learner()
        assert isinstance(learner, Learner)
        _assert_schema(learner)

    def test_learner_evaluate(self) -> None:
        """Assert ordered finite losses, repeatability, and unchanged state/RNG."""
        learner = self.make_learner()
        examples = self.make_probe_examples()
        original_examples = deepcopy(examples)
        weights = deepcopy(self.capture_learner_weights(learner))
        control = deepcopy(learner.state_dict())
        _assert_persistable(control)
        backend_state = deepcopy(self.capture_backend_rng_state())
        _assert_plain(backend_state)
        with _unchanged_rng():
            result = learner.evaluate(examples)
            _assert_equal(learner.evaluate(examples), result)
        _assert_equal(self.capture_backend_rng_state(), backend_state)
        _assert_equal(self.capture_learner_weights(learner), weights)
        _assert_equal(learner.state_dict(), control)
        _assert_equal(examples, original_examples)
        assert isinstance(result, EvalResult)
        assert type(result.loss) is float and math.isfinite(result.loss)
        assert isinstance(result.per_example_losses, tuple)
        assert len(result.per_example_losses) == len(examples)
        assert all(
            type(value) is float and math.isfinite(value)
            for value in result.per_example_losses
        )
        _assert_flops(result.flops)
        _assert_plain(result)

    def test_learner_probe(self) -> None:
        """Assert requested measurements, exact step count, finite losses, and plain
        results.
        """
        self._assert_artifacts(self._probe(self.make_learner()))

    def _assert_artifacts(self, result: ProbeArtifacts) -> None:
        assert isinstance(result, ProbeArtifacts)
        names = self.make_eval_batches().keys()
        assert result.pre_eval_losses.keys() == names
        assert result.post_eval_losses.keys() == names
        for mapping in (result.pre_eval_losses, result.post_eval_losses):
            for name, losses in mapping.items():
                assert type(losses) is tuple
                assert len(losses) == len(self.make_eval_batches()[name])
                for loss in losses:
                    assert isinstance(loss, BatchLoss)
                    assert type(loss.loss_sum) in (float, int)
                    assert math.isfinite(loss.loss_sum)
                    assert type(loss.n_tokens) is int and loss.n_tokens > 0
                    assert loss.mean == loss.loss_sum / loss.n_tokens
                _assert_persistable(losses)
        assert isinstance(result.train_loss_curve, tuple)
        assert len(result.train_loss_curve) == 2
        assert all(
            type(v) is float and math.isfinite(v) for v in result.train_loss_curve
        )
        assert type(result.learner_steps) is int and result.learner_steps == 2
        _assert_flops(result.flops)
        _assert_flops(result.train_flops)
        _assert_flops(result.eval_flops)
        _assert_plain(result)
        _assert_persistable(result.hook_results)

    def test_learner_train_step(self) -> None:
        """Assert persistent weight/control updates and valid detached measurements."""
        learner = self.make_learner()
        weights = dumps_plain(self.capture_learner_weights(learner), canonical=True)
        control = dumps_plain(learner.state_dict(), canonical=True)
        backend_state = deepcopy(self.capture_backend_rng_state())
        _assert_plain(backend_state)
        with _unchanged_rng():
            self._assert_artifacts(self._train_step(learner))
        _assert_equal(self.capture_backend_rng_state(), backend_state)
        assert (
            dumps_plain(self.capture_learner_weights(learner), canonical=True)
            != weights
        ), "train_step must persist weight updates"
        assert dumps_plain(learner.state_dict(), canonical=True) != control, (
            "train_step must advance control state"
        )
        _assert_persistable(learner.state_dict())
        assert self.active_hook_count(learner) == 0, "train_step leaked hook handles"

    def test_learner_stateless_reset(self) -> None:
        """Assert probes always repeat outputs and preserve weights and control."""
        learner = self.make_learner()
        weights = deepcopy(self.capture_learner_weights(learner))
        control = deepcopy(learner.state_dict())
        _assert_persistable(control)
        expected = deepcopy(self._probe(learner))
        _assert_equal(self.capture_learner_weights(learner), weights)
        _assert_equal(learner.state_dict(), control)
        _assert_equal(self._probe(learner), expected)
        _assert_equal(self.capture_learner_weights(learner), weights)
        _assert_equal(learner.state_dict(), control)

    def test_learner_checkpoint(self, tmp_path: Path) -> None:
        """Assert snapshots reproduce subsequent artifacts and weight bits."""
        learner = self.make_learner()
        self._train_step(learner)
        weights = deepcopy(self.capture_learner_weights(learner))
        control = deepcopy(learner.state_dict())
        checkpoint = learner.snapshot(tmp_path)
        assert isinstance(checkpoint, CheckpointRef)
        expected = deepcopy(self._train_step(learner))
        post_weights = deepcopy(self.capture_learner_weights(learner))
        post_control = deepcopy(learner.state_dict())
        self._train_step(learner)
        learner.restore(checkpoint)
        _assert_equal(self.capture_learner_weights(learner), weights)
        _assert_equal(learner.state_dict(), control)
        _assert_equal(self._train_step(learner), expected)
        _assert_equal(self.capture_learner_weights(learner), post_weights)
        _assert_equal(learner.state_dict(), post_control)

    def test_learner_hook_isolation(self, tmp_path: Path) -> None:
        """Assert hooks preserve gradients, weights, losses, RNGs, and handles."""
        self._check_hook_isolation(tmp_path, self._probe)

    def test_learner_train_step_hook_isolation(self, tmp_path: Path) -> None:
        """Assert hook isolation also holds for persistent updates."""
        self._check_hook_isolation(tmp_path, self._train_step)

    def _check_hook_isolation(
        self,
        tmp_path: Path,
        run: Callable[[Learner, tuple[HookSpec, ...]], ProbeArtifacts],
    ) -> None:
        learner = self.make_learner()
        checkpoint = learner.snapshot(tmp_path)
        backend_state = deepcopy(self.capture_backend_rng_state())
        _assert_plain(backend_state)
        with _unchanged_rng():
            baseline = deepcopy(run(learner, ()))
        if backend_state is not None:
            _assert_equal(self.capture_backend_rng_state(), backend_state)
        gradients = deepcopy(self.capture_last_gradients(learner))
        weights = deepcopy(self.capture_learner_weights(learner))
        assert self.active_hook_count(learner) == 0, "Probe leaked hook handles"
        learner.restore(checkpoint)
        hook = self.make_isolation_hook()
        backend_state = deepcopy(self.capture_backend_rng_state())
        _assert_plain(backend_state)
        with _unchanged_rng():
            hooked = run(learner, (hook,))
        if backend_state is not None:
            _assert_equal(self.capture_backend_rng_state(), backend_state)
        assert self.active_hook_count(learner) == 0, "Probe leaked hook handles"
        assert hook.name in hooked.hook_results, "Requested hook result is missing"
        _assert_equal(self.capture_last_gradients(learner), gradients)
        _assert_equal(self.capture_learner_weights(learner), weights)
        _assert_equal(hooked.pre_eval_losses, baseline.pre_eval_losses)
        _assert_equal(hooked.post_eval_losses, baseline.post_eval_losses)
        _assert_equal(hooked.train_loss_curve, baseline.train_loss_curve)
        _assert_plain(hooked)
        _assert_persistable(hooked.hook_results)

    def test_learner_exceptional_cleanup(self) -> None:
        """Assert failing probes propagate errors and restore weights, control, RNG."""
        learner = self.make_learner()
        hook = self.make_failing_hook()
        weights = deepcopy(self.capture_learner_weights(learner))
        control = deepcopy(learner.state_dict())
        backend_state = deepcopy(self.capture_backend_rng_state())
        _assert_plain(backend_state)
        caught: Exception | None = None
        with _unchanged_rng():
            try:
                self._probe(learner, (hook,))
            except Exception as error:
                # The plugin author chooses the hook's exception type. Record it to
                # verify propagation, while checking cleanup even on other failures.
                caught = error
            finally:
                assert self.active_hook_count(learner) == 0, (
                    "Failing hook leaked handles"
                )
                _assert_equal(self.capture_learner_weights(learner), weights)
                _assert_equal(learner.state_dict(), control)
                _assert_equal(self.capture_backend_rng_state(), backend_state)
        assert caught is not None, (
            "The failing hook exception was swallowed or never ran"
        )


class SignalContractTests:
    """Verify schema, finite outputs, and pure repeatable signal computation.

    Override make_signal, make_probe_artifacts, and make_loop_context. Artifacts
    must satisfy the signal request; comparisons detect mutations to nested inputs.
    """

    def make_signal(self) -> Signal:
        """Return a fresh signal configured to consume make_probe_artifacts output.

        Raises:
            NotImplementedError: Override this factory/helper in the test subclass.
        """
        raise NotImplementedError

    def make_probe_artifacts(self) -> ProbeArtifacts:
        """Return detached valid artifacts satisfying the signal artifact request.

        Raises:
            NotImplementedError: Override this factory/helper in the test subclass.
        """
        raise NotImplementedError

    def make_loop_context(self) -> LoopContext:
        """Return reproducible context suitable for the plugin under test.

        Raises:
            NotImplementedError: Override this factory/helper in the test subclass.
        """
        raise NotImplementedError

    def test_signal_structure(self) -> None:
        """Assert schema, artifact request, and optional stateful flag type."""
        signal = self.make_signal()
        assert isinstance(signal, Signal)
        _assert_schema(signal)
        assert isinstance(signal.artifact_request(), ArtifactRequest)

    def test_signal_purity(self) -> None:
        """Assert finite plain results, repeatability, and unchanged inputs."""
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
    """Verify capability declarations, ID-only directives, and state round-trips.

    Override optimizer, context, and signal factories. Generated IDs are supplied
    by the suite; the optimizer must not call a source or resolve store IDs.
    """

    def make_optimizer(self) -> Optimizer:
        """Return a fresh optimizer with isolated control state and replay-buffer IDs.

        Raises:
            NotImplementedError: Override this factory/helper in the test subclass.
        """
        raise NotImplementedError

    def make_loop_context(self) -> LoopContext:
        """Return reproducible context suitable for the plugin under test.

        Raises:
            NotImplementedError: Override this factory/helper in the test subclass.
        """
        raise NotImplementedError

    def make_signal_result(self) -> SignalResult:
        """Return a valid finite signal suitable for optimizer tell().

        Raises:
            NotImplementedError: Override this factory/helper in the test subclass.
        """
        raise NotImplementedError

    def test_optimizer_structure(self) -> None:
        """Assert structural conformance, capability-set types, and config_schema."""
        optimizer = self.make_optimizer()
        assert isinstance(optimizer, Optimizer)
        assert isinstance(optimizer.required_capabilities, frozenset)
        assert all(
            isinstance(cap, Capability) for cap in optimizer.required_capabilities
        )
        _assert_schema(optimizer)

    def _ask_tell(
        self, optimizer: Optimizer, *, step: int = 0
    ) -> tuple[GenerationSpec, UpdateDirective | None]:
        spec = optimizer.ask(self.make_loop_context())
        assert isinstance(spec, GenerationSpec)
        assert isinstance(spec.id, str) and spec.id
        assert type(spec.n) is int and spec.n > 0
        _assert_plain(spec)
        ids = tuple(f"contract-example-{step}-{i}" for i in range(spec.n))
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
        """Assert a valid generation request and aligned ID-based update or None."""
        self._ask_tell(self.make_optimizer())

    def test_optimizer_state_round_trip(self) -> None:
        """Assert restored control state reproduces the next ask/tell transition."""
        optimizer = self.make_optimizer()
        self._ask_tell(optimizer, step=0)
        state = deepcopy(optimizer.state_dict())
        _assert_persistable(state)
        expected = deepcopy(self._ask_tell(optimizer, step=1))
        self._ask_tell(optimizer, step=2)
        optimizer.load_state_dict(deepcopy(state))
        _assert_equal(optimizer.state_dict(), state)
        _assert_equal(self._ask_tell(optimizer, step=1), expected)


class ObserverContractTests:
    """Verify observer schema and read-only lifecycle behavior.

    Override make_observer with a fresh instance. The suite supplies complete events
    with known/unknown FLOPs and checks input and Python/NumPy RNG preservation,
    including on_run_end in finally. No plotting/tracking dependency is required.
    """

    def make_observer(self) -> Observer:
        """Return a fresh observer with isolated output resources for lifecycle checks.

        Raises:
            NotImplementedError: Override this factory/helper in the test subclass.
        """
        raise NotImplementedError

    def test_observer_structure(self) -> None:
        """Assert structural observer conformance and a Pydantic config_schema."""
        observer = self.make_observer()
        assert isinstance(observer, Observer)
        _assert_schema(observer)

    def test_observer_non_interference(self) -> None:
        """Assert callbacks preserve nested inputs and Python/NumPy RNGs."""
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
                measure_learner_flops=0.0,
                update_learner_flops=flops,
                learner_steps=2,
                persistent_learner_steps=2,
                conditioning={"weights": [0.25, 0.75]},
                pre_eval_losses={"eval": (BatchLoss(2.0, 2),)},
                post_eval_losses={"eval": (BatchLoss(1.0, 2),)},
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
