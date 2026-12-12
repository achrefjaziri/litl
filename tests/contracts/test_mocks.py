"""Small external-style plugin examples and adversarial contract checks."""

import ast
import importlib
import inspect
import random
import subprocess
import sys
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import Any, ClassVar, cast, get_type_hints

import numpy as np
import numpy.typing as npt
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
    ProbeArtifacts,
    Provenance,
    SamplingParams,
    SignalResult,
    StepEvent,
    UpdateDirective,
    UpdateResult,
    WeightUpdate,
)
from litl.testing import (
    LearnerContractTests,
    ObserverContractTests,
    OptimizerContractTests,
    SignalContractTests,
    SourceContractTests,
    TrainableSourceContractTests,
)
from litl.testing.contracts import _assert_persistable, _assert_plain


class Config(BaseModel):
    scale: float = 1.0


def generation_spec() -> GenerationSpec:
    return GenerationSpec("mock", n=2, conditioning={"scale": 1.0})


def examples() -> tuple[Example, ...]:
    return (
        Example("a", {"features": np.array([1.0, 2.0])}, Provenance("mock", 17)),
        Example("b", {"features": np.array([2.0, 3.0])}, Provenance("mock", 17)),
    )


def _batch_losses(mean: float) -> Any:
    batch_loss = importlib.import_module("litl.core.interfaces").BatchLoss
    return (batch_loss(mean * 2, 2),)


def eval_batches() -> dict[str, Any]:
    return {"validation": (examples(),)}


def context() -> LoopContext:
    return LoopContext(2, 17, {"history": [1.0, 0.5]})


def artifacts() -> ProbeArtifacts:
    return ProbeArtifacts(
        {"validation": _batch_losses(1.0)},
        {"validation": _batch_losses(0.5)},
        (1.0, 0.75),
        {"spectrum": np.array([0.25, 0.5])},
        learner_steps=2,
    )


def signal_result() -> SignalResult:
    return SignalResult(0.5, {"gain": 0.5}, {"spectrum": [0.25, 0.5]})


def weight_update(examples: tuple[Example, ...]) -> WeightUpdate:
    return WeightUpdate(examples, tuple(0.5 for _ in examples))


class MockSource:
    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.CONDITIONABLE}
    )
    config_schema: ClassVar[type[BaseModel]] = Config

    def __init__(self) -> None:
        self.cursor = 0
        self.weight = np.array([1.0])

    def generate(self, spec: GenerationSpec, *, seed: int) -> GenerationResult:
        rng = np.random.default_rng(seed)
        batch = tuple(
            Example(
                f"{spec.id}-{self.cursor}-{i}",
                {"features": rng.normal(size=2) + self.weight},
                Provenance("mock", seed, SamplingParams(), {"cursor": self.cursor}),
            )
            for i in range(spec.n)
        )
        self.cursor += spec.n
        return GenerationResult(batch, generated_tokens=2 * spec.n, flops=None)

    def state_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor,
            "weight": self.weight.copy(),
            "config": Config().model_dump(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.cursor = state["cursor"]
        self.weight = state["weight"].copy()


class MockTrainableSource(MockSource):
    capabilities: ClassVar[frozenset[Capability]] = frozenset({Capability.TRAINABLE})

    def __init__(self) -> None:
        super().__init__()
        self.checkpoints: dict[Path, dict[str, Any]] = {}

    def update_weights(self, update: WeightUpdate) -> UpdateResult:
        self.weight += sum(update.advantages)
        return UpdateResult(12.0, {"gain": float(sum(update.advantages))})

    def state_dict(self) -> dict[str, Any]:
        return {"cursor": self.cursor, "config": Config().model_dump()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.cursor = state["cursor"]

    def snapshot(self, output_dir: Path) -> CheckpointRef:
        ref = CheckpointRef(output_dir / "source")
        self.checkpoints[ref.path] = {"weight": self.weight.copy()}
        return ref

    def restore(self, checkpoint: CheckpointRef) -> None:
        self.weight = self.checkpoints[checkpoint.path]["weight"].copy()


class HookFailure(RuntimeError):
    """The intentional failure raised by the test hook."""


class MockLearner:
    config_schema: ClassVar[type[BaseModel]] = Config

    def __init__(self) -> None:
        self.weights = np.array([0.5, 0.25])
        self.gradients = np.zeros(2)
        self.active_hooks = 0
        self.checkpoints: dict[Path, dict[str, Any]] = {}
        self.completed_steps = 0

    def _invoke_hook(self, hook: HookSpec, rng: np.random.Generator) -> float:
        callback = cast(
            Callable[[MockLearner, np.random.Generator], float], hook.factory()
        )
        self.active_hooks += 1
        try:
            return callback(self, rng)
        finally:
            self.active_hooks -= 1

    def _reset(self, weights: npt.NDArray[np.float64]) -> None:
        self.weights = weights.copy()

    def evaluate(self, examples: tuple[Example, ...]) -> Any:
        interfaces = importlib.import_module("litl.core.interfaces")
        result_type = getattr(interfaces, "EvalResult", None)
        assert result_type is not None, "EvalResult must be defined in core.interfaces"
        losses = tuple(
            float(np.sum((self.weights - example.payload["features"]) ** 2))
            for example in examples
        )
        return result_type(
            loss=sum(losses) / len(losses),
            per_example_losses=losses,
            flops=8.0,
        )

    def state_dict(self) -> dict[str, Any]:
        return {"completed_steps": self.completed_steps}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.completed_steps = state["completed_steps"]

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
        saved, control = self.weights.copy(), self.state_dict()
        try:
            return self.train_step(
                examples,
                eval_batches=eval_batches,
                request=request,
                steps=steps,
                seed=seed,
            )
        finally:
            self._reset(saved)
            self.load_state_dict(control)

    def train_step(
        self,
        examples: tuple[Example, ...],
        *,
        eval_batches: dict[str, Any],
        request: ArtifactRequest,
        steps: int,
        seed: int,
    ) -> ProbeArtifacts:
        target = np.mean([e.payload["features"] for e in examples], axis=0)
        curve: list[float] = []
        hook_results: dict[str, Any] = {}

        def evaluate() -> Any:
            batch_loss = importlib.import_module("litl.core.interfaces").BatchLoss
            return {
                name: tuple(
                    batch_loss(
                        float(
                            sum(
                                np.sum((self.weights - e.payload["features"]) ** 2)
                                for e in batch
                            )
                        ),
                        len(batch),
                    )
                    for batch in batches
                )
                for name, batches in eval_batches.items()
            }

        rng = np.random.default_rng(seed)
        pre = evaluate()
        for step in range(steps):
            curve.append(float(np.sum((self.weights - target) ** 2)))
            self.gradients = 2.0 * (self.weights - target)
            if step == steps - 1:
                for hook in request.hooks:
                    hook_results[hook.name] = self._invoke_hook(hook, rng)
            self.weights -= 0.1 * self.gradients
            self.completed_steps += 1
        return ProbeArtifacts(
            pre_eval_losses=pre if request.pre_eval_losses else {},
            post_eval_losses=evaluate() if request.post_eval_losses else {},
            train_loss_curve=tuple(curve) if request.train_loss_curve else (),
            hook_results=hook_results,
            flops=None if request.hooks else 24.0,
            learner_steps=steps,
        )

    def snapshot(self, output_dir: Path) -> CheckpointRef:
        ref = CheckpointRef(output_dir / "learner")
        self.checkpoints[ref.path] = {
            "weights": self.weights.copy(),
            "gradients": self.gradients.copy(),
            "control": self.state_dict(),
        }
        return ref

    def restore(self, checkpoint: CheckpointRef) -> None:
        state = self.checkpoints[checkpoint.path]
        self.weights, self.gradients = (
            state["weights"].copy(),
            state["gradients"].copy(),
        )
        self.load_state_dict(state["control"])


def isolated_hook(learner: MockLearner, rng: np.random.Generator) -> float:
    return float(np.dot(learner.gradients, rng.normal(size=2)))


def failing_hook(learner: MockLearner, rng: np.random.Generator) -> float:
    raise HookFailure("intentional contract hook failure")


def hook_spec(
    callback: Callable[[MockLearner, np.random.Generator], float],
) -> HookSpec:
    return HookSpec(callback.__name__, "1", "mock-config", lambda: callback)


def isolation_spec() -> HookSpec:
    return hook_spec(isolated_hook)


def failure_spec() -> HookSpec:
    return hook_spec(failing_hook)


def capture_weights(learner: Learner) -> npt.NDArray[np.float64]:
    assert isinstance(learner, MockLearner)
    return learner.weights.copy()


def capture_gradients(learner: Learner) -> npt.NDArray[np.float64]:
    assert isinstance(learner, MockLearner)
    return learner.gradients.copy()


def hook_count(learner: Learner) -> int:
    assert isinstance(learner, MockLearner)
    return learner.active_hooks


class MockSignal:
    config_schema: ClassVar[type[BaseModel]] = Config

    def artifact_request(self) -> ArtifactRequest:
        return ArtifactRequest(pre_eval_losses=True, post_eval_losses=True)

    def compute(self, artifacts: ProbeArtifacts, ctx: LoopContext) -> SignalResult:
        pre: Any = artifacts.pre_eval_losses
        post: Any = artifacts.post_eval_losses
        gain = sum(b.mean for group in pre.values() for b in group) - sum(
            b.mean for group in post.values() for b in group
        )
        return SignalResult(
            float(gain),
            {"step": float(ctx.step)},
            {"curve": list(artifacts.train_loss_curve)},
        )


class MockOptimizer:
    required_capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.TRAINABLE}
    )
    config_schema: ClassVar[type[BaseModel]] = Config

    def __init__(self) -> None:
        self.counter = 0
        self.reward = 0.0

    def ask(self, ctx: LoopContext) -> GenerationSpec:
        self.counter += 1
        return GenerationSpec(
            f"{ctx.step}-{self.counter}", 2, metadata={"reward": self.reward}
        )

    def tell(
        self, spec: GenerationSpec, generated_ids: tuple[str, ...], signal: SignalResult
    ) -> UpdateDirective | None:
        self.reward += signal.value
        return UpdateDirective(
            generated_ids, tuple(self.reward for _ in generated_ids), {"spec": spec.id}
        )

    def state_dict(self) -> dict[str, Any]:
        return {"counter": self.counter, "reward": self.reward}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.counter, self.reward = state["counter"], state["reward"]


class MockObserver:
    config_schema: ClassVar[type[BaseModel]] = Config

    def __init__(self) -> None:
        self.events: list[Any] = []

    def on_run_start(self, manifest: dict[str, Any]) -> None:
        self.events.append(deepcopy(manifest))

    def on_step(self, event: StepEvent) -> None:
        self.events.append(deepcopy(event))

    def on_eval(self, event: EvalEvent) -> None:
        self.events.append(deepcopy(event))

    def on_run_end(self, summary: dict[str, Any]) -> None:
        self.events.append(deepcopy(summary))


class TestSource(SourceContractTests):
    def make_source(self) -> MockSource:
        return MockSource()

    make_generation_spec = staticmethod(generation_spec)


class TestTrainableSource(TrainableSourceContractTests):
    def make_source(self) -> MockTrainableSource:
        return MockTrainableSource()

    make_generation_spec = staticmethod(generation_spec)
    make_weight_update = staticmethod(weight_update)


class TestLearner(LearnerContractTests):
    def make_learner(self) -> Learner:
        return cast(Learner, MockLearner())

    make_probe_examples = staticmethod(examples)
    make_eval_batches = staticmethod(eval_batches)
    make_isolation_hook = staticmethod(isolation_spec)
    make_failing_hook = staticmethod(failure_spec)
    capture_learner_weights = staticmethod(capture_weights)
    capture_last_gradients = staticmethod(capture_gradients)
    active_hook_count = staticmethod(hook_count)


class TestSignal(SignalContractTests):
    def make_signal(self) -> MockSignal:
        return MockSignal()

    make_probe_artifacts = staticmethod(artifacts)
    make_loop_context = staticmethod(context)


class TestOptimizer(OptimizerContractTests):
    def make_optimizer(self) -> MockOptimizer:
        return MockOptimizer()

    make_loop_context = staticmethod(context)
    make_signal_result = staticmethod(signal_result)


class TestObserver(ObserverContractTests):
    def make_observer(self) -> MockObserver:
        return MockObserver()


class NondeterministicSource(MockSource):
    is_deterministic = True

    def __init__(self) -> None:
        super().__init__()
        self.untracked = 0

    def generate(self, spec: GenerationSpec, *, seed: int) -> GenerationResult:
        self.untracked += 1
        return super().generate(spec, seed=seed + self.untracked)


class LeakyProbeLearner(MockLearner):
    def _reset(self, weights: npt.NDArray[np.float64]) -> None:
        pass


class UncleanLearner(MockLearner):
    def _invoke_hook(self, hook: HookSpec, rng: np.random.Generator) -> float:
        callback = cast(
            Callable[[MockLearner, np.random.Generator], float], hook.factory()
        )
        self.active_hooks += 1
        result = callback(self, rng)
        self.active_hooks -= 1
        return result


def corrupt_gradients(learner: MockLearner, rng: np.random.Generator) -> float:
    learner.gradients += 1.0
    return 0.0


def corrupt_weights(learner: MockLearner, rng: np.random.Generator) -> float:
    learner.weights += 1.0
    return 0.0


def corrupt_python_rng(learner: MockLearner, rng: np.random.Generator) -> float:
    return random.random()


def corrupt_numpy_rng(learner: MockLearner, rng: np.random.Generator) -> float:
    return float(np.random.random())


class ImpureSignal(MockSignal):
    def compute(self, artifacts: ProbeArtifacts, ctx: LoopContext) -> SignalResult:
        artifacts.pre_eval_losses["validation"] = _batch_losses(100.0)
        return super().compute(artifacts, ctx)


def test_source_rejects_false_determinism(monkeypatch: pytest.MonkeyPatch) -> None:
    contract = TestSource()
    monkeypatch.setattr(contract, "make_source", NondeterministicSource)
    with pytest.raises(AssertionError):
        contract.test_source_determinism()


def test_probe_rejects_weight_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    contract = TestLearner()
    monkeypatch.setattr(contract, "make_learner", LeakyProbeLearner)
    with pytest.raises(AssertionError, match="Array bits changed"):
        contract.test_learner_stateless_reset()


@pytest.mark.usefixtures("deterministic_cpu")
@pytest.mark.parametrize(
    "callback",
    [corrupt_gradients, corrupt_weights, corrupt_python_rng, corrupt_numpy_rng],
)
def test_hook_rejects_corruption(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    callback: Callable[[MockLearner, np.random.Generator], float],
) -> None:
    contract = TestLearner()
    monkeypatch.setattr(contract, "make_isolation_hook", lambda: hook_spec(callback))
    with pytest.raises(AssertionError):
        contract.test_learner_hook_isolation(tmp_path)


def test_failing_hook_rejects_leaked_handles(monkeypatch: pytest.MonkeyPatch) -> None:
    _batch_losses(1.0)  # Missing records must fail before the negative assertion.
    contract = TestLearner()
    monkeypatch.setattr(contract, "make_learner", UncleanLearner)
    with pytest.raises(AssertionError, match="Failing hook leaked handles"):
        contract.test_learner_exceptional_cleanup()


def test_hook_exception_propagates() -> None:
    learner = MockLearner()
    with pytest.raises(HookFailure, match="intentional contract hook failure"):
        learner.probe(
            examples(),
            eval_batches=eval_batches(),
            steps=2,
            seed=17,
            request=ArtifactRequest(hooks=(failure_spec(),)),
        )
    assert learner.active_hooks == 0


def test_signal_rejects_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    contract = TestSignal()
    monkeypatch.setattr(contract, "make_signal", ImpureSignal)
    with pytest.raises(AssertionError, match="Float bits changed"):
        contract.test_signal_purity()


@pytest.mark.parametrize(
    "target", ["manifest", "step", "eval", "summary", "python_rng", "numpy_rng"]
)
def test_observer_rejects_interference(
    monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    observer = MockObserver()
    if target == "manifest":
        monkeypatch.setattr(
            observer, "on_run_start", lambda m: m["config"]["layers"].append(99)
        )
    elif target == "step":
        monkeypatch.setattr(observer, "on_step", lambda e: e.signal.diagnostics.clear())
    elif target == "eval":
        monkeypatch.setattr(observer, "on_eval", lambda e: e.metrics.clear())
    elif target == "summary":
        monkeypatch.setattr(observer, "on_run_end", lambda s: s["metrics"].clear())
    elif target == "python_rng":
        monkeypatch.setattr(observer, "on_eval", lambda e: random.random())
    else:
        monkeypatch.setattr(observer, "on_eval", lambda e: np.random.random())
    contract = TestObserver()
    monkeypatch.setattr(contract, "make_observer", lambda: observer)
    with pytest.raises(AssertionError):
        contract.test_observer_non_interference()


def test_observer_full_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    observer = MockObserver()
    contract = TestObserver()
    monkeypatch.setattr(contract, "make_observer", lambda: observer)
    contract.test_observer_non_interference()
    assert len(observer.events) == 6
    assert observer.events[1].source_gen_flops == 12.0
    assert observer.events[2].cumulative_flops == 36.0
    assert observer.events[3].source_gen_flops is None
    assert observer.events[4].cumulative_flops is None


def test_public_mixins_are_small_to_subclass() -> None:
    for cls in (
        TestSource,
        TestTrainableSource,
        TestLearner,
        TestSignal,
        TestOptimizer,
        TestObserver,
    ):
        assert len(inspect.getsource(cls).splitlines()) < 15


def test_no_framework_imports_in_fresh_process() -> None:
    code = """
import sys
from importlib.abc import MetaPathFinder
class RejectTorch(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise AssertionError("Contract suite attempted a torch import")
assert "torch" not in sys.modules
sys.meta_path.insert(0, RejectTorch())
import litl.testing
import litl.testing.contracts
assert not any(n == "torch" or n.startswith("torch.") for n in sys.modules)
assert len(litl.testing.__all__) == 6
for name in litl.testing.__all__:
    assert getattr(litl.testing, name) is getattr(litl.testing.contracts, name)
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stdout + result.stderr
    import litl.testing

    for path in Path(litl.testing.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                assert all(alias.name.split(".")[0] != "torch" for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "torch"


def test_failing_hook_must_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    _batch_losses(1.0)  # The contract catches hook errors, including missing APIs.
    contract = TestLearner()
    monkeypatch.setattr(contract, "make_failing_hook", isolation_spec)
    with pytest.raises(AssertionError, match="swallowed or never ran"):
        contract.test_learner_exceptional_cleanup()


def test_hooks_actually_execute() -> None:
    learner = MockLearner()
    result = learner.probe(
        examples(),
        eval_batches=eval_batches(),
        steps=2,
        seed=17,
        request=ArtifactRequest(hooks=(isolation_spec(),)),
    )
    assert set(result.hook_results) == {"isolated_hook"}
    assert type(result.hook_results["isolated_hook"]) is float
    assert learner.active_hooks == 0


@pytest.mark.parametrize("bad_flops", [-1.0, float("nan"), float("inf"), 1, True])
def test_source_rejects_bad_flops(
    monkeypatch: pytest.MonkeyPatch,
    bad_flops: Any,
) -> None:
    src = MockSource()
    original = src.generate(generation_spec(), seed=17)
    result = GenerationResult(original.examples, flops=bad_flops)
    monkeypatch.setattr(src, "generate", lambda spec, *, seed: result)
    contract = TestSource()
    monkeypatch.setattr(contract, "make_source", lambda: src)
    with pytest.raises(AssertionError, match="FLOPs"):
        contract.test_source_generation()


@pytest.mark.parametrize("container", ["dict", "array", "model"])
def test_source_rejects_nonplain_state(
    monkeypatch: pytest.MonkeyPatch,
    container: str,
) -> None:
    class StateModel(BaseModel):
        value: Any

    opaque = object()
    values = {
        "dict": {"nested": opaque},
        "array": np.array([opaque], dtype=object),
        "model": StateModel(value=opaque),
    }
    src = MockSource()
    monkeypatch.setattr(src, "state_dict", lambda: {"bad": values[container]})
    contract = TestSource()
    monkeypatch.setattr(contract, "make_source", lambda: src)
    with pytest.raises(AssertionError, match="Expected plain"):
        contract.test_source_plain_state()


def test_source_rejects_broken_state_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    src = MockSource()
    monkeypatch.setattr(src, "load_state_dict", lambda state: None)
    contract = TestSource()
    monkeypatch.setattr(contract, "make_source", lambda: src)
    with pytest.raises(AssertionError):
        contract.test_source_state_round_trip()


def test_trainable_source_rejects_broken_restore(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    src = MockTrainableSource()
    monkeypatch.setattr(src, "restore", lambda checkpoint: None)
    contract = TestTrainableSource()
    monkeypatch.setattr(contract, "make_source", lambda: src)
    with pytest.raises(AssertionError):
        contract.test_trainable_source_checkpoint(tmp_path)


def test_learner_rejects_broken_restore(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    learner = MockLearner()
    monkeypatch.setattr(learner, "restore", lambda checkpoint: None)
    contract = TestLearner()
    monkeypatch.setattr(contract, "make_learner", lambda: learner)
    with pytest.raises(AssertionError, match="Array bits changed"):
        contract.test_learner_checkpoint(tmp_path)


def test_optimizer_rejects_broken_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    optimizer = MockOptimizer()
    monkeypatch.setattr(optimizer, "load_state_dict", lambda state: None)
    contract = TestOptimizer()
    monkeypatch.setattr(contract, "make_optimizer", lambda: optimizer)
    with pytest.raises(AssertionError):
        contract.test_optimizer_state_round_trip()


def test_optimizer_accepts_no_update(monkeypatch: pytest.MonkeyPatch) -> None:
    optimizer = MockOptimizer()
    monkeypatch.setattr(optimizer, "tell", lambda spec, generated_ids, signal: None)
    contract = TestOptimizer()
    monkeypatch.setattr(contract, "make_optimizer", lambda: optimizer)
    contract.test_optimizer_ask_tell()
    contract.test_optimizer_state_round_trip()


def test_nondeterministic_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    src = NondeterministicSource()
    monkeypatch.setattr(src, "is_deterministic", False)
    contract = TestSource()
    monkeypatch.setattr(contract, "make_source", lambda: src)
    contract.test_source_determinism()
    contract.test_source_state_round_trip()


def test_plain_accepts_paths_and_capabilities() -> None:
    _assert_plain(Path("checkpoints/source"))
    _assert_plain(Capability.TRAINABLE)
    _assert_plain({"path": Path("checkpoints"), "capabilities": frozenset(Capability)})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("as_list", [False, True])
def test_signal_rejects_nonfinite_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
    value: float,
    as_list: bool,
) -> None:
    signal = MockSignal()
    result = SignalResult(0.5, diagnostics={"invalid": [value] if as_list else value})
    monkeypatch.setattr(signal, "compute", lambda artifacts, ctx: result)
    contract = TestSignal()
    monkeypatch.setattr(contract, "make_signal", lambda: signal)
    with pytest.raises(AssertionError, match="Diagnostics must be finite"):
        contract.test_signal_purity()


def test_hook_isolation_requires_hook_result(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    contract = TestLearner()
    original_probe = contract._probe

    def probe(learner: Learner, hooks: tuple[HookSpec, ...] = ()) -> ProbeArtifacts:
        result = original_probe(learner, hooks)
        result.hook_results.clear()
        return result

    monkeypatch.setattr(contract, "_probe", probe)
    with pytest.raises(AssertionError, match="Requested hook result is missing"):
        contract.test_learner_hook_isolation(tmp_path)


@pytest.mark.parametrize(
    "value",
    [
        np.longdouble(1.0),
        np.float32(1.0),
        np.int64(3),
        np.array([], dtype=np.float32),
        np.array([(1, 2.0)], dtype=[("count", "i8"), ("score", "f4")]),
    ],
)
def test_plain_numpy_values_are_persistable(value: Any) -> None:
    _assert_plain(value)
    _assert_persistable(value)


@pytest.mark.parametrize(
    "value",
    [
        np.array(["plain text"], dtype=object),
        np.array([("plain text",)], dtype=[("text", object)]),
        np.array([("plain text",)], dtype=[("text", object)])[0],
    ],
)
def test_plain_rejects_all_object_containing_numpy_values(value: Any) -> None:
    with pytest.raises(AssertionError, match="without object references"):
        _assert_plain(value)


@pytest.mark.parametrize(
    "value", [Config(), SamplingParams(), np.array([1], dtype=object)]
)
@pytest.mark.parametrize(
    "surface",
    ["payload", "metadata", "provenance_metadata", "source", "optimizer", "probe"],
)
def test_persisted_contract_surfaces_reject_unserializable_values(
    monkeypatch: pytest.MonkeyPatch, surface: str, value: Any
) -> None:
    if surface in {"payload", "metadata", "provenance_metadata"}:
        example = examples()[0]
        if surface == "payload":
            example = replace(example, payload={"bad": value})
        elif surface == "metadata":
            example = replace(example, metadata={"bad": value})
        else:
            example = replace(
                example,
                provenance=replace(example.provenance, metadata={"bad": value}),
            )
        src = MockSource()
        result = GenerationResult((example,))
        monkeypatch.setattr(src, "generate", lambda spec, *, seed: result)
        source_contract = TestSource()
        monkeypatch.setattr(source_contract, "make_source", lambda: src)
        check = source_contract.test_source_generation
    elif surface == "source":
        src = MockSource()
        monkeypatch.setattr(src, "state_dict", lambda: {"bad": value})
        source_contract = TestSource()
        monkeypatch.setattr(source_contract, "make_source", lambda: src)
        check = source_contract.test_source_plain_state
    elif surface == "optimizer":
        optimizer = MockOptimizer()
        monkeypatch.setattr(optimizer, "state_dict", lambda: {"bad": value})
        optimizer_contract = TestOptimizer()
        monkeypatch.setattr(optimizer_contract, "make_optimizer", lambda: optimizer)
        check = optimizer_contract.test_optimizer_state_round_trip
    else:
        result_artifacts = replace(artifacts(), hook_results={"bad": value})
        learner_contract = TestLearner()
        monkeypatch.setattr(
            learner_contract, "_probe", lambda learner: result_artifacts
        )
        check = learner_contract.test_learner_probe
    with pytest.raises(AssertionError, match="codec|without object references"):
        check()


def test_hook_results_must_be_persistable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    contract = TestLearner()
    original_probe = contract._probe

    def probe(learner: Learner, hooks: tuple[HookSpec, ...] = ()) -> ProbeArtifacts:
        result = original_probe(learner, hooks)
        if hooks:
            result.hook_results[hooks[0].name] = Config()
        return result

    monkeypatch.setattr(contract, "_probe", probe)
    with pytest.raises(AssertionError, match="plain-value codec"):
        contract.test_learner_hook_isolation(tmp_path)


def test_trainable_checkpoint_requires_control_state_restore(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    src = MockTrainableSource()
    monkeypatch.setattr(src, "load_state_dict", lambda state: None)
    contract = TestTrainableSource()
    monkeypatch.setattr(contract, "make_source", lambda: src)
    with pytest.raises(AssertionError, match="Values changed"):
        contract.test_trainable_source_checkpoint(tmp_path)


@pytest.mark.parametrize("mutate_during", [None, "baseline", "hook"])
def test_optional_backend_rng_capture(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mutate_during: str | None,
) -> None:
    contract = TestLearner()
    assert contract.capture_backend_rng_state() is None
    backend_rng = np.random.default_rng(71)
    monkeypatch.setattr(
        contract, "capture_backend_rng_state", lambda: backend_rng.bit_generator.state
    )
    original_probe = contract._probe

    def probe(learner: Learner, hooks: tuple[HookSpec, ...] = ()) -> ProbeArtifacts:
        if mutate_during == ("hook" if hooks else "baseline"):
            backend_rng.random()
        return original_probe(learner, hooks)

    monkeypatch.setattr(contract, "_probe", probe)
    if mutate_during is None:
        contract.test_learner_hook_isolation(tmp_path)
    else:
        with pytest.raises(AssertionError, match="Values changed"):
            contract.test_learner_hook_isolation(tmp_path)


def test_learner_protocol_exposes_explicit_verbs_and_plain_control_state() -> None:
    assert "mode" not in get_type_hints(Learner), "Mode belongs to LoopConfig"
    for name in (
        "evaluate",
        "probe",
        "train_step",
        "state_dict",
        "load_state_dict",
        "snapshot",
        "restore",
    ):
        method = getattr(Learner, name, None)
        assert callable(method), f"Learner protocol is missing {name}()"
    interfaces = importlib.import_module("litl.core.interfaces")
    result_type = getattr(interfaces, "EvalResult", None)
    assert result_type is not None, "EvalResult must be defined in core.interfaces"
    assert get_type_hints(getattr(Learner, "evaluate", None))["return"] is result_type
    for name in ("probe", "train_step"):
        method = getattr(Learner, name)
        hints = get_type_hints(method)
        assert hints["return"] is ProbeArtifacts
        assert hints["examples"] == tuple[Example, ...]
        assert hints["eval_batches"] == dict[str, tuple[tuple[Example, ...], ...]]
        assert hints["request"] is ArtifactRequest
        assert hints["seed"] is int
        assert {"steps", "seed", "request", "eval_batches"} <= set(
            inspect.signature(method).parameters
        )
    probe = inspect.signature(Learner.probe)
    initialization = interfaces.RollbackOptimizerInit
    assert get_type_hints(Learner.probe)["optimizer_init"] is initialization
    assert probe.parameters["optimizer_init"].kind is inspect.Parameter.KEYWORD_ONLY
    assert probe.parameters["optimizer_init"].default is initialization.CARRY
    assert "optimizer_init" not in inspect.signature(Learner.train_step).parameters
    learner = MockLearner()
    assert not hasattr(learner, "mode")
    assert isinstance(learner, Learner)


def test_eval_result_core_definition_reexports_and_lazy_imports() -> None:
    interfaces = importlib.import_module("litl.core.interfaces")
    core = importlib.import_module("litl.core")
    hf = importlib.import_module("litl.learners.hf")
    result_type = getattr(interfaces, "EvalResult", None)
    assert result_type is not None, "EvalResult must move to core.interfaces"
    assert result_type.__module__ == interfaces.__name__
    result = result_type(loss=2.0, per_example_losses=(1.0, 3.0), flops=None)
    for module in (interfaces, core, hf):
        assert getattr(module, "EvalResult", None) is result_type
        assert "EvalResult" in module.__all__
    assert get_type_hints(result_type) == {
        "loss": float,
        "per_example_losses": tuple[float, ...],
        "flops": float | None,
    }
    _assert_plain(result)
    _assert_persistable(asdict(result))
    script = """
import sys
import litl.core
from litl.core.interfaces import EvalResult
assert litl.core.EvalResult is EvalResult
assert not {'torch', 'transformers', 'numpy', 'pyarrow'}.intersection(sys.modules)
"""
    process = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert process.returncode == 0, process.stdout + process.stderr


def test_probe_artifacts_split_flops_defaults_types_and_plain_roundtrip() -> None:
    interfaces = importlib.import_module("litl.core.interfaces")
    hints = get_type_hints(ProbeArtifacts)
    defaults = {item.name: item.default for item in fields(ProbeArtifacts)}
    for name in ("train_flops", "eval_flops", "flops"):
        assert hints.get(name) == float | None, f"Missing nullable {name}"
        assert defaults[name] is None
    for total in (None, 42.0):
        result = interfaces.ProbeArtifacts(
            train_flops=30.0,
            eval_flops=12.0,
            flops=total,
        )
        assert asdict(result)["flops"] == total
        _assert_persistable(asdict(result))


def _verb_contract(contract: TestLearner, verb: str) -> Callable[[], None]:
    check = getattr(contract, f"test_learner_{verb}", None)
    assert callable(check), (
        f"LearnerContractTests must test {verb}() on the same fixture"
    )
    return cast(Callable[[], None], check)


@pytest.mark.parametrize("verb", ["evaluate", "probe", "train_step"])
def test_one_learner_fixture_supports_each_verb_contract(verb: str) -> None:
    contract = TestLearner()
    _verb_contract(contract, verb)()


@pytest.mark.parametrize("damage", ["weights", "control", "python_rng", "numpy_rng"])
def test_evaluate_contract_rejects_mutation(
    monkeypatch: pytest.MonkeyPatch,
    damage: str,
) -> None:
    learner = MockLearner()
    contract = TestLearner()
    check = _verb_contract(contract, "evaluate")
    original = learner.evaluate

    def corrupt(batch: tuple[Example, ...]) -> Any:
        result = original(batch)
        if damage == "weights":
            learner.weights += 1.0
        elif damage == "control":
            learner.completed_steps += 1
        elif damage == "python_rng":
            random.random()
        else:
            np.random.random()
        return result

    monkeypatch.setattr(learner, "evaluate", corrupt)
    monkeypatch.setattr(contract, "make_learner", lambda: learner)
    with pytest.raises(AssertionError):
        check()


@pytest.mark.parametrize(
    "changes",
    [
        {"loss": float("nan")},
        {"per_example_losses": (1.0,)},
        {"per_example_losses": [1.0, 2.0]},
        {"per_example_losses": (1.0, float("inf"))},
        {"flops": -1.0},
    ],
)
def test_evaluate_contract_rejects_invalid_results(
    monkeypatch: pytest.MonkeyPatch,
    changes: dict[str, Any],
) -> None:
    contract = TestLearner()
    check = _verb_contract(contract, "evaluate")
    learner = MockLearner()
    valid = learner.evaluate(examples())
    monkeypatch.setattr(learner, "evaluate", lambda batch: replace(valid, **changes))
    monkeypatch.setattr(contract, "make_learner", lambda: learner)
    with pytest.raises(AssertionError):
        check()


def test_train_step_contract_rejects_a_learner_that_only_returns_artifacts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contract = TestLearner()
    check = _verb_contract(contract, "train_step")
    learner = MockLearner()
    monkeypatch.setattr(learner, "train_step", lambda *args, **kwargs: artifacts())
    monkeypatch.setattr(contract, "make_learner", lambda: learner)
    with pytest.raises(AssertionError):
        check()


def test_probe_contract_rejects_control_state_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contract = TestLearner()
    learner = MockLearner()
    original = learner.probe

    def leaky(*args: Any, **kwargs: Any) -> ProbeArtifacts:
        result = original(*args, **kwargs)
        learner.completed_steps += 1
        return result

    monkeypatch.setattr(learner, "probe", leaky)
    monkeypatch.setattr(contract, "make_learner", lambda: learner)
    with pytest.raises(AssertionError):
        contract.test_learner_stateless_reset()


def test_exceptional_probe_contract_checks_weights_and_control_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _batch_losses(1.0)  # Require valid artifacts before exercising failed cleanup.
    contract = TestLearner()
    learner = MockLearner()
    monkeypatch.setattr(learner, "_reset", lambda weights: None)
    monkeypatch.setattr(learner, "load_state_dict", lambda state: None)
    monkeypatch.setattr(contract, "make_learner", lambda: learner)
    with pytest.raises(AssertionError):
        contract.test_learner_exceptional_cleanup()
