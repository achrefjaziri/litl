"""Step 6 Pass A: executable contracts, with target imports deferred to tests.

No production Step 6 implementation is supplied here. Stateful mocks consume
all available CPU RNG streams so checkpoint tests exercise actual restoration.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import math
import os
import random
import subprocess
import sys
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import (
    FrozenInstanceError,
    asdict,
    dataclass,
    fields,
    is_dataclass,
    replace,
)
from pathlib import Path
from typing import Any, ClassVar, cast

import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from litl.core.cache import CachedGeneration, ContentAddressedCache
from litl.core.config import BudgetConfig, LoopConfig, RecipeConfig, SlotConfig
from litl.core.errors import CapabilityMismatchError, RecipeValidationError
from litl.core.interfaces import (
    ArtifactRequest,
    Capability,
    CheckpointRef,
    EvalEvent,
    Example,
    GenerationResult,
    GenerationSpec,
    LoopContext,
    Observer,
    ProbeArtifacts,
    Provenance,
    SignalResult,
    StepEvent,
    TrainableSource,
    UpdateDirective,
    UpdateResult,
    WeightUpdate,
)
from litl.core.store import ExampleStore, dumps_plain, loads_plain
from litl.testing import ObserverContractTests


class FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _record(tracker: Any, **overrides: Any) -> None:
    values = {
        "source_gen_flops": 12.0,
        "source_train_flops": 18.0,
        "learner_flops": 30.0,
        "generated_tokens": 8,
        "learner_steps": 2,
        "step_wall_clock_seconds": 1.0,
    }
    tracker.record_step(**(values | overrides))


@pytest.mark.parametrize(
    "name,factor",
    [
        ("estimate_forward_flops", 2.0),
        ("estimate_train_flops", 6.0),
    ],
)
@pytest.mark.parametrize(
    "params,tokens", [(0, 0), (0, 9), (7, 0), (7, 11), (124_000_000, 512)]
)
def test_flops_estimators_exact(
    name: str, factor: float, params: int, tokens: int
) -> None:
    budget = importlib.import_module("litl.core.budget")
    result = getattr(budget, name)(params, tokens)
    assert type(result) is float
    assert result == factor * params * tokens


@pytest.mark.parametrize("name", ["estimate_forward_flops", "estimate_train_flops"])
@pytest.mark.parametrize("params,tokens", [(-1, 0), (0, -1), (-2, -3)])
def test_flops_estimators_reject_negatives(name: str, params: int, tokens: int) -> None:
    budget = importlib.import_module("litl.core.budget")
    with pytest.raises(ValueError, match="(?i)(negative|non.?negative|>=|at least)"):
        getattr(budget, name)(params, tokens)


@pytest.mark.parametrize(
    "bound",
    [
        {"max_steps": 3},
        {"max_total_flops": 125.0},
        {"max_wall_clock_seconds": 3.0},
    ],
)
def test_budget_each_bound_stops_at_crossing(bound: dict[str, Any]) -> None:
    module = importlib.import_module("litl.core.budget")
    clock = FakeClock()
    tracker = module.ComputeBudgetTracker(BudgetConfig(**bound), clock=clock)
    assert tracker.steps == tracker.learner_steps == tracker.generated_tokens == 0
    assert tracker.wall_clock_seconds == 0.0
    assert tracker.total_flops == 0.0
    for slot in ("source_gen_flops", "source_train_flops", "learner_flops"):
        assert getattr(tracker, slot) == 0.0
    for _ in range(3):
        assert not tracker.is_exhausted()
        assert tracker.exhaustion_reason() is None
        clock.advance(1.0)
        _record(tracker)
    assert tracker.is_exhausted()
    assert isinstance(tracker.exhaustion_reason(), str)
    assert tracker.exhaustion_reason()
    assert tracker.steps == 3
    assert tracker.learner_steps == 6
    assert tracker.generated_tokens == 24
    assert tracker.wall_clock_seconds == 3.0
    assert tracker.total_flops == 180.0


@pytest.mark.parametrize(
    "unknown", ["source_gen_flops", "source_train_flops", "learner_flops"]
)
def test_unknown_flops_stay_unknown_through_json_resume(unknown: str) -> None:
    module = importlib.import_module("litl.core.budget")
    config = BudgetConfig(max_steps=6)
    clock = FakeClock()
    tracker = module.ComputeBudgetTracker(config, clock=clock)
    zeros = dict.fromkeys(
        ("source_gen_flops", "source_train_flops", "learner_flops"), 0.0
    )
    clock.advance(1.0)
    _record(tracker, **(zeros | {unknown: None}))
    clock.advance(1.0)
    _record(tracker, **zeros)
    assert tracker.total_flops is None
    state = json.loads(json.dumps(tracker.state_dict(), allow_nan=False))
    # A new clock origin must not charge checkpoint downtime to the run.
    restored_clock = FakeClock(10_000.0)
    restored = module.ComputeBudgetTracker(config, clock=restored_clock)
    restored.load_state_dict(state)
    assert restored.state_dict() == state
    assert restored.steps == 2
    assert restored.generated_tokens == 16
    assert restored.learner_steps == 4
    assert restored.wall_clock_seconds == 2.0
    for slot in zeros:
        if slot == unknown:
            assert getattr(restored, slot) is None
        else:
            assert getattr(restored, slot) == 0.0
    restored_clock.advance(1.0)
    _record(restored)
    assert getattr(restored, unknown) is None
    assert restored.total_flops is None
    assert restored.wall_clock_seconds == 3.0


@pytest.mark.parametrize(
    "slot", ["source_gen_flops", "source_train_flops", "learner_flops"]
)
def test_unknown_flops_rejected_under_flops_cap(slot: str) -> None:
    module = importlib.import_module("litl.core.budget")
    tracker = module.ComputeBudgetTracker(
        BudgetConfig(max_total_flops=100.0), clock=FakeClock()
    )
    _record(tracker)
    before = tracker.state_dict()
    total_before = tracker.total_flops
    with pytest.raises(RecipeValidationError, match="(?i)(flops|unknown)"):
        _record(tracker, **{slot: None})
    assert tracker.state_dict() == before
    assert tracker.total_flops == total_before == 60.0


@pytest.mark.parametrize(
    "field",
    [
        "source_gen_flops",
        "source_train_flops",
        "learner_flops",
        "step_wall_clock_seconds",
    ],
)
@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf"), -float("inf")])
def test_budget_rejects_invalid_float_accounting(field: str, value: float) -> None:
    module = importlib.import_module("litl.core.budget")
    tracker = module.ComputeBudgetTracker(BudgetConfig(max_steps=3))
    with pytest.raises(ValueError, match="(?i)(finite|negative|flops|wall|seconds)"):
        _record(tracker, **{field: value})


@pytest.mark.parametrize("field", ["generated_tokens", "learner_steps"])
@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_budget_rejects_invalid_integer_accounting(field: str, value: Any) -> None:
    module = importlib.import_module("litl.core.budget")
    tracker = module.ComputeBudgetTracker(BudgetConfig(max_steps=3))
    with pytest.raises((TypeError, ValueError), match="(?i)(integer|int|tokens|steps)"):
        _record(tracker, **{field: value})


def _api(name: str) -> Any:
    return getattr(importlib.import_module("litl.core.interfaces"), name)


def _evals(spec: Any) -> Any:
    return spec.evals


def _group_losses(groups: dict[str, Any], mean: float) -> Any:
    return {
        name: tuple(
            _api("BatchLoss")(mean * len(batch), len(batch)) for batch in batches
        )
        for name, batches in groups.items()
    }


def _example(example_id: str = "seed", seed: int = 17) -> Example:
    return Example(
        example_id,
        {"text": f"héllo {example_id}", "values": [1, 2]},
        Provenance("mock", seed),
    )


def _event(step: int) -> StepEvent:
    return StepEvent(
        step=step,
        spec_id=f"spec-{step}",
        signal=SignalResult(0.5, {"gain": 0.5}),
        generated_ids=(f"example-{step}",),
        source_gen_flops=None,
        source_train_flops=0.0,
        learner_flops=30.0,
        generated_tokens=8,
        learner_steps=2,
        wall_clock_seconds=1.0,
    )


def _reject_json_constant(value: str) -> Any:
    raise AssertionError(f"Non-finite JSON constant: {value}")


def _events(root: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line, parse_constant=_reject_json_constant)
        for line in (root / "events.jsonl").read_text().splitlines()
    ]


def _sample_rows(root: Path) -> list[dict[str, Any]]:
    parquet = importlib.import_module("pyarrow.parquet")
    return list(parquet.read_table(root / "samples.parquet").to_pylist())


def _assert_no_tmp(root: Path) -> None:
    assert not list(root.rglob("*.tmp"))


def _watch_replaces(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Path, Path]]:
    calls: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        source, destination = Path(src), Path(dst)
        assert source.exists(), f"Missing atomic staging path: {source}"
        if destination.name.startswith("step_"):
            assert source.is_dir() and source.name.endswith(".tmp")
            state = json.loads((source / "state.json").read_text())
            assert state["completed_steps"] == int(
                destination.name.removeprefix("step_")
            )
            assert list(source.rglob("learner_weights.npy"))
            assert list(source.rglob("source_weights.npy"))
        calls.append((source, destination))
        real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", replace)
    for module_name in (
        "litl.core.observers",
        "litl.core.loop",
        "litl.core.store",
        "litl.core.cache",
    ):
        module = sys.modules.get(module_name)
        if module is not None:
            for name, value in tuple(vars(module).items()):
                if value is real_replace:
                    monkeypatch.setattr(module, name, replace)
    return calls


class TestJsonlObserverContract(ObserverContractTests):
    @pytest.fixture(autouse=True)
    def observer_directory(self, tmp_path: Path) -> None:
        self.run_dir = tmp_path

    def make_observer(self) -> Observer:
        module = importlib.import_module("litl.core.observers")
        observer: Observer = module.JsonlObserver(self.run_dir)
        return observer


def test_jsonl_config_is_frozen_strict_and_validated(tmp_path: Path) -> None:
    module = importlib.import_module("litl.core.observers")
    schema = module.JsonlObserverConfig
    assert issubclass(schema, BaseModel)
    assert module.JsonlObserver.config_schema is schema
    config = schema(run_dir=tmp_path)
    assert config.run_dir == tmp_path
    assert config.sample_log_every is None
    with pytest.raises(ValidationError, match="frozen"):
        config.run_dir = tmp_path / "other"
    with pytest.raises(ValidationError, match="extra"):
        schema(run_dir=tmp_path, unexpected=True)
    for interval in (0, -1):
        with pytest.raises(ValidationError):
            schema(run_dir=tmp_path, sample_log_every=interval)


def test_jsonl_appends_flushes_versions_and_preserves_null(tmp_path: Path) -> None:
    module = importlib.import_module("litl.core.observers")
    for step in range(2):
        observer = module.JsonlObserver(tmp_path)
        observer.on_run_start({"name": "flush-test"})
        try:
            event = _event(step)
            observer.on_step(event)
            # Read while the observer is still open: closing cannot supply the flush.
            records = _events(tmp_path)
            assert len(records) == 2 * step + 1
            assert records[-1] == json.loads(json.dumps(asdict(event))) | {
                "event_type": "step"
            }
            assert records[-1]["source_gen_flops"] is None
            assert records[-1]["source_train_flops"] == 0.0
            evaluation = EvalEvent(step, {"loss": 0.25}, cumulative_flops=None)
            observer.on_eval(evaluation)
            assert _events(tmp_path)[-1] == asdict(evaluation) | {"event_type": "eval"}
        finally:
            observer.on_run_end({"completed_steps": step + 1})
    assert [row["event_type"] for row in _events(tmp_path)] == ["step", "eval"] * 2


@pytest.mark.parametrize("kind", ["step", "eval"])
def test_jsonl_rejects_nonfinite_json(tmp_path: Path, kind: str) -> None:
    module = importlib.import_module("litl.core.observers")
    observer = module.JsonlObserver(tmp_path)
    observer.on_run_start({})
    try:
        with pytest.raises(ValueError):
            if kind == "step":
                observer.on_step(StepEvent(0, "bad", SignalResult(float("nan"))))
            else:
                observer.on_eval(EvalEvent(0, {"loss": float("inf")}))
    finally:
        observer.on_run_end({})


@pytest.mark.parametrize("interval", [None, 2])
def test_samples_interval_atomicity_and_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interval: int | None
) -> None:
    module = importlib.import_module("litl.core.observers")
    replacements = _watch_replaces(monkeypatch)
    observer = module.JsonlObserver(tmp_path, sample_log_every=interval)
    observer.on_run_start({})
    expected: list[tuple[int, Example, float]] = []
    try:
        for step in range(5):
            examples = (_example(f"a-{step}", step), _example(f"b-{step}", step + 1))
            signal = SignalResult(step + 0.25)
            before = (tmp_path / "samples.parquet").read_bytes() if expected else None
            observer.record_samples(step, examples, signal)
            due = interval is not None and (step + 1) % interval == 0
            if due:
                expected.extend((step, item, signal.value) for item in examples)
                rows = _sample_rows(tmp_path)
                assert len(rows) == len(expected)
                for row, (saved_step, item, value) in zip(rows, expected, strict=True):
                    assert row["step"] == saved_step
                    assert row["example_id"] == item.id
                    assert row["source"] == item.provenance.source
                    assert row["seed"] == item.provenance.seed
                    assert loads_plain(row["payload"]) == item.payload
                    assert row["signal_value"] == value
            elif before is None:
                assert not (tmp_path / "samples.parquet").exists()
            else:
                assert (tmp_path / "samples.parquet").read_bytes() == before
    finally:
        observer.on_run_end({})
    writes = [(src, dst) for src, dst in replacements if dst.name == "samples.parquet"]
    assert len(writes) == (0 if interval is None else 2)
    assert all(src.name.endswith(".tmp") for src, _ in writes)
    _assert_no_tmp(tmp_path)


@pytest.mark.parametrize("completed_steps", [0, 3, 5])
def test_observer_rewind_atomically_drops_future_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, completed_steps: int
) -> None:
    module = importlib.import_module("litl.core.observers")
    observer = module.JsonlObserver(tmp_path, sample_log_every=1)
    observer.on_run_start({})
    try:
        for step in range(5):
            observer.on_step(_event(step))
            observer.on_eval(EvalEvent(step, {"loss": float(step)}))
            observer.record_samples(
                step, (_example(f"e-{step}"),), SignalResult(float(step))
            )
        old_events, old_samples = _events(tmp_path), _sample_rows(tmp_path)
        replacements = _watch_replaces(monkeypatch)
        observer.rewind(completed_steps)
        assert _events(tmp_path) == [
            row for row in old_events if row["step"] < completed_steps
        ]
        assert _sample_rows(tmp_path) == [
            row for row in old_samples if row["step"] < completed_steps
        ]
        if completed_steps < 5:
            for name in ("events.jsonl", "samples.parquet"):
                assert any(
                    dst.name == name and src.name.endswith(".tmp")
                    for src, dst in replacements
                )
        # Rewind must leave the live writer attached to the replaced file.
        observer.on_step(_event(completed_steps))
        observer.record_samples(completed_steps, (_example("new"),), SignalResult(7.0))
        steps = [
            row["step"] for row in _events(tmp_path) if row["event_type"] == "step"
        ]
        assert steps == list(range(completed_steps + 1))
        assert _sample_rows(tmp_path)[-1]["example_id"] == "new"
    finally:
        observer.on_run_end({})
    _assert_no_tmp(tmp_path)


@pytest.mark.parametrize("completed_steps", [0, 1, 2])
def test_samples_plain_nullable_text_preserves_payload_through_rewind(
    tmp_path: Path, completed_steps: int
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from litl.core.observers import JsonlObserver

    payloads: list[dict[str, Any]] = [
        {"text": "héllo 世界 🌱\nsecond line", "token_ids": [1, 2, 3]},
        {"text": "", "values": (1, 2)},
        {"messages": [{"role": "user", "content": "keep this payload"}]},
        {"text": None},
        {"text": 42},
        {"text": b"bytes are not plain text"},
    ]
    examples = tuple(
        Example(f"text-{index}", payload, Provenance("test", index))
        for index, payload in enumerate(payloads)
    )
    expected_text = [payloads[0]["text"], "", None, None, None, None]
    observer = JsonlObserver(tmp_path, sample_log_every=1)
    observer.on_run_start({})
    try:
        for step in range(2):
            observer.record_samples(step, examples, SignalResult(0.5))
        table = pq.read_table(tmp_path / "samples.parquet")
        assert "text" in table.column_names, "samples.parquet needs a plain text column"
        assert table.schema.field("text").type == pa.string()
        assert table.schema.field("text").nullable
        assert table.column("text").to_pylist() == expected_text * 2
        original_rows = table.to_pylist()
        for row, example in zip(original_rows, examples * 2, strict=True):
            assert row["payload"] == dumps_plain(example.payload)
            assert loads_plain(row["payload"]) == example.payload

        observer.rewind(completed_steps)
        retained = pq.read_table(tmp_path / "samples.parquet")
        assert retained.schema == table.schema
        assert retained.to_pylist() == [
            row for row in original_rows if row["step"] < completed_steps
        ]
        observer.record_samples(completed_steps, examples, SignalResult(0.75))
        appended = pq.read_table(tmp_path / "samples.parquet").to_pylist()
        assert appended[: len(retained)] == retained.to_pylist()
        assert [row["text"] for row in appended[-len(examples) :]] == expected_text
        assert [row["payload"] for row in appended[-len(examples) :]] == [
            dumps_plain(example.payload) for example in examples
        ]
    finally:
        observer.on_run_end({})
    _assert_no_tmp(tmp_path)


class MockConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _assert_driver_caller() -> None:
    """The operation's immediate caller must belong to the loop module."""
    frame = inspect.currentframe()
    try:
        assert frame is not None and frame.f_back is not None
        caller = frame.f_back.f_back
        assert caller is not None
        assert caller.f_globals["__name__"] == "litl.core.loop", (
            f"Driver-owned operation called from {caller.f_globals['__name__']}"
        )
    finally:
        del frame


def _random_draw() -> float:
    value = random.random() + float(np.random.random())
    if importlib.util.find_spec("torch") is not None:
        torch = importlib.import_module("torch")
        value += float(torch.rand((), device="cpu").item())
    return value


def _seed_rng(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if importlib.util.find_spec("torch") is not None:
        importlib.import_module("torch").manual_seed(seed)


class TracedStore(ExampleStore):
    def __init__(self, root: Path, trace: list[str]) -> None:
        super().__init__(root)
        self.trace = trace
        self.lookups: list[tuple[str, ...]] = []

    def get_by_ids(self, ids: Sequence[str]) -> tuple[Example, ...]:
        _assert_driver_caller()
        self.trace.append("get_by_ids")
        self.lookups.append(tuple(ids))
        return super().get_by_ids(ids)

    def put_batch(self, examples: Sequence[Example]) -> tuple[str, ...]:
        self.trace.append("put_batch")
        return super().put_batch(examples)


class MockSource:
    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.CONDITIONABLE}
    )
    config_schema: ClassVar[type[BaseModel]] = MockConfig

    def __init__(self, trace: list[str], clock: FakeClock) -> None:
        self.trace, self.clock = trace, clock
        self.weights = np.array([0.25, -0.5], dtype=np.float64)
        self.cursor = 0
        self.flops: float | None = 12.0
        self.generated: list[tuple[Example, ...]] = []
        self.restores = 0

    def generate(self, spec: GenerationSpec, *, seed: int) -> GenerationResult:
        _assert_driver_caller()
        self.trace.append("generate")
        self.clock.advance(0.125)
        rng = np.random.default_rng(seed)
        examples = tuple(
            Example(
                f"{spec.id}-{self.cursor}-{i}",
                {
                    "text": f"sample {i}",
                    "features": (self.weights + rng.random(2)).tolist(),
                },
                Provenance("mock", seed),
            )
            for i in range(spec.n)
        )
        self.cursor += spec.n
        self.generated.append(examples)
        return GenerationResult(examples, generated_tokens=8, flops=self.flops)

    def state_dict(self) -> dict[str, Any]:
        # Weights deliberately live only in the trainable source snapshot.
        return {"cursor": self.cursor}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.cursor = state["cursor"]
        self.restores += 1
        _random_draw()  # The driver must restore RNG states after every slot.


class MockTrainableSource(MockSource):
    capabilities: ClassVar[frozenset[Capability]] = frozenset({Capability.TRAINABLE})

    def __init__(self, trace: list[str], clock: FakeClock) -> None:
        super().__init__(trace, clock)
        self.updates: list[WeightUpdate] = []
        self.update_flops: float | None = 18.0
        self.snapshot_restores = 0

    def update_weights(self, update: WeightUpdate) -> UpdateResult:
        _assert_driver_caller()
        self.trace.append("update_weights")
        self.clock.advance(0.375)
        self.updates.append(deepcopy(update))
        self.weights += sum(update.advantages) * 0.01 + _random_draw() * 0.001
        return UpdateResult(self.update_flops, {"gain": float(sum(update.advantages))})

    def snapshot(self, output_dir: Path) -> CheckpointRef:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir / "source_weights.npy", self.weights, allow_pickle=False)
        return CheckpointRef(output_dir)

    def restore(self, checkpoint: CheckpointRef) -> None:
        self.weights = np.load(
            checkpoint.path / "source_weights.npy", allow_pickle=False
        )
        self.snapshot_restores += 1
        _random_draw()


class MockLearner:
    config_schema: ClassVar[type[BaseModel]] = MockConfig

    def __init__(self, trace: list[str], clock: FakeClock) -> None:
        self.trace, self.clock = trace, clock
        self.weights = np.array([1.0, -0.0], dtype=np.float64)
        self.flops: float | None = 30.0
        self.calls: list[dict[str, Any]] = []
        self.restores = 0
        self.completed_steps = 0

    def evaluate(self, examples: tuple[Example, ...]) -> Any:
        interfaces = importlib.import_module("litl.core.interfaces")
        result_type = getattr(interfaces, "EvalResult", None)
        assert result_type is not None, "EvalResult must be a core record"
        losses = tuple(float(self.weights[0]) for _ in examples)
        return result_type(loss=losses[0], per_example_losses=losses, flops=0.0)

    def probe(
        self,
        examples: tuple[Example, ...],
        *,
        eval_batches: dict[str, Any],
        request: ArtifactRequest,
        steps: int,
        seed: int,
        optimizer_init: Any,
    ) -> ProbeArtifacts:
        _assert_driver_caller()
        weights, control = self.weights.copy(), self.state_dict()
        try:
            result = self._update(
                examples,
                eval_batches=eval_batches,
                request=request,
                steps=steps,
                seed=seed,
                verb="probe",
            )
            self.calls[-1]["optimizer_init"] = optimizer_init
            return result
        finally:
            self.weights = weights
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
        _assert_driver_caller()
        return self._update(
            examples,
            eval_batches=eval_batches,
            request=request,
            steps=steps,
            seed=seed,
            verb="train_step",
        )

    def _update(
        self,
        examples: tuple[Example, ...],
        *,
        eval_batches: dict[str, Any],
        request: ArtifactRequest,
        steps: int,
        seed: int,
        verb: str,
    ) -> ProbeArtifacts:
        self.trace.append(verb)
        self.clock.advance(0.5)
        self.calls.append(
            deepcopy(
                {
                    "verb": verb,
                    "examples": examples,
                    "eval_batches": eval_batches,
                    "request": request,
                    "steps": steps,
                    "seed": seed,
                }
            )
        )
        before = float(self.weights[0])
        increment = sum(float(item.payload["features"][0]) for item in examples) * 0.001
        self.weights += increment + _random_draw() * 0.01
        self.completed_steps += steps
        return ProbeArtifacts(
            pre_eval_losses=_group_losses(eval_batches, before)
            if request.pre_eval_losses
            else {},
            post_eval_losses=_group_losses(eval_batches, float(self.weights[0]))
            if request.post_eval_losses
            else {},
            train_loss_curve=(before, float(self.weights[0]))
            if request.train_loss_curve
            else (),
            flops=self.flops,
            learner_steps=steps,
        )

    def state_dict(self) -> dict[str, Any]:
        return {"completed_steps": self.completed_steps}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.completed_steps = state["completed_steps"]

    def snapshot(self, output_dir: Path) -> CheckpointRef:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir / "learner_weights.npy", self.weights, allow_pickle=False)
        (output_dir / "control.json").write_text(json.dumps(self.state_dict()))
        return CheckpointRef(output_dir)

    def restore(self, checkpoint: CheckpointRef) -> None:
        self.weights = np.load(
            checkpoint.path / "learner_weights.npy", allow_pickle=False
        )
        self.load_state_dict(json.loads((checkpoint.path / "control.json").read_text()))
        self.restores += 1
        _random_draw()


class MockSignal:
    config_schema: ClassVar[type[BaseModel]] = MockConfig

    def __init__(self, trace: list[str]) -> None:
        self.trace = trace
        self.results: list[SignalResult] = []
        self.contexts: list[LoopContext] = []

    def artifact_request(self) -> ArtifactRequest:
        return ArtifactRequest(
            pre_eval_losses=True, post_eval_losses=True, train_loss_curve=True
        )

    def compute(self, artifacts: ProbeArtifacts, ctx: LoopContext) -> SignalResult:
        self.trace.append("compute")
        self.contexts.append(ctx)
        value = artifacts.train_loss_curve[-1] - artifacts.train_loss_curve[0]
        result = SignalResult(
            value, {"gain": value}, {"curve": list(artifacts.train_loss_curve)}
        )
        self.results.append(result)
        return result


class InjectedCrash(RuntimeError):
    """Deliberately interrupt between completed steps."""


class MockOptimizer:
    config_schema: ClassVar[type[BaseModel]] = MockConfig
    required_capabilities: ClassVar[frozenset[Capability]] = frozenset()

    def __init__(
        self, trace: list[str], *, update: bool = True, crash_at: int | None = None
    ) -> None:
        self.trace, self.update, self.crash_at = trace, update, crash_at
        self.buffer: tuple[str, ...] = ("seed",)
        self.count = 0
        self.reward = 0.0
        self.contexts: list[LoopContext] = []
        self.tells: list[tuple[GenerationSpec, tuple[str, ...], SignalResult]] = []
        self.restores = 0

    def ask(self, ctx: LoopContext) -> GenerationSpec:
        if ctx.step == self.crash_at:
            raise InjectedCrash(f"interrupted before step {ctx.step}")
        self.trace.append("ask")
        self.contexts.append(ctx)
        return cast(
            GenerationSpec,
            _api("GenerationSpec")(
                f"spec-{ctx.step}",
                n=2,
                evals={
                    "buffer": _api("EvalRequest")(
                        batches=(self.buffer,) if self.buffer else ()
                    )
                },
                conditioning={"step": ctx.step},
            ),
        )

    def tell(
        self, spec: GenerationSpec, generated_ids: tuple[str, ...], signal: SignalResult
    ) -> UpdateDirective | None:
        self.trace.append("tell")
        self.tells.append((spec, generated_ids, signal))
        self.buffer = generated_ids
        self.count += 1
        self.reward += signal.value
        if not self.update:
            return None
        # Reverse order and distinct advantages detect incorrectly resolved IDs.
        return UpdateDirective(
            tuple(reversed(generated_ids)),
            (signal.value, -2 * signal.value),
            {"spec": spec.id},
        )

    def state_dict(self) -> dict[str, Any]:
        return {"buffer": list(self.buffer), "count": self.count, "reward": self.reward}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.buffer = tuple(state["buffer"])
        self.count, self.reward = state["count"], state["reward"]
        self.restores += 1
        _random_draw()


class RecordingObserver:
    config_schema: ClassVar[type[BaseModel]] = MockConfig

    def __init__(self, trace: list[str]) -> None:
        self.trace = trace
        self.starts: list[dict[str, Any]] = []
        self.ends: list[dict[str, Any]] = []
        self.events: list[StepEvent] = []

    def on_run_start(self, manifest: dict[str, Any]) -> None:
        self.trace.append("on_run_start")
        self.starts.append(deepcopy(manifest))

    def on_step(self, event: StepEvent) -> None:
        self.trace.append("on_step")
        self.events.append(deepcopy(event))

    def on_eval(self, event: EvalEvent) -> None:
        pass

    def on_run_end(self, summary: dict[str, Any]) -> None:
        self.trace.append("on_run_end")
        self.ends.append(deepcopy(summary))


@dataclass
class Harness:
    driver: Any
    source: MockSource
    learner: MockLearner
    signal: MockSignal
    optimizer: MockOptimizer
    store: TracedStore
    budget: Any
    observer: RecordingObserver
    trace: list[str]
    root: Path
    jsonl: Any


def _harness(
    root: Path,
    *,
    config: BudgetConfig | None = None,
    trainable: bool = True,
    update: bool = True,
    crash_at: int | None = None,
    extra_observers: Sequence[Observer] = (),
    sample_every: int | None = 1,
    checkpoint_every: int = 3,
    clock: FakeClock | None = None,
) -> Harness:
    # Runtime-only imports keep collection independent of unimplemented modules.
    loop = importlib.import_module("litl.core.loop")
    budgets = importlib.import_module("litl.core.budget")
    observers = importlib.import_module("litl.core.observers")
    config = config if config is not None else BudgetConfig(max_steps=6)
    clock = clock if clock is not None else FakeClock()
    trace: list[str] = []
    source = (MockTrainableSource if trainable else MockSource)(trace, clock)
    learner = MockLearner(trace, clock)
    signal = MockSignal(trace)
    optimizer = MockOptimizer(trace, update=update, crash_at=crash_at)
    store = TracedStore(root / "store", trace)
    if not store.has_id("seed"):
        ExampleStore.put_batch(store, (_example(),))
    budget = budgets.ComputeBudgetTracker(config, clock=clock)
    recorder = RecordingObserver(trace)
    jsonl = observers.JsonlObserver(root, sample_log_every=sample_every)
    recipe = RecipeConfig(
        name="step-six-test",
        loop=LoopConfig.model_validate(
            {
                "probe_steps": 2,
                "checkpoint_every": checkpoint_every,
                "sample_log_every": sample_every,
                "seed": 17,
            }
        ),
        budget=config,
        source=SlotConfig(type="mock-source"),
        learner=SlotConfig(type="mock-learner"),
        signal=SlotConfig(type="mock-signal"),
        optimizer=SlotConfig(type="mock-optimizer"),
    )
    driver = loop.LoopDriver(
        recipe=recipe,
        source=source,
        learner=learner,
        signal=signal,
        optimizer=optimizer,
        store=store,
        cache=ContentAddressedCache(root / "cache"),
        budget=budget,
        run_dir=root,
        observers=(jsonl, recorder, *extra_observers),
        eval_batches={"fixed": ((_example("fixed"),),)},
        clock=clock,
    )
    return Harness(
        driver,
        source,
        learner,
        signal,
        optimizer,
        store,
        budget,
        recorder,
        trace,
        root,
        jsonl,
    )


def _store_contents(store: ExampleStore) -> str:
    ids = sorted(store.state_dict()["ids"])
    # Test inspection explicitly bypasses the driver-only spy, not its storage.
    examples = ExampleStore.get_by_ids(store, ids)
    return dumps_plain([asdict(item) for item in examples], canonical=True)


def _set_learner_plan(harness: Harness, mode: str) -> None:
    data = harness.driver.recipe.model_dump(mode="json")
    data["loop"]["learner_plan"] = mode
    harness.driver.recipe = RecipeConfig.model_validate(data)


def _step_lines(root: Path) -> list[bytes]:
    return [
        line
        for line in (root / "events.jsonl").read_bytes().splitlines()
        if json.loads(line)["event_type"] == "step"
    ]


@pytest.mark.parametrize("plan", ["rollback", "persistent", "measure_then_persist"])
def test_missing_signal_eval_keys_fail_before_learner_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plan: str
) -> None:
    from litl.signals.epiplexity import EpiplexitySignal, EpiplexitySignalConfig

    harness = _harness(tmp_path, config=BudgetConfig(max_steps=1))
    _set_learner_plan(harness, plan)
    config = EpiplexitySignalConfig(eval_keys=("buffr",))
    harness.driver.signal = EpiplexitySignal(config)
    data = harness.driver.recipe.model_dump()
    data["signal"] = {"type": "epiplexity", "params": config.model_dump()}
    harness.driver.recipe = RecipeConfig.model_validate(data)
    # Keep the mock's unintended training path backend-free on the red baseline.
    monkeypatch.setattr(sys.modules[__name__], "_random_draw", lambda: 0.0)
    before_weights = harness.learner.weights.copy()
    with pytest.raises(RecipeValidationError) as error:
        harness.driver.run()
    message = str(error.value)
    for key in ("buffr", "buffer", "fixed"):
        assert key in message
    assert harness.learner.calls == []
    np.testing.assert_array_equal(harness.learner.weights, before_weights)
    assert harness.budget.steps == 0
    assert harness.optimizer.tells == []
    assert harness.observer.events == []


@pytest.mark.parametrize("interrupt_at", [0, 3])
def test_keyboard_interrupt_preserves_last_committed_checkpoint_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt_at: int
) -> None:
    harness = _harness(tmp_path, checkpoint_every=2)
    original_ask = harness.optimizer.ask
    files_at_interrupt: dict[str, bytes] = {}

    def interrupt(ctx: LoopContext) -> GenerationSpec:
        if ctx.step == interrupt_at:
            files_at_interrupt.update(_run_files(tmp_path))
            raise KeyboardInterrupt
        return original_ask(ctx)

    monkeypatch.setattr(harness.optimizer, "ask", interrupt)
    with pytest.raises(KeyboardInterrupt):
        harness.driver.run()
    expected_checkpoint = (
        None if interrupt_at == 0 else tmp_path / "checkpoints" / "step_000002"
    )
    assert harness.driver.last_checkpoint == expected_checkpoint
    assert harness.budget.steps == interrupt_at
    assert len(harness.observer.ends) == 1
    assert harness.observer.ends[0]["completed_steps"] == interrupt_at
    assert harness.observer.ends[0]["last_checkpoint"] == expected_checkpoint
    assert _run_files(tmp_path) == files_at_interrupt
    if expected_checkpoint is not None:
        state = json.loads((expected_checkpoint / "state.json").read_text())
        assert state["completed_steps"] == 2
    _assert_no_tmp(tmp_path)


def test_six_step_order_ownership_accounting_and_atomic_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = _harness(tmp_path)
    replacements = _watch_replaces(monkeypatch)
    manifest = {"name": "ownership", "seed": 17, "nested": {"values": [1, 2]}}
    original = deepcopy(manifest)
    summary = harness.driver.run(manifest=manifest)
    per_step = [
        "ask",
        "get_by_ids",
        "generate",
        "put_batch",
        "train_step",
        "compute",
        "tell",
        "get_by_ids",
        "update_weights",
        "on_step",
    ]
    assert harness.trace == ["on_run_start", *(per_step * 6), "on_run_end"]
    assert manifest == original
    assert harness.observer.starts == [manifest]
    assert harness.observer.ends == [asdict(summary)]
    assert summary.completed_steps == 6
    assert summary.stop_reason == harness.budget.exhaustion_reason()
    assert summary.total_flops == 360.0
    assert summary.source_gen_flops == 72.0
    assert summary.source_train_flops == 108.0
    assert summary.learner_flops == 180.0
    assert summary.generated_tokens == 48
    assert summary.learner_steps == 12
    assert summary.wall_clock_seconds == 6.0
    assert summary.last_checkpoint == tmp_path / "checkpoints" / "step_000006"
    assert isinstance(harness.source, MockTrainableSource)
    assert isinstance(harness.source, TrainableSource)
    assert len(harness.store) == 13
    for step, (call, tell, event, update) in enumerate(
        zip(
            harness.learner.calls,
            harness.optimizer.tells,
            harness.observer.events,
            harness.source.updates,
            strict=True,
        )
    ):
        spec, ids, signal = tell
        assert harness.optimizer.contexts[step].step == step
        assert harness.signal.contexts[step] == harness.optimizer.contexts[step]
        assert call["examples"] == harness.source.generated[step]
        assert call["steps"] == 2
        assert call["request"] == harness.signal.artifact_request()
        assert call["eval_batches"]["fixed"] == ((_example("fixed"),),)
        assert (
            tuple(item.id for item in call["eval_batches"]["buffer"][0])
            == _evals(spec)["buffer"].batches[0]
        )
        assert harness.store.lookups[2 * step] == _evals(spec)["buffer"].batches[0]
        assert harness.store.lookups[2 * step + 1] == tuple(reversed(ids))
        assert tuple(item.id for item in update.examples) == tuple(reversed(ids))
        assert update.advantages == (signal.value, -2 * signal.value)
        assert update.metadata == {"spec": spec.id}
        assert event.step == step and event.spec_id == spec.id
        assert event.generated_ids == ids and event.signal == signal
        assert (
            event.source_gen_flops,
            event.source_train_flops,
            event.learner_flops,
        ) == (12.0, 18.0, 30.0)
        assert (event.generated_tokens, event.learner_steps) == (8, 2)
    checkpoints = [
        (src, dst) for src, dst in replacements if dst.name.startswith("step_")
    ]
    assert [dst.name for _, dst in checkpoints] == ["step_000003", "step_000006"]
    assert all(src.name.endswith(".tmp") for src, _ in checkpoints)
    for _, checkpoint in checkpoints:
        state = json.loads((checkpoint / "state.json").read_text())
        assert isinstance(state["trajectory_key"], str) and state["trajectory_key"]
    assert len(_sample_rows(tmp_path)) == 12
    _assert_no_tmp(tmp_path)


def test_run_summary_is_frozen_dataclass_with_public_fields(tmp_path: Path) -> None:
    loop = importlib.import_module("litl.core.loop")
    harness = _harness(tmp_path, config=BudgetConfig(max_steps=1))
    summary = harness.driver.run()
    assert isinstance(summary, loop.RunSummary) and is_dataclass(type(summary))
    assert {field.name for field in fields(summary)} == {
        "completed_steps",
        "stop_reason",
        "total_flops",
        "source_gen_flops",
        "source_train_flops",
        "learner_flops",
        "generated_tokens",
        "learner_steps",
        "wall_clock_seconds",
        "last_checkpoint",
    }
    assert summary.last_checkpoint is None
    with pytest.raises(FrozenInstanceError):
        summary.completed_steps = 99


@pytest.mark.parametrize("trainable", [True, False])
def test_no_directive_skips_update_and_reports_zero_training(
    tmp_path: Path, trainable: bool
) -> None:
    harness = _harness(
        tmp_path, trainable=trainable, update=False, config=BudgetConfig(max_steps=2)
    )
    summary = harness.driver.run()
    assert "update_weights" not in harness.trace
    assert (
        harness.source.weights.tobytes()
        == np.array([0.25, -0.5], dtype=np.float64).tobytes()
    )
    assert summary.source_train_flops == 0.0
    assert summary.total_flops == 84.0
    assert len(harness.store.lookups) == 2  # Evaluation resolution only.
    assert all(event.source_train_flops == 0.0 for event in harness.observer.events)
    assert all(row["source_train_flops"] == 0.0 for row in _events(tmp_path))
    assert all(event.optimizer_metrics == {} for event in harness.observer.events)
    assert all(row["optimizer_metrics"] == {} for row in _events(tmp_path))


def test_optimizer_metrics_forward_only_finite_scalar_floats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = _harness(tmp_path, config=BudgetConfig(max_steps=1))
    expected = {
        "baseline": 1.25,
        "advantage": -0.5,
        "buffer_size": 2.0,
        "negative_zero": -0.0,
    }
    metadata: dict[str, Any] = expected | {
        "integer": 2,
        "boolean": True,
        "text": "2.0",
        "missing": None,
        "sequence": [2.0],
        "mapping": {"value": 2.0},
        "numpy_scalar": np.float32(2.0),
        "array": np.array([2.0]),
    }
    original_metadata = dumps_plain(metadata, canonical=True)
    original_tell = harness.optimizer.tell

    def tell(
        spec: GenerationSpec, generated_ids: tuple[str, ...], signal: SignalResult
    ) -> UpdateDirective:
        directive = original_tell(spec, generated_ids, signal)
        assert directive is not None
        return UpdateDirective(directive.example_ids, directive.advantages, metadata)

    monkeypatch.setattr(harness.optimizer, "tell", tell)
    assert harness.driver.run().completed_steps == 1
    event = harness.observer.events[0]
    assert event.optimizer_metrics == expected
    assert all(type(value) is float for value in event.optimizer_metrics.values())
    assert event.optimizer_metrics["negative_zero"].hex() == (-0.0).hex()
    assert _events(tmp_path)[0]["optimizer_metrics"] == expected
    assert dumps_plain(metadata, canonical=True) == original_metadata
    assert isinstance(harness.source, MockTrainableSource)
    assert (
        dumps_plain(harness.source.updates[0].metadata, canonical=True)
        == original_metadata
    )


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"integer": 2, "boolean": True, "text": "2.0", "missing": None},
    ],
)
def test_optimizer_metrics_are_empty_without_finite_float_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metadata: dict[str, Any]
) -> None:
    harness = _harness(tmp_path, config=BudgetConfig(max_steps=1))
    original_tell = harness.optimizer.tell

    def tell(
        spec: GenerationSpec, generated_ids: tuple[str, ...], signal: SignalResult
    ) -> UpdateDirective:
        directive = original_tell(spec, generated_ids, signal)
        assert directive is not None
        return UpdateDirective(directive.example_ids, directive.advantages, metadata)

    monkeypatch.setattr(harness.optimizer, "tell", tell)
    assert harness.driver.run().completed_steps == 1
    assert harness.observer.events[0].optimizer_metrics == {}
    assert _events(tmp_path)[0]["optimizer_metrics"] == {}


@pytest.mark.parametrize(
    "metadata,message",
    [
        ({"valid": 1.0, "bad": float("nan")}, "finite"),
        ({"valid": 1.0, "bad": float("inf")}, "finite"),
        ({"valid": 1.0, "bad": -float("inf")}, "finite"),
        ({"valid": 1.0, 1: 2.0}, "string"),
        ({"valid": 1.0, None: 2.0}, "string"),
        ({"valid": 1.0, ("metric",): 2.0}, "string"),
    ],
    ids=["nan", "positive-inf", "negative-inf", "int-key", "none-key", "tuple-key"],
)
def test_invalid_optimizer_metric_metadata_fails_before_source_update_or_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    metadata: dict[Any, Any],
    message: str,
) -> None:
    # Any keys deliberately exercise malformed third-party directive metadata.
    harness = _harness(tmp_path, config=BudgetConfig(max_steps=1))
    original_tell = harness.optimizer.tell

    def tell(
        spec: GenerationSpec, generated_ids: tuple[str, ...], signal: SignalResult
    ) -> UpdateDirective:
        directive = original_tell(spec, generated_ids, signal)
        assert directive is not None
        return UpdateDirective(directive.example_ids, directive.advantages, metadata)

    monkeypatch.setattr(harness.optimizer, "tell", tell)
    with pytest.raises(ValueError, match=message):
        harness.driver.run()
    assert isinstance(harness.source, MockTrainableSource)
    assert harness.source.updates == []
    assert "update_weights" not in harness.trace
    assert harness.observer.events == []
    assert len(harness.observer.starts) == len(harness.observer.ends) == 1
    if (tmp_path / "events.jsonl").exists():
        assert _events(tmp_path) == []


def test_directive_to_nontrainable_source_fails_and_ends_observers(
    tmp_path: Path,
) -> None:
    harness = _harness(tmp_path, trainable=False)
    assert not isinstance(harness.source, TrainableSource)
    with pytest.raises(
        CapabilityMismatchError, match="(?i)(trainable|capabilit|update)"
    ):
        harness.driver.run(manifest={"test": "bad-directive"})
    assert len(harness.observer.starts) == len(harness.observer.ends) == 1
    assert harness.observer.events == []


@pytest.mark.parametrize(
    "config,steps,total",
    [
        (BudgetConfig(max_total_flops=125.0), 3, 180.0),
        (BudgetConfig(max_total_flops=120.0), 2, 120.0),
        (BudgetConfig(max_wall_clock_seconds=2.5), 3, 180.0),
    ],
)
def test_loop_budget_stops_exactly_at_crossing(
    tmp_path: Path, config: BudgetConfig, steps: int, total: float
) -> None:
    harness = _harness(tmp_path, config=config)
    summary = harness.driver.run()
    assert summary.completed_steps == steps
    assert summary.total_flops == total
    assert summary.stop_reason == harness.budget.exhaustion_reason()
    assert len(harness.source.generated) == len(harness.observer.events) == steps


@pytest.mark.parametrize("slot", ["generation", "training", "learner"])
@pytest.mark.parametrize("capped", [False, True])
def test_loop_unknown_flops_are_null_or_loud_failure(
    tmp_path: Path, slot: str, capped: bool
) -> None:
    config = (
        BudgetConfig(max_total_flops=100.0) if capped else BudgetConfig(max_steps=2)
    )
    harness = _harness(tmp_path, config=config)
    assert isinstance(harness.source, MockTrainableSource)
    if slot == "generation":
        harness.source.flops = None
        event_field = "source_gen_flops"
    elif slot == "training":
        harness.source.update_flops = None
        event_field = "source_train_flops"
    else:
        harness.learner.flops = None
        event_field = "learner_flops"
    if capped:
        with pytest.raises(RecipeValidationError, match="(?i)(flops|unknown)"):
            harness.driver.run()
    else:
        summary = harness.driver.run()
        assert summary.completed_steps == 2
        assert summary.total_flops is None
        assert getattr(summary, event_field) is None
        assert len(_events(tmp_path)) == 2
        assert all(row[event_field] is None for row in _events(tmp_path))
    assert len(harness.observer.ends) == 1


@pytest.mark.parametrize("stage", ["ask", "train_step", "compute", "tell", "on_step"])
def test_on_run_end_finally_on_step_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    harness = _harness(tmp_path)
    targets = {
        "ask": harness.optimizer,
        "train_step": harness.learner,
        "compute": harness.signal,
        "tell": harness.optimizer,
        "on_step": harness.observer,
    }

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise InjectedCrash(f"failure in {stage}")

    monkeypatch.setattr(targets[stage], stage, fail)
    with pytest.raises(InjectedCrash, match=stage):
        harness.driver.run()
    assert len(harness.observer.starts) == len(harness.observer.ends) == 1
    assert harness.trace[-1] == "on_run_end"


@pytest.mark.usefixtures("deterministic_cpu")
def test_extra_observer_cannot_change_training_or_examples(tmp_path: Path) -> None:
    baseline = _harness(tmp_path / "baseline")
    _seed_rng(123)
    baseline.driver.run()
    extra = RecordingObserver([])
    observed = _harness(tmp_path / "observed", extra_observers=(extra,))
    _seed_rng(123)
    observed.driver.run()
    assert observed.source.weights.tobytes() == baseline.source.weights.tobytes()
    assert observed.learner.weights.tobytes() == baseline.learner.weights.tobytes()
    assert observed.signal.results == baseline.signal.results
    assert observed.source.generated == baseline.source.generated
    assert observed.optimizer.state_dict() == baseline.optimizer.state_dict()
    assert _store_contents(observed.store) == _store_contents(baseline.store)
    assert _step_lines(observed.root) == _step_lines(baseline.root)
    assert extra.events == observed.observer.events
    assert len(extra.starts) == len(extra.ends) == 1


@pytest.mark.usefixtures("deterministic_cpu")
@pytest.mark.parametrize(
    "crash_at", [3, 4], ids=["checkpoint-interrupt", "unclean-future-step"]
)
@pytest.mark.parametrize("plan", ["persistent", "measure_then_persist"])
def test_bit_exact_cpu_checkpoint_resume_and_rewind(
    tmp_path: Path, crash_at: int, plan: str
) -> None:
    reference = _harness(tmp_path / "reference")
    _set_learner_plan(reference, plan)
    _seed_rng(391)
    reference_summary = reference.driver.run(manifest={"seed": 17})
    interrupted = _harness(tmp_path / "resumed", crash_at=crash_at)
    _set_learner_plan(interrupted, plan)
    _seed_rng(391)
    with pytest.raises(InjectedCrash, match=f"step {crash_at}"):
        interrupted.driver.run(manifest={"seed": 17})
    checkpoint = interrupted.root / "checkpoints" / "step_000003"
    assert checkpoint.is_dir()
    assert not (interrupted.root / "checkpoints" / "step_000006").exists()
    assert len(_step_lines(interrupted.root)) == crash_at
    assert len(_sample_rows(interrupted.root)) == 2 * crash_at
    saved = json.loads((checkpoint / "state.json").read_text())
    assert saved["version"] == 2
    assert saved["completed_steps"] == 3
    reference_saved = json.loads(
        (reference.root / "checkpoints" / "step_000003" / "state.json").read_text()
    )
    assert saved["trajectory_key"] == reference_saved["trajectory_key"]
    # New slot objects and a different time/RNG origin rule out in-memory restore.
    resumed = _harness(interrupted.root, clock=FakeClock(90_000.0))
    _set_learner_plan(resumed, plan)
    _seed_rng(999)
    summary = resumed.driver.run(resume_from=checkpoint, manifest={"seed": 17})
    assert [ctx.step for ctx in resumed.optimizer.contexts] == [3, 4, 5]
    assert isinstance(resumed.source, MockTrainableSource)
    assert resumed.source.restores == resumed.source.snapshot_restores == 1
    assert resumed.learner.restores == resumed.optimizer.restores == 1
    assert resumed.source.weights.tobytes() == reference.source.weights.tobytes()
    assert resumed.learner.weights.tobytes() == reference.learner.weights.tobytes()
    assert resumed.source.state_dict() == reference.source.state_dict()
    assert dumps_plain(resumed.optimizer.state_dict(), canonical=True) == dumps_plain(
        reference.optimizer.state_dict(), canonical=True
    )
    assert _store_contents(resumed.store) == _store_contents(reference.store)
    assert len(resumed.store) == len(reference.store) == 13
    assert _step_lines(resumed.root) == _step_lines(reference.root)
    assert [
        row["step"] for row in _events(resumed.root) if row["event_type"] == "step"
    ] == list(range(6))
    assert dumps_plain(_sample_rows(resumed.root), canonical=True) == dumps_plain(
        _sample_rows(reference.root), canonical=True
    )
    assert asdict(summary) | {"last_checkpoint": None} == asdict(reference_summary) | {
        "last_checkpoint": None
    }
    assert summary.last_checkpoint == resumed.root / "checkpoints" / "step_000006"
    final = json.loads((summary.last_checkpoint / "state.json").read_text())
    reference_final = json.loads(
        (reference_summary.last_checkpoint / "state.json").read_text()
    )
    assert final["trajectory_key"] == reference_final["trajectory_key"]
    _assert_no_tmp(resumed.root)


@pytest.mark.parametrize("interval", [None, 2])
def test_driver_calls_sample_logging_only_when_due(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interval: int | None
) -> None:
    harness = _harness(tmp_path, sample_every=interval)
    calls: list[tuple[int, tuple[Example, ...], SignalResult]] = []
    real_record = harness.jsonl.record_samples

    def record(step: int, examples: Sequence[Example], signal: SignalResult) -> None:
        calls.append((step, tuple(examples), signal))
        real_record(step, examples, signal)

    monkeypatch.setattr(harness.jsonl, "record_samples", record)
    harness.driver.run()
    due_steps = [] if interval is None else [1, 3, 5]
    assert [step for step, _, _ in calls] == due_steps
    for step, examples, signal in calls:
        assert examples == harness.source.generated[step]
        assert signal == harness.signal.results[step]
    if interval is None:
        assert not (tmp_path / "samples.parquet").exists()
    else:
        assert [row["step"] for row in _sample_rows(tmp_path)] == [1, 1, 3, 3, 5, 5]


@pytest.mark.parametrize(
    "deterministic,present", [(True, True), (True, False), (False, True)]
)
def test_generation_cache_requires_determinism_and_live_store_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deterministic: bool, present: bool
) -> None:
    harness = _harness(tmp_path, update=False, config=BudgetConfig(max_steps=1))
    cached_examples = tuple(
        Example(f"cached-{i}", {"features": [0.25, 0.5]}, Provenance("cached", 17))
        for i in range(2)
    )
    cached_ids = tuple(item.id for item in cached_examples)
    if present:
        ExampleStore.put_batch(harness.store, cached_examples)
    cached = CachedGeneration(cached_ids, generated_tokens=8, flops=12.0)
    lookups: list[str] = []

    def get_generation(
        self: ContentAddressedCache, key: str, *, is_deterministic: bool = True
    ) -> CachedGeneration | None:
        lookups.append(key)
        return cached if is_deterministic else None

    monkeypatch.setattr(ContentAddressedCache, "get_generation", get_generation)
    if not deterministic:
        monkeypatch.setattr(harness.source, "is_deterministic", False, raising=False)
    # The True branch deliberately leaves the optional plugin flag absent.
    harness.driver.run()
    if deterministic and present:
        assert lookups
        assert harness.source.generated == []
        assert harness.learner.calls[0]["examples"] == cached_examples
        assert harness.observer.events[0].generated_ids == cached_ids
        assert len(harness.store) == 3  # Cache hits must not reinsert existing IDs.
    else:
        assert len(harness.source.generated) == 1
        assert harness.learner.calls[0]["examples"] == harness.source.generated[0]
        assert harness.observer.events[0].generated_ids != cached_ids


@pytest.mark.usefixtures("deterministic_cpu")
def test_source_updates_invalidate_shared_cache_with_stateless_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class SnapshotOnlySource(MockTrainableSource):
        def generate(self, spec: GenerationSpec, *, seed: int) -> GenerationResult:
            _assert_driver_caller()
            self.trace.append("generate")
            self.clock.advance(0.125)
            examples = tuple(
                Example(
                    f"{spec.id}-{self.weights.tobytes().hex()}-{i}",
                    {"features": self.weights.tolist()},
                    Provenance("mock", seed),
                )
                for i in range(spec.n)
            )
            # Cursor/state_dict stay unchanged; weights live only in snapshots.
            self.generated.append(examples)
            return GenerationResult(examples, generated_tokens=8, flops=12.0)

    class FixedArtifactsLearner(MockLearner):
        def probe(
            self,
            examples: tuple[Example, ...],
            *,
            eval_batches: dict[str, Any],
            request: ArtifactRequest,
            steps: int,
            seed: int,
            optimizer_init: Any,
        ) -> ProbeArtifacts:
            self.trace.append("probe")
            self.clock.advance(0.5)
            return ProbeArtifacts(
                train_loss_curve=(2.0, 1.0), flops=30.0, learner_steps=steps
            )

    def configure(harness: Harness, shared: Harness | None = None) -> None:
        _set_learner_plan(harness, "rollback")
        harness.source = SnapshotOnlySource(harness.trace, harness.source.clock)
        harness.learner = FixedArtifactsLearner(harness.trace, harness.learner.clock)
        harness.driver.source = harness.source
        harness.driver.learner = harness.learner
        if shared is not None:
            harness.store = TracedStore(shared.store.root_dir, harness.trace)
            harness.driver.store = harness.store
            harness.driver.cache = ContentAddressedCache(shared.driver.cache.root_dir)

    lookups: list[tuple[str, CachedGeneration | None]] = []
    real_get = ContentAddressedCache.get_generation

    def get_generation(
        self: ContentAddressedCache, key: str, *, is_deterministic: bool = True
    ) -> CachedGeneration | None:
        cached = real_get(self, key, is_deterministic=is_deterministic)
        lookups.append((key, cached))
        return cached

    monkeypatch.setattr(ContentAddressedCache, "get_generation", get_generation)
    baseline = _harness(
        tmp_path / "baseline", update=False, config=BudgetConfig(max_steps=2)
    )
    configure(baseline)
    baseline.driver.run()
    baseline_keys = [key for key, _ in lookups]
    assert len(baseline_keys) == 2
    assert baseline.driver.source_trajectory_key is None
    assert baseline.driver.trajectory_key is None

    trained = _harness(
        tmp_path / "trained",
        config=BudgetConfig(max_steps=2),
        checkpoint_every=1,
        crash_at=1,
    )
    configure(trained, shared=baseline)
    with pytest.raises(InjectedCrash, match="step 1"):
        trained.driver.run()
    assert lookups[-1][0] == baseline_keys[0]
    assert lookups[-1][1] is not None  # Real cache reuse before the first update.
    assert trained.source.generated == []
    assert trained.source.state_dict() == baseline.source.state_dict()
    assert trained.source.weights.tobytes() != baseline.source.weights.tobytes()
    checkpoint = trained.root / "checkpoints" / "step_000001"
    saved = json.loads((checkpoint / "state.json").read_text())
    source_key = trained.driver.source_trajectory_key
    assert isinstance(source_key, str) and source_key
    assert saved["source_trajectory_key"] == source_key
    assert saved["trajectory_key"] is None

    resumed = _harness(
        trained.root, config=BudgetConfig(max_steps=2), checkpoint_every=1
    )
    configure(resumed, shared=baseline)
    assert resumed.driver.cache is not trained.driver.cache
    assert resumed.driver.cache.root_dir == trained.driver.cache.root_dir
    # Stale examples are live, ruling out a miss caused by missing store IDs.
    assert all(resumed.store.has_id(item.id) for item in baseline.source.generated[1])
    real_ask = resumed.optimizer.ask
    restored_keys: list[str] = []

    def ask(ctx: LoopContext) -> GenerationSpec:
        assert resumed.driver.source_trajectory_key == source_key
        assert resumed.driver.trajectory_key is None
        restored_keys.append(resumed.driver.source_trajectory_key)
        return real_ask(ctx)

    monkeypatch.setattr(resumed.optimizer, "ask", ask)
    summary = resumed.driver.run(resume_from=checkpoint)
    assert restored_keys == [source_key]
    assert len(lookups) == 4
    assert lookups[-1][0] != baseline_keys[1]
    assert lookups[-1][1] is None
    assert len(resumed.source.generated) == 1
    assert resumed.source.generated[0] != baseline.source.generated[1]
    assert resumed.driver.source_trajectory_key != source_key
    assert summary.last_checkpoint is not None
    final = json.loads((summary.last_checkpoint / "state.json").read_text())
    assert final["source_trajectory_key"] == resumed.driver.source_trajectory_key
    _assert_no_tmp(trained.root)


@pytest.mark.parametrize("invalid_key", [7, ["invalid"]])
def test_resume_rejects_invalid_source_trajectory_key(
    tmp_path: Path, invalid_key: Any
) -> None:
    harness = _harness(tmp_path, config=BudgetConfig(max_steps=1), checkpoint_every=1)
    summary = harness.driver.run()
    checkpoint = summary.last_checkpoint
    assert checkpoint is not None
    state_path = checkpoint / "state.json"
    state = json.loads(state_path.read_text())
    state["source_trajectory_key"] = invalid_key
    state_path.write_text(json.dumps(state))
    resumed = _harness(tmp_path, config=BudgetConfig(max_steps=2), checkpoint_every=1)
    with pytest.raises(RecipeValidationError, match="source_trajectory_key"):
        resumed.driver.run(resume_from=checkpoint)
    assert resumed.source.restores == resumed.learner.restores == 0


def test_generation_cache_replays_cursor_across_warm_run(tmp_path: Path) -> None:
    harness = _harness(tmp_path, trainable=False, update=False)
    specs = [GenerationSpec(f"cursor-{step}", n=2) for step in range(3)]
    first = [harness.driver._generate(spec, 17) for spec in specs]
    assert harness.source.cursor == 6
    harness.source.cursor = 0
    second = [harness.driver._generate(spec, 17) for spec in specs]
    assert second == first
    assert harness.source.cursor == 6
    assert len(harness.source.generated) == 3
    assert harness.source.restores == 3
    states = [
        loads_plain(path.read_text())["post_source_state"]
        for path in (tmp_path / "cache").glob("generation-*.json")
    ]
    assert sorted(state["cursor"] for state in states) == [2, 4, 6]


def test_generation_hit_copies_post_source_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = _harness(tmp_path, trainable=False, update=False)
    state: dict[str, Any] = {"cursor": 1, "nested": [2]}
    cached = CachedGeneration(("seed",), 0, 0.0, post_source_state=state)

    def hit(key: str, *, is_deterministic: bool = True) -> CachedGeneration:
        return cached

    def restore(value: dict[str, Any]) -> None:
        harness.source.cursor = value["cursor"]
        value["nested"].append(99)

    monkeypatch.setattr(harness.driver.cache, "get_generation", hit)
    monkeypatch.setattr(harness.source, "load_state_dict", restore)
    harness.driver._generate(GenerationSpec("hit", 1), 17)
    assert state == {"cursor": 1, "nested": [2]}
    assert harness.source.cursor == 1


class DefaultScaleConfig(MockConfig):
    scale: float = 1.0


class ChangedScaleConfig(MockConfig):
    scale: float = 7.0


def test_direct_driver_resolves_defaults_in_generation_and_probe_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = _harness(tmp_path, trainable=False, update=False)
    generation_keys: list[str] = []
    probe_keys: list[str] = []

    def miss_generation(
        key: str, *, is_deterministic: bool = True
    ) -> CachedGeneration | None:
        generation_keys.append(key)
        return None

    def miss_probe(key: str, *, is_deterministic: bool = True) -> ProbeArtifacts | None:
        probe_keys.append(key)
        return None

    monkeypatch.setattr(harness.driver.cache, "get_generation", miss_generation)
    monkeypatch.setattr(harness.driver.cache, "get_probe", miss_probe)
    _set_learner_plan(harness, "rollback")
    fingerprints = []
    for schema in (DefaultScaleConfig, ChangedScaleConfig):
        monkeypatch.setattr(type(harness.source), "config_schema", schema)
        monkeypatch.setattr(type(harness.learner), "config_schema", schema)
        # A new empty store prevents ID collisions while keeping cache inputs fixed.
        harness.driver.store = ExampleStore(tmp_path / schema.__name__)
        harness.source.cursor = 0
        harness.driver._generate(GenerationSpec("defaults", 1), 17)
        harness.driver._probe(
            (Example("fixed", {"features": [0.25, 0.5]}, Provenance("fixed", 17)),),
            {},
            17,
            ArtifactRequest(),
        )
        resolved = harness.driver._resolved_recipe()
        assert resolved.source.params == {"scale": schema().model_dump()["scale"]}
        fingerprints.append(resolved.resume_fingerprint())
    assert generation_keys[0] != generation_keys[1]
    assert probe_keys[0] != probe_keys[1]
    assert fingerprints[0] != fingerprints[1]
    assert harness.driver.recipe.source.params == {}
    assert harness.driver.recipe.learner.params == {}


def _run_files(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize("field", ["seed", "source", "learner", "signal", "optimizer"])
def test_resume_rejects_nonbudget_changes_without_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    first = _harness(tmp_path, config=BudgetConfig(max_steps=1), checkpoint_every=1)
    checkpoint = first.driver.run().last_checkpoint
    assert checkpoint is not None
    resumed = _harness(tmp_path, config=BudgetConfig(max_steps=2), checkpoint_every=1)
    if field == "seed":
        data = resumed.driver.recipe.model_dump()
        data["loop"]["seed"] += 1
        resumed.driver.recipe = RecipeConfig.model_validate(data)
    else:
        # Changed *defaults*, with the input recipe and plugin version unchanged.
        monkeypatch.setattr(
            type(getattr(resumed.driver, field)), "config_schema", ChangedScaleConfig
        )
    before = _run_files(tmp_path)
    source_state = deepcopy(resumed.source.state_dict())
    optimizer_state = deepcopy(resumed.optimizer.state_dict())
    budget = deepcopy(resumed.budget.state_dict())
    for operation in (resumed.driver.preflight_resume, resumed.driver._load_checkpoint):
        with pytest.raises(RecipeValidationError, match="non-budget.*new run"):
            operation(checkpoint)
        assert _run_files(tmp_path) == before
        assert resumed.source.state_dict() == source_state
        assert resumed.optimizer.state_dict() == optimizer_state
        assert resumed.budget.state_dict() == budget
        assert resumed.source.restores == resumed.learner.restores == 0
        assert resumed.observer.starts == resumed.observer.ends == []


def test_resume_budget_extension_preserves_identity(tmp_path: Path) -> None:
    first = _harness(tmp_path, config=BudgetConfig(max_steps=1), checkpoint_every=1)
    checkpoint = first.driver.run().last_checkpoint
    assert checkpoint is not None
    state = json.loads((checkpoint / "state.json").read_text())
    resolved = first.driver._resolved_recipe()
    assert state["recipe_fingerprint"] == resolved.resume_fingerprint()
    assert state["recipe_canonical_hash"] == resolved.canonical_hash()
    resumed = _harness(tmp_path, config=BudgetConfig(max_steps=2), checkpoint_every=1)
    before = _run_files(tmp_path)
    rng = dumps_plain((random.getstate(), np.random.get_state()))
    resumed.driver.preflight_resume(checkpoint)
    assert _run_files(tmp_path) == before
    assert rng == dumps_plain((random.getstate(), np.random.get_state()))
    assert resumed.driver.run(resume_from=checkpoint).completed_steps == 2
    assert resumed.driver.last_checkpoint is not None
    final = json.loads((resumed.driver.last_checkpoint / "state.json").read_text())
    assert final["recipe_fingerprint"] == state["recipe_fingerprint"]
    assert final["recipe_canonical_hash"] != state["recipe_canonical_hash"]


def test_resume_future_checkpoints_rejected_before_rewind(tmp_path: Path) -> None:
    first = _harness(tmp_path, config=BudgetConfig(max_steps=3), checkpoint_every=1)
    first.driver.run()
    # Staging directories are not completed checkpoints and should not be listed.
    (tmp_path / "checkpoints" / "step_000004.tmp").mkdir()
    resumed = _harness(tmp_path, config=BudgetConfig(max_steps=4), checkpoint_every=1)
    before = _run_files(tmp_path)
    with pytest.raises(RecipeValidationError, match="step_000002, step_000003"):
        resumed.driver.run(resume_from=tmp_path / "checkpoints" / "step_000001")
    assert _run_files(tmp_path) == before
    assert resumed.budget.steps == 0
    assert resumed.source.restores == resumed.learner.restores == 0
    assert resumed.observer.starts == resumed.observer.ends == []
    resumed.driver.preflight_resume(tmp_path / "checkpoints" / "step_000003")


def test_resume_preflight_requires_owning_store_without_creating_output(
    tmp_path: Path,
) -> None:
    first = _harness(
        tmp_path / "owner", config=BudgetConfig(max_steps=1), checkpoint_every=1
    )
    checkpoint = first.driver.run().last_checkpoint
    assert checkpoint is not None
    other = tmp_path / "other"
    first.driver.run_dir = other
    first.driver.store = ExampleStore(other / "store", initialize=False)
    before = _run_files(tmp_path)
    with pytest.raises(RecipeValidationError, match="owning run directory's store"):
        first.driver.run(resume_from=checkpoint)
    assert not other.exists()
    assert _run_files(tmp_path) == before


@pytest.mark.parametrize(
    "damage,match",
    [
        ("json", "Invalid checkpoint"),
        ("fingerprint", "recipe_fingerprint"),
        ("canonical_hash", "recipe_canonical_hash"),
        ("budget", "budget steps"),
        ("source_state", "source_state"),
        ("rng", "RNG"),
        ("torch_rng", "Torch RNG"),
        ("torch_missing", "install torch to resume"),
        ("snapshot", "Missing slot checkpoint"),
        ("source_capability", "trainable source"),
        ("shard", "owning run directory's store"),
    ],
)
def test_resume_preflight_validates_checkpoint_without_side_effects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str, match: str
) -> None:
    first = _harness(tmp_path, config=BudgetConfig(max_steps=1), checkpoint_every=1)
    checkpoint = first.driver.run().last_checkpoint
    assert checkpoint is not None
    resumed = _harness(tmp_path, config=BudgetConfig(max_steps=2), checkpoint_every=1)
    state_path = checkpoint / "state.json"
    state = json.loads(state_path.read_text())
    if damage == "fingerprint":
        del state["recipe_fingerprint"]
    elif damage == "canonical_hash":
        state["recipe_canonical_hash"] = "invalid"
    elif damage == "budget":
        state["budget"]["steps"] += 1
    elif damage == "source_state":
        state["source_state"] = dumps_plain([])
    elif damage == "rng":
        state["rng"] = dumps_plain({})
    elif damage == "torch_rng":
        rng = loads_plain(state["rng"])
        rng["torch"] = [1, 2]
        state["rng"] = dumps_plain(rng)
    elif damage == "torch_missing":
        rng = loads_plain(state["rng"])
        rng["torch"] = np.zeros(16, dtype=np.uint8)
        state["rng"] = dumps_plain(rng)
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    elif damage == "snapshot":
        state["learner_snapshot"]["path"] = "absent"
    elif damage == "source_capability":
        state["source_snapshot"] = None
    elif damage == "shard":
        location = next(iter(state["store"]["ids"].values()))
        location["shard"] = "absent.parquet"
    state_path.write_text("{" if damage == "json" else json.dumps(state))
    before = _run_files(tmp_path)
    with pytest.raises(RecipeValidationError, match=match):
        resumed.driver._load_checkpoint(checkpoint)
    assert _run_files(tmp_path) == before
    assert resumed.budget.steps == 0
    assert resumed.source.restores == resumed.learner.restores == 0
    assert resumed.observer.starts == resumed.observer.ends == []


@pytest.mark.parametrize(
    "mode,deterministic",
    [
        ("rollback", True),
        ("rollback", False),
        ("persistent", True),
    ],
)
def test_probe_cache_only_shortcuts_deterministic_stateless_learners(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    deterministic: bool,
) -> None:
    harness = _harness(tmp_path, update=False, config=BudgetConfig(max_steps=1))
    cached = ProbeArtifacts(train_loss_curve=(4.0, 3.0), flops=30.0, learner_steps=2)
    lookups: list[str] = []

    def get_probe(
        self: ContentAddressedCache, key: str, *, is_deterministic: bool = True
    ) -> ProbeArtifacts | None:
        lookups.append(key)
        return cached if is_deterministic else None

    monkeypatch.setattr(ContentAddressedCache, "get_probe", get_probe)
    _set_learner_plan(harness, mode)
    if not deterministic:
        monkeypatch.setattr(harness.learner, "is_deterministic", False, raising=False)
    harness.driver.run()
    if mode == "rollback" and deterministic:
        assert lookups
        assert harness.learner.calls == []
        assert harness.signal.results[0].value == -1.0
    else:
        assert len(harness.learner.calls) == 1
        assert harness.learner.calls[0]["verb"] == (
            "train_step" if mode == "persistent" else "probe"
        )
        assert harness.signal.results[0].value != -1.0
    if mode == "persistent":
        assert lookups == [], "Stateful execution must never consult probe artifacts"


@pytest.mark.parametrize("plan", ["persistent", "measure_then_persist"])
def test_persistent_trajectory_chains_every_step_and_is_checkpointed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plan: str
) -> None:
    loop = importlib.import_module("litl.core.loop")
    cache_module = importlib.import_module("litl.core.cache")
    harness = _harness(tmp_path)
    _set_learner_plan(harness, plan)
    source_config_hash = loop._hash(
        harness.driver.recipe.source.model_dump(mode="json")
    )
    original = cache_module.chain_trajectory_key
    calls: dict[str, list[tuple[str | None, str]]] = {
        "trajectory_key": [],
        "source_trajectory_key": [],
    }

    def chain(prev_key: str | None, **kwargs: Any) -> str:
        key: str = original(prev_key, **kwargs)
        field = (
            "source_trajectory_key"
            if kwargs["learner_config_hash"] == source_config_hash
            else "trajectory_key"
        )
        calls[field].append((prev_key, key))
        return key

    monkeypatch.setattr(cache_module, "chain_trajectory_key", chain)
    for name, value in tuple(vars(loop).items()):
        if value is original:
            monkeypatch.setattr(loop, name, chain)
    harness.driver.run()
    for field, chain_calls in calls.items():
        assert len(chain_calls) == 6
        assert len({key for _, key in chain_calls}) == 6
        assert chain_calls[0][0] is None
        for index in range(1, 6):
            assert chain_calls[index][0] == chain_calls[index - 1][1]
        for completed in (3, 6):
            checkpoint = (
                tmp_path / "checkpoints" / f"step_{completed:06d}" / "state.json"
            )
            assert (
                json.loads(checkpoint.read_text())[field]
                == chain_calls[completed - 1][1]
            )


def test_failed_snapshot_cleans_staging_and_ends_observers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = _harness(tmp_path)

    def fail_snapshot(output_dir: Path) -> CheckpointRef:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "partial.bin").write_bytes(b"incomplete")
        raise InjectedCrash("source snapshot failed")

    monkeypatch.setattr(harness.source, "snapshot", fail_snapshot)
    with pytest.raises(InjectedCrash, match="snapshot"):
        harness.driver.run()
    assert not (tmp_path / "checkpoints" / "step_000003").exists()
    assert len(harness.observer.ends) == 1
    _assert_no_tmp(tmp_path)


@pytest.mark.parametrize("missing_from", ["evaluation", "directive"])
def test_missing_store_ids_fail_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing_from: str
) -> None:
    harness = _harness(tmp_path)
    if missing_from == "evaluation":
        harness.optimizer.buffer = ("missing",)
    else:

        def tell(
            spec: GenerationSpec, generated_ids: tuple[str, ...], signal: SignalResult
        ) -> UpdateDirective:
            return UpdateDirective(("missing",), (1.0,))

        monkeypatch.setattr(harness.optimizer, "tell", tell)
    with pytest.raises(KeyError, match="missing"):
        harness.driver.run()
    assert "update_weights" not in harness.trace
    assert len(harness.observer.ends) == 1


@pytest.mark.parametrize(
    "module", ["litl.core.budget", "litl.core.observers", "litl.core.loop"]
)
def test_fresh_import_does_not_import_torch(module: str) -> None:
    # Deliberately fail here for absent modules, rather than hide a subprocess error.
    importlib.import_module(module)
    script = f"""
import importlib
import importlib.abc
import sys

class NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise AssertionError('Core import attempted to import ' + fullname)
        return None

sys.meta_path.insert(0, NoTorch())
importlib.import_module({module!r})
assert not any(name == 'torch' or name.startswith('torch.') for name in sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("mode", ["rollback", "persistent"])
def test_explicit_verbs_route_repeated_inputs_and_persistent_probe_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    harness = _harness(tmp_path, update=False, trainable=False)
    _set_learner_plan(harness, mode)
    assert not hasattr(harness.learner, "mode")
    batch = (Example("routing", {"features": [0.25, 0.5]}, Provenance("mock", 17)),)
    request = harness.signal.artifact_request()
    before = harness.learner.weights.tobytes()
    original_update = harness.learner._update

    def update_with_flops(*args: Any, **kwargs: Any) -> ProbeArtifacts:
        result = replace(
            original_update(*args, **kwargs), train_flops=24.0, eval_flops=6.0
        )
        assert isinstance(result, ProbeArtifacts)
        return result

    monkeypatch.setattr(harness.learner, "_update", update_with_flops)

    if mode == "persistent":

        def forbidden(*args: Any, **kwargs: Any) -> Any:
            pytest.fail("Stateful train_step must neither read nor write probe cache")

        monkeypatch.setattr(ContentAddressedCache, "get_probe", forbidden)
        monkeypatch.setattr(ContentAddressedCache, "put_probe", forbidden)
        monkeypatch.setattr(harness.learner, "probe", forbidden)
    else:

        def forbidden_train(*args: Any, **kwargs: Any) -> Any:
            pytest.fail("Stateless routing must only call probe")

        monkeypatch.setattr(harness.learner, "train_step", forbidden_train)

    first = harness.driver._probe(batch, {"fixed": (batch,)}, 17, request)
    after_first = harness.learner.weights.tobytes()
    # Reopen the real disk cache, ensuring stateless reuse survives a new instance.
    harness.driver.cache = ContentAddressedCache(harness.driver.cache.root_dir)
    second = harness.driver._probe(batch, {"fixed": (batch,)}, 17, request)
    assert asdict(first)["train_flops"] == asdict(second)["train_flops"] == 24.0
    assert asdict(first)["eval_flops"] == asdict(second)["eval_flops"] == 6.0
    if mode == "persistent":
        assert [call["verb"] for call in harness.learner.calls] == ["train_step"] * 2
        assert before != after_first != harness.learner.weights.tobytes()
        assert harness.learner.completed_steps == 4
        assert first != second
        assert not list((tmp_path / "cache").glob("probe-*.json"))
    else:
        assert [call["verb"] for call in harness.learner.calls] == ["probe"]
        assert before == after_first == harness.learner.weights.tobytes()
        assert harness.learner.completed_steps == 0
        assert first == second
        assert list((tmp_path / "cache").glob("probe-*.json"))
    assert harness.learner.calls[0] == {
        "verb": "train_step" if mode == "persistent" else "probe",
        "examples": batch,
        "eval_batches": {"fixed": (batch,)},
        "request": request,
        "steps": 2,
        "seed": 17,
        **(
            {"optimizer_init": _api("RollbackOptimizerInit").CARRY}
            if mode == "rollback"
            else {}
        ),
    }


@pytest.mark.parametrize("initial_mode", ["rollback", "persistent"])
def test_resume_mode_switch_rejected_at_preflight_without_side_effects(
    tmp_path: Path,
    initial_mode: str,
) -> None:
    first = _harness(tmp_path, config=BudgetConfig(max_steps=1), checkpoint_every=1)
    _set_learner_plan(first, initial_mode)
    checkpoint = first.driver.run().last_checkpoint
    assert checkpoint is not None
    resumed = _harness(tmp_path, config=BudgetConfig(max_steps=2), checkpoint_every=1)
    next_mode = "rollback" if initial_mode == "persistent" else "persistent"
    _set_learner_plan(resumed, next_mode)
    before_files = _run_files(tmp_path)
    before_weights = resumed.learner.weights.tobytes()
    before_control = deepcopy(resumed.learner.state_dict())
    before_budget = deepcopy(resumed.budget.state_dict())
    before_rng = dumps_plain((random.getstate(), np.random.get_state()))
    for operation in (resumed.driver.preflight_resume, resumed.driver._load_checkpoint):
        with pytest.raises(RecipeValidationError, match="non-budget.*new run"):
            operation(checkpoint)
        assert _run_files(tmp_path) == before_files
        assert resumed.learner.weights.tobytes() == before_weights
        assert resumed.learner.state_dict() == before_control
        assert resumed.budget.state_dict() == before_budget
        assert dumps_plain((random.getstate(), np.random.get_state())) == before_rng
        assert resumed.source.restores == resumed.learner.restores == 0
        assert resumed.optimizer.restores == 0
        assert resumed.observer.starts == resumed.observer.ends == []


@pytest.mark.parametrize("mode", ["rollback", "persistent"])
def test_known_model_flops_do_not_mask_unknown_hook_total_under_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    harness = _harness(
        tmp_path,
        update=False,
        config=BudgetConfig(max_steps=1, max_total_flops=1000.0),
    )
    _set_learner_plan(harness, mode)
    records = importlib.import_module("litl.core.interfaces")
    result = records.ProbeArtifacts(
        train_loss_curve=(2.0, 1.0),
        train_flops=30.0,
        eval_flops=12.0,
        flops=None,
        learner_steps=2,
        hook_results={"trace": 1.0},
    )
    verb = "train_step" if mode == "persistent" else "probe"
    monkeypatch.setattr(harness.learner, verb, lambda *args, **kwargs: result)
    before = deepcopy(harness.budget.state_dict())
    with pytest.raises(RecipeValidationError, match="[Uu]nknown|FLOPs"):
        harness.driver.run()
    after = harness.budget.state_dict()
    # Generation consumed real time; rejected compute must leave counters intact.
    assert {k: v for k, v in after.items() if k != "wall_clock_seconds"} == {
        k: v for k, v in before.items() if k != "wall_clock_seconds"
    }
    assert harness.observer.events == []


@pytest.mark.parametrize("include_generated", [False, True])
def test_grouped_eval_resolution_preserves_boundaries_and_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    include_generated: bool,
) -> None:
    harness = _harness(tmp_path, update=False, config=BudgetConfig(max_steps=2))
    stored = tuple(_example(name) for name in ("a", "b", "c"))
    ExampleStore.put_batch(harness.store, stored)
    spec = _api("GenerationSpec")(
        "grouped",
        2,
        evals={
            "buffer": _api("EvalRequest")(
                batches=(("b", "a"), ("c",)),
                include_generated=include_generated,
            ),
            "empty": _api("EvalRequest")(),
        },
    )
    original_spec, fixed = deepcopy(spec), deepcopy(harness.driver.eval_batches)
    monkeypatch.setattr(harness.optimizer, "ask", lambda ctx: spec)
    harness.driver.run()
    assert len(harness.learner.calls) == 2
    for call, generated in zip(
        harness.learner.calls, harness.source.generated, strict=True
    ):
        expected: tuple[tuple[Example, ...], ...] = (
            (stored[1], stored[0]),
            (stored[2],),
        )
        if include_generated:
            expected += (generated,)
        assert call["eval_batches"] == {**fixed, "buffer": expected, "empty": ()}
    assert spec == original_spec
    assert harness.driver.eval_batches == fixed


def test_fixed_and_requested_eval_key_collision_fails_loudly(
    tmp_path: Path,
) -> None:
    harness = _harness(tmp_path, update=False, config=BudgetConfig(max_steps=1))
    harness.driver.eval_batches["buffer"] = ((_example("fixed-buffer"),),)
    fixed = deepcopy(harness.driver.eval_batches)
    with pytest.raises(
        ValueError,
        match="buffer",
    ):
        harness.driver.run()
    assert harness.driver.eval_batches == fixed
    assert harness.learner.calls == []
    assert harness.observer.events == []


@pytest.mark.parametrize("plan", ["rollback", "persistent", "measure_then_persist"])
@pytest.mark.parametrize("optimizer_init", ["carry", "fresh"])
@pytest.mark.parametrize(
    "measure_flops,update_flops", [(11.0, 23.0), (None, 23.0), (11.0, None)]
)
def test_learner_plan_routes_measurement_update_and_flat_accounting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plan: str,
    optimizer_init: str,
    measure_flops: float | None,
    update_flops: float | None,
) -> None:
    harness = _harness(tmp_path, update=False, config=BudgetConfig(max_steps=1))
    _set_learner_plan(harness, plan)
    data = harness.driver.recipe.model_dump(mode="json")
    data["loop"]["rollback_optimizer"] = optimizer_init
    harness.driver.recipe = RecipeConfig.model_validate(data)
    batch_loss = _api("BatchLoss")
    measure: ProbeArtifacts = _api("ProbeArtifacts")(
        pre_eval_losses={"buffer": (batch_loss(6.0, 2),)},
        post_eval_losses={"buffer": (batch_loss(2.0, 2),)},
        train_loss_curve=(4.0, 2.0),
        learner_steps=2,
        flops=measure_flops,
    )
    update: ProbeArtifacts = _api("ProbeArtifacts")(
        train_loss_curve=(100.0, 101.0) if plan == "persistent" else (),
        learner_steps=2,
        flops=update_flops,
    )
    calls: list[tuple[str, tuple[Example, ...], dict[str, Any]]] = []
    received: list[ProbeArtifacts] = []
    request = ArtifactRequest(
        pre_eval_losses=True,
        post_eval_losses=True,
        train_loss_curve=True,
        hooks=(_api("HookSpec")("measurement", "1", "test", lambda: None),),
    )
    monkeypatch.setattr(harness.signal, "artifact_request", lambda: request)

    def probe(examples: tuple[Example, ...], **kwargs: Any) -> ProbeArtifacts:
        calls.append(("probe", examples, kwargs))
        return measure

    def train(examples: tuple[Example, ...], **kwargs: Any) -> ProbeArtifacts:
        calls.append(("train_step", examples, kwargs))
        return update

    def compute(artifacts: ProbeArtifacts, ctx: LoopContext) -> SignalResult:
        received.append(artifacts)
        return SignalResult(7.0)

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("Persistent learner plans must bypass probe cache reads and writes")

    monkeypatch.setattr(harness.learner, "probe", probe)
    monkeypatch.setattr(harness.learner, "train_step", train)
    monkeypatch.setattr(harness.signal, "compute", compute)
    if plan != "rollback":
        monkeypatch.setattr(ContentAddressedCache, "get_probe", forbidden)
        monkeypatch.setattr(ContentAddressedCache, "put_probe", forbidden)
    summary = harness.driver.run()
    expected_verbs = {
        "rollback": ["probe"],
        "persistent": ["train_step"],
        "measure_then_persist": ["probe", "train_step"],
    }[plan]
    assert [verb for verb, _, _ in calls] == expected_verbs
    for _, examples, kwargs in calls:
        assert examples == harness.source.generated[0]
        assert kwargs["steps"] == 2
    assert calls[0][2]["eval_batches"] == {
        **harness.driver.eval_batches,
        "buffer": ((_example(),),),
    }
    assert calls[0][2]["request"] == harness.signal.artifact_request()
    if plan != "persistent":
        assert calls[0][2]["optimizer_init"] is _api("RollbackOptimizerInit")(
            optimizer_init
        )
    if plan == "measure_then_persist":
        assert calls[1][2]["eval_batches"] == {}
        assert calls[1][2]["request"] == ArtifactRequest()
        assert calls[0][2]["seed"] != calls[1][2]["seed"]
        assert "optimizer_init" not in calls[1][2]
    chosen = update if plan == "persistent" else measure
    assert received == [chosen]
    event = harness.observer.events[0]
    data = asdict(event)
    assert event.schema_version == 2
    assert data["measure_learner_flops"] == (
        0.0 if plan == "persistent" else measure_flops
    )
    assert data["update_learner_flops"] == (0.0 if plan == "rollback" else update_flops)
    assert data["persistent_learner_steps"] == (0 if plan == "rollback" else 2)
    assert (
        event.learner_steps
        == summary.learner_steps
        == (4 if plan == "measure_then_persist" else 2)
    )
    if plan == "measure_then_persist":
        total = (
            None
            if measure_flops is None or update_flops is None
            else measure_flops + update_flops
        )
    else:
        total = chosen.flops
    assert event.learner_flops == summary.learner_flops == total
    assert event.pre_eval_losses == chosen.pre_eval_losses
    assert event.post_eval_losses == chosen.post_eval_losses
    assert (harness.driver.trajectory_key is None) == (plan == "rollback")


def test_rollback_optimizer_init_changes_probe_cache_key(tmp_path: Path) -> None:
    harness = _harness(tmp_path, update=False)
    _set_learner_plan(harness, "rollback")
    examples = (Example("cache", {"features": [0.25]}, Provenance("mock", 17)),)
    request = harness.signal.artifact_request()
    for initialization, expected_calls in (
        ("carry", 1),
        ("carry", 1),
        ("fresh", 2),
        ("fresh", 2),
    ):
        data = harness.driver.recipe.model_dump(mode="json")
        data["loop"]["rollback_optimizer"] = initialization
        harness.driver.recipe = RecipeConfig.model_validate(data)
        harness.driver._probe(examples, {"fixed": (examples,)}, 17, request)
        harness.driver.cache = ContentAddressedCache(harness.driver.cache.root_dir)
        assert len(harness.learner.calls) == expected_calls
    assert [call["optimizer_init"].value for call in harness.learner.calls] == [
        "carry",
        "fresh",
    ]
    assert len(list((tmp_path / "cache").glob("probe-*.json"))) == 2


@pytest.mark.parametrize(
    "field,before,after",
    [
        ("learner_plan", "persistent", "measure_then_persist"),
        ("learner_plan", "measure_then_persist", "rollback"),
        ("learner_plan", "rollback", "persistent"),
        ("rollback_optimizer", "carry", "fresh"),
        ("rollback_optimizer", "fresh", "carry"),
    ],
)
def test_checkpoint_v2_rejects_plan_and_optimizer_changes_without_side_effects(
    tmp_path: Path,
    field: str,
    before: str,
    after: str,
) -> None:
    first = _harness(tmp_path, config=BudgetConfig(max_steps=1), checkpoint_every=1)
    data = first.driver.recipe.model_dump(mode="json")
    data["loop"][field] = before
    first.driver.recipe = RecipeConfig.model_validate(data)
    checkpoint = first.driver.run().last_checkpoint
    assert checkpoint is not None
    assert json.loads((checkpoint / "state.json").read_text())["version"] == 2
    resumed = _harness(tmp_path, config=BudgetConfig(max_steps=2), checkpoint_every=1)
    data = resumed.driver.recipe.model_dump(mode="json")
    data["loop"][field] = after
    resumed.driver.recipe = RecipeConfig.model_validate(data)
    files = _run_files(tmp_path)
    state = dumps_plain(
        (
            resumed.learner.weights,
            resumed.learner.state_dict(),
            resumed.source.state_dict(),
            resumed.optimizer.state_dict(),
            resumed.budget.state_dict(),
            random.getstate(),
            np.random.get_state(),
        )
    )
    with pytest.raises(RecipeValidationError, match="non-budget.*new run"):
        resumed.driver.preflight_resume(checkpoint)
    assert _run_files(tmp_path) == files
    assert (
        dumps_plain(
            (
                resumed.learner.weights,
                resumed.learner.state_dict(),
                resumed.source.state_dict(),
                resumed.optimizer.state_dict(),
                resumed.budget.state_dict(),
                random.getstate(),
                np.random.get_state(),
            )
        )
        == state
    )
    assert (
        resumed.source.restores
        == resumed.learner.restores
        == resumed.optimizer.restores
        == 0
    )
    assert resumed.observer.starts == resumed.observer.ends == []


def test_group_boundaries_participate_in_rollback_cache_identity(
    tmp_path: Path,
) -> None:
    harness = _harness(tmp_path, update=False)
    _set_learner_plan(harness, "rollback")
    examples = tuple(
        Example(name, {"features": [0.25]}, Provenance("mock", 17))
        for name in ("a", "b")
    )
    request = harness.signal.artifact_request()
    for batches, expected_calls in (
        ((examples,), 1),
        ((examples[:1], examples[1:]), 2),
        ((examples[:1], examples[1:]), 2),
        ((examples,), 2),
    ):
        result = harness.driver._probe(examples, {"buffer": batches}, 17, request)
        assert len(result.pre_eval_losses["buffer"]) == len(batches)
        harness.driver.cache = ContentAddressedCache(harness.driver.cache.root_dir)
        assert len(harness.learner.calls) == expected_calls


def test_jsonl_step_v2_serializes_batch_records_and_split_accounting(
    tmp_path: Path,
) -> None:
    observer = importlib.import_module("litl.core.observers").JsonlObserver(tmp_path)
    batch_loss = _api("BatchLoss")
    event = _api("StepEvent")(
        0,
        "grouped",
        SignalResult(1.0),
        measure_learner_flops=12.0,
        update_learner_flops=None,
        learner_flops=None,
        learner_steps=4,
        persistent_learner_steps=2,
        pre_eval_losses={
            "buffer": (batch_loss(6.0, 2), batch_loss(9.0, 3)),
            "empty": (),
        },
        post_eval_losses={
            "buffer": (batch_loss(4.0, 2), batch_loss(6.0, 3)),
            "empty": (),
        },
    )
    observer.on_run_start({})
    try:
        observer.on_step(event)
        row = _events(tmp_path)[0]
        assert row["schema_version"] == 2
        assert row["measure_learner_flops"] == 12.0
        assert row["update_learner_flops"] is row["learner_flops"] is None
        assert row["learner_steps"] == 4 and row["persistent_learner_steps"] == 2
        assert row["pre_eval_losses"] == {
            "buffer": [
                {"loss_sum": 6.0, "n_tokens": 2},
                {"loss_sum": 9.0, "n_tokens": 3},
            ],
            "empty": [],
        }
        assert row["post_eval_losses"] == {
            "buffer": [
                {"loss_sum": 4.0, "n_tokens": 2},
                {"loss_sum": 6.0, "n_tokens": 3},
            ],
            "empty": [],
        }
    finally:
        observer.on_run_end({})


def test_driver_assigns_reproducible_64_bit_source_update_seeds(tmp_path: Path) -> None:
    sequences = []
    for name, recipe_seed in (("first", 17), ("repeat", 17), ("changed", 18)):
        harness = _harness(tmp_path / name, config=BudgetConfig(max_steps=3))
        data = harness.driver.recipe.model_dump(mode="json")
        data["loop"]["seed"] = recipe_seed
        harness.driver.recipe = RecipeConfig.model_validate(data)
        harness.driver.run()
        assert isinstance(harness.source, MockTrainableSource)
        seeds = [getattr(update, "seed", None) for update in harness.source.updates]
        assert len(seeds) == 3
        assert all(type(seed) is int and 0 <= seed < 2**64 for seed in seeds)
        assert len(set(seeds)) == 3
        sequences.append(seeds)
    assert sequences[0] == sequences[1]
    assert all(a != b for a, b in zip(sequences[0], sequences[2], strict=True))
    # (seed=17, step=1) and (seed=18, step=0) must not collapse to seed + step.
    assert sequences[0][1] != sequences[2][0]


def test_source_update_seed_survives_checkpoint_continuation(tmp_path: Path) -> None:
    reference = _harness(
        tmp_path / "reference", config=BudgetConfig(max_steps=3), checkpoint_every=1
    )
    reference.driver.run()
    interrupted = _harness(
        tmp_path / "resumed",
        config=BudgetConfig(max_steps=3),
        checkpoint_every=1,
        crash_at=1,
    )
    with pytest.raises(InjectedCrash):
        interrupted.driver.run()
    resumed = _harness(
        tmp_path / "resumed", config=BudgetConfig(max_steps=3), checkpoint_every=1
    )
    resumed.driver.run(resume_from=tmp_path / "resumed/checkpoints/step_000001")
    assert isinstance(reference.source, MockTrainableSource)
    assert isinstance(interrupted.source, MockTrainableSource)
    assert isinstance(resumed.source, MockTrainableSource)
    expected = [getattr(u, "seed", None) for u in reference.source.updates]
    actual = [
        getattr(u, "seed", None)
        for u in interrupted.source.updates + resumed.source.updates
    ]
    assert all(type(seed) is int for seed in expected)
    assert actual == expected


def test_frozengen_driver_reports_optimizer_metrics_without_source_update(
    tmp_path: Path,
) -> None:
    module = importlib.import_module("litl.optimizers.reinforce")
    harness = _harness(tmp_path, config=BudgetConfig(max_steps=3))
    params = {
        "batch_size": 2,
        "ema_decay": 0.5,
        "buffer_size": 3,
        "buffer_sample_size": 2,
        "frozengen": True,
    }
    harness.driver.optimizer = module.ReinforceOptimizer.from_config(
        module.ReinforceOptimizerConfig.model_validate(params)
    )
    data = harness.driver.recipe.model_dump(mode="json")
    data["optimizer"] = {"type": "reinforce", "params": params}
    harness.driver.recipe = RecipeConfig.model_validate(data)
    harness.driver.run()
    baseline = 0.0
    for index, event in enumerate(harness.observer.events):
        assert event.optimizer_metrics == {
            "baseline": baseline,
            "advantage": event.signal.value - baseline,
            "buffer_size": float(min(3, 2 * (index + 1))),
        }
        assert all(math.isfinite(v) for v in event.optimizer_metrics.values())
        assert event.source_train_flops == 0.0
        baseline = 0.5 * baseline + 0.5 * event.signal.value
    assert isinstance(harness.source, MockTrainableSource)
    assert harness.source.updates == []
    assert [row["optimizer_metrics"] for row in _events(tmp_path)] == [
        event.optimizer_metrics for event in harness.observer.events
    ]


@pytest.mark.parametrize("value", [2.0, float("nan"), float("inf"), -float("inf")])
def test_optional_metrics_hook_is_structural_and_validated_without_directive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    value: float,
) -> None:
    harness = _harness(tmp_path, update=False, config=BudgetConfig(max_steps=1))
    published = {"baseline": 0.0, "advantage": value, "buffer_size": 2.0}
    reads = []

    def metrics() -> dict[str, float]:
        # Driver must read after tell, without assuming any REINFORCE class/state.
        assert harness.optimizer.count == 1
        reads.append(deepcopy(harness.optimizer.state_dict()))
        return published

    monkeypatch.setattr(harness.optimizer, "last_metrics", metrics, raising=False)
    if math.isfinite(value):
        harness.driver.run()
        assert harness.observer.events[0].optimizer_metrics == published
        published["advantage"] = 999.0
        assert harness.observer.events[0].optimizer_metrics["advantage"] == 2.0
    else:
        with pytest.raises(ValueError, match="(?i)(finite|advantage|metric)"):
            harness.driver.run()
        assert harness.observer.events == []
    assert reads == [harness.optimizer.state_dict()]
    assert isinstance(harness.source, MockTrainableSource)
    assert harness.source.updates == []
