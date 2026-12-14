"""Offline Step 15 source adapters through the locked driver/evaluator contracts.

Seed replay is asserted for the deterministic stub, never promised for live vLLM.
No Trainer, CLI command, or corpus-scale Track B recipe is introduced by Step 15.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import random
import socket
import sys
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import replace
from importlib.machinery import ModuleSpec
from itertools import count
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, ClassVar, cast

import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict

from litl.core.budget import ComputeBudgetTracker
from litl.core.cache import ContentAddressedCache
from litl.core.config import BudgetConfig, LoopConfig, RecipeConfig, SlotConfig
from litl.core.interfaces import (
    ArtifactRequest,
    BatchLoss,
    CheckpointRef,
    EvalEvent,
    EvalResult,
    Example,
    Learner,
    LearnerPlan,
    ProbeArtifacts,
    RollbackOptimizerInit,
    Source,
    StepEvent,
)
from litl.core.loop import LoopDriver
from litl.core.store import ExampleStore, dumps_plain
from litl.optimizers.bandit import UCBBanditOptimizer, UCBBanditOptimizerConfig
from litl.signals.epiplexity import EpiplexitySignal, EpiplexitySignalConfig


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def deny_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Step 15 integration must never access the network")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket, "create_connection", deny_network)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        yield
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)


def _install_backend(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Use vLLM's request/completion shape without importing any neural backend."""
    calls: list[dict[str, Any]] = []

    class LLM:
        def __init__(self, model: str, **kwargs: Any) -> None:
            pass

        def generate(
            self, prompts: list[str], sampling_params: Any, **kwargs: Any
        ) -> list[SimpleNamespace]:
            calls.append({"prompts": list(prompts), **vars(sampling_params)})
            results: list[SimpleNamespace] = []
            index = 0
            for prompt in prompts:
                outputs = []
                for completion_index in range(getattr(sampling_params, "n", 1)):
                    tokens = [3, 4, 5] if index % 2 == 0 else [6, 7, 8, 9]
                    outputs.append(
                        SimpleNamespace(
                            index=completion_index,
                            text=" ".join(f"t{token}" for token in tokens),
                            token_ids=tokens,
                            finish_reason="stop",
                        )
                    )
                    index += 1
                results.append(
                    SimpleNamespace(
                        request_id=str(len(results)),
                        prompt=prompt,
                        prompt_token_ids=[11, 12],
                        outputs=outputs,
                        finished=True,
                    )
                )
            return results

    module = ModuleType("vllm")
    module.__spec__ = ModuleSpec("vllm", loader=None)
    module.__dict__.update(LLM=LLM, SamplingParams=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "vllm", module)
    return calls


def _source(model: Path) -> tuple[Source, dict[str, Any]]:
    # Missing Pass B modules fail in test bodies, allowing clean Pass A collection.
    module = importlib.import_module("litl.sources.vllm_source")
    model.mkdir(parents=True, exist_ok=True)
    config = module.VLLMSourceConfig(
        model=str(model),
        model_num_parameters=97,
        max_new_tokens=8,
        prompt_template="Question: {prompt}\nAnswer:",
    )
    source = module.VLLMSource.from_config(config)
    return cast(Source, source), cast(dict[str, Any], config.model_dump(mode="json"))


class _EmptyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class _Learner:
    config_schema: ClassVar[type[BaseModel]] = _EmptyConfig

    def __init__(self) -> None:
        self.steps = 0

    def evaluate(self, examples: tuple[Example, ...]) -> EvalResult:
        return EvalResult(1.0, tuple(1.0 for _ in examples), 0.0)

    def train_step(
        self,
        examples: tuple[Example, ...],
        *,
        eval_batches: dict[str, tuple[tuple[Example, ...], ...]],
        request: ArtifactRequest,
        steps: int,
        seed: int,
    ) -> ProbeArtifacts:
        assert examples and eval_batches["generated"] == (examples,)
        self.steps += steps
        return ProbeArtifacts(
            pre_eval_losses={"generated": (BatchLoss(10.0, 5),)},
            post_eval_losses={"generated": (BatchLoss(5.0, 5),)},
            train_loss_curve=tuple(2.0 for _ in range(steps)),
            learner_steps=steps,
            train_flops=24.0,
            eval_flops=6.0,
            flops=30.0,
        )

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
        raise AssertionError("Persistent learner plan must call train_step")

    def state_dict(self) -> dict[str, Any]:
        return {"steps": self.steps}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.steps = state["steps"]

    def snapshot(self, output_dir: Path) -> CheckpointRef:
        raise AssertionError("Backend-free loop tests do not schedule checkpoints")

    def restore(self, checkpoint: CheckpointRef) -> None:
        raise AssertionError("Backend-free loop tests do not restore checkpoints")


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


def _driver(
    root: Path,
    source: Source,
    source_params: dict[str, Any],
    *,
    storage: Path | None = None,
    learner: Learner | None = None,
    learner_params: dict[str, Any] | None = None,
    checkpoint_every: int = 100,
    max_total_flops: float | None = None,
) -> tuple[LoopDriver, _Recorder]:
    optimizer_config = UCBBanditOptimizerConfig(
        arms=({"prompt": "t3 t4"}, {"prompt": "t5 t6"}), batch_size=2
    )
    budget = BudgetConfig(max_steps=2, max_total_flops=max_total_flops)
    recipe = RecipeConfig(
        name="step15-offline-adapter",
        source=SlotConfig(type="vllm", params=source_params),
        learner=SlotConfig(
            type="hf" if learner_params else "plain-test", params=learner_params or {}
        ),
        optimizer=SlotConfig(
            type="ucb_bandit", params=optimizer_config.model_dump(mode="json")
        ),
        signal=SlotConfig(type="epiplexity"),
        loop=LoopConfig(
            seed=17,
            learner_plan=LearnerPlan.PERSISTENT,
            probe_steps=1,
            checkpoint_every=checkpoint_every,
        ),
        budget=budget,
    )
    storage = root if storage is None else storage
    ticks = count()
    recorder = _Recorder()
    driver = LoopDriver(
        recipe,
        source,
        _Learner() if learner is None else learner,
        EpiplexitySignal(EpiplexitySignalConfig()),
        UCBBanditOptimizer(optimizer_config),
        ExampleStore(storage / "store"),
        ContentAddressedCache(storage / "cache"),
        ComputeBudgetTracker(budget, clock=lambda: 0.0),
        root,
        observers=(recorder,),
        clock=lambda: next(ticks) / 4,
    )
    return driver, recorder


def test_seeded_stub_execution_preserves_rng_and_exact_logical_compute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _install_backend(monkeypatch)
    python_rng, numpy_rng = random.getstate(), dumps_plain(np.random.get_state())
    first_source, params = _source(tmp_path / "model")
    first, first_events = _driver(tmp_path / "first", first_source, params)
    first_summary = first.run()
    second_source, params = _source(tmp_path / "model")
    second, second_events = _driver(tmp_path / "second", second_source, params)
    assert second.run() == first_summary
    # Backend telemetry may contain timings; seeded payloads/losses/accounting
    # remain exact while discretionary source metrics need not be bit-identical.
    assert [replace(event, source_metrics={}) for event in second_events.events] == [
        replace(event, source_metrics={}) for event in first_events.events
    ]
    assert second.optimizer.state_dict() == first.optimizer.state_dict()
    assert second_source.state_dict() == first_source.state_dict()
    assert len(calls) == 4 and [call["seed"] for call in calls] == [17, 18, 17, 18]
    assert calls[:2] == calls[2:]
    assert first_summary.completed_steps == first_summary.learner_steps == 2
    assert first_summary.generated_tokens == 14
    assert first_summary.source_gen_flops == 2 * 97 * 14
    assert first_summary.source_train_flops == 0.0
    assert first_summary.total_flops == 2 * 97 * 14 + 60.0
    assert first_summary.wall_clock_seconds == 0.5
    for event in first_events.events:
        assert event.schema_version == 2
        assert event.generated_tokens == 7  # Prompt tokens are excluded.
        assert event.source_gen_flops == 2 * 97 * 7
        assert event.source_train_flops == event.measure_learner_flops == 0.0
        assert event.learner_flops == event.update_learner_flops == 30.0
        assert event.persistent_learner_steps == 1
    assert random.getstate() == python_rng
    assert dumps_plain(np.random.get_state()) == numpy_rng


def test_nondeterministic_source_bypasses_shared_cache_for_identical_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _install_backend(monkeypatch)
    source, params = _source(tmp_path / "model")
    initial = deepcopy(source.state_dict())
    first, first_events = _driver(
        tmp_path / "first", source, params, storage=tmp_path / "shared"
    )
    expected = first.run()
    source, params = _source(tmp_path / "model")
    assert source.state_dict() == initial
    assert getattr(source, "is_deterministic", True) is False
    second, second_events = _driver(
        tmp_path / "second", source, params, storage=tmp_path / "shared"
    )
    assert second.run() == expected
    assert len(calls) == 4, "Both identical runs must execute the backend"
    assert calls[:2] == calls[2:]
    assert [replace(event, source_metrics={}) for event in second_events.events] == [
        replace(event, source_metrics={}) for event in first_events.events
    ]


def test_generated_token_flops_stop_driver_at_the_declared_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _install_backend(monkeypatch)
    source, params = _source(tmp_path / "model")
    driver, recorder = _driver(tmp_path / "run", source, params, max_total_flops=1300.0)
    summary = driver.run()
    assert summary.stop_reason == "max_total_flops"
    assert summary.completed_steps == len(calls) == len(recorder.events) == 1
    assert summary.generated_tokens == 7
    assert summary.total_flops == 2 * 97 * 7 + 30.0


@pytest.mark.torch
def test_local_hf_checkpoint_is_directly_evaluable_and_cli_preserves_budgets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    epigen_tiny_model: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _install_backend(monkeypatch)
    torch = importlib.import_module("torch")
    hf = importlib.import_module("litl.learners.hf")
    evaluator_module = importlib.import_module("litl.evaluators.hf")
    cli = importlib.import_module("litl.cli")
    python_rng, numpy_rng = random.getstate(), dumps_plain(np.random.get_state())
    torch_rng = torch.get_rng_state().clone()
    source, params = _source(epigen_tiny_model)
    learner_params = {"model": str(epigen_tiny_model), "device": "cpu", "lr": 0.01}
    learner = hf.HFLearner(hf.HFLearnerConfig(**learner_params))
    driver, recorder = _driver(
        tmp_path / "run",
        source,
        params,
        learner=learner,
        learner_params=learner_params,
        checkpoint_every=2,
    )
    summary = driver.run()
    weights = {
        name: tensor.detach().clone()
        for name, tensor in learner._model.state_dict().items()
    }
    repeat_source, repeat_params = _source(epigen_tiny_model)
    repeat_learner = hf.HFLearner(hf.HFLearnerConfig(**learner_params))
    repeat_driver, repeat_recorder = _driver(
        tmp_path / "repeat-run",
        repeat_source,
        repeat_params,
        learner=repeat_learner,
        learner_params=learner_params,
        checkpoint_every=2,
    )
    repeat_summary = repeat_driver.run()
    repeated_weights = repeat_learner._model.state_dict()
    assert repeated_weights.keys() == weights.keys()
    assert all(
        torch.equal(repeated_weights[name], value) for name, value in weights.items()
    )
    assert repeat_learner.state_dict() == learner.state_dict()
    assert repeat_summary.completed_steps == summary.completed_steps
    assert repeat_summary.generated_tokens == summary.generated_tokens
    assert repeat_summary.learner_steps == summary.learner_steps
    assert repeat_summary.total_flops == summary.total_flops
    assert repeat_summary.source_gen_flops == summary.source_gen_flops
    assert repeat_summary.source_train_flops == summary.source_train_flops
    assert repeat_summary.learner_flops == summary.learner_flops
    assert repeat_summary.wall_clock_seconds == summary.wall_clock_seconds
    for first, repeated in zip(recorder.events, repeat_recorder.events, strict=True):
        assert repeated.step == first.step
        assert repeated.conditioning == first.conditioning
        assert repeated.signal == first.signal
        assert repeated.pre_eval_losses == first.pre_eval_losses
        assert repeated.post_eval_losses == first.post_eval_losses
        assert repeated.learner_flops == first.learner_flops
        assert repeated.source_gen_flops == first.source_gen_flops
        assert repeated.generated_tokens == first.generated_tokens
        assert repeated.persistent_learner_steps == first.persistent_learner_steps
    assert summary.last_checkpoint is not None
    checkpoint = CheckpointRef(summary.last_checkpoint)
    state = json.loads((checkpoint.path / "state.json").read_text())
    assert state["source_snapshot"] is None
    assert state["completed_steps"] == summary.completed_steps == 2
    assert summary.source_gen_flops == 2 * 97 * 14
    assert summary.total_flops is not None and summary.total_flops > 2 * 97 * 14
    assert all(event.persistent_learner_steps == 1 for event in recorder.events)
    before = {
        path.relative_to(checkpoint.path): path.read_bytes()
        for path in checkpoint.path.rglob("*")
        if path.is_file()
    }
    dataset = tmp_path / "heldout.json"
    dataset.write_text(json.dumps(list(range(3, 35))), encoding="utf-8")
    config = evaluator_module.HFPerplexityEvaluatorConfig(
        dataset_source="local_tokens",
        dataset_path=str(dataset),
        tokenizer=str(epigen_tiny_model),
        eval_tokens=16,
        seq_len=8,
        eval_offset=8,
        real_train_tokens=8,
        device="cpu",
    )
    metrics = evaluator_module.HFPerplexityEvaluator(config).evaluate(checkpoint)
    assert metrics["eval_tokens"] == 16.0
    assert all(np.isfinite(value) for value in metrics.values())
    config_path = tmp_path / "eval.yaml"
    config_path.write_text(config.model_dump_json(), encoding="utf-8")
    output = tmp_path / "results" / "eval.jsonl"
    assert (
        cli.main(
            [
                "eval",
                str(checkpoint.path),
                "--config",
                str(config_path),
                "--out",
                str(output),
            ]
        )
        == 0
    )
    captured = capsys.readouterr()
    assert captured.err == ""
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(records) == 1
    event = records[0]
    assert event["event_type"] == "eval" and event["step"] == 2
    assert event["cumulative_flops"] == summary.total_flops
    assert event["wall_clock_seconds"] == state["budget"]["wall_clock_seconds"] == 0.5
    assert event["metrics"] == pytest.approx(metrics, rel=0, abs=1e-6)
    sidecar = output.with_name(output.name + ".provenance.json")
    provenance = json.loads(sidecar.read_text())
    assert provenance["checkpoints"] == [{"path": str(checkpoint.path), "step": 2}]
    assert provenance["resolved_config"] == config.model_dump(mode="json")
    assert (
        provenance["dataset_sha256"] == hashlib.sha256(dataset.read_bytes()).hexdigest()
    )
    assert {path.name for path in output.parent.iterdir()} == {
        output.name,
        sidecar.name,
    }
    assert {
        path.relative_to(checkpoint.path): path.read_bytes()
        for path in checkpoint.path.rglob("*")
        if path.is_file()
    } == before
    assert random.getstate() == python_rng
    assert dumps_plain(np.random.get_state()) == numpy_rng
    assert torch.equal(torch.get_rng_state(), torch_rng)
