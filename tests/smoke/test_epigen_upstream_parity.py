"""Live world-size-1 oracle; no upstream code is copied or substituted.

Set LITL_UPSTREAM_EPIGEN_DIR to the pinned checkout and install its import-time
dependencies (hydra-core, wandb, datasets). Only an unset path skips. Models and
inputs are local; independent operation seeds align dropout across paired calls.
The upstream functions receive tensors internally; litl slot inputs stay plain.
"""

import importlib
import importlib.util
import math
import os
import struct
import subprocess
import sys
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from litl.core.interfaces import (
    ArtifactRequest,
    Example,
    GenerationResult,
    GenerationSpec,
    LoopContext,
    Provenance,
    RollbackOptimizerInit,
    SamplingParams,
    StepEvent,
    WeightUpdate,
)

pytestmark = [pytest.mark.torch, pytest.mark.upstream]
PIN = "473ee8cc8eca16db28e16a4a06f362bfda18dff6"
STEPS = 2
LR_LEARNER = 1e-5
LR_SOURCE = 1e-6


@pytest.fixture
def upstream() -> Iterator[tuple[ModuleType, ModuleType, ModuleType]]:
    directory = os.environ.get("LITL_UPSTREAM_EPIGEN_DIR")
    if not directory:
        pytest.skip("Set LITL_UPSTREAM_EPIGEN_DIR to the pinned EpiGen checkout")
    path = Path(directory).resolve()
    assert path.is_dir(), f"Upstream checkout does not exist: {path}"
    revision = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    ).stdout.strip()
    assert revision == PIN, f"Expected upstream {PIN}, found {revision}"
    for dependency in ("torch", "hydra", "wandb", "datasets", "omegaconf"):
        if importlib.util.find_spec(dependency) is None:
            pytest.fail(
                f"Live upstream import requires {dependency}; "
                "install upstream dependencies"
            )
    original_path = sys.path[:]
    previous = {
        name: module
        for name, module in sys.modules.items()
        if name == "datagen" or name.startswith("datagen.")
    }
    try:
        for name in previous:
            del sys.modules[name]
        sys.path.insert(0, str(path))
        modules = tuple(
            importlib.import_module(f"datagen.{name}")
            for name in ("reward", "train", "buffer")
        )
        for module in modules:
            assert module.__file__ is not None
            assert Path(module.__file__).resolve().is_relative_to(path / "datagen")
        reward, train, buffer = modules
        for name in ("_loss_drop", "learner_step", "compute_learner_reward"):
            assert callable(getattr(reward, name))
        assert callable(train.generator_reinforce_step)
        assert callable(buffer.Buffer)
        yield reward, train, buffer
    finally:
        sys.path[:] = original_path
        for name in tuple(sys.modules):
            if name == "datagen" or name.startswith("datagen."):
                del sys.modules[name]
        sys.modules.update(previous)


def _bits(value: Any) -> Any:
    torch = importlib.import_module("torch")
    if torch.is_tensor(value):
        return (
            str(value.dtype),
            tuple(value.shape),
            value.detach().cpu().contiguous().numpy().tobytes(),
        )
    if type(value) is float:
        return struct.pack("!d", value)
    if isinstance(value, dict):
        return {key: _bits(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return tuple(_bits(item) for item in value)
    return value


def _error(left: Any, right: Any) -> float:
    """Absolute fp32 error, with structural mismatches and NaNs failing loudly."""
    torch = importlib.import_module("torch")
    if torch.is_tensor(left):
        assert (
            torch.is_tensor(right)
            and left.shape == right.shape
            and left.dtype == right.dtype
        )
        assert bool(torch.isfinite(left).all()) and bool(torch.isfinite(right).all())
        return float((left.detach().double() - right.detach().double()).abs().max())
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        return max((_error(left[key], right[key]) for key in left), default=0.0)
    if isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        return max(
            (_error(a, b) for a, b in zip(left, right, strict=True)), default=0.0
        )
    if isinstance(left, (int, float)):
        assert math.isfinite(left) and math.isfinite(right)
        return abs(float(left) - float(right))
    assert left == right
    return 0.0


@dataclass
class Pair:
    torch: Any
    reward: ModuleType
    train: ModuleType
    buffer: ModuleType
    learner: Any
    source: Any
    reference_learner: Any
    reference_source: Any
    learner_optimizer: Any
    source_optimizer: Any
    signal: Any
    batches: tuple[tuple[Example, ...], ...]
    tokens: tuple[Any, ...]


@pytest.fixture
def pair(
    upstream: tuple[ModuleType, ModuleType, ModuleType],
    request: pytest.FixtureRequest,
) -> Pair:
    # Resolve the optional fixture only after the env gate, including without Torch.
    path = request.getfixturevalue("epigen_tiny_model")
    torch = importlib.import_module("torch")
    hf_learner = importlib.import_module("litl.learners.hf")
    hf_source = importlib.import_module("litl.sources.hf")
    epiplexity = importlib.import_module("litl.signals.epiplexity")
    common = dict(
        model=str(path),
        device="cpu",
        dtype="float32",
        weight_decay=0.01,
        max_grad_norm=1.0,
        gradient_checkpointing=True,
    )
    learner = hf_learner.HFLearner.from_config(
        hf_learner.HFLearnerConfig(
            **common,
            lr=LR_LEARNER,
            sequence_view="completion_only",
            eval_micro_batch=32,
        )
    )
    source = hf_source.HFSource.from_config(
        hf_source.HFSourceConfig(
            **common,
            lr=LR_SOURCE,
            max_new_tokens=8,
            stop_on_eos=False,
            sampling_params=SamplingParams(),
            objective="epigen_upstream",
        )
    )
    signal = epiplexity.EpiplexitySignal.from_config(
        epiplexity.EpiplexitySignalConfig(
            reduction="batch_mean_pooled",
            eval_keys=("buffer",),
        )
    )
    reference_learner, reference_source = (
        deepcopy(learner._model),
        deepcopy(source._model),
    )
    for model in (learner._model, source._model, reference_learner, reference_source):
        assert model.config.eos_token_id == 2
        assert (
            model.config.resid_pdrop
            == model.config.embd_pdrop
            == model.config.attn_pdrop
            == 0.1
        )
        assert model.is_gradient_checkpointing
    assert _bits(learner._model.state_dict()) == _bits(reference_learner.state_dict())
    assert _bits(source._model.state_dict()) == _bits(reference_source.state_dict())
    # Differing batch lengths make equal batch weighting observable. EOS occurs
    # inside completions and at their end; it is a real target, never padding.
    tokens = tuple(
        torch.tensor(
            [
                [
                    3 + (step * 7 + row * 11 + i) % 60 if i != 1 else 2
                    for i in range(6 + step)
                ]
                for row in range(2)
            ]
        )
        for step in range(4)
    )
    for batch in tokens:
        batch[1, -1] = 2
    batches = tuple(
        tuple(
            Example(
                f"batch-{step}-{row}",
                {"token_ids": [2, *sequence], "prompt_len": 1},
                Provenance("hf", 42 + step, SamplingParams()),
            )
            for row, sequence in enumerate(batch.tolist())
        )
        for step, batch in enumerate(tokens)
    )
    reward, train, buffer = upstream
    return Pair(
        torch,
        reward,
        train,
        buffer,
        learner,
        source,
        reference_learner,
        reference_source,
        torch.optim.AdamW(
            reference_learner.parameters(), lr=LR_LEARNER, weight_decay=0.01
        ),
        torch.optim.AdamW(
            reference_source.parameters(), lr=LR_SOURCE, weight_decay=0.01
        ),
        signal,
        batches,
        tokens,
    )


def _persistent_update(pair: Pair, batch: int, seed: int) -> None:
    pair.torch.manual_seed(seed)
    pair.learner.train_step(
        pair.batches[batch],
        eval_batches={},
        request=ArtifactRequest(),
        steps=STEPS,
        seed=seed,
    )
    pair.torch.manual_seed(seed)
    for _ in range(STEPS):
        pair.reward.learner_step(
            pair.reference_learner, pair.learner_optimizer, pair.tokens[batch]
        )


@pytest.mark.parametrize("history", [0, 1, 3])
def test_paired_reward_fresh_probe_preserves_persistent_adamw(
    pair: Pair, history: int
) -> None:
    for step in range(history):
        _persistent_update(pair, step, 700 + step)
    if history:
        moments = pair.learner._optimizer.state_dict()["state"]
        assert moments and any(
            bool(state["exp_avg"].ne(0).any()) for state in moments.values()
        )
    saved = _bits(
        (pair.learner._model.state_dict(), pair.learner._optimizer.state_dict())
    )
    reference_saved = _bits(
        (pair.reference_learner.state_dict(), pair.learner_optimizer.state_dict())
    )
    current = pair.batches[history]
    evaluations = (*pair.batches[:history], current)
    seed = 1200 + history
    pair.torch.manual_seed(seed)
    artifacts = pair.learner.probe(
        current,
        eval_batches={"buffer": evaluations},
        request=pair.signal.artifact_request(),
        steps=STEPS,
        seed=seed,
        optimizer_init=RollbackOptimizerInit.FRESH,
    )
    actual = pair.signal.compute(artifacts, LoopContext(history, seed)).value
    pair.torch.manual_seed(seed)
    if history == 0:
        expected = pair.reward.compute_learner_reward(
            pair.tokens[history],
            pair.reference_learner,
            STEPS,
            LR_LEARNER,
        )
    else:
        expected = pair.reward._loss_drop(
            pair.reference_learner,
            pair.tokens[history],
            [*pair.tokens[:history], pair.tokens[history]],
            STEPS,
            LR_LEARNER,
        )
    assert saved == _bits(
        (pair.learner._model.state_dict(), pair.learner._optimizer.state_dict())
    )
    assert reference_saved == _bits(
        (pair.reference_learner.state_dict(), pair.learner_optimizer.state_dict())
    )
    assert len(artifacts.pre_eval_losses["buffer"]) == history + 1
    assert len(artifacts.post_eval_losses["buffer"]) == history + 1
    assert actual == pytest.approx(expected, abs=1e-6, rel=0), f"history={history}"


@pytest.mark.parametrize("history", [0, 2])
def test_paired_persistent_learner_weights_and_adamw(pair: Pair, history: int) -> None:
    for step in range(history + 1):
        _persistent_update(pair, step, 800 + step)
    errors = {
        "weights": _error(
            pair.learner._model.state_dict(), pair.reference_learner.state_dict()
        ),
        "AdamW": _error(
            pair.learner._optimizer.state_dict()["state"],
            pair.learner_optimizer.state_dict()["state"],
        ),
    }
    assert all(value <= 1e-6 for value in errors.values()), errors


def _capture_update(
    pair: Pair, monkeypatch: pytest.MonkeyPatch, reference: bool
) -> dict[str, Any]:
    """Observe real backward scalars and clip boundaries without replacing math."""
    torch = pair.torch
    original_clip, original_backward = (
        torch.nn.utils.clip_grad_norm_,
        torch.autograd.backward,
    )
    captured: dict[str, Any] = {"loss": 0.0}
    backward_depth = 0

    def backward(tensors: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal backward_depth
        # Reentrant checkpoint recomputation invokes backward on hidden states;
        # only outer calls are the objective scalars we are measuring.
        if backward_depth == 0:
            losses = (tensors,) if torch.is_tensor(tensors) else tensors
            captured["loss"] += sum(float(loss.detach()) for loss in losses)
        backward_depth += 1
        try:
            return original_backward(tensors, *args, **kwargs)
        finally:
            backward_depth -= 1

    def clip(parameters: Any, *args: Any, **kwargs: Any) -> Any:
        parameters = tuple(parameters)
        captured["pre_clip"] = tuple(p.grad.detach().clone() for p in parameters)
        result = original_clip(parameters, *args, **kwargs)
        captured["post_clip"] = tuple(p.grad.detach().clone() for p in parameters)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(torch.autograd, "backward", backward)
        patch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
        torch.manual_seed(991)
        if reference:
            pair.train.generator_reinforce_step(
                pair.reference_source,
                pair.source_optimizer,
                pair.tokens[0],
                3.25,
            )
            captured["weights"] = deepcopy(pair.reference_source.state_dict())
        else:
            result = pair.source.update_weights(
                WeightUpdate(
                    pair.batches[0],
                    (3.25, 3.25),
                    seed=991,
                )
            )
            assert result.metrics["loss"] == pytest.approx(
                captured["loss"], abs=1e-12, rel=0
            )
            captured["weights"] = deepcopy(pair.source._model.state_dict())
    assert captured["pre_clip"] and captured["post_clip"]
    # This advantage exercises clipping, rather than comparing two no-op clips.
    assert sum(float(g.double().square().sum()) for g in captured["pre_clip"]) > 1.0
    return captured


@pytest.mark.parametrize("quantity", ["loss", "pre_clip", "post_clip", "weights"])
def test_paired_generator_reinforce_update(
    pair: Pair,
    monkeypatch: pytest.MonkeyPatch,
    quantity: str,
) -> None:
    actual = _capture_update(pair, monkeypatch, reference=False)
    expected = _capture_update(pair, monkeypatch, reference=True)
    error = _error(actual[quantity], expected[quantity])
    assert error <= 1e-6, f"Generator {quantity} max absolute error: {error:.9g}"


@pytest.mark.parametrize("ablation", ["default", "frozengen", "nobuffer"])
def test_paired_multistep_loop(
    pair: Pair,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ablation: str,
) -> None:
    from litl.core.budget import ComputeBudgetTracker
    from litl.core.cache import ContentAddressedCache
    from litl.core.config import RecipeConfig
    from litl.core.loop import LoopDriver
    from litl.core.observers import JsonlObserver
    from litl.core.store import ExampleStore
    from litl.optimizers.reinforce import ReinforceOptimizer, ReinforceOptimizerConfig

    optimizer = ReinforceOptimizer(
        ReinforceOptimizerConfig(
            batch_size=2,
            ema_decay=0.99,
            replay_unit="batch",
            buffer_size=None,
            buffer_sample_size=2,
            include_generated=True,
            frozengen=ablation == "frozengen",
            nobuffer=ablation == "nobuffer",
        )
    )
    recipe = RecipeConfig.model_validate(
        {
            "name": "paired-upstream-cpu",
            "source": {"type": "hf", "params": pair.source._config.model_dump()},
            "learner": {"type": "hf", "params": pair.learner._config.model_dump()},
            "signal": {
                "type": "epiplexity",
                "params": pair.signal._config.model_dump(),
            },
            "optimizer": {
                "type": "reinforce",
                "params": optimizer._config.model_dump(),
            },
            "loop": {
                "learner_plan": "measure_then_persist",
                "rollback_optimizer": "fresh",
                "seed": 42,
                "probe_steps": STEPS,
                "checkpoint_every": 100,
            },
            "budget": {"max_steps": 4},
        }
    )
    seeds: dict[str, list[int]] = {"probe": [], "train_step": [], "source": []}
    specs: list[GenerationSpec] = []
    snapshots: list[dict[str, Any]] = []
    original_ask = optimizer.ask

    def ask(ctx: LoopContext) -> GenerationSpec:
        spec = original_ask(ctx)
        specs.append(spec)
        return spec

    def generate(spec: GenerationSpec, *, seed: int) -> GenerationResult:
        assert spec.n == 2
        index = seed - 42
        return GenerationResult(
            examples=pair.batches[index],
            flops=1.0,
            generated_tokens=pair.tokens[index].numel(),
        )

    # Taps record public operation seeds, without duplicating private seed hashes.
    def tap(method: Any, name: str) -> Any:
        def call(*args: Any, **kwargs: Any) -> Any:
            seeds[name].append(kwargs["seed"])
            pair.torch.manual_seed(kwargs["seed"])
            return method(*args, **kwargs)

        return call

    original_update = pair.source.update_weights

    def update(value: WeightUpdate) -> Any:
        assert value.seed is not None
        seeds["source"].append(value.seed)
        pair.torch.manual_seed(value.seed)
        return original_update(value)

    class Capture(JsonlObserver):
        def on_step(self, event: StepEvent) -> None:
            super().on_step(event)
            snapshots.append(
                {
                    "event": event,
                    "learner": deepcopy(pair.learner._model.state_dict()),
                    "source": deepcopy(pair.source._model.state_dict()),
                    "baseline": optimizer.state_dict()["baseline"],
                }
            )

    monkeypatch.setattr(optimizer, "ask", ask)
    monkeypatch.setattr(pair.source, "generate", generate)
    monkeypatch.setattr(pair.source, "update_weights", update)
    for method in ("probe", "train_step"):
        monkeypatch.setattr(
            pair.learner, method, tap(getattr(pair.learner, method), method)
        )
    run = tmp_path / "paired-loop"
    driver = LoopDriver(
        recipe,
        pair.source,
        pair.learner,
        pair.signal,
        optimizer,
        ExampleStore(run / "store"),
        ContentAddressedCache(run / "cache"),
        ComputeBudgetTracker(recipe.budget),
        run,
        observers=(Capture(run),),
    )
    assert driver.run().completed_steps == 4
    assert (
        len(snapshots)
        == len(specs)
        == len(seeds["probe"])
        == len(seeds["train_step"])
        == 4
    )
    assert len(seeds["source"]) == (0 if ablation == "frozengen" else 4)
    buffer = pair.buffer.Buffer()
    baseline = 0.0
    by_ids = {
        tuple(example.id for example in batch): index
        for index, batch in enumerate(pair.batches)
    }
    discrepancies: list[dict[str, Any]] = []
    for step, snapshot in enumerate(snapshots):
        # Feed the oracle exactly the selected historical batch indices. Only
        # replay randomness is supplied; upstream Buffer still owns storage.
        indices = [by_ids[ids] for ids in specs[step].evals["buffer"].batches]
        assert len(indices) == (0 if ablation == "nobuffer" else min(step, 2))
        assert len(set(indices)) == len(indices) and all(
            index < step for index in indices
        )

        def select(
            population: Any, k: int, selected: tuple[int, ...] = tuple(indices)
        ) -> list[int]:
            assert k == len(selected) and all(index in population for index in selected)
            return list(selected)

        with monkeypatch.context() as patch:
            patch.setattr(pair.buffer.random, "sample", select)
            evaluations = buffer.sample(2, curr_batch=pair.tokens[step])
        assert len(evaluations) == len(indices) + 1
        pair.torch.manual_seed(seeds["probe"][step])
        if ablation == "nobuffer":
            reward = pair.reward.compute_learner_reward(
                pair.tokens[step],
                pair.reference_learner,
                STEPS,
                LR_LEARNER,
            )
        else:
            reward = pair.reward._loss_drop(
                pair.reference_learner,
                pair.tokens[step],
                evaluations,
                STEPS,
                LR_LEARNER,
            )
        pair.torch.manual_seed(seeds["train_step"][step])
        for _ in range(STEPS):
            pair.reward.learner_step(
                pair.reference_learner, pair.learner_optimizer, pair.tokens[step]
            )
        advantage = reward - baseline
        if ablation != "frozengen":
            pair.torch.manual_seed(seeds["source"][step])
            pair.train.generator_reinforce_step(
                pair.reference_source,
                pair.source_optimizer,
                pair.tokens[step],
                advantage,
            )
        event = snapshot["event"]
        errors = {
            "reward": abs(event.signal.value - reward),
            "baseline_before": abs(event.optimizer_metrics["baseline"] - baseline),
            "advantage": abs(event.optimizer_metrics["advantage"] - advantage),
            "learner_weights": _error(
                snapshot["learner"], pair.reference_learner.state_dict()
            ),
            "generator_weights": _error(
                snapshot["source"], pair.reference_source.state_dict()
            ),
        }
        baseline = 0.99 * baseline + (1 - 0.99) * reward
        errors["baseline_after"] = abs(snapshot["baseline"] - baseline)
        if ablation != "nobuffer":
            buffer.add(pair.tokens[step])
        assert event.optimizer_metrics["buffer_size"] == len(buffer)
        if not all(math.isfinite(value) and value <= 1e-5 for value in errors.values()):
            discrepancies.append({"step": step, **errors})
    assert not discrepancies, discrepancies
