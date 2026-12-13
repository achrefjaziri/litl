"""Run the actual 124M gate recipe at offline CPU sizes, including resume."""

import importlib
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "recipes" / "epigen_124m_gate.yaml"
pytestmark = pytest.mark.torch


def _bits(value: Any) -> Any:
    torch = importlib.import_module("torch")
    if torch.is_tensor(value):
        return (
            str(value.dtype),
            tuple(value.shape),
            value.contiguous().numpy().tobytes(),
        )
    if type(value) is float:
        return struct.pack("!d", value)
    if isinstance(value, dict):
        return {key: _bits(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return tuple(_bits(item) for item in value)
    return value


def _json(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text())
    assert isinstance(result, dict)
    return result


def _events(output: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()
    ]


def _run_cli(model: Path, output: Path, ablation: str, *extra: str) -> None:
    overrides = [
        f"source.params.model={model}",
        f"learner.params.model={model}",
        "source.params.device=cpu",
        "learner.params.device=cpu",
        # Preserve this fixture's checkpointing coverage as GPU defaults change.
        "source.params.gradient_checkpointing=true",
        "learner.params.gradient_checkpointing=true",
        "source.params.max_new_tokens=8",
        "optimizer.params.batch_size=2",
        "loop.probe_steps=2",
        "optimizer.params.buffer_sample_size=2",
        "loop.checkpoint_every=2",
        "budget.max_steps=4",
    ]
    if ablation != "default":
        overrides.append(f"optimizer.params.{ablation}=true")
    script = """
import random
import runpy
import socket
import numpy as np
import torch
def deny_network(*args, **kwargs):
    raise AssertionError('Gate recipe CPU smoke must not access the network')
socket.socket.connect = deny_network
socket.create_connection = deny_network
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
runpy.run_module('litl.cli', run_name='__main__')
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            "search",
            str(RECIPE),
            "--out",
            str(output),
            *(arg for item in overrides for arg in ("--set", item)),
            *extra,
        ],
        cwd=ROOT,
        env={
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _assert_events(output: Path, ablation: str) -> None:
    recipe = _json(output / "manifest.json")["recipe"]
    assert recipe["loop"]["learner_plan"] == "measure_then_persist"
    assert recipe["loop"]["rollback_optimizer"] == "fresh"
    assert recipe["source"]["params"]["objective"] == "epigen_upstream"
    assert recipe["source"]["params"]["stop_on_eos"] is False
    assert recipe["learner"]["params"]["sequence_view"] == "completion_only"
    assert recipe["signal"]["params"]["reduction"] == "batch_mean_pooled"
    assert recipe["optimizer"]["params"]["replay_unit"] == "batch"
    assert recipe["optimizer"]["params"]["include_generated"] is True
    for slot in ("source", "learner"):
        assert recipe[slot]["params"]["gradient_checkpointing"] is True
    events = _events(output)
    assert [row["step"] for row in events] == list(range(4))
    baseline = 0.0
    for step, row in enumerate(events):
        assert row["event_type"] == "step"
        count = 1 if ablation == "nobuffer" else min(step, 2) + 1
        before, after = (
            row["pre_eval_losses"]["buffer"],
            row["post_eval_losses"]["buffer"],
        )
        assert len(before) == len(after) == count
        for batch in (*before, *after):
            assert batch["n_tokens"] == 2 * (8 - 1)
            assert math.isfinite(batch["loss_sum"])
        reward = row["signal"]["value"]
        assert math.isfinite(reward)
        expected = (
            sum(batch["loss_sum"] / batch["n_tokens"] for batch in before)
            - sum(batch["loss_sum"] / batch["n_tokens"] for batch in after)
        ) / count
        assert reward == pytest.approx(expected, abs=1e-12, rel=0)
        curve = row["signal"]["diagnostics"]["train_loss_curve"]
        assert len(curve) == 2 and all(math.isfinite(loss) for loss in curve)
        assert row["learner_steps"] == 4
        assert row["persistent_learner_steps"] == 2
        assert row["measure_learner_flops"] > 0
        assert row["update_learner_flops"] > 0
        metrics = row["optimizer_metrics"]
        assert set(metrics) == {"baseline", "advantage", "buffer_size"}
        assert all(
            type(value) is float and math.isfinite(value) for value in metrics.values()
        )
        assert _bits(metrics["baseline"]) == _bits(baseline)
        assert _bits(metrics["advantage"]) == _bits(reward - baseline)
        if ablation != "nobuffer":
            assert metrics["buffer_size"] == step + 1
        baseline = 0.99 * baseline + (1 - 0.99) * reward
        if ablation == "frozengen":
            assert row["source_train_flops"] == 0
        else:
            assert row["source_train_flops"] > 0


@pytest.mark.parametrize("ablation", ["default", "frozengen", "nobuffer"])
def test_gate_recipe_cpu_fidelity_and_bitwise_resume(
    tmp_path: Path,
    request: pytest.FixtureRequest,
    ablation: str,
) -> None:
    # Missing deliverables must fail before expensive optional-backend setup.
    assert RECIPE.is_file(), "Commit 4 requires recipes/epigen_124m_gate.yaml"
    model = request.getfixturevalue("epigen_tiny_model")
    reference, resumed = tmp_path / "reference", tmp_path / "resumed"
    _run_cli(model, reference, ablation)
    _assert_events(reference, ablation)
    _run_cli(model, resumed, ablation, "--set", "budget.max_steps=2")
    checkpoint = resumed / "checkpoints" / "step_000002"
    assert _json(checkpoint / "state.json")["completed_steps"] == 2
    assert [row["step"] for row in _events(resumed)] == [0, 1]
    assert not (resumed / "checkpoints" / "step_000004").exists()
    _run_cli(model, resumed, ablation, "--resume", str(checkpoint))
    _assert_events(resumed, ablation)
    # Elapsed time is inherently nondeterministic; every other event field is exact.
    a, b = [
        [
            {key: value for key, value in row.items() if key != "wall_clock_seconds"}
            for row in _events(output)
        ]
        for output in (reference, resumed)
    ]
    assert _bits(a) == _bits(b)
    torch = importlib.import_module("torch")
    safetensors = importlib.import_module("safetensors.torch")
    left, right = [
        output / "checkpoints" / "step_000004" for output in (reference, resumed)
    ]
    for slot in ("source", "learner"):
        paths = [
            root / _json(root / "state.json")[f"{slot}_snapshot"]["path"]
            for root in (left, right)
        ]
        weights = [safetensors.load_file(path / "model.safetensors") for path in paths]
        states = [
            torch.load(path / "optimizer.pt", map_location="cpu", weights_only=True)
            for path in paths
        ]
        assert _bits(weights[0]) == _bits(weights[1]), slot
        assert _bits(states[0]) == _bits(states[1]), slot
        if slot == "source" and ablation == "frozengen":
            initial = safetensors.load_file(model / "model.safetensors")
            assert _bits(weights[0]) == _bits(initial)
