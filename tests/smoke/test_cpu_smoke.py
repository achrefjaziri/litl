"""Step 11 Pass A: real-plugin CPU smoke, resume, and README contracts.

LADDER specifies recipes/epigen_smoke.yaml and four steps on a two-layer GPT-2.
PROGRESS supersedes the older hf_causal_lm/hf_stateful names with hf/hf and
loop.learner_plan=persistent. The epiplexity signal remains a real prerequisite;
these tests never replace it with a stand-in. Only local model paths are
overridden for execution, using a deterministic model built without downloads.
Missing deliverables fail inside tests, before optional-backend setup.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import os
import re
import socket
import subprocess
import sys
import textwrap
from dataclasses import asdict
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from litl.core.config import RecipeConfig, load_recipe
from litl.core.registry import PluginRegistry
from litl.core.store import ExampleStore, dumps_plain, loads_plain

ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "recipes" / "epigen_smoke.yaml"
CORPUS = ROOT / "tests" / "fixtures" / "smoke_corpus.parquet"
FLOPS_FIELDS = ("source_gen_flops", "source_train_flops", "learner_flops")


def _recipe_path() -> Path:
    assert RECIPE.is_file(), "Step 11 requires recipes/epigen_smoke.yaml"
    return RECIPE


def _validated_recipe() -> RecipeConfig:
    # Exercise installed entry points, including the pending epiplexity plugin.
    return load_recipe(_recipe_path(), registry=PluginRegistry()).resolved_recipe()


def test_smoke_recipe_validates_real_slots_and_bounded_cpu_settings() -> None:
    recipe = _validated_recipe()
    assert recipe.source.type == recipe.learner.type == "hf"
    assert recipe.signal.type == "epiplexity"
    assert recipe.optimizer.type == "reinforce"
    loop: Any = recipe.loop
    assert loop.learner_plan.value == "persistent"
    assert recipe.budget.max_steps == 4
    assert recipe.loop.checkpoint_every in (1, 2), "Commit step 2 for resume"
    assert recipe.loop.sample_log_every is not None
    assert 1 <= recipe.loop.sample_log_every <= 4
    for slot in (recipe.source, recipe.learner):
        assert slot.params["device"] == "cpu"
        assert slot.params["dtype"] == "float32"
    optimizer = recipe.optimizer.params
    assert optimizer["batch_size"] == 2
    assert "batch_size" not in recipe.loop.model_dump()
    assert "inner_steps" not in recipe.learner.params
    assert optimizer["buffer_size"] > 0 and optimizer["buffer_sample_size"] > 0
    assert optimizer["frozengen"] is False and optimizer["nobuffer"] is False
    sampling = recipe.source.params["sampling_params"]
    assert sampling["top_p"] == 1.0 and sampling["top_k"] == 0


def test_smoke_recipe_validation_and_inspection_do_not_import_backends() -> None:
    recipe = _recipe_path()
    script = """
        import importlib.abc
        import importlib.util
        import sys
        from pathlib import Path

        blocked = {'torch', 'transformers', 'safetensors'}
        class NoBackend(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in blocked:
                    raise AssertionError('Unexpected backend import: ' + fullname)
                return None

        original_find_spec = importlib.util.find_spec
        def absent_backend(name, package=None):
            if name.split('.')[0] in blocked:
                return None
            return original_find_spec(name, package)

        sys.meta_path.insert(0, NoBackend())
        importlib.util.find_spec = absent_backend
        from litl.core.config import load_recipe
        from litl.core.registry import PluginRegistry
        validated = load_recipe(Path(sys.argv[1]), registry=PluginRegistry())
        recipe = validated.resolved_recipe()
        assert recipe.source.type == recipe.learner.type == 'hf'
        assert recipe.optimizer.type == 'reinforce'
        assert recipe.signal.type == 'epiplexity'
        assert recipe.model_dump(mode='json')['budget']['max_steps'] == 4
        assert not any(name.split('.')[0] in blocked for name in sys.modules)
    """
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script), str(recipe)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "override,diagnostic",
    [("budget.max_steps=0", "max_steps"), ("loop.probe_mode=stateless", "probe_mode")],
)
def test_invalid_smoke_recipe_fails_before_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    override: str,
    diagnostic: str,
) -> None:
    _validated_recipe()  # A missing baseline recipe/plugin is not a negative pass.
    from litl.cli import main

    output = tmp_path / "uncreated"
    assert (
        main(
            ["search", str(RECIPE), "--out", str(output), "--set", override],
            registry=PluginRegistry(),
        )
        == 1
    )
    error = capsys.readouterr().err
    assert diagnostic in error.lower() and "Traceback" not in error
    assert not output.exists()


def _backend(name: str) -> ModuleType:
    if importlib.util.find_spec(name) is None:
        pytest.fail(f"CPU smoke execution requires {name}; install litl[torch]")
    # Present but broken installations must raise the original import failure.
    return importlib.import_module(name)


def _deny_network(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("CPU smoke must not access the network")


def _local_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Path:
    """Build a roughly 1M-parameter, two-layer GPT-2 from the committed corpus."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty-hf-cache"))
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(socket.socket, "connect", _deny_network)
    monkeypatch.setattr(socket, "create_connection", _deny_network)
    torch, transformers, tokenizers = (
        _backend(name) for name in ("torch", "transformers", "tokenizers")
    )
    _backend("safetensors")
    request.getfixturevalue("deterministic_cpu")
    import pyarrow.parquet as pq

    rows = pq.read_table(CORPUS).to_pylist()
    assert len(rows) == 200
    vocabulary = {"[PAD]": 0, "[UNK]": 1, "[BOS]": 2}
    words = sorted({word for row in rows for word in row["text"].split()})
    vocabulary.update({word: index + 3 for index, word in enumerate(words)})
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocabulary, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    path = tmp_path / "tiny-gpt2"
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        unk_token="[UNK]",
        bos_token="[BOS]",
        model_max_length=128,
    ).save_pretrained(path)
    config = transformers.GPT2Config(
        vocab_size=len(vocabulary),
        n_positions=128,
        n_ctx=128,
        n_embd=192,
        n_layer=2,
        n_head=3,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        bos_token_id=2,
        eos_token_id=None,
        pad_token_id=0,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8128)
        model = transformers.GPT2LMHeadModel(config)
        assert 800_000 <= sum(p.numel() for p in model.parameters()) <= 1_500_000
        model.save_pretrained(path, safe_serialization=True)
    return path


def _run_cli(model: Path, output: Path, *extra: str) -> None:
    # A fresh process proves resume does not depend on surviving Python objects.
    script = """
        import random
        import runpy
        import socket
        import sys
        import numpy as np
        import torch

        def deny_network(*args, **kwargs):
            raise AssertionError('CPU smoke must not access the network')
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
            textwrap.dedent(script),
            "search",
            str(RECIPE),
            "--out",
            str(output),
            "--set",
            f"source.params.model={model}",
            "--set",
            f"learner.params.model={model}",
            *extra,
        ],
        cwd=ROOT,
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    # Bound recorded loop work independently of imports and process startup.
    durations = [row["wall_clock_seconds"] for row in _events(output)]
    assert durations and all(
        math.isfinite(value) and value >= 0.0 for value in durations
    )
    loop_seconds = sum(durations)
    assert loop_seconds < 15.0, (
        f"CPU smoke loop exceeded 15 seconds: {loop_seconds:.3f}s"
    )


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _events(output: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()
    ]
    assert all(row["event_type"] == "step" for row in rows)
    return rows


def _without_time(value: dict[str, Any]) -> dict[str, Any]:
    return {key: item for key, item in value.items() if key != "wall_clock_seconds"}


def _bits(value: Any) -> Any:
    """Compare checkpoint tensors and floats by bits, including signed zeros."""
    torch = _backend("torch")
    if torch.is_tensor(value):
        assert value.device.type == "cpu"
        return (
            str(value.dtype),
            tuple(value.shape),
            value.contiguous().numpy().tobytes(),
        )
    if type(value) is float:
        return value.hex()
    if isinstance(value, dict):
        return {key: _bits(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return tuple(_bits(item) for item in value)
    return value


def _snapshot(checkpoint: Path, state: dict[str, Any], slot: str) -> Path:
    relative = state[f"{slot}_snapshot"]["path"]
    assert isinstance(relative, str)
    path = (checkpoint / relative).resolve()
    assert path.is_relative_to(checkpoint.resolve()) and path.is_dir()
    for name in ("model.safetensors", "optimizer.pt", "snapshot.json"):
        assert (path / name).is_file()
    return path


def _group_mean(batches: list[dict[str, Any]]) -> float:
    if not batches:
        return 0.0
    return float(
        sum(b["loss_sum"] for b in batches) / sum(b["n_tokens"] for b in batches)
    )


def _assert_artifacts(
    output: Path,
    recipe: RecipeConfig,
    *,
    frozen: bool = False,
    plan: str = "persistent",
) -> None:
    import pyarrow.parquet as pq

    manifest = _json(output / "manifest.json")
    resolved = RecipeConfig.model_validate(manifest["recipe"])
    assert manifest["schema_version"] == 1
    assert manifest["canonical_hash"] == resolved.canonical_hash()
    assert manifest["seed"] == recipe.loop.seed
    events = _events(output)
    assert [row["step"] for row in events] == list(range(4))
    drops = []
    baseline = 0.0
    generated_count = 0
    decay = recipe.optimizer.params["ema_decay"]
    for row in events:
        assert row["schema_version"] == 2
        assert math.isfinite(row["signal"]["value"])
        assert row["generated_tokens"] > 0
        assert row["learner_steps"] == recipe.loop.probe_steps * (
            2 if plan == "measure_then_persist" else 1
        )
        assert row["persistent_learner_steps"] == recipe.loop.probe_steps
        assert row["update_learner_flops"] > 0.0
        assert row["measure_learner_flops"] == (
            0.0
            if plan == "persistent"
            else row["learner_flops"] - row["update_learner_flops"]
        )
        for key in FLOPS_FIELDS:
            assert isinstance(row[key], float) and math.isfinite(row[key])
            if key == "source_train_flops" and frozen:
                assert row[key] == 0.0
            else:
                assert row[key] > 0.0
        pre, post = row["pre_eval_losses"], row["post_eval_losses"]
        assert pre.keys() == post.keys()
        signal = row["signal"]
        curve = signal["diagnostics"]["train_loss_curve"]
        assert type(curve) is list and len(curve) == recipe.loop.probe_steps
        assert all(type(loss) is float and math.isfinite(loss) for loss in curve)
        expected_auc = sum(
            (curve[index] + curve[index + 1]) * 0.5 for index in range(len(curve) - 1)
        )
        assert signal["components"]["train_loss_auc"] == expected_auc > 0.0
        expected_drop = _group_mean(pre["buffer"]) - _group_mean(post["buffer"])
        assert (
            signal["value"] == signal["components"]["loss_reduction"] == expected_drop
        )
        generated_count += len(row["generated_ids"])
        metrics = row["optimizer_metrics"]
        if frozen:
            assert metrics == {}
        else:
            assert set(metrics) == {"baseline", "advantage", "buffer_size"}
            assert all(
                type(value) is float and math.isfinite(value)
                for value in metrics.values()
            )
            assert metrics["baseline"].hex() == baseline.hex()
            assert metrics["advantage"].hex() == (signal["value"] - baseline).hex()
            assert metrics["buffer_size"] == float(
                min(generated_count, recipe.optimizer.params["buffer_size"])
            )
            if row["step"] == 0:
                assert metrics["baseline"] == metrics["advantage"] == 0.0
        baseline = decay * baseline + (1.0 - decay) * signal["value"]
        if row["step"] > 0:
            assert "buffer" in pre, "Replay must produce measurable loss drops"
        else:
            assert pre == post == {"buffer": []}
            assert signal["value"] == 0.0
        for key in pre:
            for loss in (*pre[key], *post[key]):
                assert set(loss) == {"loss_sum", "n_tokens"}
                assert math.isfinite(loss["loss_sum"])
                assert type(loss["n_tokens"]) is int and loss["n_tokens"] > 0
            drops.append(_group_mean(pre[key]) - _group_mean(post[key]))
    assert drops and any(drop > 0.0 for drop in drops), "Expected a finite loss drop"
    ids = tuple(item for row in events for item in row["generated_ids"])
    assert len(set(ids)) == len(ids) == 4 * recipe.optimizer.params["batch_size"]
    store = ExampleStore(output / "store")
    assert len(store) == len(ids)
    assert all(example.provenance.source == "hf" for example in store.get_by_ids(ids))
    assert (output / "cache" / "index.json").is_file()
    samples = pq.read_table(output / "samples.parquet").to_pylist()
    interval = recipe.loop.sample_log_every
    assert interval is not None
    expected_steps = [step for step in range(4) if (step + 1) % interval == 0]
    assert [row["step"] for row in samples] == [
        step
        for step in expected_steps
        for _ in range(recipe.optimizer.params["batch_size"])
    ]
    for sample in samples:
        example = store.get_by_ids((sample["example_id"],))[0]
        assert sample["example_id"] in events[sample["step"]]["generated_ids"]
        assert loads_plain(sample["payload"]) == example.payload
    for completed in (2, 4):
        checkpoint = output / "checkpoints" / f"step_{completed:06d}"
        state = _json(checkpoint / "state.json")
        assert state["version"] == 2
        assert state["completed_steps"] == state["budget"]["steps"] == completed
        for key in FLOPS_FIELDS:
            assert state["budget"][key] == sum(row[key] for row in events[:completed])
        for slot in ("source", "learner"):
            _snapshot(checkpoint, state, slot)
    assert not list(output.rglob("*.tmp"))


@pytest.mark.torch
@pytest.mark.parametrize("plan", ["persistent", "measure_then_persist"])
def test_cpu_smoke_writes_artifacts_and_resumes_bit_exactly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    plan: str,
) -> None:
    recipe = _validated_recipe()
    model = _local_model(tmp_path, monkeypatch, request)
    plan_args = ("--set", f"loop.learner_plan={plan}")
    reference, resumed = tmp_path / "reference", tmp_path / "resumed"
    _run_cli(model, reference, *plan_args)
    _assert_artifacts(reference, recipe, plan=plan)
    _run_cli(model, resumed, *plan_args, "--set", "budget.max_steps=2")
    assert [row["step"] for row in _events(resumed)] == [0, 1]
    checkpoint = resumed / "checkpoints" / "step_000002"
    assert _json(checkpoint / "state.json")["completed_steps"] == 2
    assert not (resumed / "checkpoints" / "step_000004").exists()
    original_manifest = (resumed / "manifest.json").read_bytes()
    _run_cli(model, resumed, *plan_args, "--resume", str(checkpoint))
    _assert_artifacts(resumed, recipe, plan=plan)
    assert (resumed / "manifest.json").read_bytes() == original_manifest
    history = [
        json.loads(line)
        for line in (resumed / "resume_history.jsonl").read_text().splitlines()
    ]
    assert len(history) == 1
    assert Path(history[0]["resumed_from"]) == checkpoint
    assert history[0]["budget"]["max_steps"] == 4
    assert (
        history[0]["canonical_hash"]
        == _json(reference / "manifest.json")["canonical_hash"]
    )
    assert _bits([_without_time(row) for row in _events(resumed)]) == _bits(
        [_without_time(row) for row in _events(reference)]
    )
    import pyarrow.parquet as pq

    assert (
        pq.read_table(resumed / "samples.parquet").to_pylist()
        == pq.read_table(reference / "samples.parquet").to_pylist()
    )
    ids = tuple(item for row in _events(reference) for item in row["generated_ids"])
    assert dumps_plain(
        [
            asdict(example)
            for example in ExampleStore(reference / "store").get_by_ids(ids)
        ]
    ) == dumps_plain(
        [asdict(example) for example in ExampleStore(resumed / "store").get_by_ids(ids)]
    )
    left = reference / "checkpoints" / "step_000004"
    right = resumed / "checkpoints" / "step_000004"
    a, b = _json(left / "state.json"), _json(right / "state.json")
    for key in (
        "source_state",
        "optimizer_state",
        "trajectory_key",
        "source_trajectory_key",
        "recipe_fingerprint",
        "recipe_canonical_hash",
    ):
        assert a[key] == b[key], key
    assert _bits(_without_time(a["budget"])) == _bits(_without_time(b["budget"]))
    torch, safetensors = _backend("torch"), _backend("safetensors.torch")
    for slot in ("source", "learner"):
        first, second = _snapshot(left, a, slot), _snapshot(right, b, slot)
        assert _json(first / "snapshot.json") == _json(second / "snapshot.json")
        assert _bits(safetensors.load_file(first / "model.safetensors")) == _bits(
            safetensors.load_file(second / "model.safetensors")
        )
        assert _bits(
            torch.load(first / "optimizer.pt", map_location="cpu", weights_only=True)
        ) == _bits(
            torch.load(second / "optimizer.pt", map_location="cpu", weights_only=True)
        )


@pytest.mark.torch
def test_cpu_smoke_frozengen_preserves_generator_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    recipe = _validated_recipe()
    model = _local_model(tmp_path, monkeypatch, request)
    transformers = _backend("transformers")
    initial = _bits(
        transformers.AutoModelForCausalLM.from_pretrained(model).state_dict()
    )
    output = tmp_path / "frozen"
    _run_cli(model, output, "--set", "optimizer.params.frozengen=true")
    _assert_artifacts(output, recipe, frozen=True)
    checkpoint = output / "checkpoints" / "step_000004"
    state = _json(checkpoint / "state.json")
    source = _snapshot(checkpoint, state, "source")
    safetensors = _backend("safetensors.torch")
    assert _bits(safetensors.load_file(source / "model.safetensors")) == initial
    learner = _snapshot(checkpoint, state, "learner")
    assert _bits(safetensors.load_file(learner / "model.safetensors")) != initial


def test_readme_documents_install_slots_flops_and_cpu_smoke() -> None:
    path = ROOT / "README.md"
    assert path.is_file(), "Step 11 requires a root README.md"
    text = path.read_text(encoding="utf-8")
    lower = text.lower()
    assert re.search(r"\buv\s+(?:sync|pip\s+install)\b", lower), (
        "Document uv installation"
    )
    assert re.search(r"\bpip\s+install\b", lower), "Document pip installation"
    assert "[torch]" in lower, "Document the optional litl[torch] installation"
    assert re.search(r"(?:six|6)[\s-]+slot", lower), "Explain the six-slot architecture"
    for slot in ("source", "learner", "signal", "optimizer", "trainer", "evaluator"):
        assert re.search(rf"\b{slot}\b", lower), f"Document the {slot} slot"
    # Allow prose, tables, or bullets, but require the meanings beside the values.
    assert "flops" in lower
    assert re.search(r"(?:none.{0,160}unknown|unknown.{0,160}none)", lower, re.DOTALL)
    assert re.search(
        r"(?:0\.0.{0,160}(?:known|zero)|(?:known|zero).{0,160}0\.0)", lower, re.DOTALL
    )
    assert re.search(r"litl\s+search\s+recipes/epigen_smoke\.yaml\b", text)
    assert "--out" in text and "cpu" in lower, "Include the quick CPU smoke command"
