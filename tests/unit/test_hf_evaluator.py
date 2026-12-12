"""Commit 5 Pass A: backend-free schemas and offline checkpoint perplexity.

Resolve the new module inside test bodies so an absent implementation fails at
execution, never collection. Local token fixtures are JSON arrays of token IDs;
local text is the same whitespace-tokenized stream. Evaluation takes exactly
``eval_tokens`` input tokens after ``eval_offset`` and chunks them at ``seq_len``.
"""

import importlib
import json
import math
import os
import subprocess
import sys
import tomllib
from importlib import metadata
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest
import yaml
from pydantic import BaseModel, ValidationError

from litl.core.interfaces import CheckpointRef, Evaluator

ROOT = Path(__file__).resolve().parents[2]
MODULE = "litl.evaluators.hf"
DEFAULTS = {
    "dataset_source": "fineweb",
    "dataset_path": None,
    "dataset_name": "HuggingFaceFW/fineweb",
    "dataset_config": "sample-10BT",
    "dataset_split": "train",
    "dataset_revision": None,
    "tokenizer": None,
    "eval_tokens": 1_000_000,
    "seq_len": 512,
    "eval_offset": 0,
    "real_train_tokens": 0,
    "eval_micro_batch": 32,
    "device": "cpu",
    "dtype": "float32",
}


def _module() -> ModuleType:
    return importlib.import_module(MODULE)


def _schema() -> type[BaseModel]:
    return cast(type[BaseModel], _module().HFPerplexityEvaluatorConfig)


def test_hf_perplexity_entry_point_is_declared_and_installed() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    entries = project["project"]["entry-points"].get("litl.evaluators", {})
    assert entries.get("hf_perplexity") == MODULE + ":HFPerplexityEvaluator"
    installed = [
        entry
        for entry in metadata.entry_points(group="litl.evaluators")
        if entry.name == "hf_perplexity"
    ]
    assert len(installed) == 1
    assert installed[0].value == entries["hf_perplexity"]


def test_hf_evaluator_config_defaults_and_model_policy() -> None:
    schema = _schema()
    assert schema.model_validate({}).model_dump() == DEFAULTS
    assert schema.model_config["extra"] == "forbid"
    assert schema.model_config["frozen"] is True
    assert schema.model_config["allow_inf_nan"] is False
    config = schema.model_validate({})
    with pytest.raises(ValidationError, match="frozen"):
        config.__setattr__("eval_offset", 9)


@pytest.mark.parametrize(
    "params,field",
    [
        ({"unexpected": True}, "unexpected"),
        ({"dataset_source": "other"}, "dataset_source"),
        ({"dtype": "float16"}, "dtype"),
        ({"dtype": "bfloat16"}, "dtype"),
        ({"eval_tokens": 0}, "eval_tokens"),
        ({"eval_tokens": -1}, "eval_tokens"),
        ({"eval_micro_batch": 0}, "eval_micro_batch"),
        ({"eval_micro_batch": -1}, "eval_micro_batch"),
        ({"seq_len": 1}, "seq_len"),
        ({"seq_len": 0}, "seq_len"),
        ({"seq_len": -1}, "seq_len"),
        ({"eval_offset": -1}, "eval_offset"),
        ({"real_train_tokens": -1}, "real_train_tokens"),
        ({"dataset_source": "local_text"}, "dataset_path"),
        ({"dataset_source": "local_tokens"}, "dataset_path"),
        ({"dataset_source": "local_text", "dataset_path": None}, "dataset_path"),
        ({"dataset_source": "local_tokens", "dataset_path": None}, "dataset_path"),
    ],
)
def test_hf_evaluator_config_rejects_invalid_values(
    params: dict[str, Any], field: str
) -> None:
    schema = _schema()
    with pytest.raises(ValidationError, match=field):
        schema.model_validate(params)


@pytest.mark.parametrize(
    "field",
    ["eval_tokens", "seq_len", "eval_offset", "real_train_tokens", "eval_micro_batch"],
)
@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_hf_evaluator_config_rejects_nonfinite_numbers(
    field: str, value: float
) -> None:
    schema = _schema()
    with pytest.raises(ValidationError, match=field):
        schema.model_validate({field: value})


@pytest.mark.parametrize("source", ["fineweb", "local_text", "local_tokens"])
@pytest.mark.parametrize("micro_batch", [1, 2, 32, None])
def test_hf_evaluator_config_accepts_sources_and_micro_batches(
    source: str, micro_batch: int | None
) -> None:
    params: dict[str, Any] = {
        "dataset_source": source,
        "eval_micro_batch": micro_batch,
        "dataset_revision": "pinned-revision",
        "tokenizer": "/offline/tokenizer",
        "dataset_name": "custom/dataset",
        "dataset_config": "subset",
        "dataset_split": "validation",
        "eval_tokens": 1,
        "seq_len": 2,
    }
    if source != "fineweb":
        params["dataset_path"] = "/offline/fixture"
    resolved = _schema().model_validate(params).model_dump()
    assert all(resolved[key] == value for key, value in params.items())


@pytest.mark.parametrize("offset", [0, 100, 499, 500, 501])
def test_hf_evaluator_leakage_invariant(offset: int) -> None:
    schema = _schema()
    params = {"eval_offset": offset, "real_train_tokens": 500}
    if offset < 500:
        with pytest.raises(ValidationError) as caught:
            schema.model_validate(params)
        assert "eval_offset" in str(caught.value)
        assert "real_train_tokens" in str(caught.value)
    else:
        assert schema.model_validate(params).model_dump()["eval_offset"] == offset


@pytest.mark.parametrize("offset", [100, 500, 600])
def test_hf_evaluator_registry_and_recipe_validation_are_backend_free(
    tmp_path: Path, offset: int
) -> None:
    recipe = yaml.safe_load((ROOT / "recipes/epigen_smoke.yaml").read_text())
    recipe["evaluator"] = {
        "type": "hf_perplexity",
        "params": {"eval_offset": offset, "real_train_tokens": 500},
    }
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    script = f"""
import importlib.abc
import sys
from pathlib import Path

blocked = {{"torch", "transformers", "safetensors", "datasets"}}
attempted = []
assert not any(name.split(".")[0] in blocked for name in sys.modules)
class NoBackend(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in blocked:
            attempted.append(fullname)
            raise AssertionError("Unexpected backend import: " + fullname)
        return None
sys.meta_path.insert(0, NoBackend())
from pydantic import ValidationError
from litl.core.config import load_recipe
from litl.core.errors import RecipeValidationError
from litl.core.registry import PluginRegistry, SlotKind
registry = PluginRegistry()
plugin = registry.get(SlotKind.EVALUATOR, "hf_perplexity")
from litl.evaluators.hf import HFPerplexityEvaluator, HFPerplexityEvaluatorConfig
assert plugin is HFPerplexityEvaluator
assert plugin.config_schema is HFPerplexityEvaluatorConfig
assert HFPerplexityEvaluatorConfig().eval_tokens == 1_000_000
if {offset} < 500:
    try:
        load_recipe(Path({str(path)!r}), registry=registry)
    except RecipeValidationError as error:
        assert "eval_offset" in str(error) and "real_train_tokens" in str(error)
        assert isinstance(error.__cause__, ValidationError)
    else:
        raise AssertionError("Leaking evaluator recipe was accepted")
else:
    validated = load_recipe(Path({str(path)!r}), registry=registry)
    assert isinstance(validated.evaluator_params, HFPerplexityEvaluatorConfig)
    assert validated.evaluator_params.eval_offset == {offset}
assert attempted == []
assert not any(name.split(".")[0] in blocked for name in sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _tokens() -> list[int]:
    # Repeated prefix and nonrepeating suffix make an offset bug observable.
    return [3] * 16 + [4 + (index * 7) % 59 for index in range(80)]


def _local_data(tmp_path: Path, source: str, tokens: list[int]) -> Path:
    path = tmp_path / ("eval.txt" if source == "local_text" else "eval.json")
    path.write_text(
        " ".join(f"t{token}" for token in tokens)
        if source == "local_text"
        else json.dumps(tokens),
        encoding="utf-8",
    )
    return path


def _evaluator(model: Path, data: Path, source: str, **overrides: Any) -> Evaluator:
    module = _module()
    config = module.HFPerplexityEvaluatorConfig.model_validate(
        {
            "dataset_source": source,
            "dataset_path": str(data),
            "tokenizer": str(model),
            "eval_tokens": 40,
            "seq_len": 8,
            "device": "cpu",
            "dtype": "float32",
            **overrides,
        }
    )
    return cast(Evaluator, module.HFPerplexityEvaluator(config))


def _snapshot(model: Path, parent: Path) -> CheckpointRef:
    from litl.learners.hf import HFLearner, HFLearnerConfig

    return HFLearner(HFLearnerConfig(model=str(model))).snapshot(parent)


def _assert_metrics(metrics: dict[str, float]) -> None:
    assert type(metrics) is dict
    assert {"loss", "perplexity", "eval_tokens", "num_chunks"} <= metrics.keys()
    assert all(type(key) is str for key in metrics)
    assert all(
        type(value) is float and math.isfinite(value) for value in metrics.values()
    )
    assert metrics["perplexity"] == pytest.approx(
        math.exp(metrics["loss"]), abs=1e-6, rel=0
    )
    assert metrics["eval_tokens"] == 40.0
    assert metrics["num_chunks"] == 5.0
    assert json.loads(json.dumps(metrics, allow_nan=False)) == metrics


def _reference_loss(model_path: Path, tokens: list[int]) -> float:
    """Independent next-token reference with equal non-overlapping chunks."""
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True
        ).eval()
        loss_sum = 0.0
        targets = 0
        for start in range(0, len(tokens), 8):
            ids = torch.tensor([tokens[start : start + 8]], dtype=torch.long)
            logits = model(input_ids=ids[:, :-1], use_cache=False).logits
            losses = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                ids[:, 1:].reshape(-1),
                reduction="none",
            )
            loss_sum += float(losses.double().sum())
            targets += losses.numel()
        return loss_sum / targets


def _files(path: Path) -> dict[str, bytes]:
    return {
        str(item.relative_to(path)): item.read_bytes()
        for item in path.rglob("*")
        if item.is_file()
    }


@pytest.mark.torch
@pytest.mark.parametrize("source", ["local_text", "local_tokens"])
def test_hf_evaluator_protocol_and_checkpoint_format_parity(
    tmp_path: Path, epigen_tiny_model: Path, source: str
) -> None:
    _module()
    data = _local_data(tmp_path, source, _tokens())
    snapshot = _snapshot(epigen_tiny_model, tmp_path / "snapshot")
    evaluator = _evaluator(epigen_tiny_model, data, source)
    # contracts.py has no EvaluatorContractTests; exercise its protocol directly.
    assert isinstance(evaluator, Evaluator)
    pretrained = evaluator.evaluate(CheckpointRef(epigen_tiny_model))
    saved = evaluator.evaluate(snapshot)
    _assert_metrics(pretrained)
    _assert_metrics(saved)
    for key in ("loss", "perplexity", "eval_tokens", "num_chunks"):
        assert saved[key] == pytest.approx(pretrained[key], abs=1e-6, rel=0)
    assert saved["loss"] == pytest.approx(
        _reference_loss(epigen_tiny_model, _tokens()[:40]), abs=1e-6, rel=0
    )


@pytest.mark.torch
@pytest.mark.parametrize("source", ["local_text", "local_tokens"])
@pytest.mark.parametrize("checkpoint_format", ["pretrained", "snapshot"])
def test_hf_evaluator_micro_batches_match_unchunked(
    tmp_path: Path, epigen_tiny_model: Path, source: str, checkpoint_format: str
) -> None:
    _module()
    data = _local_data(tmp_path, source, _tokens())
    checkpoint = (
        CheckpointRef(epigen_tiny_model)
        if checkpoint_format == "pretrained"
        else _snapshot(epigen_tiny_model, tmp_path / "snapshot")
    )
    results = [
        _evaluator(epigen_tiny_model, data, source, eval_micro_batch=size).evaluate(
            checkpoint
        )
        for size in (1, 2, 32, None)
    ]
    for result in results:
        _assert_metrics(result)
        for key in ("loss", "perplexity"):
            assert result[key] == pytest.approx(results[-1][key], abs=1e-6, rel=0)


@pytest.mark.torch
@pytest.mark.parametrize("source", ["local_text", "local_tokens"])
def test_hf_evaluator_offset_matches_exact_slice_and_is_repeatable(
    tmp_path: Path, epigen_tiny_model: Path, source: str
) -> None:
    _module()
    tokens = _tokens()
    data = _local_data(tmp_path, source, tokens)
    checkpoint = CheckpointRef(epigen_tiny_model)
    initial = _evaluator(epigen_tiny_model, data, source).evaluate(checkpoint)
    shifted = _evaluator(epigen_tiny_model, data, source, eval_offset=8)
    result = shifted.evaluate(checkpoint)
    _assert_metrics(result)
    assert shifted.evaluate(checkpoint) == result
    assert abs(result["loss"] - initial["loss"]) > 1e-6
    assert result["loss"] == pytest.approx(
        _reference_loss(epigen_tiny_model, tokens[8:48]), abs=1e-6, rel=0
    )
    sliced_dir = tmp_path / "sliced"
    sliced_dir.mkdir()
    sliced = _local_data(sliced_dir, source, tokens[8:48])
    explicit = _evaluator(epigen_tiny_model, sliced, source).evaluate(checkpoint)
    assert result == explicit


@pytest.mark.torch
@pytest.mark.parametrize("source", ["local_text", "local_tokens"])
@pytest.mark.parametrize("offset,available", [(0, 39), (8, 47), (48, 47)])
def test_hf_evaluator_rejects_short_streams(
    tmp_path: Path, epigen_tiny_model: Path, source: str, offset: int, available: int
) -> None:
    _module()
    data = _local_data(tmp_path, source, _tokens()[:available])
    with pytest.raises(ValueError, match=r"(?i)(token|stream|short|insufficient)"):
        _evaluator(epigen_tiny_model, data, source, eval_offset=offset).evaluate(
            CheckpointRef(epigen_tiny_model)
        )


@pytest.mark.torch
@pytest.mark.parametrize("source", ["local_text", "local_tokens"])
def test_hf_evaluator_step_directory_preserves_files_and_cpu_rng(
    tmp_path: Path, epigen_tiny_model: Path, source: str
) -> None:
    _module()
    torch = importlib.import_module("torch")
    step = tmp_path / "checkpoints" / "step_000002"
    snapshot = _snapshot(epigen_tiny_model, step / "learner")
    assert snapshot.path == step / "learner" / "hf"
    data = _local_data(tmp_path, source, _tokens())
    before = _files(tmp_path)
    rng = torch.get_rng_state().clone()
    try:
        evaluator = _evaluator(epigen_tiny_model, data, source)
        direct = evaluator.evaluate(snapshot)
        nested = evaluator.evaluate(CheckpointRef(step))
        _assert_metrics(nested)
        assert nested == direct
        assert evaluator.evaluate(CheckpointRef(step)) == nested
    finally:
        assert _files(tmp_path) == before
        assert torch.equal(torch.get_rng_state(), rng)


@pytest.mark.torch
@pytest.mark.parametrize("checkpoint_format", ["pretrained", "snapshot"])
@pytest.mark.parametrize(
    "failure",
    [
        "missing-directory",
        "missing-weights",
        "corrupt-weights",
        "missing-config",
        "corrupt-config",
    ],
)
def test_hf_evaluator_bad_checkpoints_fail_loudly(
    tmp_path: Path, epigen_tiny_model: Path, checkpoint_format: str, failure: str
) -> None:
    _module()
    checkpoint = (
        CheckpointRef(epigen_tiny_model)
        if checkpoint_format == "pretrained"
        else _snapshot(epigen_tiny_model, tmp_path / "snapshot")
    )
    if failure == "missing-directory":
        checkpoint = CheckpointRef(tmp_path / "absent-checkpoint")
    else:
        filename = (
            "model.safetensors"
            if failure.endswith("weights")
            else "config.json"
            if checkpoint_format == "pretrained"
            else "snapshot.json"
        )
        target = checkpoint.path / filename
        assert target.is_file()
        if failure.startswith("missing"):
            target.unlink()
        else:
            target.write_bytes(b"not a valid checkpoint\x00\xff")
    data = _local_data(tmp_path, "local_tokens", _tokens())
    evaluator = _evaluator(epigen_tiny_model, data, "local_tokens")
    with pytest.raises((ValueError, FileNotFoundError)) as caught:
        evaluator.evaluate(checkpoint)
    assert str(caught.value).strip(), "Checkpoint errors must explain the failure"
