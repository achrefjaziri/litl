"""Step 8 Pass A: offline HFSource acceptance tests, with runtime-only imports.

This pass targets the explicitly requested ``litl.sources.hf`` / ``hf`` API.
LADDER currently names ``litl.plugins.sources.hf`` / ``hf_causal_lm`` instead;
neither control docs nor implementation/packaging are changed by these tests.
Config uses ``model`` (local directory or Hub ID) and ``sampling_params``;
conditioning uses ``prompt`` plus optional temperature/top_p/top_k overrides.
Payload token_ids contain the prompt followed by the completion, with prompt_len
marking the boundary. Backend observations stay inside tests, never slot records.
"""

import importlib
import importlib.util
import json
import math
import os
import random
import shutil
import socket
import subprocess
import sys
import textwrap
import tomllib
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import wraps
from importlib import metadata
from pathlib import Path
from types import ModuleType
from typing import Any, ClassVar, cast, get_type_hints

import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from litl.core.budget import estimate_forward_flops, estimate_train_flops
from litl.core.config import RecipeConfig, validate_recipe
from litl.core.errors import LitlError
from litl.core.interfaces import (
    Capability,
    CheckpointRef,
    Example,
    GenerationResult,
    GenerationSpec,
    Provenance,
    SamplingParams,
    TrainableSource,
    UpdateResult,
    WeightUpdate,
)
from litl.core.registry import PluginRegistry, SlotKind
from litl.core.store import dumps_plain, loads_plain
from litl.testing import TrainableSourceContractTests

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def hf_module() -> ModuleType:
    # Import before optional-backend checks: Pass A must be red, not all skipped.
    return importlib.import_module("litl.sources.hf")


def _backend(name: str) -> ModuleType:
    if importlib.util.find_spec(name) is None:
        pytest.skip(f"Install the torch extra in Pass B (missing {name})")
    # A present but broken optional dependency must fail, never silently skip.
    return importlib.import_module(name)


@pytest.fixture
def tiny_gpt2(
    hf_module: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    deterministic_cpu: None,
) -> Path:
    """Create all model/tokenizer files locally; no Hub cache or network needed."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    torch = _backend("torch")
    transformers = _backend("transformers")
    tokenizers = _backend("tokenizers")
    path = tmp_path / "tiny-gpt2"
    vocabulary = {"[PAD]": 0, "[UNK]": 1, "[BOS]": 2}
    vocabulary.update({f"t{i}": i for i in range(3, 128)})
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocabulary, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    fast_tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        unk_token="[UNK]",
        bos_token="[BOS]",
        model_max_length=64,
    )
    fast_tokenizer.save_pretrained(path)
    config = transformers.GPT2Config(
        vocab_size=128,
        n_positions=64,
        n_ctx=64,
        n_embd=32,
        n_layer=2,
        n_head=2,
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
        model.save_pretrained(path, safe_serialization=True)
    return path


@dataclass
class SourceHarness:
    source: TrainableSource
    model: Any  # Test-only Hugging Face model; never returned across a slot boundary.


@pytest.fixture
def source_factory(
    hf_module: ModuleType, tiny_gpt2: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[..., SourceHarness]:
    """Observe the loaded model without prescribing HFSource's private fields."""
    transformers = _backend("transformers")
    original = transformers.AutoModelForCausalLM.from_pretrained
    loaded: list[Any] = []

    def load(*args: Any, **kwargs: Any) -> Any:
        model = original(*args, **kwargs)
        loaded.append(model)
        return model

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", load)

    def make(**overrides: Any) -> SourceHarness:
        params = hf_module.HFSourceConfig.model_validate(
            {
                "model": str(tiny_gpt2),
                "dtype": "float32",
                "device": "cpu",
                "lr": 0.001,
                "weight_decay": 0.0,
                "max_grad_norm": 1.0,
                "max_new_tokens": 4,
                "sampling_params": SamplingParams(),
                **overrides,
            }
        )
        count = len(loaded)
        source = hf_module.HFSource.from_config(params)
        assert len(loaded) == count + 1, "Load the configured local causal LM"
        assert isinstance(source, TrainableSource)
        return SourceHarness(source, loaded[-1])

    return make


def _spec(**sampling: Any) -> GenerationSpec:
    return GenerationSpec(
        "tiny-generation", n=2, conditioning={"prompt": "t4 t5 t6", **sampling}
    )


def _assert_plain(value: Any) -> None:
    """Stricter than the codec: these source boundaries contain only Python data."""
    if type(value) in (str, int, float, bool, type(None)):
        return
    if type(value) is dict:
        for key, item in value.items():
            assert type(key) is str
            _assert_plain(item)
        return
    if type(value) in (tuple, list):
        for item in value:
            _assert_plain(item)
        return
    pytest.fail(f"Non-plain source value: {type(value)!r}")


def _weights(model: Any) -> dict[str, Any]:
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def _assert_tensor_tree_equal(left: Any, right: Any) -> None:
    torch = _backend("torch")
    if torch.is_tensor(left):
        assert torch.is_tensor(right)
        assert left.dtype == right.dtype and left.shape == right.shape
        # Compare bytes as well as values (including the sign bit of zero).
        assert left.cpu().contiguous().numpy().tobytes() == (
            right.cpu().contiguous().numpy().tobytes()
        )
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_tensor_tree_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            _assert_tensor_tree_equal(a, b)
    else:
        assert left == right


def _manual_token_logprobs(
    model: Any, examples: tuple[Example, ...], *, temperature: float | None = None
) -> list[tuple[int, float]]:
    """Independent unpadded forwards with an explicit causal shift and mask."""
    torch = _backend("torch")
    training = model.training
    result: list[tuple[int, float]] = []
    try:
        model.eval()
        with torch.no_grad():
            for example in examples:
                tokens = example.payload["token_ids"]
                prompt_len = example.payload["prompt_len"]
                # The fixture has a distinct pad token (0); padding is trailing.
                unpadded = list(tokens)
                while unpadded and unpadded[-1] == 0:
                    unpadded.pop()
                ids = torch.tensor([unpadded], dtype=torch.long)
                logits = model(input_ids=ids, attention_mask=(ids != 0).long()).logits
                params = example.provenance.sampling_params
                assert params is not None
                scale = params.temperature if temperature is None else temperature
                log_probs = torch.log_softmax(logits[0, :-1] / scale, dim=-1)
                selected = log_probs.gather(-1, ids[0, 1:, None]).squeeze(-1)
                result.extend(
                    (int(unpadded[pos]), float(selected[pos - 1]))
                    for pos in range(prompt_len, len(unpadded))
                    if unpadded[pos] != 0
                )
    finally:
        model.train(training)
    return result


def _mean_logprob(model: Any, examples: tuple[Example, ...]) -> float:
    values = [value for _, value in _manual_token_logprobs(model, examples)]
    assert values
    return sum(values) / len(values)


def test_schema_and_class_metadata(hf_module: ModuleType) -> None:
    cls, schema = hf_module.HFSource, hf_module.HFSourceConfig
    assert cls.config_schema is schema
    assert issubclass(schema, BaseModel)
    assert schema.model_config["extra"] == "forbid"
    assert schema.model_config["frozen"] is True
    assert cls.capabilities == frozenset(
        {Capability.TRAINABLE, Capability.CONDITIONABLE}
    )
    hints = get_type_hints(cls)
    assert hints["capabilities"] == ClassVar[frozenset[Capability]]
    assert hints["config_schema"] == ClassVar[type[BaseModel]]
    assert callable(cls.from_config)
    assert {
        "model",
        "dtype",
        "device",
        "lr",
        "weight_decay",
        "max_grad_norm",
        "max_new_tokens",
        "sampling_params",
    } <= schema.model_fields.keys()
    config = schema.model_validate({"model": "offline-owner/model-id"})
    assert config.model == "offline-owner/model-id"
    assert config.sampling_params == SamplingParams()
    assert math.isfinite(config.lr) and config.lr > 0
    assert math.isfinite(config.weight_decay) and config.weight_decay >= 0
    assert math.isfinite(config.max_grad_norm) and config.max_grad_norm > 0
    assert config.max_new_tokens > 0
    with pytest.raises(ValidationError, match="extra_forbidden"):
        schema.model_validate({"model": "local", "unexpected": True})
    with pytest.raises(ValidationError, match="frozen_instance"):
        config.lr = 0.5


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model", ""),
        ("dtype", "not-a-dtype"),
        ("lr", 0.0),
        ("lr", float("nan")),
        ("weight_decay", -0.1),
        ("weight_decay", float("inf")),
        ("max_grad_norm", 0.0),
        ("max_grad_norm", float("inf")),
        ("max_new_tokens", 0),
        ("sampling_params", {"temperature": 0.0}),
        ("sampling_params", {"temperature": float("nan")}),
        ("sampling_params", {"top_p": 0.0}),
        ("sampling_params", {"top_p": 1.1}),
        ("sampling_params", {"top_k": -1}),
    ],
)
def test_schema_rejects_invalid_values(
    hf_module: ModuleType, field: str, value: Any
) -> None:
    with pytest.raises(ValidationError):
        hf_module.HFSourceConfig.model_validate({"model": "local", field: value})


class EmptyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SchemaOnlyPlugin:
    config_schema: ClassVar[type[BaseModel]] = EmptyConfig
    required_capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.TRAINABLE, Capability.CONDITIONABLE}
    )

    def __init__(self) -> None:
        raise AssertionError("validate_recipe must never instantiate a plugin")


@pytest.mark.torch
def test_validate_recipe_does_not_construct_source_or_load_weights(
    hf_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("validate_recipe must not construct HFSource or load weights")

    monkeypatch.setattr(hf_module.HFSource, "__init__", forbidden)
    monkeypatch.setattr(hf_module.HFSource, "from_config", forbidden)
    if importlib.util.find_spec("transformers") is not None:
        transformers = importlib.import_module("transformers")
        monkeypatch.setattr(
            transformers.AutoModelForCausalLM, "from_pretrained", forbidden
        )
        monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", forbidden)
    monkeypatch.setattr(
        metadata, "entry_points", lambda **kwargs: metadata.EntryPoints(())
    )
    registry = PluginRegistry()
    registry.register(SlotKind.SOURCE, "hf", hf_module.HFSource)
    for kind in (SlotKind.LEARNER, SlotKind.SIGNAL, SlotKind.OPTIMIZER):
        registry.register(kind, "schema-only", SchemaOnlyPlugin)
    recipe = RecipeConfig.model_validate(
        {
            "name": "schema-only",
            "loop": {},
            "budget": {"max_steps": 1},
            "source": {"type": "hf", "params": {"model": "not-downloaded/model"}},
            "learner": {"type": "schema-only"},
            "signal": {"type": "schema-only"},
            "optimizer": {"type": "schema-only"},
        }
    )
    validated = validate_recipe(recipe, registry)
    assert validated.recipe is recipe
    assert isinstance(validated.source_params, hf_module.HFSourceConfig)
    assert validated.source_params.sampling_params == SamplingParams()
    assert validated.resolved_recipe().source.params["model"] == "not-downloaded/model"


def test_hf_entrypoint_is_declared_and_discoverable(hf_module: ModuleType) -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert config["project"]["entry-points"]["litl.sources"]["hf"] == (
        "litl.sources.hf:HFSource"
    )
    assert PluginRegistry().get(SlotKind.SOURCE, "hf") is hf_module.HFSource


@pytest.mark.torch
@pytest.mark.parametrize("factory", ["constructor", "from_config"])
def test_missing_local_model_path_is_actionable_domain_error(
    hf_module: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    factory: str,
) -> None:
    missing = tmp_path / "not-created"
    assert missing.is_absolute() and not missing.exists()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    def deny_network(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("Missing local model paths must fail without network access")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket, "create_connection", deny_network)
    config = hf_module.HFSourceConfig(model=str(missing), device="cpu", dtype="float32")
    create = (
        hf_module.HFSource
        if factory == "constructor"
        else hf_module.HFSource.from_config
    )
    with pytest.raises(LitlError) as caught:
        create(config)

    diagnostic = str(caught.value)
    assert str(missing) in diagnostic
    explanation = diagnostic.replace(str(missing), "").lower()
    assert "local" in explanation and "model" in explanation
    assert any(
        phrase in explanation for phrase in ("does not exist", "not found", "missing")
    )
    assert "repo id" not in diagnostic.lower()
    assert "repo_id" not in diagnostic.lower()


@pytest.mark.torch
@pytest.mark.parametrize("override", [False, True])
def test_generation_payload_provenance_and_exact_accounting(
    source_factory: Callable[..., SourceHarness], tiny_gpt2: Path, override: bool
) -> None:
    configured = SamplingParams(temperature=0.7, top_p=0.9, top_k=8)
    harness = source_factory(sampling_params=configured)
    torch = _backend("torch")
    assert harness.model.config.n_layer == 2
    assert harness.model.config.n_embd == 32
    assert harness.model.config.n_head == 2
    assert harness.model.config.n_positions == 64
    assert all(
        parameter.dtype == torch.float32 and parameter.device.type == "cpu"
        for parameter in harness.model.parameters()
    )
    used = SamplingParams(temperature=1.5) if override else configured
    spec = _spec(temperature=1.5, top_p=1.0, top_k=0) if override else _spec()
    result = harness.source.generate(spec, seed=37)
    assert isinstance(result, GenerationResult)
    assert type(result.examples) is tuple and len(result.examples) == spec.n
    assert len({example.id for example in result.examples}) == spec.n
    tokenizer = _backend("transformers").AutoTokenizer.from_pretrained(
        tiny_gpt2, local_files_only=True
    )
    generated_tokens = 0
    for example in result.examples:
        assert isinstance(example, Example)
        _assert_plain(example.payload)
        _assert_plain(example.provenance.metadata)
        payload = example.payload
        tokens, prompt_len = payload["token_ids"], payload["prompt_len"]
        assert type(tokens) is list and all(type(token) is int for token in tokens)
        assert all(0 <= token < 128 for token in tokens)
        assert type(prompt_len) is int and 0 < prompt_len < len(tokens)
        assert tokens[:prompt_len] == tokenizer.encode("t4 t5 t6")
        assert 0 < len(tokens) - prompt_len <= 4
        assert type(payload["text"]) is str
        # Either full decoded text or completion-only text is valid display data;
        # training must use the exact stored token_ids in both cases.
        assert payload["text"] in (
            tokenizer.decode(tokens, skip_special_tokens=True),
            tokenizer.decode(tokens[prompt_len:], skip_special_tokens=True),
        )
        assert isinstance(example.provenance, Provenance)
        assert example.provenance.source == "hf"
        assert example.provenance.seed == 37
        assert example.provenance.sampling_params == used
        generated_tokens += len(tokens) - prompt_len
    assert type(result.generated_tokens) is int
    assert result.generated_tokens == generated_tokens > 0
    num_params = sum(parameter.numel() for parameter in harness.model.parameters())
    assert isinstance(result.flops, float) and math.isfinite(result.flops)
    assert result.flops == estimate_forward_flops(num_params, generated_tokens) > 0


@pytest.mark.torch
def test_generation_is_bit_exact_and_preserves_python_numpy_rng(
    source_factory: Callable[..., SourceHarness], deterministic_cpu: None
) -> None:
    source = source_factory().source
    state = deepcopy(source.state_dict())
    python_rng, numpy_rng = random.getstate(), deepcopy(np.random.get_state())
    first = source.generate(_spec(temperature=0.7), seed=21)
    assert random.getstate() == python_rng
    assert dumps_plain(np.random.get_state()) == dumps_plain(numpy_rng)
    source.generate(_spec(), seed=99)
    source.load_state_dict(deepcopy(state))
    second = source.generate(_spec(temperature=0.7), seed=21)
    assert [ex.payload["token_ids"] for ex in first.examples] == [
        ex.payload["token_ids"] for ex in second.examples
    ]
    assert [ex.payload["text"] for ex in first.examples] == [
        ex.payload["text"] for ex in second.examples
    ]
    assert random.getstate() == python_rng
    assert dumps_plain(np.random.get_state()) == dumps_plain(numpy_rng)


@pytest.mark.torch
def test_control_state_is_plain_before_and_after_update(
    source_factory: Callable[..., SourceHarness],
) -> None:
    source = source_factory().source
    for stage in range(3):
        state = source.state_dict()
        assert type(state) is dict
        _assert_plain(state)
        restored = loads_plain(dumps_plain(state))
        assert restored == state
        source.load_state_dict(restored)
        assert source.state_dict() == state
        if stage == 0:
            examples = source.generate(_spec(), seed=17).examples
        elif stage == 1:
            source.update_weights(WeightUpdate(examples, (1.0, -0.5)))


@pytest.mark.torch
@pytest.mark.parametrize("temperature", [0.7, 1.5])
def test_update_uses_exact_temperature_scaled_completion_logprobs(
    source_factory: Callable[..., SourceHarness],
    monkeypatch: pytest.MonkeyPatch,
    temperature: float,
) -> None:
    torch = _backend("torch")
    harness = source_factory()
    generated = harness.source.generate(_spec(temperature=temperature), seed=17)
    examples = []
    for index, example in enumerate(generated.examples):
        payload = deepcopy(example.payload)
        # Unequal completion lengths and explicit trailing pads expose both masks.
        tokens = payload["token_ids"]
        if index and len(tokens) - payload["prompt_len"] > 1:
            tokens = tokens[:-1]
        payload["token_ids"] = tokens + [0] * (index + 1)
        examples.append(replace(example, payload=payload))
    batch = tuple(examples)
    expected = sorted(_manual_token_logprobs(harness.model, batch))
    unscaled = sorted(_manual_token_logprobs(harness.model, batch, temperature=1.0))
    assert expected and len(expected) == len(unscaled)
    assert not np.allclose(
        [value for _, value in expected],
        [value for _, value in unscaled],
        atol=1e-5,
        rtol=0,
    ), "Fixture must distinguish the recorded temperature from T=1"

    captured: list[Any] = []
    tensor_log_softmax = torch.Tensor.log_softmax
    torch_log_softmax = torch.log_softmax

    def record(result: Any) -> Any:
        if result.requires_grad and result.shape[-1] == 128:
            result.retain_grad()
            captured.append(result)
        return result

    def tensor_spy(tensor: Any, *args: Any, **kwargs: Any) -> Any:
        return record(tensor_log_softmax(tensor, *args, **kwargs))

    def torch_spy(*args: Any, **kwargs: Any) -> Any:
        return record(torch_log_softmax(*args, **kwargs))

    # F.log_softmax delegates to Tensor.log_softmax. Cover the torch API too.
    # Observe autograd-used entries, not a separately reported diagnostic metric.
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "log_softmax", tensor_spy)
        patch.setattr(torch, "log_softmax", torch_spy)
        result = harness.source.update_weights(WeightUpdate(batch, (1.0, 1.0)))
    observed: list[tuple[int, float]] = []
    for log_probs in captured:
        if log_probs.grad is None:
            continue
        used = log_probs.grad.detach().reshape(-1, 128) != 0
        rows, tokens = used.nonzero(as_tuple=True)
        values = log_probs.detach().reshape(-1, 128)[rows, tokens]
        observed.extend(zip(tokens.tolist(), values.tolist(), strict=True))
    observed.sort()
    assert [token for token, _ in observed] == [token for token, _ in expected], (
        "Only completion tokens may contribute gradients; exclude prompt and padding"
    )
    np.testing.assert_allclose(
        [value for _, value in observed],
        [value for _, value in expected],
        atol=1e-5,
        rtol=0,
    )
    assert isinstance(result, UpdateResult)


def _capture_adam_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[dict[str, Any]], list[dict[int, Any]]]:
    torch = _backend("torch")
    states: list[dict[str, Any]] = []
    gradients: list[dict[int, Any]] = []
    original = torch.optim.AdamW.step

    def step(optimizer: Any, *args: Any, **kwargs: Any) -> Any:
        gradients.append(
            {
                index: parameter.grad.detach().clone()
                for index, parameter in enumerate(
                    p for group in optimizer.param_groups for p in group["params"]
                )
                if parameter.grad is not None
            }
        )
        result = original(optimizer, *args, **kwargs)
        states.append(deepcopy(optimizer.state_dict()))
        return result

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    return states, gradients


@pytest.mark.torch
def test_update_never_retokenizes_text(
    source_factory: Callable[..., SourceHarness], monkeypatch: pytest.MonkeyPatch
) -> None:
    left, right = source_factory(), source_factory()
    batch = left.source.generate(_spec(temperature=0.7), seed=17).examples
    altered = tuple(
        replace(example, payload={**example.payload, "text": "unrelated " * 200})
        for example in batch
    )
    states, gradients = _capture_adam_steps(monkeypatch)
    original = left.source.update_weights(WeightUpdate(batch, (1.0, -0.5)))

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("update_weights must not tokenize display text")

    transformers = _backend("transformers")
    for name in ("__call__", "encode", "encode_plus", "batch_encode_plus", "tokenize"):
        monkeypatch.setattr(transformers.PreTrainedTokenizerFast, name, forbidden)
    changed = right.source.update_weights(WeightUpdate(altered, (1.0, -0.5)))
    assert original.metrics == changed.metrics
    assert original.flops == changed.flops
    assert len(gradients) == len(states) == 2 and gradients[0]
    _assert_tensor_tree_equal(gradients[0], gradients[1])
    _assert_tensor_tree_equal(states[0], states[1])
    _assert_tensor_tree_equal(_weights(left.model), _weights(right.model))


@pytest.mark.torch
def test_advantage_sign_moves_generated_token_logprob_in_opposite_directions(
    source_factory: Callable[..., SourceHarness],
) -> None:
    positive, negative = source_factory(), source_factory()
    batch = positive.source.generate(_spec(temperature=1.5), seed=17).examples
    before = _mean_logprob(positive.model, batch)
    assert before == _mean_logprob(negative.model, batch)
    positive.source.update_weights(WeightUpdate(batch, (1.0, 1.0)))
    negative.source.update_weights(WeightUpdate(batch, (-1.0, -1.0)))
    assert _mean_logprob(positive.model, batch) > before
    assert _mean_logprob(negative.model, batch) < before


@pytest.mark.torch
def test_update_metrics_flops_clipping_and_finite_weights(
    source_factory: Callable[..., SourceHarness], monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = _backend("torch")
    harness = source_factory(max_grad_norm=0.05)
    batch = harness.source.generate(_spec(), seed=17).examples
    _, gradients = _capture_adam_steps(monkeypatch)
    result = harness.source.update_weights(WeightUpdate(batch, (100.0, 50.0)))
    assert isinstance(result, UpdateResult)
    assert {"loss", "grad_norm", "mean_logprob"} <= result.metrics.keys()
    assert all(
        type(value) is float and math.isfinite(value)
        for value in result.metrics.values()
    )
    _assert_plain(result.metrics)
    assert isinstance(result.flops, float) and math.isfinite(result.flops)
    num_params = sum(parameter.numel() for parameter in harness.model.parameters())
    completion_tokens = sum(
        sum(token != 0 for token in ex.payload["token_ids"][ex.payload["prompt_len"] :])
        for ex in batch
    )
    assert result.flops == estimate_train_flops(num_params, completion_tokens) > 0
    assert len(gradients) == 1 and gradients[0]
    norm = math.sqrt(
        sum(float(g.double().square().sum()) for g in gradients[0].values())
    )
    assert 0 < norm <= 0.05 + 1e-6
    assert all(bool(torch.isfinite(p).all()) for p in harness.model.parameters())


@pytest.mark.torch
@pytest.mark.parametrize(
    "case", ["empty", "length", "nan", "inf", "negative-inf", "token_ids", "prompt_len"]
)
def test_update_rejects_invalid_inputs_before_mutating_weights(
    source_factory: Callable[..., SourceHarness], case: str
) -> None:
    harness = source_factory()
    batch = harness.source.generate(_spec(), seed=17).examples
    update = WeightUpdate(batch, (1.0, 1.0))
    if case == "empty":
        update = WeightUpdate((), ())
    elif case == "length":
        # WeightUpdate validates construction already. Bypass that guard solely to
        # verify HFSource's own boundary validation, rather than retest the record.
        object.__setattr__(update, "advantages", (1.0,))
    elif case in ("nan", "inf", "negative-inf"):
        value = {"nan": math.nan, "inf": math.inf, "negative-inf": -math.inf}[case]
        update = WeightUpdate(batch, (1.0, value))
    else:
        payload = deepcopy(batch[-1].payload)
        del payload[case]
        update = WeightUpdate(
            (batch[0], replace(batch[-1], payload=payload)), (1.0, 1.0)
        )
    before = _weights(harness.model)
    with pytest.raises(ValueError) as caught:
        harness.source.update_weights(update)
    assert str(caught.value).strip(), "Invalid inputs need an actionable error"
    _assert_tensor_tree_equal(before, _weights(harness.model))


@pytest.mark.torch
@pytest.mark.parametrize(
    "sampling", [SamplingParams(top_p=0.9), SamplingParams(top_k=8), None]
)
def test_update_rejects_truncated_or_unrecorded_sampling(
    source_factory: Callable[..., SourceHarness], sampling: SamplingParams | None
) -> None:
    harness = source_factory()
    examples = harness.source.generate(_spec(), seed=17).examples
    bad = replace(
        examples[-1],
        provenance=replace(examples[-1].provenance, sampling_params=sampling),
    )
    before = _weights(harness.model)
    with pytest.raises(ValueError, match="(?i)(sampling|top_p|top_k|provenance)"):
        harness.source.update_weights(WeightUpdate((examples[0], bad), (1.0, 1.0)))
    _assert_tensor_tree_equal(before, _weights(harness.model))


@pytest.mark.torch
@pytest.mark.usefixtures("deterministic_cpu")
class TestHFSourceContracts(TrainableSourceContractTests):
    @pytest.fixture(autouse=True)
    def setup_factory(self, source_factory: Callable[..., SourceHarness]) -> None:
        self.factory = source_factory

    def make_source(self) -> TrainableSource:
        return self.factory().source

    def make_generation_spec(self) -> GenerationSpec:
        return _spec()

    def make_weight_update(self, examples: tuple[Example, ...]) -> WeightUpdate:
        return WeightUpdate(examples, tuple(1.0 for _ in examples))


@pytest.mark.torch
def test_snapshot_restores_weights_and_adamw_next_step_bit_exactly(
    source_factory: Callable[..., SourceHarness],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = source_factory()
    batch = harness.source.generate(_spec(temperature=0.7), seed=17).examples
    states, _ = _capture_adam_steps(monkeypatch)
    # Warm up AdamW so an empty/recreated optimizer cannot satisfy this test.
    harness.source.update_weights(WeightUpdate(batch, (1.0, -0.5)))
    assert len(states) == 1 and states[0]["state"]
    for state in states[0]["state"].values():
        assert {"step", "exp_avg", "exp_avg_sq"} <= state.keys()
        assert float(state["step"]) == 1
    checkpoint = harness.source.snapshot(tmp_path / "checkpoint")
    assert isinstance(checkpoint, CheckpointRef) and checkpoint.path.exists()
    assert checkpoint.path.resolve().is_relative_to((tmp_path / "checkpoint").resolve())
    control, weights = deepcopy(harness.source.state_dict()), _weights(harness.model)
    branch = source_factory()
    branch.source.load_state_dict(deepcopy(control))
    branch.source.restore(checkpoint)
    _assert_tensor_tree_equal(weights, _weights(branch.model))
    update = WeightUpdate(batch, (-0.25, 0.75))
    expected = branch.source.update_weights(update)
    expected_weights, expected_optimizer = _weights(branch.model), states[-1]
    assert all(
        float(state["step"]) == 2 for state in expected_optimizer["state"].values()
    )

    harness.source.update_weights(WeightUpdate(batch, (3.0, -2.0)))
    assert any(
        not np.array_equal(weights[key].numpy(), value.numpy())
        for key, value in _weights(harness.model).items()
    )
    harness.source.load_state_dict(deepcopy(control))
    harness.source.restore(checkpoint)
    _assert_tensor_tree_equal(weights, _weights(harness.model))
    actual = harness.source.update_weights(update)
    assert actual.metrics == expected.metrics
    assert actual.flops == expected.flops
    _assert_tensor_tree_equal(expected_weights, _weights(harness.model))
    _assert_tensor_tree_equal(expected_optimizer, states[-1])


@pytest.mark.torch
def test_snapshot_uses_safetensors_and_weights_only_optimizer_loading(
    source_factory: Callable[..., SourceHarness],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = _backend("torch")
    harness = source_factory()
    batch = harness.source.generate(_spec(), seed=17).examples
    harness.source.update_weights(WeightUpdate(batch, (1.0, -0.5)))
    checkpoint = harness.source.snapshot(tmp_path / "safe-checkpoint")
    directory = checkpoint.path if checkpoint.path.is_dir() else checkpoint.path.parent
    safe_files = list(directory.rglob("*.safetensors"))
    assert safe_files, "Model weights must be saved as safetensors"
    safe = _backend("safetensors.torch")
    saved: dict[str, Any] = {}
    for path in safe_files:
        saved.update(safe.load_file(path, device="cpu"))
    assert saved
    # Tied lm_head weights may be omitted by safe_serialization.
    model_weights = harness.model.state_dict()
    assert "transformer.wte.weight" in saved
    for key, value in saved.items():
        _assert_tensor_tree_equal(value, model_weights[key])
    assert not list(directory.rglob("pytorch_model*.bin"))
    assert not list(directory.rglob("*.pkl"))
    original = torch.load
    loaded: list[Any] = []

    def load(*args: Any, **kwargs: Any) -> Any:
        assert kwargs.get("weights_only") is True, (
            "Explicitly restrict optimizer loading"
        )
        result = original(*args, **kwargs)
        loaded.append(result)
        return result

    monkeypatch.setattr(torch, "load", load)
    harness.source.restore(checkpoint)
    assert any(
        isinstance(value, dict) and value.get("state") and "param_groups" in value
        for value in loaded
    ), "Restore must load the nonempty AdamW state with weights_only=True"


@pytest.mark.torch
@pytest.mark.parametrize("action", ["imports", "manifest", "cli-help"])
def test_core_stays_lazy_with_installed_hf_entrypoint(
    hf_module: ModuleType, tmp_path: Path, action: str
) -> None:
    # These are genuine installed dependencies/entry points, not stub modules.
    for dependency in ("torch", "transformers"):
        if importlib.util.find_spec(dependency) is None:
            pytest.skip(f"Install the torch extra in Pass B (missing {dependency})")
    registered = metadata.entry_points(group="litl.sources")
    assert any(
        ep.name == "hf" and ep.value == "litl.sources.hf:HFSource" for ep in registered
    )
    record = tmp_path / "imports.json"
    startup = textwrap.dedent(
        f"""
        import atexit
        import importlib.abc
        import importlib.util
        import json
        import sys
        from pathlib import Path

        assert importlib.util.find_spec("torch") is not None
        assert importlib.util.find_spec("transformers") is not None
        attempted = []

        class NoBackend(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in {{"torch", "transformers"}}:
                    attempted.append(fullname)
                    raise AssertionError("Unexpected backend import: " + fullname)
                return None

        sys.meta_path.insert(0, NoBackend())
        def record_imports():
            Path({str(record)!r}).write_text(json.dumps({{
                "modules": sorted(sys.modules), "attempted": attempted,
            }}))
        atexit.register(record_imports)
        """
    )
    (tmp_path / "sitecustomize.py").write_text(startup, encoding="utf-8")
    script = textwrap.dedent(
        """
        import importlib
        from importlib import metadata
        for name in (
            "litl.core.config", "litl.core.registry", "litl.core.loop",
            "litl.core.manifest", "litl.testing.contracts", "litl.cli",
        ):
            importlib.import_module(name)
        entries = metadata.entry_points(group="litl.sources")
        assert any(ep.name == "hf" for ep in entries)
        """
    )
    if action == "manifest":
        script += textwrap.dedent(
            f"""
            from pathlib import Path
            from litl.core.config import RecipeConfig
            from litl.core.manifest import write_manifest
            recipe = RecipeConfig.model_validate({{
                "name": "lazy", "loop": {{}},
                "budget": {{"max_steps": 1}},
                "source": {{"type": "hf", "params": {{"model": "unused/model"}}}},
                "learner": {{"type": "unused"}},
                "signal": {{"type": "unused"}},
                "optimizer": {{"type": "unused"}},
            }})
            manifest = write_manifest(Path({str(tmp_path / "run")!r}), recipe)
            assert any(ep["name"] == "hf" for ep in manifest["plugins"]["sources"])
            """
        )
    if action == "cli-help":
        executable = shutil.which("litl")
        assert executable is not None, "Install the litl console script"
        command = [sys.executable, executable, "--help"]
    else:
        command = [sys.executable, "-c", script]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(tmp_path), str(ROOT / "src"), environment.get("PYTHONPATH", "")]
    )
    result = subprocess.run(
        command,
        env=environment,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert record.is_file(), "The fresh-process import guard must actually execute"
    imports = json.loads(record.read_text())
    assert imports["attempted"] == []
    modules = cast(list[str], imports["modules"])
    assert not any(name.split(".")[0] in {"torch", "transformers"} for name in modules)
    assert "Unexpected backend import" not in result.stderr
    if action == "cli-help":
        assert "usage:" in result.stdout.lower() and "search" in result.stdout


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_trainable_source_rejects_16_bit_master_weights(
    hf_module: ModuleType, dtype: str
) -> None:
    with pytest.raises(ValidationError) as caught:
        hf_module.HFSourceConfig(model="offline/local-model", dtype=dtype)
    message = str(caught.value).lower()
    assert "trainable" in message and "master" in message
    assert "16-bit" in message and "float32" in message
    assert hf_module.HFSourceConfig(model="local", dtype="float32").dtype == "float32"


@pytest.mark.torch
@pytest.mark.parametrize(
    "corruption",
    [
        "param_groups",
        "unknown_parameter",
        "extra_state_key",
        "missing_state_key",
        "step_vector",
        "step_negative",
        "step_fractional",
        "step_nan",
        "step_inf",
        "exp_avg_shape",
        "exp_avg_dtype",
        "exp_avg_nan",
        "exp_avg_sq_shape",
        "exp_avg_sq_dtype",
        "exp_avg_sq_negative",
    ],
)
def test_restore_rejects_invalid_adamw_without_mutating_live_state(
    source_factory: Callable[..., SourceHarness], tmp_path: Path, corruption: str
) -> None:
    torch = _backend("torch")
    harness = source_factory()
    source = harness.source
    batch = source.generate(_spec(), seed=17).examples
    source.update_weights(WeightUpdate(batch, (1.0, -0.5)))
    checkpoint = source.snapshot(tmp_path / "saved")
    # Make the live state different, so a premature weight/optimizer restore is visible.
    source.update_weights(WeightUpdate(batch, (-0.25, 0.75)))
    live = source.snapshot(tmp_path / "live")
    before_weights = _weights(harness.model)
    before_control = deepcopy(source.state_dict())
    before_optimizer = torch.load(
        live.path / "optimizer.pt", map_location="cpu", weights_only=True
    )
    state = torch.load(
        checkpoint.path / "optimizer.pt", map_location="cpu", weights_only=True
    )
    entry = next(iter(state["state"].values()))
    if corruption == "param_groups":
        state["param_groups"][0]["lr"] *= 2
    elif corruption == "unknown_parameter":
        state["state"][max(state["state"]) + 1] = deepcopy(entry)
    elif corruption == "extra_state_key":
        entry["unexpected"] = torch.tensor(1.0)
    elif corruption == "missing_state_key":
        del entry["exp_avg"]
    elif corruption.startswith("step_"):
        entry["step"] = {
            "step_vector": torch.tensor([1.0]),
            "step_negative": torch.tensor(-1.0),
            "step_fractional": torch.tensor(1.5),
            "step_nan": torch.tensor(float("nan")),
            "step_inf": torch.tensor(float("inf")),
        }[corruption]
    else:
        moment, invalid = corruption.rsplit("_", 1)
        if invalid == "shape":
            entry[moment] = entry[moment].reshape(-1)[:1].clone()
        elif invalid == "dtype":
            entry[moment] = entry[moment].double()
        elif invalid == "nan":
            entry[moment].fill_(float("nan"))
        else:
            assert invalid == "negative"
            entry[moment].fill_(-1.0)
    torch.save(state, checkpoint.path / "optimizer.pt")
    try:
        with pytest.raises(ValueError, match="(?i)(adamw|optimizer|moment|step)"):
            source.restore(checkpoint)
    finally:
        _assert_tensor_tree_equal(before_weights, _weights(harness.model))
        assert source.state_dict() == before_control
        after = source.snapshot(tmp_path / "after-rejection")
        _assert_tensor_tree_equal(
            before_optimizer,
            torch.load(
                after.path / "optimizer.pt", map_location="cpu", weights_only=True
            ),
        )


def test_upstream_profile_schema_defaults_without_backends(
    hf_module: ModuleType,
) -> None:
    schema = hf_module.HFSourceConfig
    values = schema.model_validate({"model": "offline/local"}).model_dump()
    assert {
        key: values.get(key)
        for key in ("objective", "stop_on_eos", "revision", "gradient_checkpointing")
    } == {
        "objective": "recorded_policy",
        "stop_on_eos": True,
        "revision": None,
        "gradient_checkpointing": False,
    }
    configured = schema.model_validate(
        {
            "model": "offline/local",
            "objective": "epigen_upstream",
            "stop_on_eos": False,
            "revision": "pinned-revision",
            "gradient_checkpointing": True,
        }
    )
    assert configured.objective == "epigen_upstream"
    assert configured.stop_on_eos is False
    assert configured.revision == "pinned-revision"
    assert configured.gradient_checkpointing is True


def test_allow_tf32_is_strict_opt_in_without_backends(hf_module: ModuleType) -> None:
    schema = hf_module.HFSourceConfig
    default = schema.model_validate({"model": "offline/local"})
    assert default.model_dump().get("allow_tf32") is False
    for enabled in (False, True):
        configured = schema.model_validate(
            {"model": "offline/local", "allow_tf32": enabled}
        )
        assert configured.model_dump()["allow_tf32"] is enabled


@pytest.mark.parametrize("value", [None, 0, 1, 0.0, "false", "true"])
def test_allow_tf32_rejects_non_booleans(hf_module: ModuleType, value: Any) -> None:
    with pytest.raises(ValidationError, match="bool_type"):
        hf_module.HFSourceConfig.model_validate(
            {"model": "offline/local", "allow_tf32": value}
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("objective", "unknown"),
        ("objective", None),
        ("revision", 123),
    ],
)
def test_upstream_profile_schema_rejects_invalid_values(
    hf_module: ModuleType,
    field: str,
    value: Any,
) -> None:
    schema = hf_module.HFSourceConfig
    # Prove the field exists first; extra_forbidden is not field validation.
    schema.model_validate(
        {
            "model": "offline/local",
            "objective": "epigen_upstream",
            "revision": "revision-a",
        }
    )
    with pytest.raises(ValidationError, match=field):
        schema.model_validate({"model": "offline/local", field: value})


def test_revision_participates_in_resolved_recipe_and_cache_identity(
    hf_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litl.core.cache import make_cache_key

    monkeypatch.setattr(
        metadata, "entry_points", lambda **kwargs: metadata.EntryPoints(())
    )
    registry = PluginRegistry()
    registry.register(SlotKind.SOURCE, "hf", hf_module.HFSource)
    for kind in (SlotKind.LEARNER, SlotKind.SIGNAL, SlotKind.OPTIMIZER):
        registry.register(kind, "schema-only", SchemaOnlyPlugin)
    hashes, keys = [], []
    for revision in (None, "revision-a", "revision-b"):
        recipe = RecipeConfig.model_validate(
            {
                "name": "revision-identity",
                "loop": {},
                "budget": {"max_steps": 1},
                "source": {
                    "type": "hf",
                    "params": {"model": "offline/model", "revision": revision},
                },
                "learner": {"type": "schema-only"},
                "signal": {"type": "schema-only"},
                "optimizer": {"type": "schema-only"},
            }
        )
        resolved = validate_recipe(recipe, registry).resolved_recipe()
        assert resolved.source.params["revision"] == revision
        hashes.append(resolved.canonical_hash())
        keys.append(
            make_cache_key(
                component_type="hf",
                cache_version="1",
                canonical_config=resolved.source.model_dump(mode="json"),
                input_hashes=(),
                seed=17,
            )
        )
    assert len(set(hashes)) == len(set(keys)) == 3


@pytest.mark.torch
@pytest.mark.parametrize("stop_on_eos", [False, True])
def test_eos_profile_preserves_lossless_tokens_and_tokenizer_identity(
    source_factory: Callable[..., SourceHarness],
    tiny_gpt2: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop_on_eos: bool,
) -> None:
    torch = _backend("torch")
    # Enable an actual EOS in both model and tokenizer, keeping PAD distinct.
    config_path = tiny_gpt2 / "config.json"
    config = json.loads(config_path.read_text())
    config["eos_token_id"] = 3
    config_path.write_text(json.dumps(config))
    generation_path = tiny_gpt2 / "generation_config.json"
    generation = json.loads(generation_path.read_text())
    generation["eos_token_id"] = 3
    generation_path.write_text(json.dumps(generation))
    tokenizer = _backend("transformers").AutoTokenizer.from_pretrained(tiny_gpt2)
    tokenizer.eos_token = "t3"
    tokenizer.save_pretrained(tiny_gpt2)
    tokenizer = _backend("transformers").AutoTokenizer.from_pretrained(tiny_gpt2)
    harness = source_factory(stop_on_eos=stop_on_eos, max_new_tokens=5)
    original_generate = harness.model.generate
    raw: list[list[int]] = []

    def generate(*args: Any, **kwargs: Any) -> Any:
        output = original_generate(*args, **kwargs)
        raw.extend(output.tolist())
        return output

    def force_eos(module: Any, args: Any, output: Any) -> Any:
        logits = torch.full_like(output, -float("inf"))
        logits[..., 3] = 0.0
        return logits

    monkeypatch.setattr(harness.model, "generate", generate)
    handle = harness.model.lm_head.register_forward_hook(force_eos)
    try:
        generated = harness.source.generate(_spec(), seed=17)
    finally:
        handle.remove()
    count = 1 if stop_on_eos else 5
    assert generated.generated_tokens == 2 * count
    assert len(raw) == len(generated.examples) == 2
    for example, tokens in zip(generated.examples, raw, strict=True):
        assert example.payload["token_ids"] == tokens == [4, 5, 6] + [3] * count
        assert example.payload["prompt_len"] == 3
        assert example.payload["tokenizer_id"] == importlib.import_module(
            "litl.sources.hf"
        )._tokenizer_fingerprint(tokenizer)
        assert len(example.payload["tokenizer_id"]) == 64
        assert int(example.payload["tokenizer_id"], 16) >= 0
        _assert_plain(example.payload)


def _upstream_examples() -> tuple[Example, ...]:
    return tuple(
        Example(
            f"upstream-{i}",
            {"token_ids": tokens, "prompt_len": 3},
            Provenance("fixture", 17, SamplingParams()),
        )
        for i, tokens in enumerate(
            ([4, 5, 6, 9, 10, 11, 12], [20, 21, 22, 30, 31, 32, 33])
        )
    )


def _seeded_update(
    examples: tuple[Example, ...], advantages: tuple[float, ...], seed: int
) -> WeightUpdate:
    # Runtime lookup lets tests collect/type-check before the new field exists.
    record = importlib.import_module("litl.core.interfaces").WeightUpdate
    return cast(WeightUpdate, record(examples, advantages, seed=seed))


@pytest.mark.torch
@pytest.mark.parametrize("unequal_lengths", [False, True])
def test_upstream_objective_matches_completion_token_mean_loss_and_gradients(
    source_factory: Callable[..., SourceHarness],
    monkeypatch: pytest.MonkeyPatch,
    unequal_lengths: bool,
) -> None:
    torch = _backend("torch")
    harness = source_factory(objective="epigen_upstream", max_grad_norm=1e6)
    oracle = deepcopy(harness.model)
    oracle.train()
    examples, advantages = _upstream_examples(), (1.25, -0.5)
    if unequal_lengths:
        examples = (
            examples[0],
            replace(
                examples[1],
                payload={
                    **examples[1].payload,
                    "token_ids": examples[1].payload["token_ids"][:-1],
                },
            ),
        )
    losses = []
    total_targets = 0
    for example, advantage in zip(examples, advantages, strict=True):
        # Slice BEFORE forwarding: no prompt context or prompt->completion target.
        ids = torch.tensor([example.payload["token_ids"][3:]], dtype=torch.long)
        logits = oracle(input_ids=ids[:, :-1], use_cache=False).logits
        selected = logits.log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
        losses.append(-advantage * selected.sum())
        total_targets += selected.numel()
    loss = torch.stack(losses).sum() / total_targets
    loss.backward()
    expected = {name: p.grad.detach().clone() for name, p in oracle.named_parameters()}
    observed: dict[str, Any] = {}
    original_step = torch.optim.AdamW.step

    def step(optimizer: Any, *args: Any, **kwargs: Any) -> Any:
        assert harness.model.training, (
            "Upstream gradient recomputation runs in train mode"
        )
        observed.update(
            {
                name: p.grad.detach().clone()
                for name, p in harness.model.named_parameters()
            }
        )
        return original_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    before = _weights(harness.model)
    result = harness.source.update_weights(_seeded_update(examples, advantages, 91))
    assert result.metrics["loss"] == pytest.approx(float(loss.detach()), abs=1e-6)
    assert observed.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(
            observed[name],
            expected[name],
            atol=1e-6,
            rtol=1e-5,
            msg=lambda message, name=name: f"{name}: {message}",
        )
    assert any(
        not torch.equal(before[name], value)
        for name, value in harness.model.state_dict().items()
    )


@pytest.mark.torch
def test_upstream_dropout_uses_update_seed_and_preserves_global_cpu_rng(
    source_factory: Callable[..., SourceHarness],
    tiny_gpt2: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = _backend("torch")
    config_path = tiny_gpt2 / "config.json"
    config = json.loads(config_path.read_text())
    config.update(resid_pdrop=0.1, embd_pdrop=0.1, attn_pdrop=0.1)
    config_path.write_text(json.dumps(config))

    def run_case(
        seed: int, force_eval: bool
    ) -> tuple[Any, dict[str, Any], dict[str, Any]]:
        harness = source_factory(objective="epigen_upstream", max_grad_norm=1e6)
        assert any(
            isinstance(m, torch.nn.Dropout) and m.p == 0.1
            for m in harness.model.modules()
        )
        gradients: dict[str, Any] = {}
        modes = []
        original_step = torch.optim.AdamW.step
        original_forward = harness.model.forward

        def forward(*args: Any, **kwargs: Any) -> Any:
            if force_eval:
                harness.model.eval()
            modes.append(harness.model.training)
            return original_forward(*args, **kwargs)

        def step(optimizer: Any, *args: Any, **kwargs: Any) -> Any:
            gradients.update(
                {
                    name: p.grad.detach().clone()
                    for name, p in harness.model.named_parameters()
                }
            )
            return original_step(optimizer, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(harness.model, "forward", forward)
            patch.setattr(torch.optim.AdamW, "step", step)
            rng = torch.get_rng_state().clone()
            result = harness.source.update_weights(
                _seeded_update(_upstream_examples(), (1.0, 1.0), seed)
            )
            assert torch.equal(torch.get_rng_state(), rng)
        assert modes and all(mode is (not force_eval) for mode in modes)
        return result.metrics["loss"], gradients, _weights(harness.model)

    outcomes = [
        run_case(seed, force_eval)
        for seed, force_eval in ((91, False), (91, False), (92, False), (91, True))
    ]
    _assert_tensor_tree_equal(outcomes[0], outcomes[1])
    for index in (2, 3):
        assert outcomes[0][0] != outcomes[index][0]
        for part in (1, 2):
            assert any(
                not torch.equal(outcomes[0][part][name], outcomes[index][part][name])
                for name in outcomes[0][part]
            )


@pytest.mark.torch
def test_source_gradient_checkpointing_generates_and_updates(
    source_factory: Callable[..., SourceHarness],
) -> None:
    torch = _backend("torch")
    harness = source_factory(gradient_checkpointing=True, objective="epigen_upstream")
    assert harness.model.is_gradient_checkpointing
    generated = harness.source.generate(_spec(), seed=17)
    before = _weights(harness.model)
    result = harness.source.update_weights(
        _seeded_update(generated.examples, (1.0, 1.0), 91)
    )
    assert math.isfinite(result.metrics["loss"])
    assert any(
        not torch.equal(before[name], value)
        for name, value in harness.model.state_dict().items()
    )
    assert harness.model.is_gradient_checkpointing


@pytest.mark.torch
def test_source_revision_forwarded_to_model_and_tokenizer(
    source_factory: Callable[..., SourceHarness],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transformers = _backend("transformers")
    calls: dict[str, list[Any]] = {"model": [], "tokenizer": []}
    for name, cls in (
        ("model", transformers.AutoModelForCausalLM),
        ("tokenizer", transformers.AutoTokenizer),
    ):
        original = cls.from_pretrained

        def load(
            *args: Any, _name: str = name, _original: Any = original, **kwargs: Any
        ) -> Any:
            calls[_name].append(kwargs.get("revision"))
            return _original(*args, **kwargs)

        monkeypatch.setattr(cls, "from_pretrained", load)
    source_factory(revision="pinned-local-revision")
    assert calls == {
        "model": ["pinned-local-revision"],
        "tokenizer": ["pinned-local-revision"],
    }


@pytest.mark.torch
def test_tokenizer_fingerprint_matches_across_paths_and_rejects_changed_vocabulary(
    source_factory: Callable[..., SourceHarness],
    tiny_gpt2: Path,
    tmp_path: Path,
) -> None:
    original = source_factory().source.generate(_spec(), seed=17)
    relocated = tmp_path / "relocated"
    shutil.copytree(tiny_gpt2, relocated)
    copied = source_factory(model=str(relocated)).source.generate(_spec(), seed=17)
    assert (
        copied.examples[0].payload["tokenizer_id"]
        == original.examples[0].payload["tokenizer_id"]
    )
    learner_module = importlib.import_module("litl.learners.hf")
    learner = learner_module.HFLearner.from_config(
        learner_module.HFLearnerConfig(model=str(relocated))
    )
    assert math.isfinite(learner.evaluate(original.examples).loss)
    path = relocated / "tokenizer.json"
    data = json.loads(path.read_text())
    vocab = data["model"]["vocab"]
    vocab["t4"], vocab["t5"] = vocab["t5"], vocab["t4"]
    path.write_text(json.dumps(data))
    changed = source_factory(model=str(relocated)).source.generate(_spec(), seed=17)
    assert (
        changed.examples[0].payload["tokenizer_id"]
        != original.examples[0].payload["tokenizer_id"]
    )
    changed_learner = learner_module.HFLearner.from_config(
        learner_module.HFLearnerConfig(model=str(relocated))
    )
    with pytest.raises(ValueError, match="tokenizer"):
        changed_learner.evaluate(original.examples)


@pytest.mark.torch
@pytest.mark.parametrize("fail_forward", [False, True])
def test_upstream_update_restores_each_module_mode_and_rng_on_every_exit(
    source_factory: Callable[..., SourceHarness],
    monkeypatch: pytest.MonkeyPatch,
    fail_forward: bool,
) -> None:
    torch = _backend("torch")
    harness = source_factory(objective="epigen_upstream")
    modules = tuple(harness.model.modules())
    for index, module in enumerate(modules):
        module.training = bool(index % 2)
    modes = tuple(module.training for module in modules)
    weights = _weights(harness.model)
    rng = torch.get_rng_state().clone()

    def fail(*args: Any, **kwargs: Any) -> Any:
        assert all(module.training for module in modules)
        torch.rand(3)
        raise RuntimeError("injected upstream forward failure")

    update = _seeded_update(_upstream_examples(), (1.0, 1.0), 91)
    if fail_forward:
        monkeypatch.setattr(harness.model, "forward", fail)
        with pytest.raises(RuntimeError, match="injected upstream"):
            harness.source.update_weights(update)
        _assert_tensor_tree_equal(weights, _weights(harness.model))
    else:
        assert math.isfinite(harness.source.update_weights(update).metrics["loss"])
    assert tuple(module.training for module in modules) == modes
    assert torch.equal(torch.get_rng_state(), rng)
    assert all(parameter.grad is None for parameter in harness.model.parameters())


@pytest.mark.torch
@pytest.mark.parametrize(
    "operation", ["generate", "recorded_policy", "epigen_upstream"]
)
@pytest.mark.parametrize("allow_tf32", [False, True])
@pytest.mark.parametrize("fail_forward", [False, True])
def test_allow_tf32_is_scoped_to_source_calls_and_restored_on_every_exit(
    source_factory: Callable[..., SourceHarness],
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    allow_tf32: bool,
    fail_forward: bool,
) -> None:
    torch = _backend("torch")
    original_tf32 = torch.backends.cuda.matmul.allow_tf32
    prior_tf32 = not allow_tf32
    try:
        # The global flag can be observed on CPU, without requiring CUDA hardware.
        torch.backends.cuda.matmul.allow_tf32 = prior_tf32
        harness = source_factory(
            allow_tf32=allow_tf32,
            objective=("recorded_policy" if operation == "generate" else operation),
        )
        assert torch.backends.cuda.matmul.allow_tf32 is prior_tf32
        forward = harness.model.forward
        observed: list[bool] = []

        @wraps(forward)
        def observe(*args: Any, **kwargs: Any) -> Any:
            observed.append(torch.backends.cuda.matmul.allow_tf32)
            if fail_forward:
                raise RuntimeError("injected TF32 source forward failure")
            return forward(*args, **kwargs)

        monkeypatch.setattr(harness.model, "forward", observe)

        def invoke() -> None:
            if operation == "generate":
                harness.source.generate(_spec(), seed=17)
            else:
                harness.source.update_weights(
                    _seeded_update(_upstream_examples(), (1.0, 1.0), 17)
                )

        for _ in range(2):
            observed.clear()
            if fail_forward:
                with pytest.raises(RuntimeError, match="injected TF32 source"):
                    invoke()
            else:
                invoke()
            assert torch.backends.cuda.matmul.allow_tf32 is prior_tf32
            assert observed and all(value is allow_tf32 for value in observed)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = original_tf32
