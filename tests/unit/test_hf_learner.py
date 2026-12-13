"""Step 9.5 Pass A: explicit learner verbs and Step 9 audit regressions.

New symbols are resolved during test execution so the red pass collects cleanly.
All backend models/tokenizers are local and deterministic. Backend inspection is
test-only and does not prescribe learner private fields.
"""

import gc
import importlib
import importlib.util
import inspect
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
import weakref
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from importlib import metadata
from pathlib import Path
from types import ModuleType
from typing import Any, ClassVar, cast, get_type_hints

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError

from litl.core.budget import estimate_forward_flops, estimate_train_flops
from litl.core.errors import LitlError
from litl.core.interfaces import (
    ArtifactRequest,
    Capability,
    CheckpointRef,
    Example,
    GenerationSpec,
    HookSpec,
    Learner,
    ProbeArtifacts,
    Provenance,
)
from litl.core.registry import PluginRegistry, SlotKind
from litl.core.store import dumps_plain, loads_plain
from litl.testing.contracts import LearnerContractTests

ROOT = Path(__file__).resolve().parents[2]
VERBS = ("probe", "train_step")


@pytest.fixture
def hf_module() -> ModuleType:
    # Fail on the missing subject before checking optional backends. No xfail.
    return importlib.import_module("litl.learners.hf")


def _backend(name: str) -> ModuleType:
    if importlib.util.find_spec(name) is None:
        pytest.fail(f"Offline HF learner tests require {name}; install litl[torch]")
    # A broken installed backend must raise its real import error.
    return importlib.import_module(name)


@pytest.fixture
def tiny_gpt2(
    hf_module: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> Path:
    """Use the same small architecture/token vocabulary as Step 8, entirely local."""
    request.getfixturevalue("deterministic_cpu")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    torch, transformers, tokenizers = (
        _backend(name) for name in ("torch", "transformers", "tokenizers")
    )
    assert torch.get_num_threads() == 1
    path = tmp_path / "tiny-gpt2"
    vocabulary = {"[PAD]": 0, "[UNK]": 1, "[BOS]": 2}
    vocabulary.update({f"t{i}": i for i in range(3, 128)})
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocabulary, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        unk_token="[UNK]",
        bos_token="[BOS]",
        model_max_length=64,
    ).save_pretrained(path)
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
        transformers.GPT2LMHeadModel(config).save_pretrained(
            path, safe_serialization=True
        )
    return path


def _batch() -> tuple[Example, ...]:
    return tuple(
        Example(
            f"row-{index}",
            {"token_ids": tokens, "text": " ".join(f"t{x}" for x in tokens)},
            Provenance("offline-fixture", 17),
        )
        for index, tokens in enumerate(([3] * 6, list(range(7, 27))))
    )


def _bits(value: Any) -> Any:
    """Capture exact tensor/float bits without retaining any Torch object."""
    torch = _backend("torch")
    if torch.is_tensor(value):
        array = value.detach().cpu().contiguous().numpy()
        return (
            str(value.dtype),
            str(value.device),
            tuple(value.shape),
            array.tobytes(),
        )
    if isinstance(value, np.ndarray):
        return (value.dtype.str, value.shape, value.tobytes())
    if type(value) is float:
        return value.hex()
    if isinstance(value, dict):
        return {key: _bits(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return tuple(_bits(item) for item in value)
    return value


def _assert_plain(value: Any) -> None:
    if type(value) in (str, int, float, bool, type(None)):
        if type(value) is float:
            assert math.isfinite(value)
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
    pytest.fail(f"Expected plain Python state/results, received {type(value)!r}")


def _rng() -> Any:
    return _bits(
        (random.getstate(), np.random.get_state(), _backend("torch").get_rng_state())
    )


def _gradients(model: Any) -> Any:
    return _bits({name: parameter.grad for name, parameter in model.named_parameters()})


def _handles(model: Any) -> int:
    # Include parameter hooks as well as forward/backward module hooks.
    return sum(
        len(getattr(item, name, None) or {})
        for item in (*model.modules(), *model.parameters())
        for name in (
            "_forward_hooks",
            "_forward_pre_hooks",
            "_backward_hooks",
            "_backward_pre_hooks",
            "_post_accumulate_grad_hooks",
        )
    )


@dataclass
class LearnerHarness:
    learner: Any
    model: Any  # Test-only backend observation, never a public slot value.
    optimizers: list[weakref.ReferenceType[Any]]
    last_step_gradients: Any = None
    step_grad_norm: float = 0.0
    step_states: list[Any] = field(default_factory=list)

    @property
    def optimizer(self) -> Any:
        parameters = {id(parameter) for parameter in self.model.parameters()}
        for reference in reversed(self.optimizers):
            optimizer = reference()
            if optimizer is not None and parameters == {
                id(parameter)
                for group in optimizer.param_groups
                for parameter in group["params"]
            }:
                return optimizer
        raise AssertionError("Learner must own an AdamW optimizer for its model")

    def state(self) -> Any:
        return _bits(
            (
                self.model.state_dict(),
                self.optimizer.state_dict(),
                _gradients(self.model),
                tuple(m.training for m in self.model.modules()),
                self.learner.state_dict(),
            )
        )


@pytest.fixture
def learner_factory(
    hf_module: ModuleType,
    tiny_gpt2: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[..., LearnerHarness]:
    """Observe standard backend construction/steps instead of private attributes."""
    torch, transformers = _backend("torch"), _backend("transformers")
    models: list[weakref.ReferenceType[Any]] = []
    optimizers: list[weakref.ReferenceType[Any]] = []
    harnesses: list[weakref.ReferenceType[LearnerHarness]] = []
    original_load = transformers.AutoModelForCausalLM.from_pretrained
    original_init, original_step = torch.optim.AdamW.__init__, torch.optim.AdamW.step

    def load(*args: Any, **kwargs: Any) -> Any:
        model = original_load(*args, **kwargs)
        models.append(weakref.ref(model))
        return model

    def initialize(optimizer: Any, *args: Any, **kwargs: Any) -> None:
        original_init(optimizer, *args, **kwargs)
        optimizers.append(weakref.ref(optimizer))

    def step(optimizer: Any, *args: Any, **kwargs: Any) -> Any:
        parameters = {id(p) for g in optimizer.param_groups for p in g["params"]}
        active = [
            h
            for ref in harnesses
            if (h := ref()) is not None
            and {id(p) for p in h.model.parameters()} == parameters
        ]
        for harness in active:
            harness.last_step_gradients = _gradients(harness.model)
            harness.step_grad_norm = math.sqrt(
                sum(
                    float(p.grad.detach().double().square().sum())
                    for p in harness.model.parameters()
                    if p.grad is not None
                )
            )
        result = original_step(optimizer, *args, **kwargs)
        for harness in active:
            harness.step_states.append(_bits(optimizer.state_dict()))
        return result

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", load)
    monkeypatch.setattr(torch.optim.AdamW, "__init__", initialize)
    monkeypatch.setattr(torch.optim.AdamW, "step", step)

    def make(**overrides: Any) -> LearnerHarness:
        config = hf_module.HFLearnerConfig.model_validate(
            {
                "model": str(tiny_gpt2),
                "dtype": "float32",
                "device": "cpu",
                "lr": 0.001,
                "weight_decay": 0.0,
                "max_grad_norm": 1.0,
                **overrides,
            }
        )
        count = len(models)
        learner = hf_module.HFLearner.from_config(config)
        assert isinstance(learner, Learner)
        assert len(models) == count + 1, "from_config must load the local causal LM"
        model = models[-1]()
        assert model is not None
        assert all(
            p.device.type == "cpu" and p.dtype == torch.float32
            for p in model.parameters()
        )
        harness = LearnerHarness(learner, model, optimizers)
        harnesses.append(weakref.ref(harness))
        assert isinstance(harness.optimizer, torch.optim.AdamW)
        return harness

    return make


def _probe(
    learner: Any,
    batch: tuple[Example, ...] | None = None,
    *,
    hooks: tuple[HookSpec, ...] = (),
    steps: int = 2,
    seed: int = 17,
    verb: str = "probe",
) -> Any:
    examples = _batch() if batch is None else batch
    operation = getattr(learner, verb, None)
    assert callable(operation), f"Learner must expose {verb}()"
    result = operation(
        examples,
        eval_batches={"batch": (examples,)},
        steps=steps,
        seed=seed,
        request=ArtifactRequest(
            pre_eval_losses=True,
            post_eval_losses=True,
            train_loss_curve=True,
            hooks=hooks,
        ),
    )
    assert isinstance(result, ProbeArtifacts)
    return result


def _losses(result: ProbeArtifacts) -> Any:
    return _bits(
        (result.pre_eval_losses, result.post_eval_losses, result.train_loss_curve)
    )


def _manual_loss(
    model: Any, batch: tuple[Example, ...]
) -> tuple[float, tuple[float, ...]]:
    """Independent unpadded forwards: sum CE / valid targets, not mean of rows."""
    torch = _backend("torch")
    modes = tuple((module, module.training) for module in model.modules())
    sums: list[float] = []
    counts: list[int] = []
    try:
        model.eval()
        with torch.no_grad():
            for example in batch:
                tokens = list(example.payload["token_ids"])
                while tokens and tokens[-1] == 0:
                    tokens.pop()
                ids = torch.tensor([tokens], dtype=torch.long)
                logits = model(
                    input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False
                ).logits
                loss_sum = torch.nn.functional.cross_entropy(
                    logits[0, :-1],
                    ids[0, 1:],
                    reduction="sum",
                )
                sums.append(float(loss_sum))
                counts.append(len(tokens) - 1)
    finally:
        for module, training in modes:
            module.training = training
    return sum(sums) / sum(counts), tuple(
        s / n for s, n in zip(sums, counts, strict=True)
    )


def _hutchinson(refs: list[weakref.ReferenceType[Any]] | None = None) -> HookSpec:
    # These imports stay inside execution so Pass A collects without the module.
    from litl.learners.hf import ProbeHookContext, TorchProbeHook

    torch = _backend("torch")

    def factory() -> TorchProbeHook:
        def hook(ctx: ProbeHookContext) -> float:
            assert isinstance(ctx, ProbeHookContext)
            assert isinstance(ctx.generator, torch.Generator)
            assert ctx.generator is not torch.default_generator
            assert ctx.generator.device.type == "cpu"
            parameters = tuple(ctx.parameters)
            assert parameters and all(p.requires_grad for p in parameters)
            gradients = vectors = products = hessian_vectors = trace = None
            try:
                gradients = torch.autograd.grad(
                    ctx.loss,
                    parameters,
                    create_graph=True,
                    retain_graph=True,
                )
                vectors = tuple(
                    torch.randint(
                        0, 2, p.shape, device=p.device, generator=ctx.generator
                    )
                    .to(p.dtype)
                    .mul_(2)
                    .sub_(1)
                    for p in parameters
                )
                products = sum(
                    (g * v).sum() for g, v in zip(gradients, vectors, strict=True)
                )
                # The learner still needs this loss graph for its own backward.
                hessian_vectors = torch.autograd.grad(
                    products, parameters, retain_graph=True
                )
                trace = sum(
                    (h * v).sum() for h, v in zip(hessian_vectors, vectors, strict=True)
                )
                if refs is not None:
                    # Most C++ grad_fn nodes cannot be weak-referenced. Track their
                    # owning loss/derivative tensors and all hook probe tensors.
                    refs.extend(
                        weakref.ref(t)
                        for t in (
                            ctx.loss,
                            products,
                            trace,
                            *gradients,
                            *vectors,
                            *hessian_vectors,
                        )
                    )
                value = float(trace.detach())
                assert math.isfinite(value)
                return value
            finally:
                del gradients, vectors, products, hessian_vectors, trace, parameters

        return hook

    return HookSpec("hutchinson", "1", "one-rademacher-vector", factory)


def _rogue(kind: str) -> HookSpec:
    from litl.learners.hf import ProbeHookContext

    torch = _backend("torch")

    def hook(ctx: ProbeHookContext) -> Any:
        if kind == "backward":
            ctx.loss.backward(retain_graph=True)
        elif kind == "parameter":
            with torch.no_grad():
                ctx.parameters[0].add_(0.25)
        elif kind == "tensor":
            return ctx.loss.detach()
        elif kind == "exception":
            raise RuntimeError("deliberate hook failure")
        else:
            raise AssertionError(f"Unknown test hook: {kind}")
        return 0.0

    return HookSpec(f"rogue-{kind}", "1", kind, lambda: hook)


def test_schema_and_explicit_class_metadata(hf_module: ModuleType) -> None:
    cls, schema = hf_module.HFLearner, hf_module.HFLearnerConfig
    assert cls.config_schema is schema and issubclass(schema, BaseModel)
    assert schema.model_config["extra"] == "forbid"
    assert schema.model_config["frozen"] is True
    assert schema.model_config["allow_inf_nan"] is False
    assert set(schema.model_fields) == {
        "model",
        "dtype",
        "device",
        "lr",
        "weight_decay",
        "max_grad_norm",
        "eval_micro_batch",
        "sequence_view",
        "revision",
        "gradient_checkpointing",
        "allow_tf32",
    }
    assert "mode" not in get_type_hints(schema)
    hints = get_type_hints(cls)
    for name, expected in {
        "capabilities": ClassVar[frozenset[Capability]],
        "config_schema": ClassVar[type[BaseModel]],
        "is_deterministic": ClassVar[bool],
        "cache_version": ClassVar[str],
    }.items():
        assert name in cls.__annotations__, f"Explicit ClassVar required: {name}"
        assert hints[name] == expected
    assert cls.is_deterministic is True
    assert isinstance(cls.cache_version, str) and cls.cache_version
    config = schema.model_validate({"model": "offline/local-model"})
    assert not hasattr(cls, "mode")
    assert config.eval_micro_batch == 32
    assert config.lr > 0 and config.weight_decay >= 0
    assert config.max_grad_norm > 0
    with pytest.raises(ValidationError, match="extra_forbidden"):
        schema.model_validate({"model": "local", "speculative_knob": True})
    with pytest.raises(ValidationError, match="frozen_instance"):
        config.lr = 0.5


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("model", ""),
        ("model", "  "),
        ("device", ""),
        ("dtype", "float7"),
        ("mode", "other"),
        ("mode", "stateless"),
        ("mode", "stateful"),
        ("lr", 0),
        ("lr", -0.1),
        ("weight_decay", -0.1),
        ("max_grad_norm", 0),
        ("eval_micro_batch", 0),
        ("eval_micro_batch", -1),
        ("eval_micro_batch", True),
        ("eval_micro_batch", 1.5),
    ]
    + [
        (name, value)
        for name in ("lr", "weight_decay", "max_grad_norm")
        for value in (math.nan, math.inf, -math.inf)
    ],
)
def test_schema_rejects_invalid_values(
    hf_module: ModuleType, name: str, value: Any
) -> None:
    with pytest.raises(ValidationError):
        hf_module.HFLearnerConfig.model_validate({"model": "local", name: value})


def test_hf_entrypoint_is_declared_and_discoverable(hf_module: ModuleType) -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert (
        config["project"]["entry-points"]["litl.learners"]["hf"]
        == "litl.learners.hf:HFLearner"
    )
    assert PluginRegistry().get(SlotKind.LEARNER, "hf") is hf_module.HFLearner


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
    config = hf_module.HFLearnerConfig(
        model=str(missing), device="cpu", dtype="float32"
    )
    create = (
        hf_module.HFLearner
        if factory == "constructor"
        else hf_module.HFLearner.from_config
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
def test_from_config_returns_direct_hflearner_without_mode_subclass(
    learner_factory: Callable[..., LearnerHarness],
    hf_module: ModuleType,
) -> None:
    left, right = learner_factory(), learner_factory()
    assert not hasattr(hf_module, "_StatefulHFLearner")
    for harness in (left, right):
        assert type(harness.learner) is hf_module.HFLearner
        assert not hasattr(harness.learner, "mode")
        assert harness.learner.capabilities == frozenset()
        for verb in (
            "evaluate",
            "probe",
            "train_step",
            "state_dict",
            "load_state_dict",
            "snapshot",
            "restore",
        ):
            assert callable(getattr(harness.learner, verb, None)), verb
    assert left.model is not right.model


@pytest.mark.torch
def test_exported_hook_interface_is_typed(hf_module: ModuleType) -> None:
    protocol, context = hf_module.TorchProbeHook, hf_module.ProbeHookContext
    hints = get_type_hints(protocol.__call__)
    assert hints["ctx"] is context
    assert hints["return"] is float
    fields = get_type_hints(context)
    assert {"loss", "parameters", "generator"} <= fields.keys()
    assert all(fields[name] is not Any for name in ("loss", "parameters", "generator"))


@pytest.mark.torch
@pytest.mark.parametrize("padded", [False, True])
def test_evaluate_and_train_step_use_exact_token_sum_and_per_example_loss(
    learner_factory: Callable[..., LearnerHarness],
    hf_module: ModuleType,
    padded: bool,
) -> None:
    harness = learner_factory()
    batch = _batch()
    if padded:
        batch = tuple(
            replace(
                ex,
                payload={
                    **ex.payload,
                    "token_ids": ex.payload["token_ids"]
                    + [0] * (22 - len(ex.payload["token_ids"])),
                },
            )
            for ex in batch
        )
    before, per_example = _manual_loss(harness.model, batch)
    row_mean = sum(per_example) / len(per_example)
    assert abs(before - row_mean) > 1e-4, (
        "Fixture must expose incorrect averaging of rows"
    )
    evaluation = harness.learner.evaluate(batch)
    assert isinstance(evaluation, hf_module.EvalResult)
    assert type(evaluation.loss) is float and math.isfinite(evaluation.loss)
    assert evaluation.loss == pytest.approx(before, abs=1e-5, rel=0)
    assert hasattr(evaluation, "per_example_losses"), "EvalResult needs per-example CE"
    assert type(evaluation.per_example_losses) is tuple
    assert len(evaluation.per_example_losses) == len(batch)
    assert all(type(value) is float for value in evaluation.per_example_losses)
    assert evaluation.per_example_losses == pytest.approx(per_example, abs=1e-5, rel=0)
    original = deepcopy(batch)
    result = _probe(harness.learner, batch, verb="train_step")
    after, _ = _manual_loss(harness.model, batch)
    assert result.pre_eval_losses["batch"][0].mean == pytest.approx(
        before, abs=1e-5, rel=0
    )
    assert result.post_eval_losses["batch"][0].mean == pytest.approx(
        after, abs=1e-5, rel=0
    )
    assert result.train_loss_curve[0] == pytest.approx(before, abs=1e-5, rel=0)
    assert len(result.train_loss_curve) == result.learner_steps == 2
    assert all(math.isfinite(x) for x in result.train_loss_curve)
    assert batch == original


@pytest.mark.torch
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("verb", VERBS)
@pytest.mark.parametrize("with_hooks", [False, True])
@pytest.mark.parametrize("evaluations", ["none", "pre", "post", "both"])
def test_flops_count_nonpadding_input_tokens(
    learner_factory: Callable[..., LearnerHarness],
    verb: str,
    padded: bool,
    with_hooks: bool,
    evaluations: str,
) -> None:
    harness = learner_factory()
    batch = _batch()
    if padded:
        batch = tuple(
            replace(
                ex,
                payload={
                    **ex.payload,
                    "token_ids": ex.payload["token_ids"]
                    + [0] * (24 - len(ex.payload["token_ids"])),
                },
            )
            for ex in batch
        )
    parameters = sum(p.numel() for p in harness.model.parameters())
    # D=26 input tokens; causal CE has 24 targets. Padding has no compute credit.
    evaluation = harness.learner.evaluate(batch)
    assert type(evaluation.flops) is float
    assert evaluation.flops == estimate_forward_flops(parameters, 26)
    operation = getattr(harness.learner, verb, None)
    assert callable(operation), f"Learner must expose {verb}()"
    pre, post = evaluations in ("pre", "both"), evaluations in ("post", "both")
    result = operation(
        batch,
        # Two differently sized eval batches catch counting training tokens here.
        eval_batches={"short": (batch[:1],), "all": (batch,)},
        steps=3,
        seed=17,
        request=ArtifactRequest(
            train_loss_curve=True,
            pre_eval_losses=pre,
            post_eval_losses=post,
            hooks=(_hutchinson(),) if with_hooks else (),
        ),
    )
    train_flops = estimate_train_flops(parameters, 26) * 3
    eval_flops = estimate_forward_flops(parameters, 6 + 26) * (int(pre) + int(post))
    assert getattr(result, "train_flops", None) == train_flops
    assert getattr(result, "eval_flops", None) == eval_flops
    assert type(result.train_flops) is type(result.eval_flops) is float
    assert bool(result.pre_eval_losses) is pre
    assert bool(result.post_eval_losses) is post
    if with_hooks:
        assert result.flops is None, "Hook derivative FLOPs are still unknown"
    else:
        assert type(result.flops) is float
        assert result.flops == result.train_flops + result.eval_flops
    assert result.learner_steps == len(result.train_loss_curve) == 3


@pytest.mark.torch
@pytest.mark.parametrize("verb", VERBS)
def test_stored_tokens_override_changed_display_text(
    learner_factory: Callable[..., LearnerHarness],
    monkeypatch: pytest.MonkeyPatch,
    verb: str,
) -> None:
    left, right = learner_factory(), learner_factory()
    batch = _batch()
    altered = tuple(
        replace(ex, payload={**ex.payload, "text": "unrelated " * 100}) for ex in batch
    )
    expected_eval = left.learner.evaluate(batch)
    expected = _probe(left.learner, batch, verb=verb)

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("Stored token_ids must bypass tokenization of display text")

    tokenizer = _backend("transformers").PreTrainedTokenizerFast
    for name in ("__call__", "encode", "encode_plus", "batch_encode_plus", "tokenize"):
        monkeypatch.setattr(tokenizer, name, forbidden)
    actual_eval = right.learner.evaluate(altered)
    actual = _probe(right.learner, altered, verb=verb)
    assert _bits(actual_eval.loss) == _bits(expected_eval.loss)
    assert actual_eval.flops == expected_eval.flops
    assert _bits(asdict(actual)) == _bits(asdict(expected))
    assert right.state() == left.state()
    assert right.last_step_gradients == left.last_step_gradients


@pytest.mark.torch
@pytest.mark.parametrize("verb", VERBS)
def test_plain_text_without_token_ids_matches_equivalent_stored_tokens(
    learner_factory: Callable[..., LearnerHarness],
    verb: str,
) -> None:
    left, right = learner_factory(), learner_factory()
    tokens = _batch()
    text = tuple(replace(ex, payload={"text": ex.payload["text"]}) for ex in tokens)
    expected, actual = left.learner.evaluate(tokens), right.learner.evaluate(text)
    assert actual.loss == pytest.approx(expected.loss, abs=1e-5, rel=0)
    assert actual.flops == expected.flops
    assert _bits(asdict(_probe(left.learner, tokens, verb=verb))) == _bits(
        asdict(_probe(right.learner, text, verb=verb))
    )
    assert left.state() == right.state()


@pytest.mark.torch
@pytest.mark.parametrize("training", [True, False])
def test_evaluate_preserves_weights_adamw_gradients_mode_and_all_rngs(
    learner_factory: Callable[..., LearnerHarness],
    training: bool,
) -> None:
    torch = _backend("torch")
    harness = learner_factory()
    _probe(harness.learner, verb="train_step")
    assert harness.optimizer.state, "Evaluate must preserve populated AdamW moments"
    harness.model.train(training)
    # Mixed module flags catch implementations that restore only the root mode.
    next(iter(harness.model.children())).training = not training
    for parameter in harness.model.parameters():
        parameter.grad = torch.full_like(parameter, 0.125)
    gradient_ids = tuple(id(p.grad) for p in harness.model.parameters())
    before, rng = harness.state(), _rng()
    evaluation = harness.learner.evaluate(_batch())
    assert math.isfinite(evaluation.loss)
    assert harness.state() == before
    assert tuple(id(p.grad) for p in harness.model.parameters()) == gradient_ids
    assert _rng() == rng


@pytest.mark.torch
def test_probes_repeat_and_restore_weights_adamw_and_control(
    learner_factory: Callable[..., LearnerHarness],
) -> None:
    harness = learner_factory()
    _probe(harness.learner, verb="train_step")
    assert harness.optimizer.state
    harness.step_states.clear()
    before, rng = harness.state(), _rng()
    first = _probe(harness.learner, hooks=(_hutchinson(),))
    first_step_states = deepcopy(harness.step_states)
    assert first_step_states, "Stateless probing must actually train before rollback"
    assert harness.state() == before
    second = _probe(harness.learner, hooks=(_hutchinson(),))
    assert _bits(asdict(first)) == _bits(asdict(second))
    assert harness.step_states[len(first_step_states) :] == first_step_states
    assert harness.state() == before
    assert _rng() == rng


@pytest.mark.torch
def test_probe_rolls_back_a_late_optimizer_exception(
    learner_factory: Callable[..., LearnerHarness],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = learner_factory()
    _probe(harness.learner, verb="train_step")
    assert harness.optimizer.state
    before, rng = harness.state(), _rng()
    original_step = harness.optimizer.step
    updates: list[int] = []

    def failing_step(*args: Any, **kwargs: Any) -> Any:
        result = original_step(*args, **kwargs)
        updates.append(len(updates))
        if len(updates) == 2:
            raise RuntimeError("deliberate failure after AdamW mutation")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(harness.optimizer, "step", failing_step)
        with pytest.raises(RuntimeError, match="after AdamW mutation"):
            _probe(harness.learner, steps=3)
    assert updates == [0, 1]
    assert harness.state() == before
    assert _rng() == rng
    assert _handles(harness.model) == 0


@pytest.mark.torch
def test_train_steps_advance_weights_adamw_and_completed_steps(
    learner_factory: Callable[..., LearnerHarness],
) -> None:
    harness = learner_factory()
    model, optimizer_object = harness.model, harness.optimizer
    parameter_ids = tuple(id(p) for p in model.parameters())
    initial = _bits(harness.model.state_dict())
    first = _probe(harness.learner, verb="train_step")
    assert harness.learner.state_dict()["completed_steps"] == 2
    weights, optimizer = (
        _bits(harness.model.state_dict()),
        _bits(harness.optimizer.state_dict()),
    )
    assert weights != initial and harness.optimizer.state
    first_steps = [float(state["step"]) for state in harness.optimizer.state.values()]
    assert first_steps and set(first_steps) == {2.0}
    second = _probe(harness.learner, verb="train_step")
    assert harness.learner.state_dict()["completed_steps"] == 4
    assert _bits(harness.model.state_dict()) != weights
    assert _bits(harness.optimizer.state_dict()) != optimizer
    assert second.pre_eval_losses != first.pre_eval_losses
    assert second.pre_eval_losses == first.post_eval_losses
    for state in harness.optimizer.state.values():
        assert {"step", "exp_avg", "exp_avg_sq"} <= state.keys()
        assert float(state["step"]) == 4.0
    assert harness.model is model and harness.optimizer is optimizer_object
    assert tuple(id(p) for p in model.parameters()) == parameter_ids


@pytest.mark.torch
def test_train_step_avoids_full_weight_and_adamw_backups_used_by_probe(
    learner_factory: Callable[..., LearnerHarness],
    hf_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import copy

    torch = _backend("torch")
    harness = learner_factory()
    _probe(harness.learner, verb="train_step", steps=1)
    assert harness.optimizer.state
    weight_pointers = {t.data_ptr() for t in harness.model.state_dict().values()}
    cloned_weights: set[int] = set()
    optimizer_copies: list[object] = []
    original_clone, original_deepcopy = torch.Tensor.clone, copy.deepcopy

    def clone(tensor: Any, *args: Any, **kwargs: Any) -> Any:
        if tensor.data_ptr() in weight_pointers:
            cloned_weights.add(tensor.data_ptr())
        return original_clone(tensor, *args, **kwargs)

    def deepcopy_spy(value: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(value, dict) and {"state", "param_groups"} <= value.keys():
            optimizer_copies.append(object())
        return original_deepcopy(value, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "clone", clone)
        patch.setattr(copy, "deepcopy", deepcopy_spy)
        # Also intercept a `from copy import deepcopy` alias in the adapter.
        for name, value in tuple(vars(hf_module).items()):
            if value is original_deepcopy:
                patch.setattr(hf_module, name, deepcopy_spy)
        before = harness.state()
        _probe(harness.learner, steps=1)
        assert harness.state() == before
        assert cloned_weights == weight_pointers, "Probe needs a full weight backup"
        assert optimizer_copies, "Probe must preserve populated AdamW state"
        cloned_weights.clear()
        optimizer_copies.clear()
        _probe(harness.learner, verb="train_step", steps=1)
        assert harness.state() != before
        assert cloned_weights != weight_pointers, "train_step cloned the full model"
        assert not optimizer_copies, "train_step deep-copied the AdamW state"


@pytest.mark.torch
@pytest.mark.parametrize("verb", VERBS)
def test_three_updates_run_hook_factory_and_callback_once_before_final_update(
    learner_factory: Callable[..., LearnerHarness],
    verb: str,
) -> None:
    from litl.learners.hf import ProbeHookContext, TorchProbeHook

    harness = learner_factory()
    calls: list[tuple[str, int]] = []

    def factory() -> TorchProbeHook:
        calls.append(("factory", len(harness.step_states)))

        def hook(ctx: ProbeHookContext) -> float:
            calls.append(("callback", len(harness.step_states)))
            return float(ctx.loss.detach())

        return hook

    result = _probe(
        harness.learner,
        verb=verb,
        steps=3,
        hooks=(HookSpec("final-step", "1", "timing", factory),),
    )
    assert len(harness.step_states) == result.learner_steps == 3
    assert calls == [("factory", 2), ("callback", 2)]
    assert result.hook_results["final-step"] == pytest.approx(
        result.train_loss_curve[-1],
        abs=1e-5,
        rel=0,
    )


@pytest.mark.torch
@pytest.mark.parametrize("verb", VERBS)
def test_control_state_roundtrips_without_owning_backend_tensors(
    learner_factory: Callable[..., LearnerHarness],
    verb: str,
) -> None:
    harness = learner_factory()
    for _ in range(2):
        control = harness.learner.state_dict()
        assert type(control) is dict
        _assert_plain(control)
        json.dumps(control, allow_nan=False)
        restored = loads_plain(dumps_plain(control))
        assert restored == control
        _probe(harness.learner, verb=verb)
        backend = _bits((harness.model.state_dict(), harness.optimizer.state_dict()))
        harness.learner.load_state_dict(restored)
        assert harness.learner.state_dict() == control
        assert (
            _bits((harness.model.state_dict(), harness.optimizer.state_dict()))
            == backend
        )


@pytest.mark.torch
@pytest.mark.parametrize("verb", VERBS)
def test_snapshot_restores_exact_branch_including_nonempty_adamw_state(
    learner_factory: Callable[..., LearnerHarness],
    verb: str,
    tmp_path: Path,
) -> None:
    harness = learner_factory()
    _probe(harness.learner, verb="train_step")
    assert harness.optimizer.state, "Warm up moment buffers before checkpointing"
    checkpoint = harness.learner.snapshot(tmp_path / "checkpoint")
    assert isinstance(checkpoint, CheckpointRef) and checkpoint.path.exists()
    assert checkpoint.path.resolve().is_relative_to((tmp_path / "checkpoint").resolve())
    before = harness.state()
    expected = _probe(harness.learner, verb=verb, hooks=(_hutchinson(),), seed=29)
    post, step_state = harness.state(), deepcopy(harness.step_states[-1])
    _probe(harness.learner, verb=verb, seed=41)
    # Do not separately restore control state: the driver doesn't do that either.
    harness.learner.restore(checkpoint)
    assert harness.state() == before
    actual = _probe(harness.learner, verb=verb, hooks=(_hutchinson(),), seed=29)
    assert _bits(asdict(actual)) == _bits(asdict(expected))
    assert harness.state() == post
    assert harness.step_states[-1] == step_state


@pytest.mark.torch
def test_snapshot_uses_safetensors_and_safe_cpu_adamw_serialization(
    learner_factory: Callable[..., LearnerHarness],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = learner_factory()
    _probe(harness.learner, verb="train_step")
    torch = _backend("torch")
    original_save, original_load = torch.save, torch.load
    saved_optimizer: list[Any] = []
    loaded_optimizer: list[Any] = []

    def save(value: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(value, dict) and "param_groups" in value:
            saved_optimizer.append(_bits(value))
        return original_save(value, *args, **kwargs)

    def load(*args: Any, **kwargs: Any) -> Any:
        assert kwargs.get("weights_only") is True
        assert kwargs.get("map_location") == "cpu"
        result = original_load(*args, **kwargs)
        if isinstance(result, dict) and "param_groups" in result:
            loaded_optimizer.append(_bits(result))
        return result

    monkeypatch.setattr(torch, "save", save)
    checkpoint = harness.learner.snapshot(tmp_path / "safe-checkpoint")
    directory = checkpoint.path if checkpoint.path.is_dir() else checkpoint.path.parent
    safe_files = list(directory.rglob("*.safetensors"))
    assert safe_files and saved_optimizer
    assert saved_optimizer[-1] == _bits(harness.optimizer.state_dict())
    safe = _backend("safetensors.torch")
    weights: dict[str, Any] = {}
    for path in safe_files:
        weights.update(safe.load_file(path, device="cpu"))
    expected = harness.model.state_dict()
    # GPT-2 ties lm_head to the embedding; safe serializers may omit the alias.
    assert set(expected) - {"lm_head.weight"} <= weights.keys() <= expected.keys()
    for name, weight in weights.items():
        assert _bits(weight) == _bits(expected[name])
    assert not list(directory.rglob("pytorch_model*.bin"))
    monkeypatch.setattr(torch, "load", load)
    harness.learner.restore(checkpoint)
    assert loaded_optimizer == saved_optimizer


@pytest.mark.torch
@pytest.mark.parametrize("verb", VERBS)
def test_second_order_hook_preserves_backward_step_gradients_weights_losses_and_rng(
    learner_factory: Callable[..., LearnerHarness],
    verb: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = _backend("torch")
    left, right = learner_factory(), learner_factory()
    # Start with live AdamW moments on both branches.
    _probe(left.learner, verb="train_step")
    _probe(right.learner, verb="train_step")
    assert left.state() == right.state()
    captured: list[list[Any]] = []
    artifacts: list[ProbeArtifacts] = []
    original = torch.autograd.backward
    for harness, hooks in ((left, ()), (right, (_hutchinson(),))):
        backward_gradients: list[Any] = []

        def backward(
            *args: Any,
            observed: LearnerHarness = harness,
            gradients: list[Any] = backward_gradients,
            **kwargs: Any,
        ) -> Any:
            result = original(*args, **kwargs)
            gradients.append(_gradients(observed.model))
            return result

        rng = _rng()
        with monkeypatch.context() as patch:
            patch.setattr(torch.autograd, "backward", backward)
            artifacts.append(_probe(harness.learner, verb=verb, hooks=hooks))
        assert _rng() == rng
        assert len(backward_gradients) == 2
        assert all(
            any(value is not None for value in step.values())
            for step in backward_gradients
        )
        captured.append(backward_gradients)
        assert _handles(harness.model) == 0
    assert captured[0] == captured[1], (
        "Actual parameter .grad bits after backward changed"
    )
    assert left.last_step_gradients == right.last_step_gradients
    assert left.step_states == right.step_states
    assert left.state() == right.state(), (
        "Weights, AdamW, modes, and final .grad must agree"
    )
    baseline, hooked = artifacts
    assert _losses(baseline) == _losses(hooked)
    assert baseline.hook_results == {}
    trace = hooked.hook_results["hutchinson"]
    assert type(trace) is float and math.isfinite(trace)
    _assert_plain(hooked.hook_results)
    assert loads_plain(dumps_plain(hooked.hook_results)) == hooked.hook_results


def _live_tensors() -> tuple[int, int]:
    torch = _backend("torch")
    gc.collect()
    # type/issubclass avoids triggering proxy __class__ properties in gc objects.
    tensors = [
        item for item in gc.get_objects() if issubclass(type(item), torch.Tensor)
    ]
    return len(tensors), sum(t.grad_fn is not None for t in tensors)


@pytest.mark.torch
@pytest.mark.parametrize("verb", VERBS)
def test_twenty_second_order_calls_release_every_graph_and_probe_tensor(
    learner_factory: Callable[..., LearnerHarness],
    verb: str,
) -> None:
    harness = learner_factory()
    refs: list[weakref.ReferenceType[Any]] = []
    hook = _hutchinson(refs)
    # Warm up AdamW and backend caches.
    _probe(harness.learner, verb=verb, hooks=(hook,))
    baseline = _live_tensors()
    assert refs and all(ref() is None for ref in refs)
    assert baseline[1] == 0, f"No graph-owning tensors may survive {verb}()"
    refs.clear()
    counts: list[tuple[int, int]] = []
    for index in range(20):
        result = _probe(harness.learner, verb=verb, hooks=(hook,), seed=100 + index)
        _assert_plain(result.hook_results)
        del result
        counts.append(_live_tensors())
        assert refs and all(ref() is None for ref in refs), (
            "Hook loss/derivative/probe tensor leaked"
        )
        refs.clear()
        assert _handles(harness.model) == 0
    assert counts == [baseline] * 20, (
        "Live tensors or autograd graphs accumulate between probes"
    )


@pytest.mark.torch
@pytest.mark.parametrize("verb", VERBS)
@pytest.mark.parametrize("kind", ["backward", "parameter", "tensor", "exception"])
def test_rogue_hooks_fail_loudly_and_leave_learner_uncorrupted(
    learner_factory: Callable[..., LearnerHarness],
    verb: str,
    kind: str,
) -> None:
    left, right = learner_factory(), learner_factory()
    _probe(left.learner, verb="train_step")
    _probe(right.learner, verb="train_step")
    before, rng, live = left.state(), _rng(), _live_tensors()
    optimizer_before = _bits(left.optimizer.state_dict())
    control_before = deepcopy(left.learner.state_dict())
    completed_updates = len(left.step_states)

    def invoke_bad_hook() -> None:
        # Keep the exception traceback scoped here; the test must not retain it.
        with pytest.raises((RuntimeError, ValueError)) as caught:
            _probe(
                left.learner,
                verb=verb,
                hooks=(_rogue(kind),),
                steps=3 if verb == "probe" else 1,
            )
        assert str(caught.value).strip(), "Hook rejection needs an actionable error"

    invoke_bad_hook()
    assert _bits(left.optimizer.state_dict()) == optimizer_before
    assert left.learner.state_dict() == control_before
    if verb == "probe":
        assert left.state() == before
        assert len(left.step_states) == completed_updates + 2, (
            "Fail on the final hook after two real updates, then roll everything back"
        )
    else:
        assert len(left.step_states) == completed_updates, (
            "A rogue hook must be rejected before AdamW.step()"
        )
    assert _rng() == rng
    assert _handles(left.model) == 0
    assert _live_tensors() == live
    if verb == "probe":
        expected, actual = _probe(right.learner), _probe(left.learner)
        assert _bits(asdict(actual)) == _bits(asdict(expected))
        assert left.state() == right.state(), (
            "A valid probe must still work after rejection"
        )


@pytest.mark.torch
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"text": 123},
        {"text": ""},
        {"token_ids": []},
        {"token_ids": [3]},
        {"token_ids": [3, 128]},
        {"token_ids": [3, -1]},
        {"token_ids": [3, 4.5]},
        {"token_ids": [0, 0]},
    ],
)
def test_invalid_examples_fail_before_mutation(
    learner_factory: Callable[..., LearnerHarness],
    payload: dict[str, Any],
) -> None:
    harness = learner_factory()
    _probe(harness.learner, verb="train_step")
    bad = (_batch()[0], replace(_batch()[1], payload=payload))
    before, rng = harness.state(), _rng()
    actions: tuple[Callable[[], Any], ...] = (
        lambda: harness.learner.evaluate(bad),
        lambda: _probe(harness.learner, bad),
        lambda: _probe(harness.learner, bad, verb="train_step"),
    )
    for action in actions:
        with pytest.raises((ValueError, TypeError)) as caught:
            action()
        assert str(caught.value).strip()
        assert harness.state() == before and _rng() == rng


@pytest.mark.torch
def test_clipping_is_applied_to_actual_step_gradients(
    learner_factory: Callable[..., LearnerHarness],
) -> None:
    harness = learner_factory(max_grad_norm=0.02)
    _probe(harness.learner, verb="train_step", steps=1)
    assert 0 < harness.step_grad_norm <= 0.02 + 1e-6


@pytest.mark.torch
class TestHFContracts(LearnerContractTests):
    @pytest.fixture(autouse=True)
    def setup_factory(self, learner_factory: Callable[..., LearnerHarness]) -> None:
        self.factory = learner_factory
        self.harnesses: dict[int, LearnerHarness] = {}

    def make_learner(self) -> Learner:
        harness = self.factory()
        self.harnesses[id(harness.learner)] = harness
        return cast(Learner, harness.learner)

    def make_probe_examples(self) -> tuple[Example, ...]:
        return _batch()

    def make_eval_batches(self) -> dict[str, Any]:
        return {"batch": (_batch(),)}

    def make_isolation_hook(self) -> HookSpec:
        return _hutchinson()

    def make_failing_hook(self) -> HookSpec:
        return _rogue("exception")

    def capture_learner_weights(self, learner: Learner) -> Any:
        return _bits(self.harnesses[id(learner)].model.state_dict())

    def capture_last_gradients(self, learner: Learner) -> Any:
        gradients = self.harnesses[id(learner)].last_step_gradients
        assert gradients and any(value is not None for value in gradients.values())
        return gradients

    def active_hook_count(self, learner: Learner) -> int:
        return _handles(self.harnesses[id(learner)].model)

    def capture_backend_rng_state(self) -> Any:
        return _backend("torch").get_rng_state().numpy().copy()


@pytest.mark.torch
@pytest.mark.parametrize("verb", VERBS)
def test_two_step_hf_source_to_learner_interop(
    learner_factory: Callable[..., LearnerHarness],
    tiny_gpt2: Path,
    verb: str,
) -> None:
    from litl.sources.hf import HFSource, HFSourceConfig

    source = HFSource.from_config(
        HFSourceConfig(
            model=str(tiny_gpt2),
            device="cpu",
            dtype="float32",
            max_new_tokens=4,
        )
    )
    harness = learner_factory()
    ids: set[str] = set()
    for step in range(2):
        generated = source.generate(
            GenerationSpec(f"interop-{step}", n=2, conditioning={"prompt": "t4 t5 t6"}),
            seed=100 + step,
        )
        assert generated.examples and generated.generated_tokens > 0
        assert not ids.intersection(ex.id for ex in generated.examples)
        ids.update(ex.id for ex in generated.examples)
        before = deepcopy(generated.examples)
        result = _probe(
            harness.learner, generated.examples, verb=verb, steps=1, seed=200 + step
        )
        evaluation = harness.learner.evaluate(generated.examples)
        assert result.learner_steps == 1
        assert all(
            math.isfinite(value)
            for value in (
                *(b.mean for group in result.pre_eval_losses.values() for b in group),
                *(b.mean for group in result.post_eval_losses.values() for b in group),
                *result.train_loss_curve,
                evaluation.loss,
            )
        )
        for flops in (generated.flops, result.flops, evaluation.flops):
            assert type(flops) is float and math.isfinite(flops) and flops > 0
        assert generated.examples == before
        _assert_plain(asdict(result))


@pytest.mark.parametrize("action", ["imports", "manifest", "cli-help", "validate"])
def test_fresh_process_is_lazy_with_registered_hf_learner(
    hf_module: ModuleType,
    tmp_path: Path,
    action: str,
) -> None:
    entries = metadata.entry_points(group="litl.learners")
    assert any(
        ep.name == "hf" and ep.value == "litl.learners.hf:HFLearner" for ep in entries
    )
    record = tmp_path / "imports.json"
    startup = textwrap.dedent(f"""
        import atexit
        import importlib.abc
        import json
        import sys
        from pathlib import Path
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
    """)
    (tmp_path / "sitecustomize.py").write_text(startup, encoding="utf-8")
    script = textwrap.dedent("""
        import importlib
        import pkgutil
        from importlib import metadata
        import litl.core
        for module in pkgutil.iter_modules(litl.core.__path__, "litl.core."):
            importlib.import_module(module.name)
        import litl.testing.contracts
        import litl.cli
        entries = metadata.entry_points(group="litl.learners")
        assert any(ep.name == "hf" for ep in entries)
    """)
    if action in ("manifest", "validate"):
        script += textwrap.dedent("""
            from litl.core.config import RecipeConfig, validate_recipe
            from litl.core.manifest import write_manifest
            from litl.core.registry import PluginRegistry, SlotKind
            recipe = RecipeConfig.model_validate({
                "name": "lazy-learner", "loop": {},
                "budget": {"max_steps": 1}, "source": {"type": "schema-only"},
                "learner": {"type": "hf", "params": {
                    "model": "must-not-download/model",
                }},
                "signal": {"type": "schema-only"}, "optimizer": {"type": "schema-only"},
            })
        """)
    if action == "manifest":
        script += textwrap.dedent(f"""
            from pathlib import Path
            manifest = write_manifest(Path({str(tmp_path / "run")!r}), recipe)
            assert any(ep["name"] == "hf" for ep in manifest["plugins"]["learners"])
        """)
    if action == "validate":
        script += textwrap.dedent("""
            from typing import ClassVar
            from pydantic import BaseModel, ConfigDict
            from litl.core.interfaces import Capability
            hf = importlib.import_module("litl.learners.hf")
            def forbidden(*args, **kwargs):
                raise AssertionError("Validation must not instantiate/load a learner")
            hf.HFLearner.__init__ = forbidden
            hf.HFLearner.from_config = forbidden
            class EmptyConfig(BaseModel):
                model_config = ConfigDict(extra="forbid", frozen=True)
            class SchemaOnly:
                config_schema: ClassVar[type[BaseModel]] = EmptyConfig
                capabilities: ClassVar[frozenset[Capability]] = frozenset()
                required_capabilities: ClassVar[frozenset[Capability]] = frozenset()
                def __init__(self):
                    raise AssertionError("Validation must not construct any slot")
            registry = PluginRegistry()
            for kind in (SlotKind.SOURCE, SlotKind.SIGNAL, SlotKind.OPTIMIZER):
                registry.register(kind, "schema-only", SchemaOnly)
            for plan in ("rollback", "persistent", "measure_then_persist"):
                configured = recipe.model_copy(update={
                    "loop": type(recipe.loop).model_validate({
                        **recipe.loop.model_dump(), "learner_plan": plan,
                    }),
                })
                validated = validate_recipe(configured, registry)
                assert isinstance(validated.learner_params, hf.HFLearnerConfig)
                resolved = validated.resolved_recipe().learner.params
                assert "mode" not in resolved
                assert validated.resolved_recipe().loop.learner_plan.value == plan
                assert "inner_steps" not in resolved
                assert resolved["eval_micro_batch"] == 32 and "lr" in resolved
        """)
    if action == "cli-help":
        executable = shutil.which("litl")
        assert executable is not None, "Install the litl console script"
        command = [sys.executable, executable, "--help"]
    else:
        command = [sys.executable, "-c", script]
    environment = dict(os.environ)
    environment.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    environment["PYTHONPATH"] = os.pathsep.join(
        [
            str(tmp_path),
            str(ROOT / "src"),
            environment.get("PYTHONPATH", ""),
        ]
    )
    result = subprocess.run(
        command,
        env=environment,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert record.is_file(), "The fresh-process import guard must actually execute"
    imports = json.loads(record.read_text())
    assert imports["attempted"] == []
    assert not any(
        name.split(".")[0] in {"torch", "transformers"} for name in imports["modules"]
    )
    if action == "cli-help":
        assert "usage:" in result.stdout.lower() and "search" in result.stdout


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_trainable_learner_rejects_16_bit_master_weights(
    hf_module: ModuleType, dtype: str
) -> None:
    with pytest.raises(ValidationError) as caught:
        hf_module.HFLearnerConfig(model="offline/local-model", dtype=dtype)
    message = str(caught.value).lower()
    assert "trainable" in message and "master" in message
    assert "16-bit" in message and "float32" in message
    assert hf_module.HFLearnerConfig(model="local", dtype="float32").dtype == "float32"


def test_learner_rejects_removed_inner_steps(hf_module: ModuleType) -> None:
    with pytest.raises(ValidationError) as caught:
        hf_module.HFLearnerConfig(model="local", inner_steps=2)
    assert any(
        error["loc"] == ("inner_steps",) and error["type"] == "extra_forbidden"
        for error in caught.value.errors()
    )


@pytest.mark.parametrize("verb", VERBS)
def test_update_verbs_require_explicit_integer_steps(
    hf_module: ModuleType, verb: str
) -> None:
    operation = getattr(hf_module.HFLearner, verb)
    parameter = inspect.signature(operation).parameters["steps"]
    assert parameter.default is inspect.Parameter.empty
    assert get_type_hints(operation)["steps"] is int


@pytest.mark.torch
@pytest.mark.parametrize("verb", VERBS)
@pytest.mark.parametrize("steps", [None, 0, -1, True, False, 1.5, "2", "omitted"])
def test_update_verbs_reject_missing_or_invalid_steps_without_mutation(
    learner_factory: Callable[..., LearnerHarness], verb: str, steps: Any
) -> None:
    harness = learner_factory()
    before = harness.state()
    kwargs = {} if steps == "omitted" else {"steps": steps}
    try:
        with pytest.raises((TypeError, ValueError), match="(?i)steps"):
            getattr(harness.learner, verb)(
                _batch(), eval_batches={}, request=ArtifactRequest(), seed=17, **kwargs
            )
    finally:
        assert harness.state() == before


@pytest.mark.parametrize("value", [1, 2, 32, None])
def test_eval_micro_batch_accepts_positive_int_or_none(
    hf_module: ModuleType, value: int | None
) -> None:
    config = hf_module.HFLearnerConfig(model="local", eval_micro_batch=value)
    assert config.eval_micro_batch == value


@pytest.mark.parametrize("value", [0, -1, True, False, 1.5, "2"])
def test_eval_micro_batch_rejects_invalid_values(
    hf_module: ModuleType, value: Any
) -> None:
    with pytest.raises(ValidationError) as caught:
        hf_module.HFLearnerConfig(model="local", eval_micro_batch=value)
    errors = caught.value.errors()
    assert any(
        error["loc"] == ("eval_micro_batch",) and error["type"] != "extra_forbidden"
        for error in errors
    ), "eval_micro_batch must be a validated field, not an unknown extra"


@pytest.mark.torch
@pytest.mark.parametrize("kind", ["parameter", "gradient"])
@pytest.mark.parametrize("steps", [1, 3])
def test_train_step_recovers_exact_pre_hook_parameters_and_clears_rogue_grads(
    learner_factory: Callable[..., LearnerHarness], kind: str, steps: int
) -> None:
    torch = _backend("torch")
    harness = learner_factory()
    _probe(harness.learner, verb="train_step", steps=1)
    before_hook: list[Any] = []

    def corrupt(ctx: Any) -> float:
        # For steps=3, preserve the two successful updates preceding the hook.
        before_hook.append(_bits(tuple(ctx.parameters)))
        assert all(parameter.grad is None for parameter in ctx.parameters)
        with torch.no_grad():
            if kind == "parameter":
                ctx.parameters[0].add_(0.25)
            else:
                ctx.parameters[0].grad = torch.ones_like(ctx.parameters[0])
        return 0.0

    try:
        with pytest.raises(RuntimeError, match="(?i)(hook|parameter|grad)"):
            _probe(
                harness.learner,
                verb="train_step",
                steps=steps,
                hooks=(HookSpec("corrupt", "1", kind, lambda: corrupt),),
            )
    finally:
        assert len(before_hook) == 1
        assert _bits(tuple(harness.model.parameters())) == before_hook[0]
        assert all(parameter.grad is None for parameter in harness.model.parameters())


def _variable_length_eval_batch() -> tuple[Example, ...]:
    # More than the default 32 rows, with very different target counts.
    return tuple(
        Example(
            f"eval-{index}",
            {
                "token_ids": [
                    3 + (index + offset) % 100 for offset in range(2 + index % 19)
                ]
            },
            Provenance("offline-fixture", 17),
        )
        for index in range(35)
    )


@pytest.mark.torch
@pytest.mark.parametrize("micro_batch", [1, 2, 32, None])
def test_evaluate_micro_batches_match_token_weighted_reference(
    learner_factory: Callable[..., LearnerHarness], micro_batch: int | None
) -> None:
    harness = learner_factory(eval_micro_batch=micro_batch)
    batch = _variable_length_eval_batch()
    expected_loss, expected_rows = _manual_loss(harness.model, batch)
    before = harness.state()
    result = harness.learner.evaluate(batch)
    assert result.loss == pytest.approx(expected_loss, abs=1e-6, rel=0)
    assert result.per_example_losses == pytest.approx(expected_rows, abs=1e-6, rel=0)
    counts = [len(example.payload["token_ids"]) - 1 for example in batch]
    assert result.loss == pytest.approx(
        sum(
            loss * count
            for loss, count in zip(result.per_example_losses, counts, strict=True)
        )
        / sum(counts),
        abs=1e-6,
        rel=0,
    )
    assert result.flops == estimate_forward_flops(
        sum(parameter.numel() for parameter in harness.model.parameters()),
        sum(len(example.payload["token_ids"]) for example in batch),
    )
    assert harness.state() == before


@pytest.mark.torch
@pytest.mark.parametrize("micro_batch", [1, 2, 32, None])
def test_evaluate_rows_chunks_forwards_and_omits_unused_final_position(
    learner_factory: Callable[..., LearnerHarness],
    monkeypatch: pytest.MonkeyPatch,
    micro_batch: int | None,
) -> None:
    harness = learner_factory(eval_micro_batch=micro_batch)
    rows = tuple(
        example.payload["token_ids"] for example in _variable_length_eval_batch()
    )
    seen: list[tuple[int, int]] = []
    forward = harness.model.forward

    def observe(*args: Any, **kwargs: Any) -> Any:
        seen.append(tuple(kwargs["input_ids"].shape))
        return forward(*args, **kwargs)

    monkeypatch.setattr(harness.model, "forward", observe)
    result = harness.learner._evaluate_rows(rows)
    size = len(rows) if micro_batch is None else micro_batch
    expected = [
        (len(rows[start : start + size]), max(map(len, rows[start : start + size])) - 1)
        for start in range(0, len(rows), size)
    ]
    assert seen == expected
    assert len(result.per_example_losses) == len(rows)


@pytest.mark.torch
@pytest.mark.parametrize("verb", ["evaluate", "train_step"])
@pytest.mark.parametrize("check", ["shifted_forward", "zero_copy_logits"])
def test_causal_loss_omits_final_position_and_reuses_logits_storage(
    learner_factory: Callable[..., LearnerHarness],
    monkeypatch: pytest.MonkeyPatch,
    verb: str,
    check: str,
) -> None:
    torch = _backend("torch")
    harness = learner_factory()
    batch = _batch()
    forward = harness.model.forward
    cross_entropy = torch.nn.functional.cross_entropy
    shapes: list[tuple[int, int]] = []
    storage: list[int] = []
    shares_storage: list[bool] = []

    def observe(*args: Any, **kwargs: Any) -> Any:
        shapes.append(tuple(kwargs["input_ids"].shape))
        output = forward(*args, **kwargs)
        storage.append(output.logits.untyped_storage().data_ptr())
        return output

    def observe_loss(input: Any, *args: Any, **kwargs: Any) -> Any:
        shares_storage.append(input.untyped_storage().data_ptr() == storage[-1])
        return cross_entropy(input, *args, **kwargs)

    monkeypatch.setattr(harness.model, "forward", observe)
    monkeypatch.setattr(torch.nn.functional, "cross_entropy", observe_loss)
    if verb == "evaluate":
        harness.learner.evaluate(batch)
    else:
        harness.learner.train_step(
            batch,
            eval_batches={},
            request=ArtifactRequest(),
            steps=1,
            seed=17,
        )
    if check == "shifted_forward":
        assert shapes == [
            (len(batch), max(len(e.payload["token_ids"]) for e in batch) - 1)
        ]
    else:
        assert shares_storage and all(shares_storage), (
            "Cross entropy must consume a view of logits, "
            "without a vocabulary-sized gather/copy"
        )


def _manual_batch_loss(model: Any, batch: tuple[Example, ...]) -> tuple[float, int]:
    """Independent padded causal CE oracle, retaining the exact sum and target count."""
    torch = _backend("torch")
    rows = [list(ex.payload["token_ids"]) for ex in batch]
    width = max(map(len, rows))
    ids = torch.tensor([row + [0] * (width - len(row)) for row in rows])
    attention = ids.ne(0).long()
    valid = attention[:, :-1].bool() & attention[:, 1:].bool()
    targets = ids[:, 1:].masked_fill(~valid, -100)
    modes = tuple((module, module.training) for module in model.modules())
    try:
        model.eval()
        with torch.no_grad():
            logits = model(
                input_ids=ids[:, :-1], attention_mask=attention[:, :-1], use_cache=False
            ).logits
            losses = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).reshape_as(targets)
            return float(losses.sum(dim=1, dtype=torch.float64).sum()), int(valid.sum())
    finally:
        for module, training in modes:
            module.training = training


@pytest.mark.torch
@pytest.mark.parametrize("verb", VERBS)
def test_grouped_batch_losses_preserve_exact_sums_counts_and_order(
    learner_factory: Callable[..., LearnerHarness],
    verb: str,
) -> None:
    batch_loss = importlib.import_module("litl.core.interfaces").BatchLoss
    harness = learner_factory(eval_micro_batch=None)
    batch = _variable_length_eval_batch()
    groups = {"ordered": (batch[2:], batch[:1], batch[1:3]), "buffer": ()}
    original = deepcopy(groups)
    before_state = harness.state()
    expected_pre = tuple(
        _manual_batch_loss(harness.model, group) for group in groups["ordered"]
    )
    # Observe the post-update model even when probe restores it before returning.
    expected_post: list[tuple[float, int]] = []

    # A second identical learner supplies the persistent post-update oracle.
    oracle = learner_factory(eval_micro_batch=None)
    oracle.learner.train_step(
        batch, eval_batches={}, request=ArtifactRequest(), steps=2, seed=37
    )
    expected_post.extend(
        _manual_batch_loss(oracle.model, group) for group in groups["ordered"]
    )
    result = getattr(harness.learner, verb)(
        batch,
        eval_batches=groups,
        request=ArtifactRequest(pre_eval_losses=True, post_eval_losses=True),
        steps=2,
        seed=37,
    )
    for mapping, expected in (
        (result.pre_eval_losses, expected_pre),
        (result.post_eval_losses, expected_post),
    ):
        assert set(mapping) == {"ordered", "buffer"}
        assert mapping["buffer"] == ()
        assert type(mapping["ordered"]) is tuple
        assert all(isinstance(loss, batch_loss) for loss in mapping["ordered"])
        assert tuple(
            (loss.loss_sum, loss.n_tokens) for loss in mapping["ordered"]
        ) == tuple(expected)
    parameters = sum(p.numel() for p in harness.model.parameters())
    tokens = sum(
        sum(token != 0 for token in ex.payload["token_ids"])
        for group in groups["ordered"]
        for ex in group
    )
    assert result.eval_flops == 2 * estimate_forward_flops(parameters, tokens)
    assert groups == original
    if verb == "probe":
        assert harness.state() == before_state
    else:
        assert _bits(harness.model.state_dict()) == _bits(oracle.model.state_dict())
    _assert_plain(asdict(result))


@pytest.mark.torch
@pytest.mark.parametrize("verb", VERBS)
def test_present_empty_eval_group_has_zero_eval_flops(
    learner_factory: Callable[..., LearnerHarness],
    verb: str,
) -> None:
    harness = learner_factory()
    result = getattr(harness.learner, verb)(
        _batch(),
        eval_batches={"buffer": ()},
        request=ArtifactRequest(pre_eval_losses=True, post_eval_losses=True),
        steps=1,
        seed=17,
    )
    assert result.pre_eval_losses == result.post_eval_losses == {"buffer": ()}
    assert result.eval_flops == 0.0
    assert result.flops == result.train_flops > 0.0


@pytest.mark.torch
@pytest.mark.parametrize("fail", [False, True])
def test_fresh_probe_never_copies_or_mutates_persistent_adamw_and_restores_state(
    learner_factory: Callable[..., LearnerHarness],
    hf_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    fail: bool,
) -> None:
    initialization = importlib.import_module(
        "litl.core.interfaces"
    ).RollbackOptimizerInit
    torch = _backend("torch")
    harness = learner_factory(lr=0.01)
    learner, model = harness.learner, harness.model
    learner.train_step(
        _batch(), eval_batches={}, request=ArtifactRequest(), steps=3, seed=17
    )
    persistent = learner._optimizer
    assert persistent is harness.optimizer
    assert persistent.state and all(
        float(state["step"]) == 3.0 for state in persistent.state.values()
    )
    assert any(
        torch.count_nonzero(state["exp_avg"]).item()
        for state in persistent.state.values()
    )
    model.register_buffer("rollback_test", torch.tensor([7.0]))
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 0.125)
    model.train()
    next(iter(model.modules())).training = False
    before, rng_before = harness.state(), _rng()
    persistent_bits = _bits(persistent.state_dict())
    state_refs = {
        id(value) for state in persistent.state.values() for value in state.values()
    }
    param_refs = {id(p) for p in model.parameters()}
    created: list[Any] = []
    stepped: list[Any] = []
    copy_original = hf_module.deepcopy
    init_original, step_original = torch.optim.AdamW.__init__, torch.optim.AdamW.step

    def guarded_copy(value: Any, *args: Any, **kwargs: Any) -> Any:
        def contains_moments(item: Any) -> bool:
            if item is persistent or id(item) in state_refs:
                return True
            if isinstance(item, dict):
                return any(contains_moments(v) for v in item.values())
            if isinstance(item, (list, tuple)):
                return any(contains_moments(v) for v in item)
            return False

        assert not contains_moments(value), (
            "fresh probe deepcopied persistent AdamW state"
        )
        return copy_original(value, *args, **kwargs)

    def initialize(optimizer: Any, *args: Any, **kwargs: Any) -> None:
        init_original(optimizer, *args, **kwargs)
        assert not optimizer.state
        assert {
            id(p) for group in optimizer.param_groups for p in group["params"]
        } == param_refs
        created.append(optimizer)

    def step(optimizer: Any, *args: Any, **kwargs: Any) -> Any:
        assert optimizer is not persistent
        stepped.append(optimizer)
        return step_original(optimizer, *args, **kwargs)

    def mutate_buffer(*args: Any) -> None:
        model.rollback_test.add_(1.0)

    handle = model.register_forward_pre_hook(mutate_buffer)
    monkeypatch.setattr(hf_module, "deepcopy", guarded_copy)
    monkeypatch.setattr(torch.optim.AdamW, "__init__", initialize)
    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    try:
        kwargs = dict(
            eval_batches={"batch": (_batch(),)},
            steps=2,
            seed=29,
            optimizer_init=initialization.FRESH,
            request=ArtifactRequest(
                pre_eval_losses=True,
                post_eval_losses=True,
                hooks=(_rogue("exception"),) if fail else (),
            ),
        )
        if fail:
            with pytest.raises(RuntimeError, match="deliberate hook failure"):
                learner.probe(_batch(), **kwargs)
        else:
            result = learner.probe(_batch(), **kwargs)
            assert result.post_eval_losses["batch"]
    finally:
        handle.remove()
    assert len(created) == 1 and stepped
    assert all(optimizer is created[0] for optimizer in stepped)
    assert len(stepped) == (1 if fail else 2)
    assert learner._optimizer is persistent
    assert _bits(persistent.state_dict()) == persistent_bits
    assert {
        id(value) for state in persistent.state.values() for value in state.values()
    } == state_refs
    assert (
        _bits(
            (
                model.state_dict(),
                persistent.state_dict(),
                _gradients(model),
                tuple(m.training for m in model.modules()),
                learner.state_dict(),
            )
        )
        == before
    )
    assert _rng() == rng_before
    assert _handles(model) == 0


@pytest.mark.torch
def test_fresh_and_carry_have_different_post_losses_after_persistent_moments(
    learner_factory: Callable[..., LearnerHarness],
) -> None:
    initialization = importlib.import_module(
        "litl.core.interfaces"
    ).RollbackOptimizerInit
    harness = learner_factory(lr=0.01)
    learner = harness.learner
    learner.train_step(
        _batch(), eval_batches={}, request=ArtifactRequest(), steps=4, seed=17
    )
    before = harness.state()
    batch = tuple(
        replace(ex, payload={"token_ids": list(reversed(ex.payload["token_ids"]))})
        for ex in _batch()
    )
    kwargs = dict(
        eval_batches={"batch": (batch,)},
        request=ArtifactRequest(pre_eval_losses=True, post_eval_losses=True),
        steps=2,
        seed=71,
    )
    carry = learner.probe(batch, optimizer_init=initialization.CARRY, **kwargs)
    assert harness.state() == before
    fresh = learner.probe(batch, optimizer_init=initialization.FRESH, **kwargs)
    assert harness.state() == before
    assert carry.pre_eval_losses == fresh.pre_eval_losses
    assert (
        abs(
            carry.post_eval_losses["batch"][0].mean
            - fresh.post_eval_losses["batch"][0].mean
        )
        > 1e-6
    )


def test_sequence_profile_schema_defaults_without_backends(
    hf_module: ModuleType,
) -> None:
    schema = hf_module.HFLearnerConfig
    values = schema.model_validate({"model": "offline/local"}).model_dump()
    assert {
        key: values.get(key)
        for key in ("sequence_view", "revision", "gradient_checkpointing")
    } == {"sequence_view": "full", "revision": None, "gradient_checkpointing": False}
    configured = schema.model_validate(
        {
            "model": "offline/local",
            "sequence_view": "completion_only",
            "revision": "pinned-revision",
            "gradient_checkpointing": True,
        }
    )
    assert configured.sequence_view == "completion_only"
    assert configured.revision == "pinned-revision"
    assert configured.gradient_checkpointing is True


def test_allow_tf32_is_strict_opt_in_without_backends(hf_module: ModuleType) -> None:
    schema = hf_module.HFLearnerConfig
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
        hf_module.HFLearnerConfig.model_validate(
            {"model": "offline/local", "allow_tf32": value}
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("sequence_view", "targets_only"),
        ("sequence_view", None),
        ("revision", 123),
    ],
)
def test_sequence_profile_schema_rejects_invalid_values(
    hf_module: ModuleType,
    field: str,
    value: Any,
) -> None:
    schema = hf_module.HFLearnerConfig
    schema.model_validate(
        {
            "model": "offline/local",
            "sequence_view": "completion_only",
            "revision": "revision-a",
        }
    )
    with pytest.raises(ValidationError, match=field):
        schema.model_validate({"model": "offline/local", field: value})


def _completion_batch() -> tuple[Example, ...]:
    return tuple(
        Example(
            f"completion-{i}",
            {"token_ids": tokens, "prompt_len": 3},
            Provenance("fixture", 17),
        )
        for i, tokens in enumerate(
            ([100, 101, 102, 3, 4, 5, 6], [103, 104, 105, 7, 8, 9, 10, 11, 12])
        )
    )


def _sequence_call(
    harness: LearnerHarness, verb: str, batch: tuple[Example, ...]
) -> Any:
    if verb == "evaluate":
        return harness.learner.evaluate(batch)
    return getattr(harness.learner, verb)(
        batch,
        eval_batches={"batch": (batch,)},
        request=ArtifactRequest(
            pre_eval_losses=True, post_eval_losses=True, train_loss_curve=True
        ),
        steps=1,
        seed=91,
    )


@pytest.mark.torch
@pytest.mark.parametrize("verb", ["evaluate", "probe", "train_step"])
@pytest.mark.parametrize("allow_tf32", [False, True])
@pytest.mark.parametrize("fail_forward", [False, True])
def test_allow_tf32_is_scoped_to_learner_calls_and_restored_on_every_exit(
    learner_factory: Callable[..., LearnerHarness],
    monkeypatch: pytest.MonkeyPatch,
    verb: str,
    allow_tf32: bool,
    fail_forward: bool,
) -> None:
    torch = _backend("torch")
    original_tf32 = torch.backends.cuda.matmul.allow_tf32
    prior_tf32 = not allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = prior_tf32
        harness = learner_factory(allow_tf32=allow_tf32)
        assert torch.backends.cuda.matmul.allow_tf32 is prior_tf32
        forward = harness.model.forward
        observed: list[bool] = []

        def observe(*args: Any, **kwargs: Any) -> Any:
            observed.append(torch.backends.cuda.matmul.allow_tf32)
            if fail_forward:
                raise RuntimeError("injected TF32 learner forward failure")
            return forward(*args, **kwargs)

        monkeypatch.setattr(harness.model, "forward", observe)
        for _ in range(2):
            observed.clear()
            if fail_forward:
                with pytest.raises(RuntimeError, match="injected TF32 learner"):
                    _sequence_call(harness, verb, _batch())
            else:
                _sequence_call(harness, verb, _batch())
            assert torch.backends.cuda.matmul.allow_tf32 is prior_tf32
            assert observed and all(value is allow_tf32 for value in observed)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = original_tf32


@pytest.mark.torch
@pytest.mark.parametrize("verb", ["evaluate", "probe", "train_step"])
def test_completion_only_excludes_prompt_context_and_targets(
    learner_factory: Callable[..., LearnerHarness],
    monkeypatch: pytest.MonkeyPatch,
    verb: str,
) -> None:
    harness = learner_factory(sequence_view="completion_only")
    batch = _completion_batch()
    completion = tuple(
        replace(
            example,
            payload={
                "token_ids": example.payload["token_ids"][
                    example.payload["prompt_len"] :
                ]
            },
        )
        for example in batch
    )
    expected_loss, expected_rows = _manual_loss(harness.model, completion)
    full_loss, _ = _manual_loss(harness.model, batch)
    assert abs(expected_loss - full_loss) > 1e-4, "Fixture must expose prompt leakage"
    forwarded: list[list[list[int]]] = []
    original = harness.model.forward

    def forward(*args: Any, **kwargs: Any) -> Any:
        forwarded.append(kwargs["input_ids"].detach().tolist())
        return original(*args, **kwargs)

    monkeypatch.setattr(harness.model, "forward", forward)
    original_batch = deepcopy(batch)
    result = _sequence_call(harness, verb, batch)
    if verb == "evaluate":
        assert result.loss == pytest.approx(expected_loss, abs=1e-6, rel=0)
        assert result.per_example_losses == pytest.approx(
            expected_rows, abs=1e-6, rel=0
        )
    else:
        assert result.pre_eval_losses["batch"][0].mean == pytest.approx(
            expected_loss, abs=1e-6, rel=0
        )
        assert result.pre_eval_losses["batch"][0].n_tokens == 8
        assert result.train_loss_curve == pytest.approx(
            (expected_loss,), abs=1e-6, rel=0
        )
    assert forwarded
    for rows in forwarded:
        assert all(token < 100 for row in rows for token in row)
        assert [row[0] for row in rows] == [3, 7]
    assert batch == original_batch


@pytest.mark.torch
@pytest.mark.parametrize("verb", ["evaluate", "probe", "train_step"])
@pytest.mark.parametrize("prompt_len", ["missing", None, True, 1.5, "3", -1, 6, 7, 8])
def test_completion_only_rejects_missing_invalid_or_too_short_boundary_atomically(
    learner_factory: Callable[..., LearnerHarness],
    verb: str,
    prompt_len: Any,
) -> None:
    harness = learner_factory(sequence_view="completion_only")
    example = _completion_batch()[0]
    payload = dict(example.payload)
    if prompt_len == "missing":
        del payload["prompt_len"]
    else:
        payload["prompt_len"] = prompt_len
    before = harness.state()
    with pytest.raises(ValueError, match="(?i)(prompt_len|completion|two|2)"):
        _sequence_call(harness, verb, (replace(example, payload=payload),))
    assert harness.state() == before


@pytest.mark.torch
@pytest.mark.parametrize("verb", ["evaluate", "probe", "train_step"])
@pytest.mark.parametrize("identity", ["absent", "matching", "mismatched"])
def test_tokenizer_identity_guard_all_learner_verbs(
    learner_factory: Callable[..., LearnerHarness],
    tiny_gpt2: Path,
    verb: str,
    identity: str,
) -> None:
    harness = learner_factory()
    batch = _batch()
    if identity != "absent":
        tokenizer = _backend("transformers").AutoTokenizer.from_pretrained(tiny_gpt2)
        tokenizer_id = (
            importlib.import_module("litl.sources.hf")._tokenizer_fingerprint(tokenizer)
            if identity == "matching"
            else "other/tokenizer"
        )
        batch = tuple(
            replace(example, payload=example.payload | {"tokenizer_id": tokenizer_id})
            for example in batch
        )
    before = harness.state()
    if identity == "mismatched":
        with pytest.raises(ValueError, match="(?i)tokenizer"):
            _sequence_call(harness, verb, batch)
        assert harness.state() == before
    else:
        result = _sequence_call(harness, verb, batch)
        loss = result.loss if verb == "evaluate" else result.train_loss_curve[0]
        assert math.isfinite(loss)


@pytest.mark.torch
def test_learner_gradient_checkpointing_evaluate_fresh_probe_and_train(
    learner_factory: Callable[..., LearnerHarness],
) -> None:
    harness = learner_factory(gradient_checkpointing=True)
    assert harness.model.is_gradient_checkpointing
    batch = _batch()
    initial = harness.state()
    assert math.isfinite(harness.learner.evaluate(batch).loss)
    assert harness.state() == initial
    fresh = importlib.import_module("litl.core.interfaces").RollbackOptimizerInit.FRESH
    request = ArtifactRequest(
        pre_eval_losses=True, post_eval_losses=True, train_loss_curve=True
    )
    probed = harness.learner.probe(
        batch,
        eval_batches={"batch": (batch,)},
        request=request,
        steps=2,
        seed=91,
        optimizer_init=fresh,
    )
    assert len(probed.train_loss_curve) == 2
    assert all(math.isfinite(value) for value in probed.train_loss_curve)
    assert harness.state() == initial
    trained = harness.learner.train_step(
        batch, eval_batches={"batch": (batch,)}, request=request, steps=2, seed=91
    )
    assert trained == probed
    assert harness.state() != initial
    assert harness.model.is_gradient_checkpointing


@pytest.mark.torch
def test_learner_revision_forwarded_to_model_and_tokenizer(
    learner_factory: Callable[..., LearnerHarness],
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
    learner_factory(revision="pinned-local-revision")
    assert calls == {
        "model": ["pinned-local-revision"],
        "tokenizer": ["pinned-local-revision"],
    }
