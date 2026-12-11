"""Step 9 Pass A: offline acceptance tests; no learner implementation in this pass.

The requested API is litl.learners.hf:HFLearner, entry point litl.learners/hf.
LADDER still specifies litl.plugins.learners.hf_learner and hf_stateless/hf_stateful;
DESIGN/LADDER prescribe no additional configuration fields. Follow this prompt's
nine fields, without editing those documents or packaging in Pass A.

Core Capability has only source operations: FILTERABLE, CONDITIONABLE, TRAINABLE.
Learner semantics therefore use ProbeMode, not invented capability enum members.
Core ProbeArtifacts has pre_eval_losses/post_eval_losses, not loss_before/after;
hooks go through ArtifactRequest.hooks, not a new probe keyword. The additional
EvalResult(loss, flops), TorchProbeHook.__call__(ctx), and ProbeHookContext
(loss, parameters, generator) are expected exports of the HF learner module.
The existing Learner protocol requires mode metadata on the concrete class too.
Control state is plain; snapshots must include it because the driver restores
learners through snapshot/restore, without calling load_state_dict separately.

All learner imports happen at test execution, including the typed hook factory.
Backend inspection is test-only and does not prescribe learner private fields.
"""

import gc
import importlib
import importlib.util
import json
import math
import os
import random
import shutil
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
from typing import Any, ClassVar, Literal, cast, get_type_hints

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError

from litl.core.budget import estimate_forward_flops, estimate_train_flops
from litl.core.interfaces import (
    ArtifactRequest,
    Capability,
    CheckpointRef,
    Example,
    GenerationSpec,
    HookSpec,
    Learner,
    ProbeArtifacts,
    ProbeMode,
    Provenance,
)
from litl.core.registry import PluginRegistry, SlotKind
from litl.core.store import dumps_plain, loads_plain
from litl.testing.contracts import LearnerContractTests

ROOT = Path(__file__).resolve().parents[2]
MODES = (ProbeMode.STATELESS, ProbeMode.STATEFUL)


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

    def make(mode: ProbeMode = ProbeMode.STATELESS, **overrides: Any) -> LearnerHarness:
        config = hf_module.HFLearnerConfig.model_validate(
            {
                "model": str(tiny_gpt2),
                "dtype": "float32",
                "device": "cpu",
                "mode": mode.value,
                "lr": 0.001,
                "weight_decay": 0.0,
                "max_grad_norm": 1.0,
                "inner_steps": 2,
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
) -> ProbeArtifacts:
    examples = _batch() if batch is None else batch
    result = learner.probe(
        examples,
        eval_batches={"batch": examples},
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


def _manual_loss(model: Any, batch: tuple[Example, ...]) -> tuple[float, float]:
    """Independent unpadded forwards: sum CE / valid targets, not mean of rows."""
    torch = _backend("torch")
    training = model.training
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
        model.train(training)
    return sum(sums) / sum(counts), sum(
        s / n for s, n in zip(sums, counts, strict=True)
    ) / len(sums)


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
        "mode",
        "lr",
        "weight_decay",
        "max_grad_norm",
        "inner_steps",
    }
    assert get_type_hints(schema)["mode"] == Literal["stateless", "stateful"]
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
    assert config.mode in ("stateless", "stateful")
    assert config.inner_steps >= 1 and config.lr > 0 and config.weight_decay >= 0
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
        ("lr", 0),
        ("lr", -0.1),
        ("weight_decay", -0.1),
        ("max_grad_norm", 0),
        ("inner_steps", 0),
        ("inner_steps", -1),
        ("inner_steps", True),
        ("inner_steps", 1.5),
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


def test_modes_are_independent_and_use_existing_enum(
    learner_factory: Callable[..., LearnerHarness],
) -> None:
    left, right = (
        learner_factory(ProbeMode.STATELESS),
        learner_factory(ProbeMode.STATEFUL),
    )
    for harness, mode in ((left, ProbeMode.STATELESS), (right, ProbeMode.STATEFUL)):
        assert harness.learner.mode is mode
        assert type(harness.learner).mode is mode
        # Source-only Capability members cannot express statelessness.
        assert harness.learner.capabilities == frozenset()
    assert left.learner.mode is ProbeMode.STATELESS, (
        "Constructing another mode must not mutate class metadata"
    )


def test_exported_hook_interface_is_typed(hf_module: ModuleType) -> None:
    protocol, context = hf_module.TorchProbeHook, hf_module.ProbeHookContext
    hints = get_type_hints(protocol.__call__)
    assert hints["ctx"] is context
    assert hints["return"] is float
    fields = get_type_hints(context)
    assert {"loss", "parameters", "generator"} <= fields.keys()
    assert all(fields[name] is not Any for name in ("loss", "parameters", "generator"))


@pytest.mark.parametrize("padded", [False, True])
def test_evaluate_and_probe_use_exact_token_sum_loss(
    learner_factory: Callable[..., LearnerHarness],
    hf_module: ModuleType,
    padded: bool,
) -> None:
    harness = learner_factory(ProbeMode.STATEFUL)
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
    before, row_mean = _manual_loss(harness.model, batch)
    assert abs(before - row_mean) > 1e-4, (
        "Fixture must expose incorrect averaging of rows"
    )
    evaluation = harness.learner.evaluate(batch)
    assert isinstance(evaluation, hf_module.EvalResult)
    assert type(evaluation.loss) is float and math.isfinite(evaluation.loss)
    assert evaluation.loss == pytest.approx(before, abs=1e-5, rel=0)
    original = deepcopy(batch)
    result = _probe(harness.learner, batch)
    after, _ = _manual_loss(harness.model, batch)
    assert result.pre_eval_losses == pytest.approx({"batch": before}, abs=1e-5, rel=0)
    assert result.post_eval_losses == pytest.approx({"batch": after}, abs=1e-5, rel=0)
    assert result.train_loss_curve[0] == pytest.approx(before, abs=1e-5, rel=0)
    assert len(result.train_loss_curve) == result.learner_steps == 2
    assert all(math.isfinite(x) for x in result.train_loss_curve)
    assert batch == original


@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("mode", MODES)
def test_flops_count_nonpadding_input_tokens(
    learner_factory: Callable[..., LearnerHarness],
    mode: ProbeMode,
    padded: bool,
) -> None:
    harness = learner_factory(mode)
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
    result = harness.learner.probe(
        batch,
        eval_batches={},
        steps=3,
        seed=17,
        request=ArtifactRequest(train_loss_curve=True),
    )
    assert type(result.flops) is float
    assert result.flops == estimate_train_flops(parameters, 26) * 3
    assert result.learner_steps == len(result.train_loss_curve) == 3


@pytest.mark.parametrize("mode", MODES)
def test_stored_tokens_override_changed_display_text(
    learner_factory: Callable[..., LearnerHarness],
    monkeypatch: pytest.MonkeyPatch,
    mode: ProbeMode,
) -> None:
    left, right = learner_factory(mode), learner_factory(mode)
    batch = _batch()
    altered = tuple(
        replace(ex, payload={**ex.payload, "text": "unrelated " * 100}) for ex in batch
    )
    expected_eval = left.learner.evaluate(batch)
    expected = _probe(left.learner, batch)

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("Stored token_ids must bypass tokenization of display text")

    tokenizer = _backend("transformers").PreTrainedTokenizerFast
    for name in ("__call__", "encode", "encode_plus", "batch_encode_plus", "tokenize"):
        monkeypatch.setattr(tokenizer, name, forbidden)
    actual_eval = right.learner.evaluate(altered)
    actual = _probe(right.learner, altered)
    assert _bits(actual_eval.loss) == _bits(expected_eval.loss)
    assert actual_eval.flops == expected_eval.flops
    assert _bits(asdict(actual)) == _bits(asdict(expected))
    assert right.state() == left.state()
    assert right.last_step_gradients == left.last_step_gradients


@pytest.mark.parametrize("mode", MODES)
def test_plain_text_without_token_ids_matches_equivalent_stored_tokens(
    learner_factory: Callable[..., LearnerHarness],
    mode: ProbeMode,
) -> None:
    left, right = learner_factory(mode), learner_factory(mode)
    tokens = _batch()
    text = tuple(replace(ex, payload={"text": ex.payload["text"]}) for ex in tokens)
    expected, actual = left.learner.evaluate(tokens), right.learner.evaluate(text)
    assert actual.loss == pytest.approx(expected.loss, abs=1e-5, rel=0)
    assert actual.flops == expected.flops
    assert _bits(asdict(_probe(left.learner, tokens))) == _bits(
        asdict(_probe(right.learner, text))
    )
    assert left.state() == right.state()


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("mode", MODES)
def test_evaluate_preserves_weights_adamw_gradients_mode_and_all_rngs(
    learner_factory: Callable[..., LearnerHarness],
    mode: ProbeMode,
    training: bool,
) -> None:
    torch = _backend("torch")
    harness = learner_factory(mode)
    _probe(harness.learner)  # Nonempty moment buffers in stateful mode.
    harness.model.train(training)
    for parameter in harness.model.parameters():
        parameter.grad = torch.full_like(parameter, 0.125)
    before, rng = harness.state(), _rng()
    evaluation = harness.learner.evaluate(_batch())
    assert math.isfinite(evaluation.loss)
    assert harness.state() == before
    assert _rng() == rng


def test_stateless_probes_repeat_and_restore_weights_and_adamw(
    learner_factory: Callable[..., LearnerHarness],
) -> None:
    harness = learner_factory(ProbeMode.STATELESS)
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


def test_stateful_probes_advance_weights_and_adamw_moments(
    learner_factory: Callable[..., LearnerHarness],
) -> None:
    harness = learner_factory(ProbeMode.STATEFUL)
    initial = _bits(harness.model.state_dict())
    first = _probe(harness.learner)
    weights, optimizer = (
        _bits(harness.model.state_dict()),
        _bits(harness.optimizer.state_dict()),
    )
    assert weights != initial and harness.optimizer.state
    first_steps = [float(state["step"]) for state in harness.optimizer.state.values()]
    assert first_steps and set(first_steps) == {2.0}
    second = _probe(harness.learner)
    assert _bits(harness.model.state_dict()) != weights
    assert _bits(harness.optimizer.state_dict()) != optimizer
    assert second.pre_eval_losses != first.pre_eval_losses
    assert second.pre_eval_losses == first.post_eval_losses
    for state in harness.optimizer.state.values():
        assert {"step", "exp_avg", "exp_avg_sq"} <= state.keys()
        assert float(state["step"]) == 4.0


@pytest.mark.parametrize("mode", MODES)
def test_control_state_roundtrips_without_owning_backend_tensors(
    learner_factory: Callable[..., LearnerHarness],
    mode: ProbeMode,
) -> None:
    harness = learner_factory(mode)
    for _ in range(2):
        control = harness.learner.state_dict()
        assert type(control) is dict
        _assert_plain(control)
        json.dumps(control, allow_nan=False)
        restored = loads_plain(dumps_plain(control))
        assert restored == control
        _probe(harness.learner)
        backend = _bits((harness.model.state_dict(), harness.optimizer.state_dict()))
        harness.learner.load_state_dict(restored)
        assert harness.learner.state_dict() == control
        assert (
            _bits((harness.model.state_dict(), harness.optimizer.state_dict()))
            == backend
        )


@pytest.mark.parametrize("mode", MODES)
def test_snapshot_restores_exact_branch_including_nonempty_adamw_state(
    learner_factory: Callable[..., LearnerHarness],
    mode: ProbeMode,
    tmp_path: Path,
) -> None:
    harness = learner_factory(mode)
    _probe(harness.learner)
    if mode is ProbeMode.STATEFUL:
        assert harness.optimizer.state, "Warm up moment buffers before checkpointing"
    checkpoint = harness.learner.snapshot(tmp_path / "checkpoint")
    assert isinstance(checkpoint, CheckpointRef) and checkpoint.path.exists()
    assert checkpoint.path.resolve().is_relative_to((tmp_path / "checkpoint").resolve())
    before = harness.state()
    expected = _probe(harness.learner, hooks=(_hutchinson(),), seed=29)
    post, step_state = harness.state(), deepcopy(harness.step_states[-1])
    _probe(harness.learner, seed=41)
    # Do not separately restore control state: the driver doesn't do that either.
    harness.learner.restore(checkpoint)
    assert harness.state() == before
    actual = _probe(harness.learner, hooks=(_hutchinson(),), seed=29)
    assert _bits(asdict(actual)) == _bits(asdict(expected))
    assert harness.state() == post
    assert harness.step_states[-1] == step_state


def test_snapshot_uses_safetensors_and_safe_cpu_adamw_serialization(
    learner_factory: Callable[..., LearnerHarness],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = learner_factory(ProbeMode.STATEFUL)
    _probe(harness.learner)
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


@pytest.mark.parametrize("mode", MODES)
def test_second_order_hook_preserves_backward_step_gradients_weights_losses_and_rng(
    learner_factory: Callable[..., LearnerHarness],
    mode: ProbeMode,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = _backend("torch")
    left, right = learner_factory(mode), learner_factory(mode)
    # Start with live AdamW moments in stateful mode on both branches.
    _probe(left.learner)
    _probe(right.learner)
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
            artifacts.append(_probe(harness.learner, hooks=hooks))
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


@pytest.mark.parametrize("mode", MODES)
def test_twenty_second_order_probes_release_every_graph_and_probe_tensor(
    learner_factory: Callable[..., LearnerHarness],
    mode: ProbeMode,
) -> None:
    harness = learner_factory(mode)
    refs: list[weakref.ReferenceType[Any]] = []
    hook = _hutchinson(refs)
    _probe(harness.learner, hooks=(hook,))  # Warm up AdamW and backend caches.
    baseline = _live_tensors()
    assert refs and all(ref() is None for ref in refs)
    assert baseline[1] == 0, "No graph-owning tensors may survive probe()"
    refs.clear()
    counts: list[tuple[int, int]] = []
    for index in range(20):
        result = _probe(harness.learner, hooks=(hook,), seed=100 + index)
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


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kind", ["backward", "parameter", "tensor", "exception"])
def test_rogue_hooks_fail_loudly_and_leave_learner_uncorrupted(
    learner_factory: Callable[..., LearnerHarness],
    mode: ProbeMode,
    kind: str,
) -> None:
    left, right = learner_factory(mode), learner_factory(mode)
    _probe(left.learner)
    _probe(right.learner)
    before, rng, live = left.state(), _rng(), _live_tensors()

    def invoke_bad_hook() -> None:
        # Keep the exception traceback scoped here; the test must not retain it.
        with pytest.raises((RuntimeError, ValueError)) as caught:
            _probe(left.learner, hooks=(_rogue(kind),))
        assert str(caught.value).strip(), "Hook rejection needs an actionable error"

    invoke_bad_hook()
    assert left.state() == before
    assert _rng() == rng
    assert _handles(left.model) == 0
    assert _live_tensors() == live
    expected, actual = _probe(right.learner), _probe(left.learner)
    assert _bits(asdict(actual)) == _bits(asdict(expected))
    assert left.state() == right.state(), (
        "A valid probe must still work after rejection"
    )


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
    harness = learner_factory(ProbeMode.STATEFUL)
    _probe(harness.learner)
    bad = (_batch()[0], replace(_batch()[1], payload=payload))
    before, rng = harness.state(), _rng()
    for action in (
        lambda: harness.learner.evaluate(bad),
        lambda: _probe(harness.learner, bad),
    ):
        with pytest.raises((ValueError, TypeError)) as caught:
            action()
        assert str(caught.value).strip()
        assert harness.state() == before and _rng() == rng


def test_clipping_is_applied_to_actual_step_gradients(
    learner_factory: Callable[..., LearnerHarness],
) -> None:
    harness = learner_factory(ProbeMode.STATEFUL, max_grad_norm=0.02)
    _probe(harness.learner, steps=1)
    assert 0 < harness.step_grad_norm <= 0.02 + 1e-6


class _HFContracts(LearnerContractTests):
    probe_mode: ClassVar[ProbeMode]

    @pytest.fixture(autouse=True)
    def setup_factory(self, learner_factory: Callable[..., LearnerHarness]) -> None:
        self.factory = learner_factory
        self.harnesses: dict[int, LearnerHarness] = {}

    def make_learner(self) -> Learner:
        harness = self.factory(self.probe_mode)
        self.harnesses[id(harness.learner)] = harness
        return cast(Learner, harness.learner)

    def make_probe_examples(self) -> tuple[Example, ...]:
        return _batch()

    def make_eval_batches(self) -> dict[str, tuple[Example, ...]]:
        return {"batch": _batch()}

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


class TestHFStatelessContracts(_HFContracts):
    probe_mode = ProbeMode.STATELESS


class TestHFStatefulContracts(_HFContracts):
    probe_mode = ProbeMode.STATEFUL


@pytest.mark.parametrize("mode", MODES)
def test_two_step_hf_source_to_learner_interop(
    learner_factory: Callable[..., LearnerHarness],
    tiny_gpt2: Path,
    mode: ProbeMode,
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
    harness = learner_factory(mode)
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
        result = _probe(harness.learner, generated.examples, steps=1, seed=200 + step)
        evaluation = harness.learner.evaluate(generated.examples)
        assert result.learner_steps == 1
        assert all(
            math.isfinite(value)
            for value in (
                *result.pre_eval_losses.values(),
                *result.post_eval_losses.values(),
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
                "name": "lazy-learner", "loop": {"batch_size": 2},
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
            for mode in ("stateless", "stateful"):
                configured = recipe.model_copy(update={
                    "learner": recipe.learner.model_copy(update={"params": {
                        "model": "must-not-download/model", "mode": mode,
                    }}),
                })
                validated = validate_recipe(configured, registry)
                assert isinstance(validated.learner_params, hf.HFLearnerConfig)
                resolved = validated.resolved_recipe().learner.params
                assert resolved["mode"] == mode
                assert "inner_steps" in resolved and "lr" in resolved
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
