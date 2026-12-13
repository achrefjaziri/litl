"""Hugging Face causal LM probes with isolated, read-only derivative hooks.

Importing or validating this module never loads Torch or Transformers. Backend
objects exist only inside the learner and its explicitly typed local hook API;
public results and control state are plain values. Snapshots own backend state.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import random
import shutil
import tempfile
import traceback
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    ForwardRef,
    Literal,
    Protocol,
    cast,
    runtime_checkable,
)

from pydantic import BaseModel, ConfigDict, Field, field_validator

from litl.core.budget import estimate_forward_flops, estimate_train_flops
from litl.core.errors import RecipeValidationError
from litl.core.interfaces import (
    ArtifactRequest,
    BatchLoss,
    Capability,
    CheckpointRef,
    EvalResult,
    Example,
    HookSpec,
    ProbeArtifacts,
    RollbackOptimizerInit,
)
from litl.sources.hf import _scoped_tf32, _tokenizer_fingerprint

if TYPE_CHECKING:
    # Optional Torch types are absent in core-only installs. The unused-ignore
    # allowance applies only to these imports when the extra supplies its types.
    from torch import Generator, Tensor  # type: ignore[import-not-found, unused-ignore]
    from torch.nn import Module  # type: ignore[import-not-found, unused-ignore]
    from torch.optim import AdamW  # type: ignore[import-not-found, unused-ignore]

    # The optional third-party base is Any only without Torch. With Torch,
    # preserve the complete Tensor API and allow this suppression to be unused.
    class _ProbeLoss(Tensor):  # type: ignore[misc, unused-ignore]
        # Torch's Tensor.backward lacks annotations. Refine only that third-party
        # signature so strict hook clients can type-check misuse/rejection tests.
        # At runtime the loss remains an ordinary Tensor, never a subclass.
        def backward(
            self,
            gradient: Tensor | None = None,
            retain_graph: bool | None = None,
            create_graph: bool = False,
            inputs: Sequence[Tensor] | dict[str, Tensor] | None = None,
        ) -> None: ...
else:
    # Explicit get_type_hints() can resolve these types without requiring an
    # eager backend import merely to define the public hook dataclass.
    Generator = ForwardRef("__import__('torch').Generator")
    Tensor = ForwardRef("__import__('torch').Tensor")
    _ProbeLoss = ForwardRef("__import__('torch').Tensor")

__all__ = [
    "EvalResult",
    "HFLearner",
    "HFLearnerConfig",
    "ProbeHookContext",
    "TorchProbeHook",
]


@dataclass(frozen=True)
class ProbeHookContext:
    """Ephemeral backend-local inputs for a read-only derivative callback.

    Args:
        loss: Isolated scalar loss with its own forward graph.
        parameters: Trainable model parameters; never modify them or their grads.
        generator: Dedicated seeded generator, independent of global RNG streams.

    Use autograd.grad(create_graph=True), never backward(). Detach the diagnostic
    and release all graphs, probes, and handles before returning or raising. Do
    not retain this context: it is valid only during the callback.
    """

    loss: _ProbeLoss
    parameters: tuple[Tensor, ...]
    generator: Generator


@runtime_checkable
class TorchProbeHook(Protocol):
    """Typed backend-local callback produced by a HookSpec factory."""

    def __call__(self, ctx: ProbeHookContext) -> float:
        """Return a finite Python diagnostic without changing parameters or grads."""
        ...


class HFLearnerConfig(BaseModel):
    """Frozen causal LM and AdamW settings, with CPU float32 defaults.

    Both update verbs require explicit steps. eval_micro_batch bounds evaluation
    rows per forward; None disables chunking. Trainable master weights are FP32.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    model: str = Field(min_length=1)
    dtype: Literal["float32"] = "float32"
    device: str = "cpu"
    lr: float = Field(default=1e-4, gt=0)
    weight_decay: float = Field(default=0.0, ge=0)
    max_grad_norm: float = Field(default=1.0, gt=0)
    eval_micro_batch: int | None = Field(default=32, gt=0, strict=True)
    sequence_view: Literal["full", "completion_only"] = "full"
    revision: str | None = None
    gradient_checkpointing: bool = Field(default=False, strict=True)
    allow_tf32: bool = Field(default=False, strict=True)

    @field_validator("dtype", mode="before")
    @classmethod
    def validate_dtype(cls, value: Any) -> Any:
        """Explain why reduced-precision trainable weights are unsupported."""
        if value in ("float16", "bfloat16"):
            raise ValueError(
                "16-bit trainable master weights are unsupported; use float32"
            )
        return value

    @field_validator("model", "device")
    @classmethod
    def validate_nonempty(cls, value: str) -> str:
        """Reject blank model identifiers and device names."""
        if not value.strip():
            raise ValueError("Model and device must not be blank")
        return value


class HFLearner:
    """Evaluate, probe, and train a causal LM through the Learner protocol.

    Args:
        config: Validated model and optimizer configuration.

    Raises:
        ImportError: A backend is absent; install ``litl[torch]``.
        ValueError: Configuration or the loaded model cannot support probing.
        RecipeValidationError: The model path or model/tokenizer files are invalid.

    probe() always rolls back; train_step() retains updates without full backups.
    Capability contains source operations only, so learner capabilities are empty.
    """

    capabilities: ClassVar[frozenset[Capability]] = frozenset()
    config_schema: ClassVar[type[BaseModel]] = HFLearnerConfig
    is_deterministic: ClassVar[bool] = True
    cache_version: ClassVar[str] = "1"

    def __init__(self, config: HFLearnerConfig) -> None:
        for dependency in ("torch", "transformers", "safetensors"):
            if importlib.util.find_spec(dependency) is None:
                raise ImportError(
                    f"HFLearner requires {dependency}; install litl[torch]"
                )
        import torch

        # This optional dependency is absent in core-only installs; allow the
        # missing import and an unused suppression when the extra is present.
        from safetensors import SafetensorError  # type: ignore[import-not-found, unused-ignore]
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_path = Path(config.model)
        if (
            model_path.is_absolute() or config.model.startswith(("./", "../"))
        ) and not model_path.exists():
            raise RecipeValidationError(
                f"HFLearner local model path {config.model!r} does not exist; "
                "prepare the model first or provide an existing model directory"
            )
        self._config = config
        self._device = torch.device(config.device)
        if self._device.type not in ("cpu", "cuda"):
            raise ValueError("HFLearner supports cpu or cuda devices")
        if self._device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable; use device='cpu'")
        with self._isolated_rng():
            # Type Transformers' unannotated factory at its call boundary.
            load_tokenizer = cast(Callable[..., Any], AutoTokenizer.from_pretrained)
            revision = {} if config.revision is None else {"revision": config.revision}
            try:
                self._tokenizer: Any = load_tokenizer(config.model, **revision)
                # Keep Transformers' untyped output boundary private to this adapter.
                self._model: Any = AutoModelForCausalLM.from_pretrained(
                    config.model, dtype=getattr(torch, config.dtype), **revision
                )
            except (OSError, ValueError, SafetensorError) as exc:
                raise RecipeValidationError(
                    f"HFLearner could not load model {config.model!r}; check local "
                    f"tokenizer/config/weights or Hugging Face ID and access: {exc}"
                ) from exc
            cast(torch.nn.Module, self._model).to(self._device)
        self._tokenizer_id = _tokenizer_fingerprint(self._tokenizer)
        if config.gradient_checkpointing:
            # Transformers exposes this method without a typed signature.
            cast(Callable[[], None], self._model.gradient_checkpointing_enable)()
        self._pad_id: int | None = self._tokenizer.pad_token_id
        eos = self._model.config.eos_token_id
        self._eos_ids: tuple[int, ...] = (
            () if eos is None else (eos,) if isinstance(eos, int) else tuple(eos)
        )
        if self._pad_id is None and self._eos_ids:
            self._pad_id = self._eos_ids[0]
        self._vocab_size = int(self._model.config.vocab_size)
        self._context_limit: int | None = getattr(
            self._model.config, "max_position_embeddings", None
        )
        self._parameters: tuple[Tensor, ...] = tuple(
            p for p in self._model.parameters() if p.requires_grad
        )
        if not self._parameters:
            raise ValueError("HFLearner requires trainable model parameters")
        self._num_params = sum(int(p.numel()) for p in self._model.parameters())
        self._optimizer = self._new_optimizer()
        self._completed_steps = 0

    @classmethod
    def from_config(cls, params: BaseModel) -> HFLearner:
        """Load an HFLearner with independent model weights and AdamW state.

        Args:
            params: HFLearnerConfig returned by recipe validation.

        Raises:
            TypeError: params is not an HFLearnerConfig.
        """
        if not isinstance(params, HFLearnerConfig):
            raise TypeError("HFLearner.from_config requires HFLearnerConfig")
        return HFLearner(params)

    def _new_optimizer(self) -> AdamW:
        from torch.optim import AdamW

        return AdamW(
            self._parameters,
            lr=self._config.lr,
            weight_decay=self._config.weight_decay,
            foreach=False,
            fused=False,
        )

    @contextmanager
    def _isolated_rng(self, seed: int | None = None) -> Iterator[None]:
        import numpy as np
        import torch

        python_state, numpy_state = random.getstate(), np.random.get_state()
        devices = (
            [
                self._device.index
                if self._device.index is not None
                else torch.cuda.current_device()
            ]
            if self._device.type == "cuda"
            else []
        )
        try:
            with torch.random.fork_rng(devices=devices):
                if seed is not None:
                    random.seed(seed)
                    np.random.seed(seed % 2**32)
                    torch.default_generator.manual_seed(seed)
                    for device in devices:
                        torch.cuda.default_generators[device].manual_seed(seed)
                yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)

    def _valid_token(self, token: int) -> bool:
        # If PAD aliases EOS, an EOS in the stored sequence is a real target.
        # Padding added by this adapter is masked separately by row length.
        return token != self._pad_id or token in self._eos_ids

    def _tokens(self, examples: tuple[Example, ...]) -> tuple[list[int], ...]:
        if not examples:
            raise ValueError("HFLearner requires a nonempty example batch")
        rows: list[list[int]] = []
        for example in examples:
            if (
                "tokenizer_id" in example.payload
                and example.payload["tokenizer_id"] != self._tokenizer_id
            ):
                raise ValueError(
                    f"Example {example.id!r} tokenizer_id does not match "
                    "learner tokenizer"
                )
            if "token_ids" in example.payload:
                tokens = example.payload["token_ids"]
            else:
                text = example.payload.get("text")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(
                        f"Example {example.id!r} requires token_ids or nonempty text"
                    )
                tokens = self._tokenizer.encode(text, add_special_tokens=True)
            if not isinstance(tokens, list) or any(
                type(t) is not int or not 0 <= t < self._vocab_size for t in tokens
            ):
                raise ValueError(
                    "token_ids must be a list of integers inside the model vocabulary"
                )
            tokens = list(tokens)
            if self._config.sequence_view == "completion_only":
                prompt_len = example.payload.get("prompt_len")
                if (
                    type(prompt_len) is not int
                    or not 0 <= prompt_len <= len(tokens) - 2
                ):
                    raise ValueError(
                        "prompt_len must leave at least two completion tokens"
                    )
                tokens = tokens[prompt_len:]
            while tokens and not self._valid_token(tokens[-1]):
                tokens.pop()
            if self._context_limit is not None and len(tokens) > self._context_limit:
                raise ValueError("token_ids exceed the model context length")
            if not any(
                self._valid_token(a) and self._valid_token(b)
                for a, b in zip(tokens[:-1], tokens[1:], strict=True)
            ):
                raise ValueError(
                    "Each example requires at least two valid tokens "
                    "for a completion/next-token target"
                )
            rows.append(tokens)
        return tuple(rows)

    def _token_count(self, rows: tuple[list[int], ...]) -> int:
        return sum(self._valid_token(token) for row in rows for token in row)

    def _batch_inputs(self, rows: tuple[list[int], ...]) -> tuple[Tensor, Tensor]:
        import torch

        width = max(map(len, rows))
        ids = torch.full(
            (len(rows), width),
            self._pad_id if self._pad_id is not None else 0,
            dtype=torch.long,
            device=self._device,
        )
        attention = torch.zeros_like(ids)
        for index, row in enumerate(rows):
            ids[index, : len(row)] = torch.tensor(row, device=self._device)
            attention[index, : len(row)] = torch.tensor(
                [self._valid_token(t) for t in row],
                device=self._device,
            )
        return ids, attention

    def _loss(self, rows: tuple[list[int], ...]) -> Tensor:
        import torch

        # Optional Torch submodule: allow missing types in core-only installs
        # and an unused suppression when the extra is installed.
        from torch.nn.functional import cross_entropy  # type: ignore[import-not-found, unused-ignore]

        ids, attention = self._batch_inputs(rows)
        logits = targets = valid = loss = None
        try:
            logits = self._model(
                input_ids=ids[:, :-1],
                attention_mask=attention[:, :-1],
                use_cache=False,
            ).logits
            valid = attention[:, :-1].bool() & attention[:, 1:].bool()
            targets = ids[:, 1:].masked_fill(~valid, -100)
            loss = (
                cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                / valid.sum()
            )
            if not bool(torch.isfinite(loss)):
                raise ValueError(
                    "Non-finite HFLearner loss; check model logits and tokens"
                )
            return loss
        finally:
            del ids, attention, logits, targets, valid, loss

    def _evaluate_rows(self, rows: tuple[list[int], ...]) -> EvalResult:
        loss, per_example, flops = self._evaluate_batch_rows(rows)
        return EvalResult(loss.mean, per_example, flops)

    def _evaluate_batch_rows(
        self, rows: tuple[list[int], ...]
    ) -> tuple[BatchLoss, tuple[float, ...], float]:
        import torch
        from torch.nn.functional import cross_entropy

        modes: tuple[tuple[Module, bool], ...] = tuple(
            (m, m.training) for m in self._model.modules()
        )
        ids = attention = logits = valid = targets = token_losses = counts = sums = None
        per_example: list[float] = []
        loss_sum, target_count = 0.0, 0
        chunk_size = self._config.eval_micro_batch or len(rows)
        try:
            self._model.eval()
            with torch.no_grad():
                for start in range(0, len(rows), chunk_size):
                    ids, attention = self._batch_inputs(
                        rows[start : start + chunk_size]
                    )
                    logits = self._model(
                        input_ids=ids[:, :-1],
                        attention_mask=attention[:, :-1],
                        use_cache=False,
                    ).logits
                    valid = attention[:, :-1].bool() & attention[:, 1:].bool()
                    targets = ids[:, 1:].masked_fill(~valid, -100)
                    token_losses = cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        targets.reshape(-1),
                        ignore_index=-100,
                        reduction="none",
                    ).reshape_as(targets)
                    counts = valid.sum(dim=1)
                    # Keep reductions stable across different padded chunk widths.
                    sums = token_losses.sum(dim=1, dtype=torch.float64)
                    if not bool(torch.isfinite(sums).all()):
                        raise ValueError(
                            "Non-finite HFLearner loss; check model logits and tokens"
                        )
                    per_example.extend(float(value) for value in sums / counts)
                    loss_sum += float(sums.sum())
                    target_count += int(counts.sum())
                    # Free this chunk's logits before allocating the next forward.
                    ids = attention = logits = valid = targets = None
                    token_losses = counts = sums = None
                return (
                    BatchLoss(loss_sum, target_count),
                    tuple(per_example),
                    estimate_forward_flops(self._num_params, self._token_count(rows)),
                )
        finally:
            for module, training in modes:
                module.training = training
            del ids, attention, logits, valid, targets, token_losses, counts, sums

    def evaluate(self, examples: tuple[Example, ...]) -> EvalResult:
        """Measure token-weighted causal loss without mutating training state or RNG.

        Args:
            examples: Stored token_ids or plain text; tokens take precedence.

        Raises:
            ValueError: A batch is empty, malformed, too long, or has nonfinite loss.
        """
        with _scoped_tf32(self._config.allow_tf32), self._isolated_rng():
            return self._evaluate_rows(self._tokens(examples))

    @contextmanager
    def _hook_cleanup(self) -> Iterator[None]:
        # Preserve existing registrations and remove any callback-created handles,
        # including parameter hooks, on normal and exceptional exits.
        registrations: list[tuple[Any, str, dict[int, Any]]] = []
        for owner in (*self._model.modules(), *self._parameters):
            for name in (
                "_forward_hooks",
                "_forward_pre_hooks",
                "_backward_hooks",
                "_backward_pre_hooks",
                "_post_accumulate_grad_hooks",
            ):
                registrations.append(
                    (owner, name, dict(getattr(owner, name, None) or {}))
                )
        try:
            yield
        finally:
            for owner, name, original in registrations:
                current = getattr(owner, name, None)
                if current is not None:
                    current.clear()
                    current.update(original)
            registrations.clear()

    def _run_hook(
        self,
        spec: HookSpec,
        rows: tuple[list[int], ...],
        step: int,
        seed: int,
    ) -> float:
        import torch

        # Optional Torch submodule: allow missing types in core-only installs
        # and an unused suppression when the extra is installed.
        from torch.nn.attention import SDPBackend, sdpa_kernel  # type: ignore[import-not-found, unused-ignore]

        from litl.core.store import dumps_plain, loads_plain

        if any(p.grad is not None for p in self._parameters):
            raise RuntimeError("Hooks require empty parameter .grad buffers")
        identity = json.dumps([seed, step, spec.name], separators=(",", ":"))
        hook_seed = int.from_bytes(
            hashlib.sha256(identity.encode()).digest()[:8], "big"
        )
        weights = tuple(p.detach().clone() for p in self._parameters)
        versions = tuple(p._version for p in self._parameters)
        loss = context = callback = result = generator = None
        try:
            with (
                self._isolated_rng(hook_seed),
                self._hook_cleanup(),
                sdpa_kernel(SDPBackend.MATH),
            ):
                generator = torch.Generator(device=self._device).manual_seed(hook_seed)
                callback = spec.factory()
                if not isinstance(callback, TorchProbeHook):
                    raise ValueError(
                        f"Hook {spec.name!r} factory must return a callable"
                    )
                loss = self._loss(rows)
                # Refine the unannotated Tensor.backward at the Torch boundary.
                context = ProbeHookContext(
                    cast("_ProbeLoss", loss), self._parameters, generator
                )
                result = callback(context)
                if any(p.grad is not None for p in self._parameters):
                    raise RuntimeError(
                        f"Hook {spec.name!r} populated .grad; "
                        "use autograd.grad, never backward()"
                    )
                if any(
                    p._version != version
                    or not torch.equal(
                        p.detach().contiguous().view(-1).view(torch.uint8),
                        weight.contiguous().view(-1).view(torch.uint8),
                    )
                    for p, version, weight in zip(
                        self._parameters, versions, weights, strict=True
                    )
                ):
                    raise RuntimeError(f"Hook {spec.name!r} mutated a model parameter")
                if type(result) is not float or not math.isfinite(result):
                    raise ValueError(
                        f"Hook {spec.name!r} must return a finite plain Python float, "
                        "never a tensor"
                    )
                loads_plain(dumps_plain(result))
                return result
        except BaseException as error:
            with torch.no_grad():
                for parameter, weight in zip(self._parameters, weights, strict=True):
                    parameter.copy_(weight)
                    parameter.grad = None
            # A user callback's traceback must not keep its context/graphs alive.
            traceback.clear_frames(error.__traceback__)
            raise
        finally:
            del loss, context, callback, result, generator, weights, versions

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
        """Temporarily train and measure, restoring all learner state on every exit.

        Args:
            examples: Training batch, with stored tokens preferred over text.
            eval_batches: Named groups of batches for requested pre/post evaluation.
            request: Measurement flags and read-only HookSpec callbacks.
            steps: Required positive integer update count.
            seed: Nonnegative 64-bit seed for probe-local randomness.
            optimizer_init: Carry moments or create isolated fresh AdamW state.

        Returns:
            Detached measurements. Each hook runs once, immediately before the
            final inner update, and reports that diagnostic.
            FLOPs estimate model forwards and training using nonpadding tokens;
            arbitrary hook derivative work has unknown cost, reported as None.

        Raises:
            ValueError: Inputs, hook outputs, or losses violate the contract.
            RuntimeError: A hook mutates gradients/weights or training is nonfinite.
            Exception: Hook errors propagate after cleanup and complete rollback.
        """
        optimizer_init = RollbackOptimizerInit(optimizer_init)
        weights = {
            name: t.detach().clone() for name, t in self._model.state_dict().items()
        }
        optimizer_state = (
            deepcopy(self._optimizer.state_dict())
            if optimizer_init is RollbackOptimizerInit.CARRY
            else None
        )
        control = self.state_dict()
        try:
            return self._run_updates(
                examples,
                eval_batches=eval_batches,
                request=request,
                steps=steps,
                seed=seed,
                optimizer=(
                    self._optimizer
                    if optimizer_init is RollbackOptimizerInit.CARRY
                    else self._new_optimizer()
                ),
            )
        finally:
            try:
                self._model.load_state_dict(weights, strict=True)
                if optimizer_state is not None:
                    self._optimizer.load_state_dict(optimizer_state)
                self.load_state_dict(control)
            finally:
                del weights, optimizer_state, control

    def train_step(
        self,
        examples: tuple[Example, ...],
        *,
        eval_batches: dict[str, tuple[tuple[Example, ...], ...]],
        request: ArtifactRequest,
        steps: int,
        seed: int,
    ) -> ProbeArtifacts:
        """Persist updates without cloning full model or AdamW state.

        Arguments and measurements match :meth:`probe`. Gradients, module modes,
        and global RNG are restored on every exit. Successful updates remain in
        place if a later update or hook fails; use probe for transactional work.

        Raises:
            ValueError: Inputs, hook outputs, or losses violate the contract.
            RuntimeError: A hook mutates gradients/weights or training is nonfinite.
            Exception: Hook errors propagate after gradient and mode cleanup.
        """
        return self._run_updates(
            examples,
            eval_batches=eval_batches,
            request=request,
            steps=steps,
            seed=seed,
            optimizer=self._optimizer,
        )

    def _run_updates(
        self,
        examples: tuple[Example, ...],
        *,
        eval_batches: dict[str, tuple[tuple[Example, ...], ...]],
        request: ArtifactRequest,
        steps: int,
        seed: int,
        optimizer: AdamW,
    ) -> ProbeArtifacts:
        import torch

        updates = steps
        if type(updates) is not int or updates <= 0:
            raise ValueError("Probe steps must be a positive integer")
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("Probe seed must be an integer in [0, 2**64)")
        if len({h.name for h in request.hooks}) != len(request.hooks):
            raise ValueError("Probe hook names must be unique")
        rows = self._tokens(examples)
        evaluation = {
            name: tuple(self._tokens(batch) for batch in batches)
            for name, batches in eval_batches.items()
        }
        gradients = tuple(
            (p.grad, None if p.grad is None else p.grad.detach().clone())
            for p in self._parameters
        )
        modes: tuple[tuple[Module, bool], ...] = tuple(
            (m, m.training) for m in self._model.modules()
        )
        pre: dict[str, tuple[BatchLoss, ...]] = {}
        post: dict[str, tuple[BatchLoss, ...]] = {}
        curve: list[float] = []
        hook_results: dict[str, float] = {}
        train_flops = eval_flops = 0.0
        loss = None
        try:
            with _scoped_tf32(self._config.allow_tf32), self._isolated_rng(seed):
                if request.pre_eval_losses:
                    for name, batches in evaluation.items():
                        losses = []
                        for batch in batches:
                            batch_loss, _, flops = self._evaluate_batch_rows(batch)
                            losses.append(batch_loss)
                            eval_flops += flops
                        pre[name] = tuple(losses)
                self._model.train()
                for step in range(updates):
                    optimizer.zero_grad(set_to_none=True)
                    if step == updates - 1:
                        for hook in request.hooks:
                            hook_results[hook.name] = self._run_hook(
                                hook, rows, step, seed
                            )
                    loss = self._loss(rows)
                    if request.train_loss_curve:
                        curve.append(float(loss.detach()))
                    torch.autograd.backward(loss)
                    del loss
                    loss = None
                    torch.nn.utils.clip_grad_norm_(
                        self._parameters,
                        self._config.max_grad_norm,
                        error_if_nonfinite=True,
                        foreach=False,
                    )
                    optimizer.step()
                    if any(not bool(torch.isfinite(p).all()) for p in self._parameters):
                        raise RuntimeError(
                            "HFLearner AdamW produced non-finite weights"
                        )
                    self._completed_steps += 1
                    train_flops += estimate_train_flops(
                        self._num_params, self._token_count(rows)
                    )
                if request.post_eval_losses:
                    for name, batches in evaluation.items():
                        losses = []
                        for batch in batches:
                            batch_loss, _, flops = self._evaluate_batch_rows(batch)
                            losses.append(batch_loss)
                            eval_flops += flops
                        post[name] = tuple(losses)
                return ProbeArtifacts(
                    pre_eval_losses=pre,
                    post_eval_losses=post,
                    train_loss_curve=tuple(curve),
                    hook_results=hook_results,
                    flops=None if request.hooks else train_flops + eval_flops,
                    learner_steps=updates,
                    train_flops=train_flops,
                    eval_flops=eval_flops,
                )
        finally:
            with torch.no_grad():
                for parameter, (original, value) in zip(
                    self._parameters, gradients, strict=True
                ):
                    if original is not None and value is not None:
                        original.copy_(value)
                    parameter.grad = original
            for module, training in modes:
                module.training = training
            del loss, gradients

    def state_dict(self) -> dict[str, Any]:
        """Return plain control state; model weights and AdamW belong in snapshots."""
        return {"version": 1, "completed_steps": self._completed_steps}

    @staticmethod
    def _validate_control(state: dict[str, Any]) -> int:
        if (
            set(state) != {"version", "completed_steps"}
            or type(state["version"]) is not int
            or state["version"] != 1
            or type(state["completed_steps"]) is not int
            or state["completed_steps"] < 0
        ):
            raise ValueError(
                "HFLearner state requires version=1 and nonnegative completed_steps"
            )
        return int(state["completed_steps"])

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore validated plain control state without touching backend tensors.

        Raises:
            ValueError: State fields, version, or completed steps are invalid.
        """
        self._completed_steps = self._validate_control(state)

    def snapshot(self, output_dir: Path) -> CheckpointRef:
        """Atomically publish safetensors weights, AdamW, and control state.

        Args:
            output_dir: Driver-owned staging directory for a new snapshot.

        Raises:
            FileExistsError: A learner snapshot already exists at the destination.
            OSError: Serialization/publication fails; staging files are removed.
        """
        import torch

        # Optional backend import: allow absence in core-only type checking and
        # an unused suppression when the extra provides safetensors types.
        from safetensors.torch import save_file  # type: ignore[import-not-found, unused-ignore]

        output_dir.mkdir(parents=True, exist_ok=True)
        destination = output_dir / "hf"
        if destination.exists():
            raise FileExistsError(f"HFLearner snapshot already exists: {destination}")
        staging = Path(tempfile.mkdtemp(prefix=".hf-", suffix=".tmp", dir=output_dir))
        weights: dict[str, Tensor] = {}
        try:
            weights = {
                name: tensor.detach().cpu().contiguous().clone()
                for name, tensor in self._model.state_dict().items()
            }
            save_file(weights, staging / "model.safetensors")
            torch.save(self._optimizer.state_dict(), staging / "optimizer.pt")
            (staging / "snapshot.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "config": self._config.model_dump(mode="json"),
                        "control": self.state_dict(),
                    },
                    allow_nan=False,
                ),
                encoding="utf-8",
            )
            os.replace(staging, destination)
        finally:
            weights.clear()
            if staging.exists():
                shutil.rmtree(staging)
        return CheckpointRef(destination)

    def restore(self, checkpoint: CheckpointRef) -> None:
        """Validate a complete snapshot before restoring weights, AdamW, and control.

        Args:
            checkpoint: Reference returned by snapshot(), including after relocation.

        Raises:
            ValueError: Snapshot configuration, tensors, or control are incompatible.
            OSError: Snapshot files are missing or unreadable.
        """
        import torch
        from safetensors.torch import load_file

        path = checkpoint.path
        metadata = json.loads((path / "snapshot.json").read_text(encoding="utf-8"))
        if (
            not isinstance(metadata, dict)
            or set(metadata) != {"version", "config", "control"}
            or metadata["version"] != 1
            or metadata["config"] != self._config.model_dump(mode="json")
            or not isinstance(metadata["control"], dict)
        ):
            raise ValueError(
                "HFLearner snapshot version or configuration does not match"
            )
        completed_steps = self._validate_control(metadata["control"])
        weights = load_file(path / "model.safetensors", device="cpu")
        optimizer_state = None
        optimizer = None
        try:
            current = self._model.state_dict()
            if weights.keys() != current.keys():
                raise ValueError("HFLearner snapshot weight names do not match")
            for name, weight in weights.items():
                if (
                    weight.shape != current[name].shape
                    or weight.dtype != current[name].dtype
                    or not bool(torch.isfinite(weight).all())
                ):
                    raise ValueError(f"Invalid HFLearner snapshot weight: {name}")
            optimizer_state = torch.load(
                path / "optimizer.pt", map_location="cpu", weights_only=True
            )
            if not isinstance(optimizer_state, dict) or set(optimizer_state) != {
                "state",
                "param_groups",
            }:
                raise ValueError(
                    "HFLearner snapshot must contain AdamW state and param_groups"
                )
            optimizer = self._new_optimizer()
            if (
                optimizer_state["param_groups"]
                != optimizer.state_dict()["param_groups"]
            ):
                raise ValueError("HFLearner snapshot AdamW settings do not match")
            optimizer.load_state_dict(optimizer_state)
            # AdamW.load_state_dict does not validate moment shapes. Reject bad
            # buffers before committing either model or optimizer state.
            for parameter, state in optimizer.state.items():
                if (
                    not any(parameter is p for p in self._parameters)
                    or not isinstance(state, dict)
                    or set(state) != {"step", "exp_avg", "exp_avg_sq"}
                ):
                    raise ValueError("Invalid HFLearner snapshot AdamW state fields")
                step = state["step"]
                if (
                    not isinstance(step, torch.Tensor)
                    or step.ndim != 0
                    or not bool(torch.isfinite(step))
                    or float(step) < 0
                    or not float(step).is_integer()
                ):
                    raise ValueError("Invalid HFLearner snapshot AdamW step counter")
                for name in ("exp_avg", "exp_avg_sq"):
                    value = state[name]
                    if (
                        not isinstance(value, torch.Tensor)
                        or value.shape != parameter.shape
                        or value.dtype != parameter.dtype
                        or not bool(torch.isfinite(value).all())
                        or (name == "exp_avg_sq" and bool((value < 0).any()))
                    ):
                        raise ValueError(
                            f"Invalid HFLearner snapshot AdamW moment: {name}"
                        )
            self._model.load_state_dict(weights, strict=True)
            self._optimizer = optimizer
            self._completed_steps = completed_steps
            self._optimizer.zero_grad(set_to_none=True)
        finally:
            weights.clear()
            del optimizer_state, optimizer
