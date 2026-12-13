"""Trainable Hugging Face causal LM source with tensor-free slot boundaries.

Importing this module or validating HFSourceConfig never imports a backend.
Control state owns generation IDs; snapshots own model and AdamW state. Updates
use recorded tokens and temperatures and reject truncated sampling policies.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import shutil
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator

from litl.core.budget import estimate_forward_flops, estimate_train_flops
from litl.core.errors import RecipeValidationError
from litl.core.interfaces import (
    Capability,
    CheckpointRef,
    Example,
    GenerationResult,
    GenerationSpec,
    Provenance,
    SamplingParams,
    UpdateResult,
    WeightUpdate,
)

if TYPE_CHECKING:
    # Optional Torch types are absent in core-only installs. The unused-ignore
    # allowance applies only to these imports when the extra supplies its types.
    from torch import Tensor  # type: ignore[import-not-found, unused-ignore]
    from torch.optim import AdamW  # type: ignore[import-not-found, unused-ignore]

__all__ = ["HFSource", "HFSourceConfig"]


@contextmanager
def _scoped_tf32(enabled: bool) -> Iterator[None]:
    """Apply one execution's matmul policy without leaking global backend state."""
    import torch

    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = enabled
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def _tokenizer_fingerprint(tokenizer: Any) -> str:
    """Hash token semantics at the untyped HF boundary, without model/path identity.

    Shared by both HF slots. Fast tokenizer rules include merges, normalization,
    and added-token properties; vocabulary and special-token roles cover slow
    tokenizers too. This helper imports no optional backend.
    """
    backend = getattr(tokenizer, "backend_tokenizer", None)
    identity = {
        "class": type(tokenizer).__name__,
        "vocab": tokenizer.get_vocab(),
        "special_tokens": tokenizer.special_tokens_map,
        "backend": None if backend is None else json.loads(backend.to_str()),
    }
    encoded = json.dumps(
        identity, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def _validate_sampling(params: SamplingParams) -> SamplingParams:
    if not isinstance(params, SamplingParams):
        raise ValueError("Every example requires recorded SamplingParams provenance")
    for name in ("temperature", "top_p"):
        value = getattr(params, name)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Sampling {name} must be finite and positive")
    if params.top_p > 1:
        raise ValueError("Sampling top_p must be at most 1.0")
    if type(params.top_k) is not int or params.top_k < 0:
        raise ValueError("Sampling top_k must be a nonnegative integer")
    return params


class HFSourceConfig(BaseModel):
    """Frozen construction parameters for a local model directory or Hub ID.

    Sampling defaults are untruncated at temperature 1.0. CPU float32 is the
    default; trainable master weights support only float32. Model weights and
    optional frameworks are loaded only by HFSource.from_config().
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    model: str = Field(min_length=1)
    dtype: Literal["float32"] = "float32"
    device: str = "cpu"
    lr: float = Field(default=1e-4, gt=0)
    weight_decay: float = Field(default=0.0, ge=0)
    max_grad_norm: float = Field(default=1.0, gt=0)
    max_new_tokens: int = Field(default=32, gt=0, strict=True)
    sampling_params: SamplingParams = Field(default_factory=SamplingParams)
    objective: Literal["recorded_policy", "epigen_upstream"] = "recorded_policy"
    stop_on_eos: bool = Field(default=True, strict=True)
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

    @field_validator("sampling_params")
    @classmethod
    def validate_sampling(cls, value: SamplingParams) -> SamplingParams:
        """Validate policy ranges, including existing SamplingParams instances."""
        return _validate_sampling(value)


class HFSource:
    """Generate and optimize a causal LM through the TrainableSource protocol.

    Args:
        config: Validated model, sampling, and AdamW parameters.

    Raises:
        ImportError: A backend is absent; install ``litl[torch]``.
        ValueError: The device, tokenizer, or model cannot support causal sampling.
        RecipeValidationError: The model path or model/tokenizer files are invalid.
    """

    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.TRAINABLE, Capability.CONDITIONABLE}
    )
    config_schema: ClassVar[type[BaseModel]] = HFSourceConfig
    is_deterministic: ClassVar[bool] = True
    cache_version: ClassVar[str] = "1"

    def __init__(self, config: HFSourceConfig) -> None:
        for dependency in ("torch", "transformers", "safetensors"):
            if importlib.util.find_spec(dependency) is None:
                raise ImportError(
                    f"HFSource requires {dependency}; install litl[torch]"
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
                f"HFSource local model path {config.model!r} does not exist; "
                "prepare the model first or provide an existing model directory"
            )
        self._config = config
        self._device = torch.device(config.device)
        if self._device.type not in ("cpu", "cuda"):
            raise ValueError("HFSource supports cpu or cuda devices")
        if self._device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable; use device='cpu'")
        # Transformers is an untyped third-party boundary. All public records
        # below are independently validated plain/Pydantic values.
        # Type the unannotated third-party factory at its call boundary.
        load_tokenizer = cast(Callable[..., Any], AutoTokenizer.from_pretrained)
        revision = {} if config.revision is None else {"revision": config.revision}
        try:
            self._tokenizer: Any = load_tokenizer(config.model, **revision)
            self._model: Any = AutoModelForCausalLM.from_pretrained(
                config.model, dtype=getattr(torch, config.dtype), **revision
            )
        except (OSError, ValueError, SafetensorError) as exc:
            raise RecipeValidationError(
                f"HFSource could not load model {config.model!r}; check local "
                f"tokenizer/config/weights or Hugging Face ID and access: {exc}"
            ) from exc
        # Use the correctly typed nn.Module interface for Transformers' .to wrapper.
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
            # GPT-2 has no distinct pad token. Keep the first EOS as a target;
            # only subsequent EOS padding is removed when validating an update.
            self._pad_id = self._eos_ids[0]
        self._vocab_size = int(self._model.config.vocab_size)
        self._context_limit: int | None = getattr(
            self._model.config, "max_position_embeddings", None
        )
        self._num_params = sum(int(p.numel()) for p in self._model.parameters())
        self._optimizer = self._new_optimizer()
        self._generation_count = 0

    @classmethod
    def from_config(cls, params: BaseModel) -> HFSource:
        """Construct from schema-validated parameters, loading weights once.

        Args:
            params: An HFSourceConfig returned by recipe validation.

        Returns:
            An independent source with a fresh AdamW optimizer.

        Raises:
            TypeError: params is not an HFSourceConfig.
        """
        if not isinstance(params, HFSourceConfig):
            raise TypeError("HFSource.from_config requires HFSourceConfig")
        return cls(params)

    def _new_optimizer(self) -> AdamW:
        from torch.optim import AdamW

        return AdamW(
            self._model.parameters(),
            lr=self._config.lr,
            weight_decay=self._config.weight_decay,
            foreach=False,
            fused=False,
        )

    def generate(self, spec: GenerationSpec, *, seed: int) -> GenerationResult:
        """Sample n completions with recorded policy and exact token accounting.

        Args:
            spec: Positive n, optional prompt, and temperature/top_p/top_k overrides.
            seed: Nonnegative 64-bit sampling seed; global RNG streams are preserved.

        Returns:
            Plain examples containing full token_ids, prompt_len, and decoded text.

        Raises:
            ValueError: The request, policy, seed, or context length is invalid.
        """
        import torch
        from transformers import GenerationConfig

        if type(spec.n) is not int or spec.n <= 0:
            raise ValueError("GenerationSpec.n must be a positive integer")
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("Generation seed must be an integer in [0, 2**64)")
        conditioning = spec.conditioning if spec.conditioning is not None else {}
        unknown = set(conditioning) - {"prompt", "temperature", "top_p", "top_k"}
        if unknown:
            raise ValueError(f"Unknown HFSource conditioning keys: {sorted(unknown)}")
        prompt = conditioning.get("prompt", "")
        if not isinstance(prompt, str):
            raise ValueError("HFSource conditioning.prompt must be a string")
        values = asdict(self._config.sampling_params)
        values.update(
            {key: value for key, value in conditioning.items() if key != "prompt"}
        )
        sampling = _validate_sampling(SamplingParams(**values))
        prompt_ids: list[int] = self._tokenizer.encode(prompt, add_special_tokens=True)
        if not prompt_ids:
            bos_id = self._tokenizer.bos_token_id
            if bos_id is None:
                raise ValueError("Empty prompts require a tokenizer BOS token")
            prompt_ids = [int(bos_id)]
        prompt_len = len(prompt_ids)
        if (
            self._context_limit is not None
            and prompt_len + self._config.max_new_tokens > self._context_limit
        ):
            raise ValueError(
                "Prompt plus max_new_tokens exceeds the model context length"
            )
        inputs = torch.tensor([prompt_ids], dtype=torch.long, device=self._device)
        # Transformers' GenerationConfig constructor is unannotated.
        generation = cast(Callable[..., Any], GenerationConfig)(
            do_sample=True,
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            top_k=sampling.top_k,
            max_new_tokens=self._config.max_new_tokens,
            num_return_sequences=spec.n,
            pad_token_id=self._pad_id,
            eos_token_id=(
                list(self._eos_ids)
                if self._config.stop_on_eos and self._eos_ids
                else None
            ),
            bos_token_id=self._tokenizer.bos_token_id,
            use_cache=True,
        )
        devices = (
            [
                self._device.index
                if self._device.index is not None
                else torch.cuda.current_device()
            ]
            if self._device.type == "cuda"
            else []
        )
        training = self._model.training
        output = None
        try:
            self._model.eval()
            with (
                _scoped_tf32(self._config.allow_tf32),
                torch.random.fork_rng(devices=devices),
                torch.no_grad(),
            ):
                torch.default_generator.manual_seed(seed)
                for device in devices:
                    torch.cuda.default_generators[device].manual_seed(seed)
                output = self._model.generate(
                    input_ids=inputs,
                    attention_mask=torch.ones_like(inputs),
                    generation_config=generation,
                    # Override after Transformers fills defaults from the model.
                    eos_token_id=generation.eos_token_id,
                )
                sequences: list[list[int]] = output.cpu().tolist()
        finally:
            self._model.train(training)
            del output, inputs
        examples: list[Example] = []
        generated_tokens = 0
        for index, tokens in enumerate(sequences):
            for position in range(prompt_len, len(tokens)):
                if self._config.stop_on_eos and tokens[position] in self._eos_ids:
                    tokens = tokens[: position + 1]
                    break
            generated_tokens += len(tokens) - prompt_len
            identity = f"{spec.id}:{seed}:{self._generation_count}:{index}"
            examples.append(
                Example(
                    id=hashlib.sha256(identity.encode()).hexdigest(),
                    payload={
                        "text": self._tokenizer.decode(
                            tokens, skip_special_tokens=True
                        ),
                        "token_ids": tokens,
                        "prompt_len": prompt_len,
                        "tokenizer_id": self._tokenizer_id,
                    },
                    provenance=Provenance("hf", seed, sampling),
                )
            )
        self._generation_count += 1
        return GenerationResult(
            tuple(examples),
            generated_tokens=generated_tokens,
            flops=estimate_forward_flops(self._num_params, generated_tokens),
        )

    def _validate_example(
        self, example: Example
    ) -> tuple[list[int], int, SamplingParams]:
        sampling = example.provenance.sampling_params
        if sampling is None:
            raise ValueError(f"Example {example.id!r} has no sampling provenance")
        _validate_sampling(sampling)
        if sampling.top_p != 1.0 or sampling.top_k != 0:
            raise ValueError("Unbiased updates require sampling top_p=1.0 and top_k=0")
        tokens = example.payload.get("token_ids")
        prompt_len = example.payload.get("prompt_len")
        if not isinstance(tokens, list) or not tokens:
            raise ValueError(f"Example {example.id!r} requires nonempty token_ids")
        if any(
            type(token) is not int or not 0 <= token < self._vocab_size
            for token in tokens
        ):
            raise ValueError(
                "token_ids must contain integers inside the model vocabulary"
            )
        if type(prompt_len) is not int or not 1 <= prompt_len < len(tokens):
            raise ValueError("prompt_len must leave a nonempty prompt and completion")
        tokens = list(tokens)
        if self._config.objective == "epigen_upstream":
            if len(tokens) - prompt_len < 2:
                raise ValueError(
                    "Upstream updates require at least two completion tokens"
                )
        elif self._pad_id in self._eos_ids:
            for position in range(prompt_len, len(tokens)):
                if self._config.stop_on_eos and tokens[position] in self._eos_ids:
                    if any(token != self._pad_id for token in tokens[position + 1 :]):
                        raise ValueError(
                            "Only padding may follow a completion EOS token"
                        )
                    tokens = tokens[: position + 1]
                    break
        else:
            while tokens and tokens[-1] == self._pad_id:
                tokens.pop()
        if self._context_limit is not None and len(tokens) > self._context_limit:
            raise ValueError("token_ids exceed the model context length")
        if self._config.objective == "recorded_policy" and not any(
            self._is_target(token) for token in tokens[prompt_len:]
        ):
            raise ValueError(
                "An update requires at least one nonpadding completion token"
            )
        return tokens, prompt_len, sampling

    def _is_target(self, token: int) -> bool:
        return token != self._pad_id or token in self._eos_ids

    def _accumulate_gradient(
        self,
        tokens: list[int],
        prompt_len: int,
        sampling: SamplingParams,
        advantage: float,
        normalizer: int,
    ) -> tuple[float, float, int]:
        import torch

        ids = torch.tensor([tokens], dtype=torch.long, device=self._device)
        attention = torch.tensor(
            [[self._is_target(token) for token in tokens]],
            device=self._device,
        )
        logits = log_probs = selected = loss = prediction = mask = None
        try:
            logits = self._model(
                input_ids=ids,
                attention_mask=attention.long(),
                use_cache=False,
            ).logits
            # Recorded-policy updates rescale by the sampling temperature and
            # sum completions per example.
            prediction = logits[0, :-1]
            log_probs = torch.log_softmax(
                prediction.float() / sampling.temperature, dim=-1
            )
            selected = log_probs.gather(-1, ids[0, 1:, None]).squeeze(-1)
            mask = attention[0, 1:] & (
                torch.arange(1, len(tokens), device=self._device) >= prompt_len
            )
            selected = selected[mask]
            loss = -advantage * selected.sum() / normalizer
            if not bool(torch.isfinite(loss)):
                raise ValueError(
                    "Non-finite HFSource policy loss; check logits and advantages"
                )
            result = (
                float(loss.detach()),
                float(selected.detach().sum()),
                int(mask.sum()),
            )
            torch.autograd.backward(loss)
            return result
        finally:
            # Release graph references even if forward/backward raises. Gradients
            # themselves are cleared by update_weights' outer finally block.
            del logits, log_probs, selected, loss, prediction, mask, ids, attention

    def _accumulate_upstream_gradient(
        self, completions: list[list[int]], advantages: tuple[float, ...]
    ) -> tuple[float, float, int]:
        """Forward the whole batch so seeded dropout matches upstream EpiGen.

        Right-padding extends the objective to ragged completions; only real
        completion next-token targets contribute. EOS remains a valid target.
        """
        import torch

        lengths = [len(row) for row in completions]
        width = max(lengths)
        ids = torch.tensor(
            [row + [0] * (width - len(row)) for row in completions],
            dtype=torch.long,
            device=self._device,
        )
        valid = (
            torch.arange(width, device=self._device)[None, :]
            < torch.tensor(lengths, device=self._device)[:, None]
        )
        count = sum(length - 1 for length in lengths)
        # Equal-length upstream batches need no mask. Avoid changing the model's
        # attention path or dropout layout merely by supplying an all-ones mask.
        attention = (
            {} if min(lengths) == width else {"attention_mask": valid[:, :-1].long()}
        )
        logits = log_probs = selected = loss = weights = None
        try:
            logits = self._model(
                input_ids=ids[:, :-1], use_cache=False, **attention
            ).logits
            log_probs = torch.log_softmax(logits, dim=-1)
            selected = log_probs.gather(-1, ids[:, 1:, None]).squeeze(-1)
            if min(lengths) == width and all(a == advantages[0] for a in advantages):
                # Preserve upstream's reduction order for a shared batch advantage.
                loss = -advantages[0] * selected.mean()
            else:
                selected = selected.masked_fill(~valid[:, 1:], 0.0)
                weights = torch.tensor(
                    advantages, dtype=selected.dtype, device=self._device
                )
                loss = -(selected.sum(dim=1) * weights).sum() / count
            if not bool(torch.isfinite(loss)):
                raise ValueError(
                    "Non-finite HFSource policy loss; check logits and advantages"
                )
            result = (float(loss.detach()), float(selected.detach().sum()), count)
            torch.autograd.backward(loss)
            return result
        finally:
            del logits, log_probs, selected, loss, weights, ids, valid, attention

    def update_weights(self, update: WeightUpdate) -> UpdateResult:
        """Apply one clipped AdamW REINFORCE step on stored completion tokens.

        Args:
            update: Nonempty examples paired with finite scalar advantages.

        Returns:
            Completion-token training FLOPs, loss, preclip norm, and mean log-prob.

        Raises:
            ValueError: Inputs, recorded policy, or loss are invalid. Truncated
                top-k/top-p policies cannot be used for unbiased updates.
            RuntimeError: Gradients or post-step weights are non-finite.
        """
        import torch

        if not update.examples:
            raise ValueError("HFSource cannot apply an empty weight update")
        if len(update.examples) != len(update.advantages):
            raise ValueError(
                "Weight update examples and advantages must have equal lengths"
            )
        if any(
            type(a) not in (float, int) or not math.isfinite(a)
            for a in update.advantages
        ):
            raise ValueError("Weight update advantages must be finite real numbers")
        # Validate the entire batch before allocating gradients or changing weights.
        validated = [self._validate_example(example) for example in update.examples]
        upstream = self._config.objective == "epigen_upstream"
        if update.seed is not None and not 0 <= update.seed < 2**64:
            raise ValueError("WeightUpdate seed must be in [0, 2**64)")
        modes = tuple((module, module.training) for module in self._model.modules())
        devices = (
            [
                self._device.index
                if self._device.index is not None
                else torch.cuda.current_device()
            ]
            if self._device.type == "cuda"
            else []
        )
        loss_sum, logprob_sum, token_count = 0.0, 0.0, 0
        try:
            with (
                _scoped_tf32(self._config.allow_tf32),
                torch.random.fork_rng(devices=devices),
            ):
                if upstream and update.seed is not None:
                    torch.default_generator.manual_seed(update.seed)
                    for device in devices:
                        torch.cuda.default_generators[device].manual_seed(update.seed)
                self._model.train(upstream)
                self._optimizer.zero_grad(set_to_none=True)
                if upstream:
                    loss_sum, logprob_sum, token_count = (
                        self._accumulate_upstream_gradient(
                            [
                                tokens[prompt_len:]
                                for tokens, prompt_len, _ in validated
                            ],
                            update.advantages,
                        )
                    )
                else:
                    for (tokens, prompt_len, sampling), advantage in zip(
                        validated, update.advantages, strict=True
                    ):
                        loss, logprob, count = self._accumulate_gradient(
                            tokens, prompt_len, sampling, advantage, len(validated)
                        )
                        loss_sum += loss
                        logprob_sum += logprob
                        token_count += count
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self._model.parameters(),
                    self._config.max_grad_norm,
                    error_if_nonfinite=True,
                    foreach=False,
                )
                self._optimizer.step()
                if any(
                    not bool(torch.isfinite(p).all()) for p in self._model.parameters()
                ):
                    raise RuntimeError(
                        "HFSource AdamW produced non-finite model weights"
                    )
                return UpdateResult(
                    flops=estimate_train_flops(self._num_params, token_count),
                    metrics={
                        "loss": loss_sum,
                        "grad_norm": float(grad_norm),
                        "mean_logprob": logprob_sum / token_count,
                    },
                )
        finally:
            self._optimizer.zero_grad(set_to_none=True)
            for module, training in modes:
                module.training = training

    def state_dict(self) -> dict[str, Any]:
        """Return versioned plain generation control state, without tensors."""
        return {"version": 1, "generation_count": self._generation_count}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore control state without touching model weights or AdamW state.

        Raises:
            ValueError: Fields, version, or generation count are invalid.
        """
        if (
            set(state) != {"version", "generation_count"}
            or type(state["version"]) is not int
            or state["version"] != 1
            or type(state["generation_count"]) is not int
            or state["generation_count"] < 0
        ):
            raise ValueError(
                "HFSource state requires version=1 and a nonnegative generation_count"
            )
        self._generation_count = state["generation_count"]

    def _tied_parameter_aliases(self) -> dict[str, str]:
        """Map tied parameter names to their first model-owned name."""
        canonical: dict[int, str] = {}
        aliases: dict[str, str] = {}
        for name, parameter in self._model.named_parameters(remove_duplicate=False):
            identity = id(parameter)
            if identity in canonical:
                aliases[name] = canonical[identity]
            else:
                canonical[identity] = name
        return aliases

    def snapshot(self, output_dir: Path) -> CheckpointRef:
        """Atomically save safetensors weights and AdamW state under output_dir.

        Args:
            output_dir: Driver-owned staging directory for a new snapshot.

        Returns:
            A reference to the published source snapshot directory.

        Raises:
            FileExistsError: A source snapshot already exists at the destination.
            OSError: Serialization or publication fails; temporary files are removed.
        """
        import torch

        # Optional backend import: allow absence in core-only type checking and
        # an unused suppression when the extra provides safetensors types.
        from safetensors.torch import save_file  # type: ignore[import-not-found, unused-ignore]

        output_dir.mkdir(parents=True, exist_ok=True)
        destination = output_dir / "hf"
        if destination.exists():
            raise FileExistsError(f"HFSource snapshot already exists: {destination}")
        staging = Path(tempfile.mkdtemp(prefix=".hf-", suffix=".tmp", dir=output_dir))
        weights: dict[str, Tensor] = {}
        try:
            # Upstream-profile snapshots use canonical parameter names, matching
            # GPT-2 pretrained safetensors. Retain the recorded-policy file layout.
            aliases = (
                self._tied_parameter_aliases()
                if self._config.objective == "epigen_upstream"
                else {}
            )
            # Clone retained entries to isolate buffers and any shared storage
            # beyond parameter aliases. Restore preserves the live model's ties.
            weights = {
                name: tensor.detach().cpu().contiguous().clone()
                for name, tensor in self._model.state_dict().items()
                if name not in aliases
            }
            save_file(weights, staging / "model.safetensors")
            torch.save(self._optimizer.state_dict(), staging / "optimizer.pt")
            (staging / "snapshot.json").write_text(
                json.dumps(
                    {"version": 1, "config": self._config.model_dump(mode="json")},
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
        """Validate complete weights and raw AdamW state before committing either.

        Args:
            checkpoint: Reference returned by snapshot(), including after relocation.

        Raises:
            ValueError: Snapshot version, configuration, weights, or AdamW state
                are incompatible. Rejection leaves live weights/state untouched.
            OSError: Snapshot files are absent or unreadable.
        """
        import torch
        from safetensors.torch import load_file

        path = checkpoint.path
        metadata = json.loads((path / "snapshot.json").read_text(encoding="utf-8"))
        if metadata != {"version": 1, "config": self._config.model_dump(mode="json")}:
            raise ValueError(
                "HFSource snapshot version or configuration does not match"
            )
        weights = load_file(path / "model.safetensors", device="cpu")
        optimizer_state = optimizer = None
        try:
            current = self._model.state_dict()
            aliases = self._tied_parameter_aliases()
            for alias, canonical in aliases.items():
                if alias not in weights and canonical in weights:
                    weights[alias] = weights[canonical]
            if weights.keys() != current.keys():
                raise ValueError("HFSource snapshot model weight names do not match")
            for name, weight in weights.items():
                if (
                    weight.shape != current[name].shape
                    or weight.dtype != current[name].dtype
                    or not bool(torch.isfinite(weight).all())
                ):
                    raise ValueError(f"Invalid HFSource snapshot weight: {name}")
            for alias, canonical in aliases.items():
                if not torch.equal(weights[alias], weights[canonical]):
                    raise ValueError(
                        f"HFSource snapshot tied weights disagree: {alias}, {canonical}"
                    )
            optimizer_state = torch.load(
                path / "optimizer.pt", map_location="cpu", weights_only=True
            )
            if not isinstance(optimizer_state, dict) or set(optimizer_state) != {
                "state",
                "param_groups",
            }:
                raise ValueError(
                    "HFSource snapshot must contain AdamW state and param_groups"
                )
            optimizer = self._new_optimizer()
            if (
                optimizer_state["param_groups"]
                != optimizer.state_dict()["param_groups"]
            ):
                raise ValueError("HFSource snapshot AdamW settings do not match")
            if not isinstance(optimizer_state["state"], dict):
                raise ValueError("HFSource snapshot AdamW state must be a mapping")
            parameters = {
                index: parameter
                for saved, live in zip(
                    optimizer_state["param_groups"], optimizer.param_groups, strict=True
                )
                for index, parameter in zip(
                    saved["params"], live["params"], strict=True
                )
            }
            # Validate serialized buffers before AdamW.load_state_dict can cast
            # their dtypes to the live parameters and conceal an invalid snapshot.
            for index, state in optimizer_state["state"].items():
                if (
                    type(index) is not int
                    or index not in parameters
                    or not isinstance(state, dict)
                    or set(state) != {"step", "exp_avg", "exp_avg_sq"}
                ):
                    raise ValueError("Invalid HFSource snapshot AdamW state fields")
                parameter = parameters[index]
                step = state["step"]
                if (
                    not isinstance(step, torch.Tensor)
                    or step.ndim != 0
                    or not bool(torch.isfinite(step))
                    or float(step) < 0
                    or not float(step).is_integer()
                ):
                    raise ValueError("Invalid HFSource snapshot AdamW step counter")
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
                            f"Invalid HFSource snapshot AdamW moment: {name}"
                        )
            optimizer.load_state_dict(optimizer_state)
            self._model.load_state_dict(weights, strict=True)
            self._optimizer = optimizer
            self._optimizer.zero_grad(set_to_none=True)
        finally:
            weights.clear()
            del optimizer_state, optimizer
