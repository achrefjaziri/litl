"""Conditioning-only vLLM source with lazy imports and measured token counts."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from string import Formatter
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

from litl.core.interfaces import (
    Capability,
    GenerationResult,
    GenerationSpec,
    SamplingParams,
)
from litl.sources._adapters import (
    build_result,
    fingerprint,
    isolated_rng,
    load_backend,
    make_state,
    read_state,
    validate_request,
)

__all__ = ["VLLMSource", "VLLMSourceConfig"]


def _sampling(value: Any) -> SamplingParams:
    """Validate before Pydantic can coerce booleans or strings into numbers."""
    if isinstance(value, SamplingParams):
        fields = asdict(value)
    elif type(value) is dict:
        if set(value) - {"temperature", "top_p", "top_k"}:
            raise ValueError("sampling_params contains unknown fields")
        fields = asdict(SamplingParams()) | value
    else:
        raise ValueError("sampling_params must be SamplingParams or a mapping")
    for name in ("temperature", "top_p"):
        number = fields[name]
        if type(number) not in (int, float):
            raise ValueError(f"sampling {name} must be a finite positive number")
        try:
            finite = math.isfinite(number)
        except OverflowError as exc:
            raise ValueError(f"sampling {name} must be finite") from exc
        if not finite or number <= 0:
            raise ValueError(f"sampling {name} must be finite and positive")
    if fields["top_p"] > 1:
        raise ValueError("sampling top_p must be at most 1")
    if type(fields["top_k"]) is not int or fields["top_k"] < 0:
        raise ValueError("sampling top_k must be a nonnegative integer")
    return SamplingParams(
        temperature=float(fields["temperature"]),
        top_p=float(fields["top_p"]),
        top_k=fields["top_k"],
    )


class VLLMSourceConfig(BaseModel):
    """Backend-free construction parameters and default sampling policy.

    The declared parameter count must describe the generating model. Generated
    tokens are measured from completions, excluding prompt tokens.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    model: str = Field(strict=True, min_length=1)
    model_num_parameters: int = Field(strict=True, gt=0)
    max_new_tokens: int = Field(default=128, strict=True, gt=0)
    prompt_template: str = Field(default="{prompt}", strict=True)
    sampling_params: SamplingParams = Field(default_factory=SamplingParams)

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        """Reject blank local paths or model identifiers without doing I/O."""
        if not value.strip():
            raise ValueError("model must be nonblank")
        return value

    @field_validator("prompt_template")
    @classmethod
    def validate_template(cls, value: str) -> str:
        """Permit only the documented prompt substitution and literal text."""
        for _, name, format_spec, conversion in Formatter().parse(value):
            if name is not None and (
                name != "prompt" or format_spec or conversion is not None
            ):
                raise ValueError("prompt_template supports only {prompt} fields")
        return value

    @field_validator("sampling_params", mode="before")
    @classmethod
    def validate_sampling(cls, value: Any) -> SamplingParams:
        """Validate both Python SamplingParams and serialized policy mappings."""
        return _sampling(value)


class VLLMSource:
    """Generate text through a seeded vLLM call without claiming determinism."""

    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.CONDITIONABLE}
    )
    config_schema: ClassVar[type[BaseModel]] = VLLMSourceConfig
    is_deterministic: ClassVar[bool] = False
    cache_version: ClassVar[str] = "1"

    def __init__(self, config: VLLMSourceConfig) -> None:
        if not isinstance(config, VLLMSourceConfig):
            raise TypeError("VLLMSource requires VLLMSourceConfig")
        self._config = VLLMSourceConfig.model_validate(config.model_dump())
        self._config_hash = fingerprint(self._config.model_dump(mode="json"))
        self._generation_count = 0
        with isolated_rng():
            self._backend = load_backend("vllm")
            self._engine = self._backend.LLM(model=self._config.model)

    @classmethod
    def from_config(cls, params: BaseModel) -> VLLMSource:
        """Load the optional backend only after complete schema validation."""
        if not isinstance(params, VLLMSourceConfig):
            raise TypeError("VLLMSource.from_config requires VLLMSourceConfig")
        return cls(params)

    def generate(self, spec: GenerationSpec, *, seed: int) -> GenerationResult:
        """Validate all completions before publishing examples or changing state."""
        validate_request(spec, seed)
        conditioning = {} if spec.conditioning is None else spec.conditioning
        if set(conditioning) - {"prompt", "temperature", "top_p", "top_k"}:
            raise ValueError("conditioning contains unknown fields")
        prompt = conditioning.get("prompt", "")
        if type(prompt) is not str:
            raise ValueError("conditioning prompt must be a string")
        policy = _sampling(
            asdict(self._config.sampling_params)
            | {key: value for key, value in conditioning.items() if key != "prompt"}
        )
        formatted_prompt = self._config.prompt_template.format(prompt=prompt)
        with isolated_rng(seed):
            sampling = self._backend.SamplingParams(
                n=1,
                seed=seed,
                temperature=policy.temperature,
                top_p=policy.top_p,
                top_k=policy.top_k if policy.top_k else -1,
                max_tokens=self._config.max_new_tokens,
            )
            outputs = self._engine.generate(
                [formatted_prompt] * spec.n, sampling, use_tqdm=False
            )
            rows = self._completion_rows(outputs, spec.n)
            result = build_result(
                "vllm",
                rows,
                spec=spec,
                seed=seed,
                config_hash=self._config_hash,
                generation_count=self._generation_count,
                model_num_parameters=self._config.model_num_parameters,
                sampling_params=policy,
                metadata={
                    "model": self._config.model,
                    "model_num_parameters": self._config.model_num_parameters,
                },
            )
        self._generation_count += 1
        return result

    @staticmethod
    def _completion_rows(outputs: Any, expected_count: int) -> list[Mapping[str, Any]]:
        if not isinstance(outputs, (list, tuple)) or len(outputs) != expected_count:
            raise ValueError("vLLM output batch count must equal GenerationSpec.n")
        rows: list[Mapping[str, Any]] = []
        for output in outputs:
            if getattr(output, "finished", None) is not True:
                raise ValueError("vLLM output must be a finished request")
            completions = getattr(output, "outputs", None)
            if not isinstance(completions, (list, tuple)) or len(completions) != 1:
                raise ValueError("vLLM output requires exactly one completion")
            completion = completions[0]
            tokens = getattr(completion, "token_ids", None)
            if (
                not isinstance(tokens, Sequence)
                or isinstance(tokens, (str, bytes))
                or not tokens
                or any(type(token) is not int or token < 0 for token in tokens)
            ):
                raise ValueError("vLLM completion token IDs must be nonempty integers")
            rows.append(
                {
                    "text": getattr(completion, "text", None),
                    "generated_tokens": len(tokens),
                }
            )
        return rows

    def state_dict(self) -> dict[str, Any]:
        """Return detached control state bound to the resolved configuration."""
        return make_state(self._config_hash, self._generation_count)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Reject malformed or mismatched state before changing live state."""
        self._generation_count = read_state(state, self._config_hash)
