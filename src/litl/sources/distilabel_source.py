"""Conditioning-only adapter for local, explicitly configured Distilabel pipelines.

Module imports and schema validation never load Distilabel or user factories.
Factories receive a copied request and its seed; their pipeline owns SDK details.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from copy import deepcopy
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

from litl.core.interfaces import Capability, GenerationResult, GenerationSpec
from litl.sources._adapters import (
    build_result,
    fingerprint,
    isolated_rng,
    load_backend,
    load_factory,
    make_state,
    read_state,
    validate_factory_path,
    validate_request,
)

__all__ = ["DistilabelSource", "DistilabelSourceConfig"]


def _dataset_rows(dataset: object, *, label: str) -> Iterator[Mapping[str, Any]]:
    """Consume one exported dataset, closing generator resources on failure."""
    if isinstance(dataset, (str, bytes, Mapping)) or not isinstance(dataset, Iterable):
        raise ValueError(f"Distilabel {label} must contain an iterable of row mappings")
    iterator = iter(dataset)
    try:
        for row in iterator:
            if not isinstance(row, Mapping):
                raise ValueError(f"Distilabel {label} contains a non-mapping row")
            yield row
    finally:
        close = getattr(iterator, "close", None)
        if callable(close):
            close()


def _exported_rows(distiset: object) -> Iterator[Mapping[str, Any]]:
    """Flatten all leaves, including their explicit DatasetDict split mappings."""
    if not isinstance(distiset, Mapping) or not distiset:
        raise ValueError(
            "Distilabel output requires a nonempty leaf-to-dataset mapping"
        )
    for leaf_name, dataset in distiset.items():
        if type(leaf_name) is not str or not leaf_name.strip():
            raise ValueError("Distilabel output leaf names must be nonblank strings")
        if isinstance(dataset, Mapping):
            if not dataset:
                raise ValueError(f"Distilabel leaf {leaf_name!r} has no dataset splits")
            for split, rows in dataset.items():
                if type(split) is not str or not split.strip():
                    raise ValueError("Distilabel dataset split names must be nonblank")
                yield from _dataset_rows(rows, label=f"leaf {leaf_name!r}/{split!r}")
        else:
            yield from _dataset_rows(dataset, label=f"leaf {leaf_name!r}")


class DistilabelSourceConfig(BaseModel):
    """Importable local pipeline factory and explicit compute/cache declarations."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    pipeline_factory: str = Field(min_length=1, strict=True)
    model_num_parameters: int | None = Field(default=None, gt=0, strict=True)
    is_deterministic: bool = Field(default=False, strict=True)

    @field_validator("pipeline_factory")
    @classmethod
    def validate_pipeline_factory(cls, value: str) -> str:
        """Validate module:callable syntax without importing the module."""
        return validate_factory_path(value)


class DistilabelSource:
    """Run each copied request with Distilabel's internal cache disabled.

    Factory signature: ``pipeline_factory(spec, seed) -> pipeline``. Every leaf
    returned by ``pipeline.run(use_cache=False)`` contributes exported rows with
    nonblank text and measured generated_tokens. A declared parameter count
    enables logical forward FLOPs; otherwise generation compute stays unknown.
    """

    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.CONDITIONABLE}
    )
    config_schema: ClassVar[type[BaseModel]] = DistilabelSourceConfig
    cache_version: ClassVar[str] = "1"
    is_deterministic: bool = False

    def __init__(self, config: DistilabelSourceConfig) -> None:
        self._config = DistilabelSourceConfig.model_validate(config.model_dump())
        self._config_hash = fingerprint(self._config.model_dump(mode="json"))
        self._generation_count = 0
        self.is_deterministic = self._config.is_deterministic
        with isolated_rng():
            load_backend("distilabel")
            self._factory = load_factory(self._config.pipeline_factory)

    @classmethod
    def from_config(cls, params: BaseModel) -> DistilabelSource:
        """Construct from validated parameters, loading the backend and factory.

        Raises:
            TypeError: params is not a DistilabelSourceConfig.
            ImportError: The backend is absent or an installed dependency is broken.
        """
        if not isinstance(params, DistilabelSourceConfig):
            raise TypeError(
                "DistilabelSource.from_config requires DistilabelSourceConfig"
            )
        return cls(params)

    def generate(self, spec: GenerationSpec, *, seed: int) -> GenerationResult:
        """Generate and validate all exported rows before advancing control state.

        Invalid requests, empty or mismatched exports, and invalid row/token data
        fail with ValueError. Factory and backend failures propagate unchanged;
        global RNG state is restored on successful and exceptional exits.
        """
        validate_request(spec, seed)
        with isolated_rng(seed):
            pipeline = self._factory(deepcopy(spec), seed)
            run = getattr(pipeline, "run", None)
            if not callable(run):
                raise ValueError(
                    "Distilabel pipeline_factory must return a pipeline with run()"
                )
            result = build_result(
                "distilabel",
                _exported_rows(run(use_cache=False)),
                spec=spec,
                seed=seed,
                config_hash=self._config_hash,
                generation_count=self._generation_count,
                model_num_parameters=self._config.model_num_parameters,
                metadata={"pipeline_factory": self._config.pipeline_factory},
            )
        self._generation_count += 1
        return result

    def state_dict(self) -> dict[str, Any]:
        """Return detached versioned control state bound to the resolved config."""
        return make_state(self._config_hash, self._generation_count)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Validate configuration and fields before replacing generation state."""
        self._generation_count = read_state(state, self._config_hash)
