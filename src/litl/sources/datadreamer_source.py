"""Conditioning-only DataDreamer workflow adapter with scoped SDK workspaces.

No optional backend or user factory imports occur during import or validation.
DataDreamer's disk cache remains inside a config/seed/conditioning namespace.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any, ClassVar, cast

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

__all__ = ["DataDreamerSource", "DataDreamerSourceConfig"]


class DataDreamerSourceConfig(BaseModel):
    """Local workflow factory, SDK workspace root, and optional compute identity."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    workflow_factory: str = Field(min_length=1, strict=True)
    output_dir: str = Field(min_length=1, strict=True)
    model_num_parameters: int | None = Field(default=None, gt=0, strict=True)

    @field_validator("workflow_factory")
    @classmethod
    def validate_workflow_factory(cls, value: str) -> str:
        """Require module:callable syntax without resolving the user factory."""
        return validate_factory_path(value)

    @field_validator("output_dir")
    @classmethod
    def validate_output_dir(cls, value: str) -> str:
        """Reject blank workspace paths without creating any directory."""
        if not value.strip():
            raise ValueError("DataDreamer output_dir must be a nonblank local path")
        return value


class DataDreamerSource:
    """Execute exported-row factories inside a failure-safe DataDreamer context.

    ``workflow_factory(spec, seed)`` receives a copied request and returns rows
    containing text and measured generated_tokens. The SDK owns files under its
    namespaced workspace; these are not published litl results or checkpoints.
    Only validated examples escape, after the context exits successfully.
    """

    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.CONDITIONABLE}
    )
    config_schema: ClassVar[type[BaseModel]] = DataDreamerSourceConfig
    is_deterministic: ClassVar[bool] = False
    cache_version: ClassVar[str] = "1"

    def __init__(self, config: DataDreamerSourceConfig) -> None:
        self._config = DataDreamerSourceConfig.model_validate(config.model_dump())
        self._config_hash = fingerprint(self._config.model_dump(mode="json"))
        self._output_root = Path(self._config.output_dir).expanduser().resolve()
        self._generation_count = 0
        with isolated_rng():
            backend = load_backend("datadreamer", distribution="datadreamer-dev")
            context_factory = getattr(backend, "DataDreamer", None)
            if not callable(context_factory):
                raise TypeError(
                    "datadreamer.DataDreamer must be a callable context manager"
                )
            self._context_factory: Callable[..., Any] = context_factory
            self._factory = load_factory(self._config.workflow_factory)

    @classmethod
    def from_config(cls, params: BaseModel) -> DataDreamerSource:
        """Construct a workflow adapter without starting a workflow or workspace.

        Raises:
            TypeError: params is not a DataDreamerSourceConfig.
            ImportError: The backend is absent or an installed dependency is broken.
        """
        if not isinstance(params, DataDreamerSourceConfig):
            raise TypeError(
                "DataDreamerSource.from_config requires DataDreamerSourceConfig"
            )
        return cls(params)

    def generate(self, spec: GenerationSpec, *, seed: int) -> GenerationResult:
        """Validate exports while the context is active and commit after cleanup.

        Requests with invalid size/seed and malformed exports raise ValueError.
        Workflow/backend failures propagate, close the context, restore RNGs,
        and leave generation control state unchanged.
        """
        validate_request(spec, seed)
        workspace = (
            self._output_root
            / self._config_hash
            / str(seed)
            / fingerprint(spec.conditioning)
        )
        result: GenerationResult | None = None
        with isolated_rng(seed):
            with self._context_factory(str(workspace)):
                rows = self._factory(deepcopy(spec), seed)
                if isinstance(rows, (str, bytes, Mapping)) or not isinstance(
                    rows, Iterable
                ):
                    raise ValueError(
                        "DataDreamer workflow must export an iterable of row mappings"
                    )
                result = build_result(
                    "datadreamer",
                    cast(Iterable[Mapping[str, Any]], rows),
                    spec=spec,
                    seed=seed,
                    config_hash=self._config_hash,
                    generation_count=self._generation_count,
                    model_num_parameters=self._config.model_num_parameters,
                    metadata={"workflow_factory": self._config.workflow_factory},
                )
            if result is None:
                raise ValueError(
                    "DataDreamer context exited without validated output rows"
                )
        self._generation_count += 1
        return result

    def state_dict(self) -> dict[str, Any]:
        """Return detached versioned control state bound to the resolved config."""
        return make_state(self._config_hash, self._generation_count)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Validate all state fields and configuration before changing the counter."""
        self._generation_count = read_state(state, self._config_hash)
