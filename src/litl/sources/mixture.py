"""Deterministic, non-neural sampling from named local Parquet text domains."""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, field_validator

from litl.core.errors import RecipeValidationError
from litl.core.interfaces import (
    Capability,
    Example,
    GenerationResult,
    GenerationSpec,
    Provenance,
)

__all__ = ["MixtureSource", "MixtureSourceConfig"]


def _fingerprint(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False).encode()
    ).hexdigest()


class MixtureSourceConfig(BaseModel):
    """Local domain names and Parquet paths; validation performs no file I/O."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    domains: dict[str, str]

    @field_validator("domains")
    @classmethod
    def validate_domains(cls, domains: dict[str, str]) -> dict[str, str]:
        """Require at least one named domain with a nonblank local file path."""
        if not domains or any(
            not name.strip() or not path.strip() for name, path in domains.items()
        ):
            raise ValueError("domains requires nonblank names and local Parquet paths")
        return domains


class MixtureSource:
    """Sample domains by weight, then rows uniformly, with replacement.

    A local random.Random(seed) preserves caller RNG streams. Every emitted ID
    includes the corpus fingerprint and generation counter so repeated rows can
    coexist in the ExampleStore. Original domain, row position and optional ID
    remain in provenance. Text is copied without tokenization: source FLOPs and
    generated tokens are both zero. This source implements no filter or training
    API, so only CONDITIONABLE is declared.

    Construction eagerly reads and validates the local corpus. Payloads retain
    only text; extra Parquet columns are ignored. Reload a new instance to use
    changed files. State rejects a different corpus rather than resuming on it.
    Invalid corpus files raise RecipeValidationError with domain/path context;
    missing files retain FileNotFoundError.
    """

    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.CONDITIONABLE}
    )
    config_schema: ClassVar[type[BaseModel]] = MixtureSourceConfig
    is_deterministic: ClassVar[bool] = True
    cache_version: ClassVar[str] = "1"

    def __init__(self, config: MixtureSourceConfig) -> None:
        # PyArrow is a core dependency, but loading even it waits for construction.
        import pyarrow.parquet as pq

        config = MixtureSourceConfig.model_validate(config.model_dump())
        self._domains = tuple(sorted(config.domains))
        self._rows: dict[str, list[dict[str, Any]]] = {}
        for name in self._domains:
            path = Path(config.domains[name])
            try:
                with pq.ParquetFile(path) as parquet:
                    # Keep background Python-file I/O from outliving the source.
                    table = parquet.read(use_threads=False)
                if not table.num_rows or "text" not in table.column_names:
                    raise ValueError(
                        f"Domain {name!r} at {path} requires nonempty text rows"
                    )
                columns = ["text"] + (["id"] if "id" in table.column_names else [])
                rows = table.select(columns).to_pylist()
                for index, row in enumerate(rows):
                    if type(row["text"]) is not str or not row["text"].strip():
                        raise ValueError(
                            f"Domain {name!r} row {index} requires nonblank string text"
                        )
                    if "id" in row and (
                        type(row["id"]) is not str or not row["id"].strip()
                    ):
                        raise ValueError(
                            f"Domain {name!r} row {index} requires a nonblank string id"
                        )
            except ValueError as exc:
                # ArrowInvalid is a ValueError; missing files/import errors are not.
                raise RecipeValidationError(
                    f"MixtureSource could not load domain {name!r} from {path}: {exc}"
                ) from exc
            self._rows[name] = rows
        self._corpus_fingerprint = _fingerprint(self._rows)
        self._generation_count = 0

    @classmethod
    def from_config(cls, params: BaseModel) -> MixtureSource:
        """Construct from validated parameters without importing ML backends."""
        if not isinstance(params, MixtureSourceConfig):
            raise TypeError("MixtureSource.from_config requires MixtureSourceConfig")
        return cls(params)

    def _weights(self, conditioning: dict[str, Any] | None) -> list[float]:
        if conditioning is None:
            return [1.0] * len(self._domains)
        if type(conditioning) is not dict or set(conditioning) != {"weights"}:
            raise ValueError("conditioning must contain only a weights mapping")
        weights = conditioning["weights"]
        if type(weights) is not dict or set(weights) != set(self._domains):
            raise ValueError(
                f"weights must name every configured domain exactly: {self._domains}"
            )
        values = []
        for name in self._domains:
            value = weights[name]
            if type(value) not in (int, float):
                raise ValueError(
                    f"weight for {name!r} must be a finite nonnegative number"
                )
            try:
                weight = float(value)
            except OverflowError as exc:
                raise ValueError(f"weight for {name!r} must be finite") from exc
            if not math.isfinite(weight) or weight < 0:
                raise ValueError(f"weight for {name!r} must be finite and nonnegative")
            values.append(weight)
        maximum = max(values)
        if maximum == 0:
            raise ValueError("weights must have positive total mass")
        # Scaling preserves probabilities without overflowing the cumulative sum.
        return [value / maximum for value in values]

    def generate(self, spec: GenerationSpec, *, seed: int) -> GenerationResult:
        """Emit unique examples; validate the entire request before advancing state."""
        if type(spec.n) is not int or spec.n <= 0:
            raise ValueError("GenerationSpec.n must be a positive integer")
        if type(spec.id) is not str or not spec.id.strip():
            raise ValueError("GenerationSpec.id must be a nonblank string")
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        weights = self._weights(spec.conditioning)
        identity = _fingerprint(
            [
                self._corpus_fingerprint,
                self._generation_count,
                spec.id,
                spec.n,
                seed,
                weights,
            ]
        )
        rng = random.Random(seed)
        examples = []
        for index in range(spec.n):
            domain = rng.choices(self._domains, weights=weights, k=1)[0]
            rows = self._rows[domain]
            row_index = rng.randrange(len(rows))
            row = rows[row_index]
            origin: dict[str, Any] = {"domain": domain, "row_index": row_index}
            if "id" in row:
                origin["original_id"] = row["id"]
            examples.append(
                Example(
                    id=f"mixture-{identity}-{index}",
                    payload={"text": row["text"]},
                    provenance=Provenance("mixture", seed, metadata=origin),
                )
            )
        result = GenerationResult(tuple(examples), generated_tokens=0, flops=0.0)
        self._generation_count += 1
        return result

    def state_dict(self) -> dict[str, Any]:
        """Return detached plain state identifying the corpus and next emission."""
        return {
            "version": 1,
            "corpus_fingerprint": self._corpus_fingerprint,
            "generation_count": self._generation_count,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Reject malformed state or a changed corpus atomically."""
        if type(state) is not dict or set(state) != {
            "version",
            "corpus_fingerprint",
            "generation_count",
        }:
            raise ValueError(
                "Mixture state requires version, corpus_fingerprint, generation_count"
            )
        if type(state["version"]) is not int or state["version"] != 1:
            raise ValueError("Mixture state requires integer version=1")
        if (
            type(state["corpus_fingerprint"]) is not str
            or state["corpus_fingerprint"] != self._corpus_fingerprint
        ):
            raise ValueError(
                "Mixture state corpus_fingerprint does not match this corpus"
            )
        count = state["generation_count"]
        if type(count) is not int or count < 0:
            raise ValueError("Mixture generation_count must be a nonnegative integer")
        self._generation_count = count
