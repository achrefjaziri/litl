"""Private validation, accounting and RNG utilities for external source adapters."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import math
import random
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from types import ModuleType
from typing import Any, cast

import numpy as np

from litl.core.interfaces import (
    Example,
    GenerationResult,
    GenerationSpec,
    Provenance,
    SamplingParams,
)
from litl.core.store import dumps_plain


def _validate_plain(value: Any) -> None:
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) in (list, tuple):
        for item in value:
            _validate_plain(item)
        return
    if type(value) is dict and all(type(key) is str for key in value):
        for item in value.values():
            _validate_plain(item)
        return
    raise ValueError("Adapter configuration/request requires finite JSON values")


def fingerprint(value: Any) -> str:
    """Hash finite JSON configuration/request values; reject backend objects."""
    _validate_plain(value)
    # Preserve plain-value types; JSON alone would merge integer/string keys
    # and list/tuple metadata into the same identity despite different payloads.
    encoded = dumps_plain(value, canonical=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def validate_request(spec: GenerationSpec, seed: int) -> None:
    """Validate requests before backend work or source state changes."""
    if not isinstance(spec, GenerationSpec):
        raise ValueError("Adapter requires a GenerationSpec request")
    if type(spec.n) is not int or spec.n <= 0:
        raise ValueError("GenerationSpec.n must be a positive integer")
    if type(spec.id) is not str or not spec.id.strip():
        raise ValueError("GenerationSpec.id must be a nonblank string")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be a nonnegative signed 64-bit integer")
    if spec.conditioning is not None and type(spec.conditioning) is not dict:
        raise ValueError("conditioning must be a JSON mapping or None")
    fingerprint(asdict(spec))


@contextmanager
def isolated_rng(seed: int | None = None) -> Iterator[None]:
    """Restore caller RNGs without importing or initializing an optional backend.

    Torch is scoped only if already imported; CUDA only if already initialized.
    Backend imports inside the scope cannot alter Python/NumPy caller streams.
    This does not control RNGs in independent backend worker processes.
    """
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch: Any = sys.modules.get("torch")
    torch_state = None if torch is None else torch.get_rng_state().clone()
    cuda_states = (
        torch.cuda.get_rng_state_all()
        if torch is not None and torch.cuda.is_initialized()
        else None
    )
    try:
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed % 2**32)
            if torch is not None:
                # manual_seed() also queues CUDA seeding on uninitialized devices.
                torch.random.default_generator.manual_seed(seed)
                if cuda_states is not None:
                    torch.cuda.manual_seed_all(seed)
        yield
    finally:
        try:
            if torch is not None:
                torch.set_rng_state(torch_state)
                if cuda_states is not None:
                    torch.cuda.set_rng_state_all(cuda_states)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def load_backend(name: str, distribution: str | None = None) -> ModuleType:
    """Detect absence explicitly; never relabel an installed backend's failure."""
    if importlib.util.find_spec(name) is None:
        package = name if distribution is None else distribution
        raise ImportError(
            f"{name} source requires its optional backend; install litl[{name}] "
            f"and a compatible {package} package (see README)"
        )
    return __import__(name, fromlist=["__name__"])


def validate_factory_path(value: str) -> str:
    """Validate a module:callable reference without resolving or importing it."""
    module, separator, attribute = value.partition(":")
    if (
        not separator
        or not module
        or not attribute
        or any(not part.isidentifier() for part in module.split("."))
        or any(not part.isidentifier() for part in attribute.split("."))
    ):
        raise ValueError("factory must be an importable module:callable path")
    return value


def load_factory(value: str) -> Callable[..., Any]:
    """Resolve an explicitly selected user factory; propagate broken imports."""
    module, _, attribute = validate_factory_path(value).partition(":")
    result: Any = importlib.import_module(module)
    for part in attribute.split("."):
        result = getattr(result, part)
    if not callable(result):
        raise TypeError(f"Factory {value!r} must resolve to a callable")
    return cast(Callable[..., Any], result)


def make_state(config_hash: str, count: int) -> dict[str, Any]:
    """Create a detached control record containing no backend handles."""
    return {"version": 1, "config_fingerprint": config_hash, "generation_count": count}


def read_state(state: dict[str, Any], config_hash: str) -> int:
    """Validate a complete configuration-bound state before the caller mutates."""
    if type(state) is not dict or set(state) != {
        "version",
        "config_fingerprint",
        "generation_count",
    }:
        raise ValueError(
            "Adapter state requires exact version, fingerprint and count keys"
        )
    if type(state["version"]) is not int or state["version"] != 1:
        raise ValueError("Adapter state requires integer version=1")
    if (
        type(state["config_fingerprint"]) is not str
        or state["config_fingerprint"] != config_hash
    ):
        raise ValueError(
            "Adapter state config_fingerprint does not match configuration"
        )
    count = state["generation_count"]
    if type(count) is not int or count < 0:
        raise ValueError("Adapter state generation_count must be a nonnegative integer")
    return count


def build_result(
    source: str,
    rows: Iterable[Mapping[str, Any]],
    *,
    spec: GenerationSpec,
    seed: int,
    config_hash: str,
    generation_count: int,
    model_num_parameters: int | None,
    sampling_params: SamplingParams | None = None,
    metadata: dict[str, Any] | None = None,
) -> GenerationResult:
    """Validate all exports, then construct detached examples and logical FLOPs.

    No source state or files are mutated. Early overproduction/errors close row
    generators in finally, including pipeline resources owned by their iterators.
    Extra export columns are not copied into learner payloads.
    """
    checked: list[tuple[str, int, dict[str, Any]]] = []
    iterator = iter(rows)
    try:
        for index, row in enumerate(iterator):
            if index >= spec.n:
                raise ValueError(f"Expected exactly {spec.n} exported rows; got more")
            if not isinstance(row, Mapping):
                raise ValueError(f"Exported row {index} must be a mapping")
            text = row.get("text")
            tokens = row.get("generated_tokens")
            if type(text) is not str or not text.strip():
                raise ValueError(f"Exported row {index} requires nonblank string text")
            if type(tokens) is not int or tokens < 0:
                raise ValueError(
                    f"Exported row {index} generated_tokens must be "
                    "a nonnegative integer"
                )
            origin = row.get("metadata", {})
            if type(origin) is not dict:
                raise ValueError(f"Exported row {index} metadata must be a mapping")
            fingerprint(origin)
            checked.append((text, tokens, deepcopy(origin)))
    finally:
        close = getattr(iterator, "close", None)
        if callable(close):
            close()
    if len(checked) != spec.n:
        raise ValueError(f"Expected {spec.n} exported rows, got {len(checked)}")
    generated_tokens = sum(row[1] for row in checked)
    flops = None
    if model_num_parameters is not None:
        try:
            flops = float(2 * model_num_parameters * generated_tokens)
        except OverflowError as exc:
            raise ValueError(
                "Generation FLOPs cannot be represented as a finite float"
            ) from exc
        if not math.isfinite(flops):
            raise ValueError("Generation FLOPs must be finite")
    identity = fingerprint([config_hash, generation_count, asdict(spec), seed, checked])
    base = deepcopy(metadata) if metadata is not None else {}
    fingerprint(base)
    examples = tuple(
        Example(
            id=f"{source}-{identity}-{index}",
            payload={"text": text},
            provenance=Provenance(
                source,
                seed,
                sampling_params,
                metadata={
                    **deepcopy(base),
                    **origin,
                    "row_index": index,
                    "generated_tokens": tokens,
                    "model_num_parameters": model_num_parameters,
                },
            ),
        )
        for index, (text, tokens, origin) in enumerate(checked)
    )
    return GenerationResult(examples, generated_tokens=generated_tokens, flops=flops)
