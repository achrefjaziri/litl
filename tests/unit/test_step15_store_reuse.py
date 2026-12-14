"""Generated stable IDs may reuse identical stored values after real source work."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict
from test_step15_adapter_loop import _driver

from litl.core.interfaces import (
    Capability,
    Example,
    GenerationResult,
    GenerationSpec,
    Provenance,
    SamplingParams,
)
from litl.core.store import dumps_plain


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class _StableSource:
    """Return stable IDs and distinguish every actual backend invocation."""

    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {Capability.CONDITIONABLE}
    )
    config_schema: ClassVar[type[BaseModel]] = _Config
    is_deterministic: bool = False

    def __init__(self, examples: tuple[Example, ...]) -> None:
        self.examples = examples
        self.calls: list[tuple[GenerationSpec, int]] = []

    def generate(self, spec: GenerationSpec, *, seed: int) -> GenerationResult:
        assert spec.n == len(self.examples)
        self.calls.append((deepcopy(spec), seed))
        return GenerationResult(
            deepcopy(self.examples),
            generated_tokens=7 * len(self.examples),
            flops=100.0 + len(self.calls),
            metrics={"backend_calls": float(len(self.calls))},
        )

    def state_dict(self) -> dict[str, Any]:
        # Stable state deliberately gives repeated requests the same cache key.
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        assert state == {}


def _example(identifier: str) -> Example:
    return Example(
        identifier,
        {"text": f"sample {identifier}", "values": [1, 2]},
        Provenance("stable-source", 17, SamplingParams(0.7, 0.9, 3), {"row": 2}),
        {"split": "train"},
    )


def _file_bytes(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_identical_existing_ids_still_generate_and_preserve_measured_work(
    tmp_path: Path,
) -> None:
    source = _StableSource((_example("stable"),))
    driver, _ = _driver(tmp_path, source, {})
    spec = GenerationSpec("repeat", 1)
    # Populate an actual cache entry, then require the nondeterministic bypass.
    source.is_deterministic = True
    first, first_ids = driver._generate(spec, seed=17)
    assert driver.cache.total_bytes() > 0
    store_before = driver.store.state_dict()
    files_before = _file_bytes(driver.store.root_dir)
    cache_before = _file_bytes(driver.cache.root_dir)
    source.is_deterministic = False
    second, second_ids = driver._generate(spec, seed=17)

    assert source.calls == [(spec, 17), (spec, 17)]
    assert first_ids == second_ids == ("stable",)
    assert second.examples == first.examples
    assert second.generated_tokens == 7
    assert first.flops == 101.0 and second.flops == 102.0
    assert second.metrics == {"backend_calls": 2.0}
    assert driver.store.state_dict() == store_before
    assert _file_bytes(driver.store.root_dir) == files_before
    assert _file_bytes(driver.cache.root_dir) == cache_before


@pytest.mark.parametrize(
    "field",
    [
        "payload",
        "provenance_source",
        "provenance_seed",
        "sampling_policy",
        "provenance_metadata",
        "metadata",
    ],
)
def test_conflicting_existing_content_rejected_before_any_new_insertion(
    tmp_path: Path, field: str
) -> None:
    stored = _example("existing")
    conflicts = {
        "payload": replace(stored, payload=stored.payload | {"text": "changed"}),
        "provenance_source": replace(
            stored, provenance=replace(stored.provenance, source="different")
        ),
        "provenance_seed": replace(
            stored, provenance=replace(stored.provenance, seed=18)
        ),
        "sampling_policy": replace(
            stored,
            provenance=replace(stored.provenance, sampling_params=SamplingParams()),
        ),
        "provenance_metadata": replace(
            stored, provenance=replace(stored.provenance, metadata={"row": 3})
        ),
        "metadata": replace(stored, metadata={"split": "held-out"}),
    }
    source = _StableSource((_example("new-before-conflict"), conflicts[field]))
    driver, _ = _driver(tmp_path, source, {})
    driver.store.put_batch((stored,))
    state_before = driver.store.state_dict()
    files_before = _file_bytes(driver.store.root_dir)
    cache_before = _file_bytes(driver.cache.root_dir)

    with pytest.raises(ValueError, match="(?i)conflict.*existing"):
        driver._generate(GenerationSpec("conflict", 2), seed=17)

    assert len(source.calls) == 1
    assert not driver.store.has_id("new-before-conflict")
    assert driver.store.get_by_ids(("existing",)) == (stored,)
    assert driver.store.state_dict() == state_before
    assert _file_bytes(driver.store.root_dir) == files_before
    assert _file_bytes(driver.cache.root_dir) == cache_before


@pytest.mark.parametrize("already_stored", [False, True])
def test_duplicate_ids_in_one_generated_batch_remain_invalid(
    tmp_path: Path, already_stored: bool
) -> None:
    duplicate = _example("duplicate")
    source = _StableSource((_example("new"), duplicate, deepcopy(duplicate)))
    driver, _ = _driver(tmp_path, source, {})
    if already_stored:
        driver.store.put_batch((duplicate,))
    before = driver.store.state_dict()
    files_before = _file_bytes(driver.store.root_dir)

    with pytest.raises(ValueError, match="(?i)duplicate.*batch"):
        driver._generate(GenerationSpec("duplicate-request", 3), seed=17)

    assert len(source.calls) == 1
    assert not driver.store.has_id("new")
    assert driver.store.has_id("duplicate") is already_stored
    assert driver.store.state_dict() == before
    assert _file_bytes(driver.store.root_dir) == files_before


def test_mixed_existing_and_new_examples_preserve_generation_order(
    tmp_path: Path,
) -> None:
    old_a, old_d = _example("old-a"), _example("old-d")
    batch = (_example("new-b"), old_a, _example("new-c"), old_d)
    source = _StableSource(batch)
    driver, _ = _driver(tmp_path, source, {})
    driver.store.put_batch((old_d, old_a))
    old_index = driver.store.state_dict()["ids"]

    result, ids = driver._generate(GenerationSpec("mixed", 4), seed=17)

    assert len(source.calls) == 1
    assert ids == ("new-b", "old-a", "new-c", "old-d")
    assert result.examples == batch
    assert driver.store.get_by_ids(ids) == batch
    index = driver.store.state_dict()["ids"]
    assert set(index) == set(ids)
    assert {identifier: index[identifier] for identifier in old_index} == old_index


def test_equal_numpy_payloads_reuse_ids_but_changed_array_content_is_atomic(
    tmp_path: Path,
) -> None:
    original = np.array([[1.25, 2.5], [3.75, 4.0]], dtype=np.float64)
    stored = replace(_example("array"), payload={"values": original})
    # Different memory layout and distinct objects still represent equal contents.
    regenerated = replace(stored, payload={"values": np.asfortranarray(original)})
    assert not original.flags.f_contiguous
    assert regenerated.payload["values"].flags.f_contiguous
    source = _StableSource((regenerated,))
    driver, _ = _driver(tmp_path, source, {})
    driver.store.put_batch((stored,))
    before = driver.store.state_dict()
    files_before = _file_bytes(driver.store.root_dir)

    result, ids = driver._generate(GenerationSpec("numpy-equal", 1), seed=17)

    assert ids == ("array",)
    np.testing.assert_array_equal(result.examples[0].payload["values"], original)
    assert driver.store.state_dict() == before
    assert _file_bytes(driver.store.root_dir) == files_before
    changed = original.copy()
    changed[1, 0] += 1
    source.examples = (
        _example("new-before-array-conflict"),
        replace(stored, payload={"values": changed}),
    )
    with pytest.raises(ValueError, match="(?i)conflict.*array"):
        driver._generate(GenerationSpec("numpy-conflict", 2), seed=17)
    assert len(source.calls) == 2
    assert not driver.store.has_id("new-before-array-conflict")
    assert driver.store.state_dict() == before
    assert _file_bytes(driver.store.root_dir) == files_before
    restored = driver.store.get_by_ids(("array",))[0]
    assert dumps_plain(asdict(restored)) == dumps_plain(asdict(stored))
