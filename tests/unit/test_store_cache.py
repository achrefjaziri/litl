"""Step 5 acceptance tests; target modules are imported only during test runs."""

import ast
import importlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import FrozenInstanceError, fields, is_dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from litl.core.interfaces import (
    BatchLoss,
    Capability,
    EvalRequest,
    Example,
    HookSpec,
    LearnerPlan,
    ProbeArtifacts,
    Provenance,
    RollbackOptimizerInit,
    SamplingParams,
)


class PayloadKind(Enum):
    TEXT = "text"


class NonPlainPayload:
    """An arbitrary object that a strict codec must reject."""


def _factory_a() -> object:
    raise AssertionError("Cache key construction must never invoke hook factories")


def _factory_b() -> object:
    raise AssertionError("This distinct factory must also remain uncalled")


def _hooks() -> tuple[HookSpec, ...]:
    return (
        HookSpec("spectral", "1", "config-a", _factory_a),
        HookSpec("trace", "2", "config-b", _factory_b),
    )


def _assert_plain_equal(actual: Any, expected: Any) -> None:
    """Check concrete types and array bits, including signed zeros and NaNs."""
    assert type(actual) is type(expected)
    if isinstance(expected, np.ndarray):
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert actual.tobytes(order="C") == expected.tobytes(order="C")
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_plain_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for got, want in zip(actual, expected, strict=True):
            _assert_plain_equal(got, want)
    elif is_dataclass(expected) and not isinstance(expected, type):
        for item in fields(expected):
            _assert_plain_equal(
                getattr(actual, item.name), getattr(expected, item.name)
            )
    else:
        assert actual == expected


def _example(example_id: str, *, sampled: bool = True) -> Example:
    return Example(
        id=example_id,
        payload={
            "text": f"payload for {example_id}: héllo 世界",
            "f32": np.array([0, 0x80000000, 0x7FC00042, 0x3F800001], dtype=np.uint32)
            .view(np.float32)
            .reshape(2, 2),
            "f64": np.array(
                [0, 0x8000000000000000, 0x7FF8000000000042, 0x3FF0000000000001],
                dtype=np.uint64,
            ).view(np.float64),
            "i64": np.array([-(2**63), 2**53 + 1, 2**63 - 1], dtype=np.int64),
            "empty": np.empty((2, 0, 3), dtype=np.float32),
            "scalar": np.array(17, dtype=np.int64),
            "strided": np.arange(12, dtype=np.float64).reshape(3, 4)[:, ::2],
            "big_endian": np.array([1.25, -0.0], dtype=">f8"),
            "nested": {
                "list": [None, True, False, 7, 0.125, "", {"raw": b"\x00\xff\x80"}],
                "tuple": ("a", 2),
                "path": Path("relative/data file.bin"),
                "enum": PayloadKind.TEXT,
                "str_enum": Capability.CONDITIONABLE,
            },
        },
        provenance=Provenance(
            source=f"source-{example_id}",
            seed=41 if sampled else 0,
            sampling_params=SamplingParams(0.7, 0.9, 40) if sampled else None,
            metadata={"origin": Path("corpus"), "nested": {"split": ["train", None]}},
        ),
        metadata={"tags": ["test", example_id], "raw": b"meta", "score": 0.5},
    )


def _probe(flops: float | None = None) -> ProbeArtifacts:
    return ProbeArtifacts(
        pre_eval_losses={
            "eval-a": (BatchLoss(5.0, 2),),
            "eval-b": (BatchLoss(15.0, 4),),
        },
        post_eval_losses={
            "eval-a": (BatchLoss(3.0, 2),),
            "eval-b": (BatchLoss(9.0, 4),),
        },
        train_loss_curve=(4.0, 3.0, 2.0),
        hook_results={
            "spectrum": np.array([[1.25, -0.0], [3.5, 4.5]], dtype=np.float32),
            "trace": {"values": np.array([0.125, 1.5], dtype=np.float64)},
            "indices": np.array([2**53 + 1, -3], dtype=np.int64),
        },
        flops=flops,
        learner_steps=3,
    )


def _disk_snapshot(root: Path) -> dict[str, tuple[bytes, int]]:
    return {
        str(path.relative_to(root)): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in root.rglob("*")
        if path.is_file()
    }


def _assert_no_tmp(root: Path) -> None:
    assert list(root.rglob("*.tmp")) == []


def _watch_replaces(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Path, Path]]:
    """Observe real replacements without depending on private module helpers."""
    calls: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def tracked_replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        source, destination = Path(src), Path(dst)
        assert source.is_file(), f"Atomic write source is absent: {source}"
        calls.append((source, destination))
        real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", tracked_replace)
    # Cover both import styles even when pytest has already imported a module.
    for module_name in ("litl.core.store", "litl.core.cache"):
        module = sys.modules.get(module_name)
        if module is not None:
            for name, value in tuple(vars(module).items()):
                if value is real_replace:
                    monkeypatch.setattr(module, name, tracked_replace)
    return calls


def test_store_round_trip_multiple_shards_and_reopen(tmp_path: Path) -> None:
    store_module = importlib.import_module("litl.core.store")
    parquet = importlib.import_module("pyarrow.parquet")
    root = tmp_path / "store"
    store = store_module.ExampleStore(root)
    examples = (_example("a"), _example("b", sampled=False), _example("c"))
    assert store.put_batch(examples[:2]) == ("a", "b")
    assert store.put_batch(examples[2:]) == ("c",)
    shards = sorted(root.rglob("*.parquet"))
    assert len(shards) == 2
    tables = [parquet.read_table(path) for path in shards]
    assert sorted(table.num_rows for table in tables) == [1, 2]
    for path in shards:
        data = path.read_bytes()
        assert data[:4] == b"PAR1" and data[-4:] == b"PAR1"
    assert isinstance(json.loads((root / "index.json").read_text()), dict)
    requested = ("c", "a", "b", "a", "c")
    expected = (examples[2], examples[0], examples[1], examples[0], examples[2])
    for reader in (store, store_module.ExampleStore(root)):
        assert len(reader) == 3
        assert all(reader.has_id(item.id) for item in examples)
        assert not reader.has_id("absent")
        _assert_plain_equal(reader.get_by_ids(requested), expected)
    _assert_no_tmp(root)


def test_store_empty_batch_and_empty_lookup(tmp_path: Path) -> None:
    store_module = importlib.import_module("litl.core.store")
    store = store_module.ExampleStore(tmp_path)
    assert store.put_batch([]) == ()
    assert store.get_by_ids([]) == ()
    assert len(store) == 0
    assert list(tmp_path.rglob("*.parquet")) == []
    store.put_batch((_example("a"),))
    before = _disk_snapshot(tmp_path)
    assert store.put_batch(()) == ()
    assert store.get_by_ids(()) == ()
    assert _disk_snapshot(tmp_path) == before


def _watch_shard_reads(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    parquet = importlib.import_module("pyarrow.parquet")
    original = parquet.read_table
    reads: list[Path] = []

    def tracked_read(path: Path, *args: Any, **kwargs: Any) -> Any:
        reads.append(Path(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(parquet, "read_table", tracked_read)
    return reads


def test_store_shard_cache_reuses_reads_without_sharing_payloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_module = importlib.import_module("litl.core.store")
    store = store_module.ExampleStore(tmp_path)
    first, second = _example("first"), _example("second")
    store.put_batch((first, second))
    reads = _watch_shard_reads(monkeypatch)
    result = store.get_by_ids(("first", "second", "first"))
    assert len(reads) == 1
    result[0].payload["f32"][:] = 99
    result[0].payload["nested"]["list"].append("changed")
    result[0].metadata["tags"].append("changed")
    result[0].provenance.metadata["nested"]["split"].append("changed")
    _assert_plain_equal(result[2], first)
    _assert_plain_equal(store.get_by_ids(("second", "first")), (second, first))
    assert len(reads) == 1


def test_store_shard_cache_evicts_least_recently_read_of_32_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_module = importlib.import_module("litl.core.store")
    store = store_module.ExampleStore(tmp_path)
    examples = tuple(
        Example(str(index), {"value": index}, Provenance("test", index))
        for index in range(33)
    )
    for example in examples:
        store.put_batch((example,))
    reads = _watch_shard_reads(monkeypatch)
    ids = tuple(example.id for example in examples)
    _assert_plain_equal(store.get_by_ids(ids[:32]), examples[:32])
    assert len(reads) == 32
    store.get_by_ids(("0",))  # Promote the first shard before inserting the 33rd.
    store.get_by_ids(("32",))
    assert len(reads) == 33
    store.get_by_ids(("0",))
    assert len(reads) == 33
    _assert_plain_equal(store.get_by_ids(("1",)), (examples[1],))
    assert len(reads) == 34
    assert reads[-1] == reads[1]
    # One request may span more shards than the cache retains.
    _assert_plain_equal(store.get_by_ids(ids), examples)


def test_store_shard_cache_preserves_checkpoint_visibility_and_reused_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_module = importlib.import_module("litl.core.store")
    store = store_module.ExampleStore(tmp_path)
    first, future = _example("first"), _example("future")
    store.put_batch((first,))
    checkpoint = store.state_dict()
    store.put_batch((future,))
    future_checkpoint = store.state_dict()
    reads = _watch_shard_reads(monkeypatch)
    store.get_by_ids(("first", "future"))
    assert len(reads) == 2
    store.load_state_dict(checkpoint)
    with pytest.raises(KeyError, match="future"):
        store.get_by_ids(("future",))
    _assert_plain_equal(store.get_by_ids(("first",)), (first,))
    assert len(reads) == 2
    replacement = replace(future, payload={"new": True})
    store.put_batch((replacement,))
    _assert_plain_equal(store.get_by_ids(("future",)), (replacement,))
    assert len(reads) == 3
    store.load_state_dict(future_checkpoint)
    _assert_plain_equal(store.get_by_ids(("future", "first")), (future, first))
    assert len(reads) == 3


def test_store_rejects_main_module_enum_before_writing_shard(tmp_path: Path) -> None:
    store_module = importlib.import_module("litl.core.store")
    ScriptKind = Enum("ScriptKind", {"TEXT": "text"}, module="__main__", type=str)
    store = store_module.ExampleStore(tmp_path)
    before = _disk_snapshot(tmp_path)
    example = replace(_example("script-enum"), payload={"kind": ScriptKind.TEXT})
    with pytest.raises(TypeError, match="importable module.*__main__"):
        store.put_batch((example,))
    assert len(store) == 0
    assert _disk_snapshot(tmp_path) == before


def test_preflight_storage_construction_leaves_absent_directories_absent(
    tmp_path: Path,
) -> None:
    store_module = importlib.import_module("litl.core.store")
    cache_module = importlib.import_module("litl.core.cache")
    root = tmp_path / "absent"
    store = store_module.ExampleStore(root / "store", initialize=False)
    cache = cache_module.ContentAddressedCache(root / "cache", initialize=False)
    assert len(store) == cache.entry_count() == 0
    assert not root.exists()


def test_preflight_storage_construction_does_not_evict_or_modify_files(
    tmp_path: Path,
) -> None:
    store_module = importlib.import_module("litl.core.store")
    cache_module = importlib.import_module("litl.core.cache")
    store = store_module.ExampleStore(tmp_path / "store")
    store.put_batch((_example("a"),))
    cache = cache_module.ContentAddressedCache(tmp_path / "cache")
    cache.put_generation("generation", cache_module.CachedGeneration(("a",)))
    before = _disk_snapshot(tmp_path)
    store_view = store_module.ExampleStore(tmp_path / "store", initialize=False)
    cache_view = cache_module.ContentAddressedCache(
        tmp_path / "cache", max_cache_gb=1 / 1024**3, initialize=False
    )
    assert len(store_view) == cache_view.entry_count() == 1
    assert cache_view.total_bytes() > cache_view.max_bytes
    assert _disk_snapshot(tmp_path) == before


@pytest.mark.parametrize("ids", [("missing-a",), ("a", "missing-a", "missing-b", "a")])
def test_store_missing_ids_are_loud(tmp_path: Path, ids: tuple[str, ...]) -> None:
    store_module = importlib.import_module("litl.core.store")
    store = store_module.ExampleStore(tmp_path)
    store.put_batch((_example("a"),))
    with pytest.raises(KeyError) as caught:
        store.get_by_ids(ids)
    for missing in set(ids) - {"a"}:
        assert missing in str(caught.value)


@pytest.mark.parametrize("already_stored", [False, True])
def test_store_duplicate_ids_reject_whole_batch(
    tmp_path: Path, already_stored: bool
) -> None:
    store_module = importlib.import_module("litl.core.store")
    store = store_module.ExampleStore(tmp_path)
    duplicate = _example("duplicate")
    if already_stored:
        store.put_batch((duplicate,))
        batch = (_example("new"), duplicate)
    else:
        batch = (duplicate, replace(duplicate, payload={"different": True}))
    before = _disk_snapshot(tmp_path)
    with pytest.raises(ValueError, match="duplicate"):
        store.put_batch(batch)
    assert len(store) == int(already_stored)
    assert not store.has_id("new")
    assert _disk_snapshot(tmp_path) == before
    _assert_no_tmp(tmp_path)


@pytest.mark.parametrize("location", ["payload", "metadata", "provenance"])
def test_store_rejects_non_plain_objects(tmp_path: Path, location: str) -> None:
    store_module = importlib.import_module("litl.core.store")
    store = store_module.ExampleStore(tmp_path)
    invalid = {"nested": [{"bad": NonPlainPayload()}]}
    example = _example("bad")
    if location == "provenance":
        example = replace(
            example, provenance=replace(example.provenance, metadata=invalid)
        )
    elif location == "payload":
        example = replace(example, payload=invalid)
    else:
        example = replace(example, metadata=invalid)
    with pytest.raises(TypeError) as caught:
        store.put_batch((example,))
    assert str(caught.value), "Unsupported values need an actionable error"
    assert len(store) == 0
    assert not store.has_id("bad")
    _assert_no_tmp(tmp_path)


def test_store_json_checkpoint_rolls_back_persisted_view(tmp_path: Path) -> None:
    store_module = importlib.import_module("litl.core.store")
    store = store_module.ExampleStore(tmp_path)
    first, later = _example("first"), _example("later", sampled=False)
    store.put_batch((first,))
    state = store.state_dict()
    assert type(state) is dict
    encoded = json.dumps(state, allow_nan=False, sort_keys=True)
    saved = json.loads(encoded)
    assert saved == state, "Checkpoint state must already be plain JSON-compatible data"
    store.put_batch((later,))
    assert len(store) == 2
    assert json.dumps(state, allow_nan=False, sort_keys=True) == encoded
    store.load_state_dict(saved)
    for reader in (store, store_module.ExampleStore(tmp_path)):
        assert len(reader) == 1
        assert reader.has_id("first") and not reader.has_id("later")
        _assert_plain_equal(reader.get_by_ids(("first",)), (first,))
        with pytest.raises(KeyError, match="later"):
            reader.get_by_ids(("first", "later"))
    # A resumed run may reuse an ID from the discarded future without overwriting
    # a shard still referenced by the checkpoint.
    resumed = replace(later, payload={"resumed": True})
    assert store.put_batch((resumed,)) == ("later",)
    _assert_plain_equal(
        store_module.ExampleStore(tmp_path).get_by_ids(("later", "first")),
        (resumed, first),
    )
    _assert_no_tmp(tmp_path)


def test_store_atomically_replaces_shard_and_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_module = importlib.import_module("litl.core.store")
    calls = _watch_replaces(monkeypatch)
    store = store_module.ExampleStore(tmp_path)
    calls.clear()
    store.put_batch((_example("atomic"),))
    shard_calls = [(src, dst) for src, dst in calls if dst.suffix == ".parquet"]
    index_calls = [(src, dst) for src, dst in calls if dst.name == "index.json"]
    assert len(shard_calls) == 1
    assert index_calls
    for src, dst in shard_calls + index_calls:
        assert src == dst.with_name(dst.name + ".tmp")
    assert calls.index(shard_calls[0]) < calls.index(index_calls[-1])
    _assert_no_tmp(tmp_path)


def _key_arguments() -> dict[str, Any]:
    return {
        "component_type": "source",
        "cache_version": "1",
        "canonical_config": {"temperature": 0.7, "nested": {"a": 1, "b": [2, 3]}},
        "input_hashes": ("input-a", "input-b"),
        "seed": 7,
        "hook_specs": _hooks(),
    }


def test_cache_key_canonical_order_and_factory_independence() -> None:
    cache_module = importlib.import_module("litl.core.cache")
    args = _key_arguments()
    key = cache_module.make_cache_key(**args)
    assert re.fullmatch(r"[0-9a-f]{64}", key)
    assert cache_module.make_cache_key(**args) == key
    args["canonical_config"] = {"nested": {"b": [2, 3], "a": 1}, "temperature": 0.7}
    args["hook_specs"] = tuple(reversed(_hooks()))
    assert cache_module.make_cache_key(**args) == key
    args["hook_specs"] = (
        replace(_hooks()[0], factory=_factory_b),
        replace(_hooks()[1], factory=_factory_a),
    )
    assert cache_module.make_cache_key(**args) == key
    args.pop("hook_specs")
    assert cache_module.make_cache_key(**args) == cache_module.make_cache_key(
        **args, hook_specs=()
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("component_type", "learner"),
        ("cache_version", "2"),
        ("canonical_config", {"temperature": 0.8, "nested": {"a": 1, "b": [2, 3]}}),
        ("canonical_config", {"temperature": 0.7, "nested": {"a": 2, "b": [2, 3]}}),
        ("input_hashes", ("input-x", "input-b")),
        ("input_hashes", ("input-b", "input-a")),
        ("seed", 8),
        ("hook.name", "different"),
        ("hook.version", "2"),
        ("hook.config_hash", "different-config"),
    ],
)
def test_cache_key_invalidates_every_semantic_input(field: str, value: Any) -> None:
    cache_module = importlib.import_module("litl.core.cache")
    args = _key_arguments()
    original = cache_module.make_cache_key(**args)
    if field.startswith("hook."):
        args["hook_specs"] = (replace(_hooks()[0], **{field[5:]: value}), _hooks()[1])
    else:
        args[field] = value
    changed = cache_module.make_cache_key(**args)
    assert re.fullmatch(r"[0-9a-f]{64}", changed)
    assert changed != original


def test_cached_generation_is_frozen_with_independent_defaults() -> None:
    cache_module = importlib.import_module("litl.core.cache")
    first = cache_module.CachedGeneration(example_ids=("a",))
    second = cache_module.CachedGeneration(example_ids=("b",))
    assert is_dataclass(type(first))
    assert {item.name for item in fields(first)} == {
        "example_ids",
        "generated_tokens",
        "flops",
        "metrics",
        "post_source_state",
    }
    assert first.generated_tokens == 0 and first.flops is None
    assert first.metrics == second.metrics == {}
    assert first.metrics is not second.metrics
    assert first.post_source_state is second.post_source_state is None
    with pytest.raises(FrozenInstanceError):
        first.generated_tokens = 1


@pytest.mark.parametrize("flops", [None, 12345.5])
def test_cache_generation_and_probe_round_trip(
    tmp_path: Path, flops: float | None
) -> None:
    cache_module = importlib.import_module("litl.core.cache")
    cache = cache_module.ContentAddressedCache(tmp_path)
    assert cache.entry_count() == cache.total_bytes() == 0
    assert cache.get_generation("0" * 64) is None
    assert cache.get_probe("1" * 64) is None
    generation = cache_module.CachedGeneration(
        example_ids=("b", "a", "b"),
        generated_tokens=37,
        flops=flops,
        metrics={"entropy": 0.125},
        post_source_state={"cursor": 3, "rng": np.arange(4, dtype=np.uint64)},
    )
    probe = _probe(flops)
    cache.put_generation("a" * 64, generation)
    cache.put_probe("b" * 64, probe)
    for reader in (cache, cache_module.ContentAddressedCache(tmp_path)):
        assert reader.entry_count() == 2
        assert reader.total_bytes() > 0
        _assert_plain_equal(reader.get_generation("a" * 64), generation)
        _assert_plain_equal(reader.get_probe("b" * 64), probe)
    _assert_no_tmp(tmp_path)


def test_generation_files_reference_ids_without_example_payloads(
    tmp_path: Path,
) -> None:
    store_module = importlib.import_module("litl.core.store")
    cache_module = importlib.import_module("litl.core.cache")
    secret = "EXAMPLE_PAYLOAD_MUST_STAY_IN_THE_STORE_82ed9143"
    example = replace(_example("reference-id-123"), payload={"text": secret})
    store = store_module.ExampleStore(tmp_path / "store")
    ids = store.put_batch((example,))
    root = tmp_path / "cache"
    cache = cache_module.ContentAddressedCache(root)
    generation = cache_module.CachedGeneration(
        ids, 12, 64.0, {"quality": 0.5}, post_source_state={"cursor": 1}
    )
    cache.put_generation("a" * 64, generation)
    contents = [data for data, _ in _disk_snapshot(root).values()]
    assert contents
    assert any(ids[0].encode() in data for data in contents)
    assert all(secret.encode() not in data for data in contents)
    restored = cache_module.ContentAddressedCache(root).get_generation("a" * 64)
    _assert_plain_equal(restored, generation)
    assert {item.name for item in fields(restored)} == {
        "example_ids",
        "generated_tokens",
        "flops",
        "metrics",
        "post_source_state",
    }
    _assert_plain_equal(store.get_by_ids(restored.example_ids), (example,))


def test_cache_loads_legacy_generation_without_source_state(tmp_path: Path) -> None:
    store_module = importlib.import_module("litl.core.store")
    cache_module = importlib.import_module("litl.core.cache")
    generation = cache_module.CachedGeneration(("legacy",), 7, 3.0, {"score": 1.0})
    cache = cache_module.ContentAddressedCache(tmp_path)
    cache.put_generation("legacy", generation)
    entry = next(tmp_path.glob("generation-*.json"))
    data = store_module.loads_plain(entry.read_text())
    del data["post_source_state"]
    entry.write_text(store_module.dumps_plain(data))
    index = json.loads((tmp_path / "index.json").read_text())
    index["entries"][0]["bytes"] = entry.stat().st_size
    (tmp_path / "index.json").write_text(json.dumps(index))
    reopened = cache_module.ContentAddressedCache(tmp_path)
    _assert_plain_equal(reopened.get_generation("legacy"), generation)


def _chain(
    builder: Callable[..., str],
    batches: tuple[str, ...] = ("batch-0", "batch-1", "batch-2"),
    **overrides: Any,
) -> tuple[str, ...]:
    options: dict[str, Any] = {
        "learner_config_hash": "learner-a",
        "hook_specs": _hooks(),
        "cache_version": "1",
        "seed": 7,
    }
    options.update(overrides)
    previous = None
    keys = []
    for batch in batches:
        previous = builder(previous, batch_hash=batch, **options)
        assert re.fullmatch(r"[0-9a-f]{64}", previous)
        keys.append(previous)
    return tuple(keys)


def test_trajectory_prefix_invalidation_and_defaults() -> None:
    cache_module = importlib.import_module("litl.core.cache")
    builder = cache_module.chain_trajectory_key
    original = _chain(builder)
    assert len(set(original)) == 3
    assert _chain(builder) == original
    for position in (0, 1):
        batches = ["batch-0", "batch-1", "batch-2"]
        batches[position] = "changed"
        changed = _chain(builder, tuple(batches))
        assert changed[:position] == original[:position]
        assert all(
            a != b for a, b in zip(changed[position:], original[position:], strict=True)
        )
    assert _chain(builder, hook_specs=tuple(reversed(_hooks()))) == original
    assert (
        _chain(
            builder, hook_specs=(replace(_hooks()[0], factory=_factory_b), _hooks()[1])
        )
        == original
    )
    assert builder(None, batch_hash="b", learner_config_hash="l") == builder(
        None,
        batch_hash="b",
        learner_config_hash="l",
        cache_version="1",
        seed=0,
        hook_specs=(),
    )
    assert builder("a" * 64, batch_hash="b", learner_config_hash="l") != builder(
        "b" * 64, batch_hash="b", learner_config_hash="l"
    )


@pytest.mark.parametrize(
    "field",
    ["learner_config_hash", "cache_version", "seed", "name", "version", "config_hash"],
)
def test_trajectory_configuration_changes_invalidate_entire_chain(field: str) -> None:
    cache_module = importlib.import_module("litl.core.cache")
    builder = cache_module.chain_trajectory_key
    overrides: dict[str, Any]
    if field in {"name", "version", "config_hash"}:
        hook_change: dict[str, Any] = {field: "changed"}
        overrides = {"hook_specs": (replace(_hooks()[0], **hook_change), _hooks()[1])}
    else:
        overrides = {field: 8 if field == "seed" else "changed"}
    assert all(
        a != b
        for a, b in zip(_chain(builder), _chain(builder, **overrides), strict=True)
    )


@pytest.mark.parametrize("kind", ["generation", "probe"])
def test_nondeterministic_cache_operations_leave_disk_and_entries_unchanged(
    tmp_path: Path, kind: str
) -> None:
    cache_module = importlib.import_module("litl.core.cache")
    cache = cache_module.ContentAddressedCache(tmp_path)
    put, get = getattr(cache, f"put_{kind}"), getattr(cache, f"get_{kind}")
    value = (
        cache_module.CachedGeneration(("a",), 3) if kind == "generation" else _probe()
    )
    before = _disk_snapshot(tmp_path)
    put("a" * 64, value, is_deterministic=False)
    assert get("a" * 64, is_deterministic=False) is None
    assert get("a" * 64) is None
    assert cache.entry_count() == cache.total_bytes() == 0
    assert _disk_snapshot(tmp_path) == before
    put("a" * 64, value)
    before = _disk_snapshot(tmp_path)
    size = cache.total_bytes()
    put("a" * 64, value, is_deterministic=False)
    put("b" * 64, value, is_deterministic=False)
    assert get("a" * 64, is_deterministic=False) is None
    assert get("b" * 64, is_deterministic=False) is None
    assert cache.entry_count() == 1 and cache.total_bytes() == size
    assert _disk_snapshot(tmp_path) == before
    _assert_plain_equal(get("a" * 64), value)
    _assert_no_tmp(tmp_path)


@pytest.mark.parametrize("kind", ["generation", "probe"])
@pytest.mark.parametrize("reopen_before_pressure", [False, True])
def test_lru_promotes_access_and_evicts_oldest_under_cap(
    tmp_path: Path, kind: str, reopen_before_pressure: bool
) -> None:
    cache_module = importlib.import_module("litl.core.cache")
    # Measure real serialized entries; avoid assumptions about file extensions,
    # JSON whitespace, compression, or per-entry overhead.
    metrics = {f"metric-{i:04d}": i / 1024 for i in range(1024)}
    value = (
        cache_module.CachedGeneration(("reference",), 3, None, metrics)
        if kind == "generation"
        else replace(
            _probe(),
            pre_eval_losses={
                key: (BatchLoss(value, 1),) for key, value in metrics.items()
            },
        )
    )
    calibration = cache_module.ContentAddressedCache(tmp_path / "calibration")
    for key in ("a", "b"):
        getattr(calibration, f"put_{kind}")(key * 64, value)
    two_entries = calibration.total_bytes()
    getattr(calibration, f"put_{kind}")("c" * 64, value)
    three_entries = calibration.total_bytes()
    assert 0 < two_entries < three_entries
    max_bytes = (two_entries + three_entries) // 2
    max_cache_gb = max_bytes / 1024**3
    root = tmp_path / "limited"
    cache = cache_module.ContentAddressedCache(root, max_cache_gb=max_cache_gb)
    put, get = getattr(cache, f"put_{kind}"), getattr(cache, f"get_{kind}")
    put("a" * 64, value)
    put("b" * 64, value)
    assert cache.entry_count() == 2
    _assert_plain_equal(get("a" * 64), value)
    # Bypassed access must not promote B, and bypassed writes must not evict A/B.
    before = _disk_snapshot(root)
    assert get("b" * 64, is_deterministic=False) is None
    put("d" * 64, value, is_deterministic=False)
    assert _disk_snapshot(root) == before
    if reopen_before_pressure:
        cache = cache_module.ContentAddressedCache(root, max_cache_gb=max_cache_gb)
    getattr(cache, f"put_{kind}")("c" * 64, value)
    for reader in (
        cache,
        cache_module.ContentAddressedCache(root, max_cache_gb=max_cache_gb),
    ):
        read = getattr(reader, f"get_{kind}")
        assert reader.entry_count() == 2
        assert 0 < reader.total_bytes() <= max_bytes
        assert read("b" * 64) is None
        _assert_plain_equal(read("a" * 64), value)
        _assert_plain_equal(read("c" * 64), value)
    _assert_no_tmp(root)


@pytest.mark.parametrize(
    "limit", [0.0, -1.0, float("nan"), float("inf"), -float("inf")]
)
def test_cache_rejects_invalid_size_limits(tmp_path: Path, limit: float) -> None:
    cache_module = importlib.import_module("litl.core.cache")
    with pytest.raises(ValueError):
        cache_module.ContentAddressedCache(tmp_path, max_cache_gb=limit)


@pytest.mark.parametrize("kind", ["generation", "probe"])
def test_cache_does_not_retain_entry_larger_than_cap(tmp_path: Path, kind: str) -> None:
    cache_module = importlib.import_module("litl.core.cache")
    value = (
        cache_module.CachedGeneration(("reference",), 3)
        if kind == "generation"
        else _probe()
    )
    calibration = cache_module.ContentAddressedCache(tmp_path / "calibration")
    getattr(calibration, f"put_{kind}")("a" * 64, value)
    size = calibration.total_bytes()
    assert size > 1
    max_bytes = max(1, size // 4)
    root = tmp_path / "limited"
    cache = cache_module.ContentAddressedCache(root, max_cache_gb=max_bytes / 1024**3)
    getattr(cache, f"put_{kind}")("a" * 64, value)
    assert getattr(cache, f"get_{kind}")("a" * 64) is None
    assert cache.entry_count() == 0
    assert cache.total_bytes() <= max_bytes
    reopened = cache_module.ContentAddressedCache(
        root, max_cache_gb=max_bytes / 1024**3
    )
    assert reopened.entry_count() == 0
    assert getattr(reopened, f"get_{kind}")("a" * 64) is None
    _assert_no_tmp(root)


def test_cache_entry_and_lru_index_writes_are_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_module = importlib.import_module("litl.core.cache")
    calls = _watch_replaces(monkeypatch)
    cache = cache_module.ContentAddressedCache(tmp_path)
    destinations: list[set[Path]] = []
    for kind, key, value in (
        ("generation", "a" * 64, cache_module.CachedGeneration(("a",))),
        ("probe", "b" * 64, _probe()),
    ):
        calls.clear()
        getattr(cache, f"put_{kind}")(key, value)
        assert len({dst for _, dst in calls}) >= 2, (
            "Entry and LRU index both need atomic writes"
        )
        assert all(src.suffix == ".tmp" for src, _ in calls)
        destinations.append({dst for _, dst in calls})
        _assert_no_tmp(tmp_path)
    index_paths = destinations[0] & destinations[1]
    assert index_paths, "Both entry types must persist their shared LRU index"
    calls.clear()
    cache.get_generation("a" * 64)
    assert index_paths & {dst for _, dst in calls}
    assert all(src.suffix == ".tmp" for src, _ in calls)
    _assert_no_tmp(tmp_path)


@pytest.mark.parametrize("module_name", ["litl.core.store", "litl.core.cache"])
def test_store_and_cache_have_no_pickle_or_torch_imports(module_name: str) -> None:
    module = importlib.import_module(module_name)
    assert module.__file__ is not None
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    forbidden = {"pickle", "torch"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert not ({alias.name.split(".")[0] for alias in node.names} & forbidden)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] not in forbidden
            if not node.module:
                assert not ({alias.name for alias in node.names} & forbidden)
        elif isinstance(node, ast.Call) and node.args:
            function = node.func
            name = (
                function.id
                if isinstance(function, ast.Name)
                else getattr(function, "attr", "")
            )
            if name in {"import_module", "__import__"}:
                argument = node.args[0]
                if isinstance(argument, ast.Constant) and isinstance(
                    argument.value, str
                ):
                    assert argument.value.split(".")[0] not in forbidden


def test_store_and_cache_import_without_torch_in_fresh_process() -> None:
    # Import here first so Pass A fails as ModuleNotFoundError, not collection
    # failure or an unrelated subprocess assertion.
    importlib.import_module("litl.core.store")
    importlib.import_module("litl.core.cache")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "\n".join(
                [
                    "import sys",
                    "assert not any(n.split('.')[0] == 'torch' for n in sys.modules)",
                    "import litl.core.store",
                    "import litl.core.cache",
                    "assert not any(n.split('.')[0] == 'torch' for n in sys.modules)",
                ]
            ),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "scalar",
    [
        pytest.param(np.float32(0.7), id="float32"),
        pytest.param(np.float32(-0.0), id="float32-negative-zero"),
        pytest.param(
            np.array([0x7FC00042], dtype=np.uint32).view(np.float32)[0],
            id="float32-nan-payload",
        ),
        pytest.param(np.float64(0.125), id="float64"),
        pytest.param(np.int64(2**53 + 1), id="int64"),
        pytest.param(np.bool_(True), id="bool"),
    ],
)
def test_numpy_scalars_round_trip_through_store_and_probe_cache(
    tmp_path: Path, scalar: np.generic
) -> None:
    store_module = importlib.import_module("litl.core.store")
    cache_module = importlib.import_module("litl.core.cache")
    store = store_module.ExampleStore(tmp_path / "store")
    example = Example(
        "scalar",
        {"nested": [{"value": scalar}]},
        Provenance("test", 0),
        metadata={"value": scalar},
    )
    store.put_batch((example,))
    reopened_store = store_module.ExampleStore(tmp_path / "store")
    restored_example = reopened_store.get_by_ids(("scalar",))[0]
    cache = cache_module.ContentAddressedCache(tmp_path / "cache")
    cache.put_probe("scalar", ProbeArtifacts(hook_results={"nested": [scalar]}))
    reopened_cache = cache_module.ContentAddressedCache(tmp_path / "cache")
    restored_probe = reopened_cache.get_probe("scalar")
    assert restored_probe is not None
    for restored in (
        restored_example.payload["nested"][0]["value"],
        restored_example.metadata["value"],
        restored_probe.hook_results["nested"][0],
    ):
        assert type(restored) is type(scalar)
        assert restored.dtype == scalar.dtype
        assert restored.tobytes() == scalar.tobytes()
    _assert_no_tmp(tmp_path)


@pytest.mark.parametrize("data", ["", "AAAAAAA="])
def test_numpy_scalar_codec_rejects_wrong_byte_length(data: str) -> None:
    store_module = importlib.import_module("litl.core.store")
    encoded = json.loads(store_module.dumps_plain(np.float32(1.0)))
    assert encoded["type"] == "npscalar"
    encoded["data"] = data
    with pytest.raises(ValueError, match="byte length"):
        store_module.loads_plain(json.dumps(encoded))


def test_numpy_scalar_codec_rejects_object_containing_dtype() -> None:
    store_module = importlib.import_module("litl.core.store")
    scalar = np.array([(object(),)], dtype=[("object", object)])[0]
    assert isinstance(scalar, np.generic)
    with pytest.raises(TypeError, match="Object-containing"):
        store_module.dumps_plain(scalar)
    encoded = json.loads(store_module.dumps_plain(np.int64(1)))
    encoded["dtype"] = json.loads(
        store_module.dumps_plain({"metadata": None, "str": "|O"})
    )
    with pytest.raises(TypeError, match="Object-containing"):
        store_module.loads_plain(json.dumps(encoded))


@pytest.mark.parametrize(
    "value",
    [
        BatchLoss(-0.0, 7),
        EvalRequest((("b", "a"), ("c",)), include_generated=True),
        EvalRequest(),
        *LearnerPlan,
        *RollbackOptimizerInit,
    ],
)
def test_core_v2_values_round_trip_in_codec_and_cache(
    tmp_path: Path, value: object
) -> None:
    from litl.core.cache import ContentAddressedCache
    from litl.core.store import dumps_plain, loads_plain

    _assert_plain_equal(loads_plain(dumps_plain(value)), value)
    artifacts = replace(_probe(), hook_results={"contract": value})
    cache = ContentAddressedCache(tmp_path)
    cache.put_probe("v2", artifacts)
    assert json.loads((tmp_path / "index.json").read_text())["version"] == 2
    reopened = ContentAddressedCache(tmp_path)
    _assert_plain_equal(reopened.get_probe("v2"), artifacts)


def test_cache_rejects_v1_record_index(tmp_path: Path) -> None:
    from litl.core.cache import ContentAddressedCache

    (tmp_path / "index.json").write_text(json.dumps({"version": 1, "entries": []}))
    with pytest.raises(ValueError, match="version=2"):
        ContentAddressedCache(tmp_path)
