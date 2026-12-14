"""Offline Step 15b/c contracts using plain pipeline/workflow exports.

Local adapter surface proposed by this tests-first pass: a ``module:callable``
pipeline_factory(spec, seed) returns a Distilabel pipeline; workflow_factory(spec,
seed) returns exported rows inside a DataDreamer context. Rows have ``text`` and
measured ``generated_tokens``. These are litl conventions, not SDK defaults.

SDK stubs follow source-inspected releases (installed packages are unavailable):
Distilabel 1.5.3, 1b6c101c3012c9d1306227566ed9ad8dd463309b,
src/distilabel/pipeline/local.py: Pipeline.run(use_cache=False), no seed argument;
DataDreamer 0.46.0, 4d232497a17b4e5f7392c1b06e2f8a7ad289ecd4,
src/datadreamer.py: DataDreamer(output_folder_path), context-manager cleanup.
Full installed-signature verification remains a prerequisite for implementation.
"""

from __future__ import annotations

import builtins
import importlib
import importlib.util
import random
import socket
import sys
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import replace
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType, TracebackType
from typing import Any, cast

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError

from litl.core.interfaces import Capability, GenerationSpec, Source, TrainableSource
from litl.core.store import ExampleStore, dumps_plain, loads_plain
from litl.testing.contracts import SourceContractTests

FACTORY_MODULE = "_step15_offline_factories"
BACKENDS = ("distilabel", "datadreamer")


class _OtherConfig(BaseModel):
    pass


class _Harness:
    """Plain boundary doubles; neither fake imports its optional dependency."""

    def __init__(self) -> None:
        self.calls: list[tuple[GenerationSpec, int]] = []
        self.cache_flags: list[bool] = []
        self.folders: list[Path] = []
        self.active = False
        self.exits: list[type[BaseException] | None] = []
        self.rows: list[dict[str, Any]] | None = None
        self.multiple_leaves = False
        self.error: Exception | None = None

    def export(self, spec: GenerationSpec, seed: int) -> list[dict[str, Any]]:
        self.calls.append((deepcopy(spec), seed))
        # Exercise restoration even when a foreign factory consumes global RNGs.
        random.random()
        np.random.random()
        if self.error is not None:
            raise self.error
        if self.rows is not None:
            return self.rows
        rng = random.Random(seed)
        prompt = (spec.conditioning or {}).get("prompt", "default")
        return [
            {"text": f"{prompt} {rng.randrange(10000)}", "generated_tokens": i + 2}
            for i in range(spec.n)
        ]


@pytest.fixture(autouse=True)
def _offline_rng(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    python_before = random.getstate()
    numpy_before = deepcopy(np.random.get_state())

    def deny_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Step 15 pipeline tests must remain offline")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket.socket, "connect_ex", deny_network)
    monkeypatch.setattr(socket, "create_connection", deny_network)
    try:
        yield
    finally:
        random.setstate(python_before)
        np.random.set_state(numpy_before)


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> _Harness:
    result = _Harness()

    class Pipeline:
        def __init__(self, spec: GenerationSpec, seed: int) -> None:
            self.spec, self.seed = spec, seed

        def run(
            self,
            parameters: Any = None,
            load_groups: Any = None,
            use_cache: bool = True,
            storage_parameters: Any = None,
            use_fs_to_pass_data: bool = False,
            dataset: Any = None,
            dataset_batch_size: int = 50,
            logging_handlers: Any = None,
        ) -> dict[str, list[dict[str, Any]]]:
            result.cache_flags.append(use_cache)
            rows = result.export(self.spec, self.seed)
            if result.multiple_leaves:
                return {"left": rows[:1], "right": rows[1:]}
            return {"leaf": rows}

    class DataDreamer:
        def __init__(
            self,
            output_folder_path: str,
            verbose: bool | None = None,
            log_level: int | None = None,
            log_date: bool = False,
            hf_log: bool = False,
        ) -> None:
            result.folders.append(Path(output_folder_path))

        def __enter__(self) -> DataDreamer:
            assert not result.active
            result.active = True
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            traceback: TracebackType | None,
        ) -> None:
            result.active = False
            result.exits.append(exc_type)

    def build(spec: GenerationSpec, seed: int) -> Pipeline:
        return Pipeline(spec, seed)

    def workflow(spec: GenerationSpec, seed: int) -> list[dict[str, Any]]:
        assert result.active, "Workflow must execute inside the DataDreamer context"
        return result.export(spec, seed)

    for name, attributes in (
        ("distilabel", {}),
        ("distilabel.pipeline", {"Pipeline": Pipeline}),
        ("datadreamer", {"DataDreamer": DataDreamer}),
        (FACTORY_MODULE, {"build": build, "workflow": workflow}),
    ):
        module = ModuleType(name)
        module.__spec__ = ModuleSpec(name, loader=None)
        if name == "distilabel":
            module.__path__ = []
        for key, value in attributes.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
    return result


def _params(backend: str, root: Path, **changes: Any) -> dict[str, Any]:
    params: dict[str, Any] = (
        {"pipeline_factory": FACTORY_MODULE + ":build"}
        if backend == "distilabel"
        else {
            "workflow_factory": FACTORY_MODULE + ":workflow",
            "output_dir": str(root / "outputs"),
        }
    )
    return params | changes


def _class(backend: str) -> Any:
    module = importlib.import_module(f"litl.sources.{backend}_source")
    return getattr(
        module, "DistilabelSource" if backend == "distilabel" else "DataDreamerSource"
    )


def _source(backend: str, root: Path, **changes: Any) -> Source:
    cls = _class(backend)
    return cast(
        Source,
        cls.from_config(
            cls.config_schema.model_validate(_params(backend, root, **changes))
        ),
    )


def _spec(**changes: Any) -> GenerationSpec:
    return replace(GenerationSpec("pipeline-batch", 2, {"prompt": "t3 t4"}), **changes)


@pytest.mark.parametrize("backend", BACKENDS)
class TestPipelineSource(SourceContractTests):
    @pytest.fixture(autouse=True)
    def configure(self, backend: str, tmp_path: Path, harness: _Harness) -> None:
        self.backend, self.root = backend, tmp_path

    def make_source(self) -> Source:
        return _source(self.backend, self.root)

    def make_generation_spec(self) -> GenerationSpec:
        return _spec()


@pytest.mark.parametrize("backend", BACKENDS)
def test_pipeline_capabilities_and_factory_reject_wrong_schema(
    backend: str,
    tmp_path: Path,
    harness: _Harness,
) -> None:
    source = _source(backend, tmp_path)
    assert source.capabilities == frozenset({Capability.CONDITIONABLE})
    assert getattr(source, "is_deterministic", True) is False
    assert not isinstance(source, TrainableSource)
    with pytest.raises(TypeError, match="Config"):
        _class(backend).from_config(_OtherConfig())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("count", [None, 97])
def test_pipeline_provenance_exact_accounting_and_detached_exports(
    backend: str,
    count: int | None,
    tmp_path: Path,
    harness: _Harness,
) -> None:
    harness.rows = [
        {"text": "t3 t4", "generated_tokens": 2},
        {"text": "t5 t6 t7", "generated_tokens": 3},
    ]
    source = _source(backend, tmp_path, model_num_parameters=count)
    result = source.generate(_spec(), seed=71)
    assert result.generated_tokens == 5
    assert result.flops == (None if count is None else float(2 * count * 5))
    assert [example.payload["text"] for example in result.examples] == [
        "t3 t4",
        "t5 t6 t7",
    ]
    assert len({example.id for example in result.examples}) == 2
    for example in result.examples:
        assert example.provenance.source == backend
        assert example.provenance.seed == 71
    assert harness.calls == [(_spec(), 71)]
    if backend == "distilabel":
        assert harness.cache_flags == [False]
    else:
        assert harness.exits == [None] and not harness.active
    harness.rows[0]["text"] = "backend mutation"
    assert result.examples[0].payload["text"] == "t3 t4"
    store = ExampleStore(tmp_path / "store")
    ids = store.put_batch(result.examples)
    assert store.get_by_ids(ids) == result.examples
    second = source.generate(_spec(), seed=71)
    assert set(ids).isdisjoint(example.id for example in second.examples)


@pytest.mark.parametrize("backend", BACKENDS)
def test_pipeline_seed_conditioning_and_global_rng_isolation(
    backend: str,
    tmp_path: Path,
    harness: _Harness,
) -> None:
    python_before = random.getstate()
    numpy_before = dumps_plain(np.random.get_state())
    source = _source(backend, tmp_path)
    initial = loads_plain(dumps_plain(source.state_dict()))
    first = source.generate(_spec(), seed=19)
    source.load_state_dict(deepcopy(initial))
    replay = source.generate(_spec(), seed=19)
    assert replay.examples == first.examples
    assert (replay.generated_tokens, replay.flops) == (
        first.generated_tokens,
        first.flops,
    )
    source.load_state_dict(deepcopy(initial))
    assert source.generate(_spec(), seed=20).examples != first.examples
    changed = _spec(conditioning={"prompt": "different"})
    assert (
        source.generate(changed, seed=19).examples[0].payload
        != first.examples[0].payload
    )
    assert harness.calls[-1] == (changed, 19)
    assert random.getstate() == python_before
    assert dumps_plain(np.random.get_state()) == numpy_before


def test_distilabel_deterministic_local_opt_in(
    tmp_path: Path,
    harness: _Harness,
) -> None:
    source = _source("distilabel", tmp_path, is_deterministic=True)
    assert getattr(source, "is_deterministic", False) is True
    before = deepcopy(source.state_dict())
    first = source.generate(_spec(), seed=8)
    source.load_state_dict(before)
    replay = source.generate(_spec(), seed=8)
    assert replay.examples == first.examples
    assert (replay.generated_tokens, replay.flops) == (
        first.generated_tokens,
        first.flops,
    )
    assert harness.cache_flags == [False, False]


def test_distilabel_maps_all_leaf_datasets(tmp_path: Path, harness: _Harness) -> None:
    harness.multiple_leaves = True
    harness.rows = [
        {"text": "left", "generated_tokens": 2},
        {"text": "right", "generated_tokens": 3},
    ]
    source = _source("distilabel", tmp_path, model_num_parameters=97)
    result = source.generate(_spec(), seed=4)
    assert {item.payload["text"] for item in result.examples} == {"left", "right"}
    assert len(result.examples) == 2
    assert result.generated_tokens == 5
    assert result.flops == float(2 * 97 * 5)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{"text": "only one", "generated_tokens": 2}],
        [{"text": "", "generated_tokens": 2}] * 2,
        [{"text": None, "generated_tokens": 2}] * 2,
        [{"text": "missing tokens"}] * 2,
        [{"text": "bad tokens", "generated_tokens": -1}] * 2,
        [{"text": "bad tokens", "generated_tokens": True}] * 2,
        [{"text": "bad tokens", "generated_tokens": "2"}] * 2,
        [{"text": "bad tokens", "generated_tokens": float("nan")}] * 2,
    ],
)
def test_pipeline_rejects_empty_mismatched_or_corrupt_exports_without_state_change(
    backend: str,
    rows: list[dict[str, Any]],
    tmp_path: Path,
    harness: _Harness,
) -> None:
    source = _source(backend, tmp_path)
    before = dumps_plain(source.state_dict())
    harness.rows = rows
    rng = dumps_plain((random.getstate(), np.random.get_state()))
    with pytest.raises(ValueError, match="(?i)(row|text|token|count|batch|expected)"):
        source.generate(_spec(), seed=31)
    assert dumps_plain(source.state_dict()) == before
    assert dumps_plain((random.getstate(), np.random.get_state())) == rng
    assert not harness.active


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("n", [0, -1, True, 1.5])
def test_pipeline_rejects_invalid_requests_before_backend_work(
    backend: str,
    n: Any,
    tmp_path: Path,
    harness: _Harness,
) -> None:
    source = _source(backend, tmp_path)
    before = dumps_plain(source.state_dict())
    with pytest.raises(ValueError, match="(?i)(positive|integer|size|n)"):
        source.generate(_spec(n=n), seed=1)
    assert harness.calls == []
    assert dumps_plain(source.state_dict()) == before


@pytest.mark.parametrize("backend", BACKENDS)
def test_pipeline_broken_import_is_not_mislabeled_as_missing_extra(
    backend: str,
    tmp_path: Path,
    harness: _Harness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cls = _class(backend)
    config = cls.config_schema.model_validate(_params(backend, tmp_path))
    original_find = importlib.util.find_spec
    original_import = builtins.__import__
    error = ImportError("backend dependency is installed but broken")

    def find_spec(name: str, package: str | None = None) -> ModuleSpec | None:
        return (
            ModuleSpec(name, loader=None)
            if name == backend
            else original_find(name, package)
        )

    def broken_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == backend or name.startswith(backend + "."):
            raise error
        return original_import(name, *args, **kwargs)

    for name in tuple(sys.modules):
        if name == backend or name.startswith(backend + "."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(builtins, "__import__", broken_import)
    with pytest.raises(ImportError) as caught:
        source = cls.from_config(config)
        source.generate(_spec(), seed=1)
    assert caught.value is error
    assert harness.calls == []


@pytest.mark.parametrize("backend", BACKENDS)
def test_pipeline_rejects_malformed_state_atomically(
    backend: str,
    tmp_path: Path,
    harness: _Harness,
) -> None:
    source = _source(backend, tmp_path)
    original = deepcopy(source.state_dict())
    with pytest.raises(ValueError, match="(?i)(state|key|field)"):
        source.load_state_dict({**original, "unexpected_state_key": True})
    assert source.state_dict() == original


@pytest.mark.parametrize("backend", BACKENDS)
def test_pipeline_backend_failure_propagates_and_cleans_up(
    backend: str,
    tmp_path: Path,
    harness: _Harness,
) -> None:
    source = _source(backend, tmp_path)
    before = dumps_plain(source.state_dict())
    python_before, numpy_before = random.getstate(), dumps_plain(np.random.get_state())
    error = RuntimeError("deliberate pipeline failure")
    harness.error = error
    with pytest.raises(RuntimeError, match="deliberate pipeline failure") as caught:
        source.generate(_spec(), seed=17)
    assert caught.value is error
    assert dumps_plain(source.state_dict()) == before
    assert random.getstate() == python_before
    assert dumps_plain(np.random.get_state()) == numpy_before
    if backend == "datadreamer":
        assert harness.exits == [RuntimeError] and not harness.active


def test_datadreamer_namespaces_output_by_config_and_seed(
    tmp_path: Path,
    harness: _Harness,
) -> None:
    for count, seed in ((97, 3), (97, 3), (97, 4), (101, 3)):
        source = _source("datadreamer", tmp_path, model_num_parameters=count)
        source.generate(_spec(), seed=seed)
    first, repeat, new_seed, new_config = harness.folders
    assert first == repeat
    assert len({first, new_seed, new_config}) == 3
    root = (tmp_path / "outputs").resolve()
    assert all(
        path.resolve().is_relative_to(root) and path.resolve() != root
        for path in harness.folders
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_pipeline_missing_dependency_is_actionable(
    backend: str,
    tmp_path: Path,
    harness: _Harness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cls = _class(backend)  # Absent litl implementation fails outside raises().
    schema = cls.config_schema.model_validate(_params(backend, tmp_path))
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *args: None if name == backend else find_spec(name, *args),
    )
    for name in tuple(sys.modules):
        if name == backend or name.startswith(backend + "."):
            monkeypatch.delitem(sys.modules, name)
    with pytest.raises(ImportError, match=r"litl\[" + backend + r"\]"):
        source = cls.from_config(schema)
        source.generate(_spec(), seed=1)
    assert harness.calls == []


@pytest.mark.parametrize("backend", BACKENDS)
def test_pipeline_schema_rejects_invalid_factory_paths(
    backend: str,
    tmp_path: Path,
) -> None:
    schema = _class(backend).config_schema
    key = "pipeline_factory" if backend == "distilabel" else "workflow_factory"
    for value in ("", " ", "missing_colon", ":function", "module:", 42):
        with pytest.raises(ValidationError, match=key):
            schema.model_validate(_params(backend, tmp_path, **{key: value}))
