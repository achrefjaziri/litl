"""Step 13 Pass A: deterministic offline corpus sampling and source contracts."""

from __future__ import annotations

import importlib
import json
import random
import subprocess
import sys
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, ClassVar, cast, get_type_hints

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import BaseModel, ValidationError

from litl.core.errors import RecipeValidationError
from litl.core.interfaces import Capability, GenerationSpec, Source, TrainableSource
from litl.core.store import ExampleStore, dumps_plain, loads_plain
from litl.testing import SourceContractTests


class _OtherConfig(BaseModel):
    pass


def _domains(root: Path) -> dict[str, str]:
    result = {}
    for domain in ("books", "code", "web"):
        path = root / f"{domain}.parquet"
        pq.write_table(
            pa.Table.from_pylist(
                [{"id": f"row-{i}", "text": f"{domain} text {i}"} for i in range(5)]
            ),
            path,
        )
        result[domain] = str(path)
    return result


@pytest.fixture
def domains(tmp_path: Path) -> dict[str, str]:
    return _domains(tmp_path)


def _source(domains: dict[str, str]) -> Source:
    module = importlib.import_module("litl.sources.mixture")
    return cast(
        Source,
        module.MixtureSource.from_config(
            module.MixtureSourceConfig.model_validate({"domains": domains})
        ),
    )


def _spec(**changes: Any) -> GenerationSpec:
    return replace(
        GenerationSpec("sample", 12, {"weights": {"books": 3, "code": 1, "web": 0}}),
        **changes,
    )


class TestMixtureSource(SourceContractTests):
    @pytest.fixture(autouse=True)
    def corpus(self, domains: dict[str, str]) -> None:
        self.domains = domains

    def make_source(self) -> Source:
        return _source(self.domains)

    def make_generation_spec(self) -> GenerationSpec:
        return _spec()


def test_schema_metadata_factory_and_frozen_config(domains: dict[str, str]) -> None:
    module = importlib.import_module("litl.sources.mixture")
    cls, schema = module.MixtureSource, module.MixtureSourceConfig
    assert set(module.__all__) == {"MixtureSource", "MixtureSourceConfig"}
    assert cls.config_schema is schema
    assert cls.capabilities == frozenset({Capability.CONDITIONABLE})
    assert get_type_hints(cls)["capabilities"] == ClassVar[frozenset[Capability]]
    assert get_type_hints(cls)["config_schema"] == ClassVar[type[BaseModel]]
    assert schema.model_config["extra"] == "forbid"
    assert schema.model_config["frozen"] is True
    assert schema.model_config["allow_inf_nan"] is False
    assert set(schema.model_fields) == {"domains"}
    config = schema(domains=domains)
    assert isinstance(cls(config), Source)
    assert not isinstance(cls(config), TrainableSource)
    with pytest.raises(ValidationError, match="frozen"):
        config.domains = {}
    with pytest.raises(TypeError, match="MixtureSourceConfig"):
        cls.from_config(_OtherConfig())


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"domains": {}},
        {"domains": {"": "data.parquet"}},
        {"domains": {"  ": "data.parquet"}},
        {"domains": {"a": ""}},
        {"domains": {"a": "  "}},
        {"domains": {"a": 1}},
        {"domains": {1: "data.parquet"}},
        {"domains": {"a": "data.parquet"}, "seed": 1},
    ],
)
def test_schema_rejects_invalid_domains(params: dict[str, Any]) -> None:
    module = importlib.import_module("litl.sources.mixture")
    with pytest.raises(ValidationError):
        module.MixtureSourceConfig.model_validate(params)


def test_weighted_replacement_provenance_and_unique_store_ids(
    domains: dict[str, str], tmp_path: Path
) -> None:
    source = _source(domains)
    result = source.generate(_spec(n=10_000), seed=731)
    counts = Counter(item.provenance.metadata["domain"] for item in result.examples)
    assert counts["web"] == 0
    assert abs(counts["books"] / 10_000 - 0.75) < 0.02
    assert counts["books"] > 5  # Sampling with replacement supports tiny corpora.
    assert result.flops == 0.0
    assert type(result.flops) is float
    assert result.generated_tokens == 0
    assert len({item.id for item in result.examples}) == 10_000
    for item in result.examples:
        metadata = item.provenance.metadata
        assert item.provenance.source == "mixture"
        assert item.provenance.seed == 731
        assert item.provenance.sampling_params is None
        assert 0 <= metadata["row_index"] < 5
        assert metadata["original_id"] == f"row-{metadata['row_index']}"
        assert item.payload == {
            "text": f"{metadata['domain']} text {metadata['row_index']}"
        }
    store = ExampleStore(tmp_path / "store")
    first = source.generate(_spec(), seed=1)
    second = source.generate(_spec(), seed=1)
    first_ids = store.put_batch(first.examples)
    second_ids = store.put_batch(second.examples)
    assert not set(first_ids) & set(second_ids)


def test_uniform_default_and_extreme_finite_weights(domains: dict[str, str]) -> None:
    source = _source(domains)
    uniform = source.generate(_spec(n=6000, conditioning=None), seed=-19)
    counts = Counter(item.provenance.metadata["domain"] for item in uniform.examples)
    assert all(abs(counts[name] / 6000 - 1 / 3) < 0.03 for name in domains)
    for weight in (1e-300, 1e308):
        result = source.generate(
            _spec(n=500, conditioning={"weights": dict.fromkeys(domains, weight)}),
            seed=32,
        )
        assert {item.provenance.metadata["domain"] for item in result.examples} == set(
            domains
        )


@pytest.mark.parametrize(
    "conditioning",
    [
        {},
        {"weights": {}},
        {"weights": [1, 0, 0]},
        {"weights": {"books": 1}},
        {"weights": {"books": 1, "code": 0, "unknown": 0}},
        {"weights": {"books": -1, "code": 1, "web": 1}},
        {"weights": {"books": 0, "code": 0, "web": 0}},
        {"weights": {"books": True, "code": 1, "web": 1}},
        {"weights": {"books": "1", "code": 1, "web": 1}},
        {"weights": {"books": float("nan"), "code": 1, "web": 1}},
        {"weights": {"books": float("inf"), "code": 1, "web": 1}},
        {"weights": {"books": -float("inf"), "code": 1, "web": 1}},
        {"weights": {"books": 10**400, "code": 1, "web": 1}},
        {"weights": {"books": 1, "code": 1, "web": 1}, "filter": {}},
    ],
)
def test_invalid_weights_fail_atomically(
    domains: dict[str, str], conditioning: dict[str, Any]
) -> None:
    source = _source(domains)
    before = dumps_plain(source.state_dict())
    with pytest.raises(ValueError, match="(?i)(weight|conditioning)"):
        source.generate(_spec(conditioning=conditioning), seed=4)
    assert dumps_plain(source.state_dict()) == before


@pytest.mark.parametrize("n", [0, -1, True, 1.5, "2"])
def test_invalid_batch_sizes_fail_atomically(domains: dict[str, str], n: Any) -> None:
    source = _source(domains)
    before = source.state_dict()
    with pytest.raises(ValueError, match="(?i)(n|size|positive|integer)"):
        source.generate(_spec(n=n), seed=3)
    assert source.state_dict() == before


@pytest.mark.parametrize("seed", [True, 1.5, "2"])
def test_invalid_seed(domains: dict[str, str], seed: Any) -> None:
    with pytest.raises(ValueError, match="seed"):
        _source(domains).generate(_spec(), seed=seed)


@pytest.mark.parametrize("identifier", ["", "  "])
def test_invalid_spec_id(domains: dict[str, str], identifier: str) -> None:
    with pytest.raises(ValueError, match="(?i)(id|blank)"):
        _source(domains).generate(_spec(id=identifier), seed=2)


def test_determinism_rng_isolation_and_detached_inputs(domains: dict[str, str]) -> None:
    module = importlib.import_module("litl.sources.mixture")
    config = module.MixtureSourceConfig(domains=domains)
    source = cast(Source, module.MixtureSource(config))
    config.domains.clear()
    spec = _spec()
    before_spec = deepcopy(spec)
    rng = dumps_plain((random.getstate(), np.random.get_state()))
    before = loads_plain(dumps_plain(source.state_dict()))
    first = source.generate(spec, seed=7)
    assert spec == before_spec
    source.load_state_dict(before)
    assert source.generate(spec, seed=7) == first
    assert dumps_plain((random.getstate(), np.random.get_state())) == rng
    source.load_state_dict(before)
    assert source.generate(spec, seed=8).examples != first.examples
    first.examples[0].payload["text"] = "caller mutation"
    first.examples[0].provenance.metadata["domain"] = "caller mutation"
    source.load_state_dict(before)
    again = source.generate(spec, seed=7)
    assert all(item.payload["text"] != "caller mutation" for item in again.examples)
    assert all(item.provenance.metadata["domain"] in domains for item in again.examples)


def test_plain_state_continuation(domains: dict[str, str]) -> None:
    source = _source(domains)
    source.generate(_spec(), seed=3)
    state = loads_plain(dumps_plain(source.state_dict()))
    assert set(state) == {"version", "corpus_fingerprint", "generation_count"}
    assert state["version"] == 1 and state["generation_count"] == 1
    expected = source.generate(_spec(), seed=4)
    restored = _source(domains)
    restored.load_state_dict(state)
    assert restored.generate(_spec(), seed=4) == expected
    assert restored.state_dict() == source.state_dict()
    state["generation_count"] = 999
    assert restored.state_dict()["generation_count"] == 2
    assert loads_plain(dumps_plain(asdict(expected))) == asdict(expected)


@pytest.mark.parametrize(
    "patch",
    [
        {"version": 2},
        {"version": True},
        {"generation_count": -1},
        {"generation_count": True},
        {"generation_count": 1.5},
        {"generation_count": "1"},
        {"corpus_fingerprint": "0" * 64},
        {"corpus_fingerprint": None},
        {"extra": 1},
    ],
)
def test_invalid_state_rejected_atomically(
    domains: dict[str, str], patch: dict[str, Any]
) -> None:
    source = _source(domains)
    source.generate(_spec(), seed=4)
    before = deepcopy(source.state_dict())
    with pytest.raises(ValueError):
        source.load_state_dict(before | patch)
    assert source.state_dict() == before
    with pytest.raises(ValueError):
        source.load_state_dict({})
    assert source.state_dict() == before


def test_changed_corpus_rejects_restore_and_changes_identity(
    domains: dict[str, str],
) -> None:
    first = _source(domains)
    before = first.state_dict()
    pq.write_table(pa.table({"text": ["replacement"]}), domains["books"])
    changed = _source(domains)
    assert changed.state_dict()["corpus_fingerprint"] != before["corpus_fingerprint"]
    current = changed.state_dict()
    with pytest.raises(ValueError, match="(?i)(corpus|fingerprint)"):
        changed.load_state_dict(before)
    assert changed.state_dict() == current


def test_array_fingerprint_cannot_bypass_atomic_state_validation(
    domains: dict[str, str],
) -> None:
    source = _source(domains)
    before = source.state_dict()
    malformed = before | {
        "corpus_fingerprint": np.array([before["corpus_fingerprint"]]),
        "generation_count": 999,
    }
    with pytest.raises(ValueError, match="fingerprint"):
        source.load_state_dict(loads_plain(dumps_plain(malformed)))
    assert source.state_dict() == before


def test_constructor_revalidates_mutated_nested_config(domains: dict[str, str]) -> None:
    module = importlib.import_module("litl.sources.mixture")
    config = module.MixtureSourceConfig(domains=domains)
    config.domains.clear()
    with pytest.raises(ValidationError, match="domains"):
        module.MixtureSource(config)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{"other": "no text"}],
        [{"text": None}],
        [{"text": 42}],
        [{"text": ""}],
        [{"text": "  "}],
        [{"text": "valid", "id": None}],
        [{"text": "valid", "id": ""}],
        [{"text": "valid", "id": 12}],
    ],
)
def test_malformed_corpus_fails_with_domain_context(
    tmp_path: Path, rows: list[dict[str, Any]]
) -> None:
    path = tmp_path / "bad.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    with pytest.raises(RecipeValidationError, match="broken") as caught:
        _source({"broken": str(path)})
    assert str(path) in str(caught.value)
    assert "MixtureSource" in str(caught.value)
    assert isinstance(caught.value.__cause__, ValueError)


def test_missing_file_corrupt_file_and_text_only_domain(tmp_path: Path) -> None:
    path = tmp_path / "data.parquet"
    with pytest.raises(FileNotFoundError, match="data.parquet"):
        _source({"local": str(path)})
    path.write_text("not parquet")
    with pytest.raises(RecipeValidationError, match="(?i)(local|parquet)") as caught:
        _source({"local": str(path)})
    assert str(path) in str(caught.value)
    assert isinstance(caught.value.__cause__, pa.ArrowInvalid)
    pq.write_table(pa.table({"text": ["héllo offline"]}), path)
    source = _source({"local": str(path)})
    result = source.generate(GenerationSpec("text-only", 3), seed=0)
    assert [item.payload for item in result.examples] == [{"text": "héllo offline"}] * 3
    assert all(
        item.provenance.metadata["domain"] == "local" for item in result.examples
    )


@pytest.mark.parametrize("error_type", [pa.ArrowInvalid, RuntimeError, ImportError])
def test_failed_parquet_read_closes_file_and_preserves_unexpected_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_type: type[Exception]
) -> None:
    path = tmp_path / "read-error.parquet"
    pq.write_table(pa.table({"text": ["valid"]}), path)
    error = error_type("read failed\nwith details")
    closed: list[pq.ParquetFile] = []
    original_close = pq.ParquetFile.close

    def fail_read(self: pq.ParquetFile, **kwargs: Any) -> pa.Table:
        raise error

    def track_close(self: pq.ParquetFile, force: bool = False) -> None:
        original_close(self, force=force)
        closed.append(self)

    monkeypatch.setattr(pq.ParquetFile, "read", fail_read)
    monkeypatch.setattr(pq.ParquetFile, "close", track_close)
    expected = RecipeValidationError if error_type is pa.ArrowInvalid else error_type
    with pytest.raises(expected) as caught:
        _source({"broken": str(path)})
    assert len(closed) == 1
    if error_type is pa.ArrowInvalid:
        assert caught.value.__cause__ is error
        assert str(path) in str(caught.value)
    else:
        assert caught.value is error


@pytest.mark.parametrize(
    "kind",
    [
        "corrupt",
        "zero_bytes",
        "empty",
        "missing_text",
        "non_text",
        "invalid_id",
        "missing",
    ],
)
def test_cli_invalid_mixture_corpus_is_concise_and_leaves_no_output(
    tmp_path: Path, kind: str
) -> None:
    path = tmp_path / "bad.parquet"
    if kind in {"corrupt", "zero_bytes"}:
        path.write_bytes(b"not parquet" if kind == "corrupt" else b"")
    elif kind != "missing":
        rows: dict[str, list[dict[str, Any]]] = {
            "empty": [],
            "missing_text": [{"other": "no text"}],
            "non_text": [{"text": 42}],
            "invalid_id": [{"text": "valid", "id": None}],
        }
        pq.write_table(pa.Table.from_pylist(rows[kind]), path)
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        json.dumps(
            {
                "name": "invalid-mixture",
                "source": {
                    "type": "mixture",
                    "params": {"domains": {"broken": str(path)}},
                },
                "learner": {"type": "hf", "params": {"model": "unused-local-model"}},
                "signal": {"type": "epiplexity"},
                "optimizer": {
                    "type": "ucb_bandit",
                    "params": {"arms": [{"weights": {"broken": 1}}]},
                },
                "loop": {"learner_plan": "rollback"},
                "budget": {"max_steps": 1},
            }
        )
    )
    output = tmp_path / "run"
    result = subprocess.run(
        [sys.executable, "-m", "litl.cli", "search", str(recipe), "--out", str(output)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 1
    assert result.stdout == ""
    assert len(result.stderr.strip().splitlines()) == 1, result.stderr
    assert result.stderr.startswith("litl:")
    assert "Traceback" not in result.stderr
    assert str(path) in result.stderr
    if kind != "missing":
        assert "MixtureSource" in result.stderr and "broken" in result.stderr
    assert not output.exists()
