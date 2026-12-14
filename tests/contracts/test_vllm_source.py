"""Step 15a Pass A: backend-free contracts for the conditioning-only vLLM adapter.

The engine below returns ordinary RequestOutput-shaped records. No optional
backend is imported, and absent implementation modules fail inside test bodies.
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
from dataclasses import asdict, replace
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, ClassVar, NoReturn, cast, get_type_hints

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError

from litl.core.interfaces import (
    Capability,
    GenerationSpec,
    SamplingParams,
    Source,
    TrainableSource,
)
from litl.core.registry import PluginRegistry, SlotKind
from litl.core.store import ExampleStore, dumps_plain, loads_plain
from litl.testing import SourceContractTests


class _OtherConfig(BaseModel):
    pass


@pytest.fixture(autouse=True)
def offline_rng_guard(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Forbid network work and clean up host RNGs even after assertion failures."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()

    def blocked_network(*args: Any, **kwargs: Any) -> NoReturn:
        raise AssertionError("Step 15 vLLM stub tests must remain fully offline")

    monkeypatch.setattr(socket, "create_connection", blocked_network)
    monkeypatch.setattr(socket.socket, "connect", blocked_network)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked_network)
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


class VLLMStub:
    """Record real generate arguments and return detached completion records."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, Any]]] = []
        self.models: list[str] = []
        self.outputs_override: list[Any] | None = None
        self.consume_global_rng = False

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        backend = self

        class FakeSamplingParams:
            def __init__(self, **kwargs: Any) -> None:
                self.values = deepcopy(kwargs)

        class FakeLLM:
            def __init__(self, model: str, **kwargs: Any) -> None:
                backend.models.append(model)

            def generate(
                self,
                prompts: list[str],
                sampling_params: FakeSamplingParams,
                *,
                use_tqdm: bool = True,
            ) -> list[Any]:
                assert isinstance(prompts, list) and prompts
                assert all(isinstance(prompt, str) for prompt in prompts)
                assert use_tqdm is False
                params = sampling_params.values
                backend.calls.append((deepcopy(prompts), deepcopy(params)))
                if backend.consume_global_rng:
                    random.random()
                    np.random.random()
                if backend.outputs_override is not None:
                    return backend.outputs_override
                requests: list[Any] = []
                index = 0
                for prompt in prompts:
                    completions = []
                    for completion_index in range(params.get("n", 1)):
                        completions.append(
                            SimpleNamespace(
                                index=completion_index,
                                text=f"completion {index}",
                                token_ids=list(range(20, 21 + index)),
                                finish_reason="stop",
                            )
                        )
                        index += 1
                    requests.append(
                        SimpleNamespace(
                            request_id=str(len(requests)),
                            prompt=prompt,
                            prompt_token_ids=[11, 12, 13, 14],
                            outputs=completions,
                            finished=True,
                        )
                    )
                return requests

        module = ModuleType("vllm")
        module.__spec__ = ModuleSpec("vllm", loader=None)
        module.__dict__.update(LLM=FakeLLM, SamplingParams=FakeSamplingParams)
        monkeypatch.setitem(sys.modules, "vllm", module)


def install_vllm_stub(monkeypatch: pytest.MonkeyPatch) -> VLLMStub:
    backend = VLLMStub()
    backend.install(monkeypatch)
    return backend


def vllm_params(root: Path, **changes: Any) -> dict[str, Any]:
    model = root / "model"
    model.mkdir(exist_ok=True, parents=True)
    return {
        "model": str(model),
        "model_num_parameters": 97,
        "max_new_tokens": 8,
        "prompt_template": "Question: {prompt}\nAnswer:",
        "sampling_params": SamplingParams(temperature=0.8, top_p=0.9, top_k=3),
    } | changes


def _source(root: Path, **changes: Any) -> Source:
    module = importlib.import_module("litl.sources.vllm_source")
    return cast(
        Source,
        module.VLLMSource.from_config(
            module.VLLMSourceConfig.model_validate(vllm_params(root, **changes))
        ),
    )


def _spec(**changes: Any) -> GenerationSpec:
    return replace(GenerationSpec("vllm-request", 3, {"prompt": "offline"}), **changes)


class TestVLLMSource(SourceContractTests):
    @pytest.fixture(autouse=True)
    def local_backend(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root = tmp_path
        install_vllm_stub(monkeypatch)

    def make_source(self) -> Source:
        return _source(self.root)

    def make_generation_spec(self) -> GenerationSpec:
        return _spec()


def test_schema_metadata_factory_and_frozen_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_vllm_stub(monkeypatch)
    module = importlib.import_module("litl.sources.vllm_source")
    cls, schema = module.VLLMSource, module.VLLMSourceConfig
    assert cls.config_schema is schema
    assert cls.capabilities == frozenset({Capability.CONDITIONABLE})
    assert getattr(cls, "is_deterministic", True) is False
    assert get_type_hints(cls)["capabilities"] == ClassVar[frozenset[Capability]]
    assert get_type_hints(cls)["config_schema"] == ClassVar[type[BaseModel]]
    assert schema.model_config["extra"] == "forbid"
    assert schema.model_config["frozen"] is True
    assert schema.model_config["allow_inf_nan"] is False
    config = schema.model_validate(vllm_params(tmp_path))
    source = cls.from_config(config)
    assert isinstance(source, Source)
    assert not isinstance(source, TrainableSource)
    with pytest.raises(ValidationError, match="frozen"):
        config.model = "changed"
    with pytest.raises(TypeError, match="VLLMSourceConfig"):
        cls.from_config(_OtherConfig())


def test_installed_source_entrypoint() -> None:
    cls = PluginRegistry().get(SlotKind.SOURCE, "vllm")
    module = importlib.import_module("litl.sources.vllm_source")
    assert cls is module.VLLMSource


@pytest.mark.parametrize(
    "changes",
    [
        {"model": ""},
        {"model": "  "},
        {"model_num_parameters": 0},
        {"model_num_parameters": -1},
        {"model_num_parameters": True},
        {"model_num_parameters": 1.5},
        {"max_new_tokens": 0},
        {"max_new_tokens": True},
        {"max_new_tokens": 1.5},
        {"unknown": 1},
        {"sampling_params": SamplingParams(temperature=0)},
        {"sampling_params": SamplingParams(temperature=float("nan"))},
        {"sampling_params": SamplingParams(temperature=float("inf"))},
        {"sampling_params": SamplingParams(top_p=0)},
        {"sampling_params": SamplingParams(top_p=1.1)},
        {"sampling_params": SamplingParams(top_p=float("-inf"))},
        {"sampling_params": SamplingParams(top_k=-1)},
        {"sampling_params": SamplingParams(top_k=True)},
    ],
)
def test_schema_rejects_invalid_values(tmp_path: Path, changes: dict[str, Any]) -> None:
    module = importlib.import_module("litl.sources.vllm_source")
    with pytest.raises(ValidationError):
        module.VLLMSourceConfig.model_validate(vllm_params(tmp_path, **changes))


def test_prompt_sampling_seed_provenance_and_actual_completion_flops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = install_vllm_stub(monkeypatch)
    source = _source(tmp_path)
    spec = _spec(
        conditioning={"prompt": "héllo", "temperature": 0.6, "top_p": 0.7, "top_k": 2}
    )
    before_spec = deepcopy(spec)
    result = source.generate(spec, seed=731)
    assert spec == before_spec
    assert backend.models == [str(tmp_path / "model")]
    assert len(backend.calls) == 1
    prompts, params = backend.calls[0]
    assert set(prompts) == {"Question: héllo\nAnswer:"}
    assert len(prompts) * params.get("n", 1) == spec.n
    assert params["seed"] == 731
    assert params["temperature"] == 0.6
    assert params["top_p"] == 0.7
    assert params["top_k"] == 2
    assert params["max_tokens"] == 8
    assert (
        result.generated_tokens == 6
    )  # Completion lengths 1 + 2 + 3, excluding prompts.
    assert result.flops == float(2 * 97 * 6)
    assert len(result.examples) == 3
    assert len({example.id for example in result.examples}) == 3
    for index, example in enumerate(result.examples):
        assert f"completion {index}" in example.payload["text"]
        assert example.provenance.source == "vllm"
        assert example.provenance.seed == 731
        assert example.provenance.sampling_params == SamplingParams(0.6, 0.7, 2)
    assert loads_plain(dumps_plain(asdict(result))) == asdict(result)
    store = ExampleStore(tmp_path / "store")
    first_ids = store.put_batch(result.examples)
    second_ids = store.put_batch(source.generate(spec, seed=731).examples)
    assert not set(first_ids).intersection(second_ids)


def test_untruncated_top_k_maps_to_vllm_disabled_sentinel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = install_vllm_stub(monkeypatch)
    source = _source(tmp_path, sampling_params=SamplingParams())
    result = source.generate(_spec(), seed=2)
    # vLLM accepts either 0 or its older -1 sentinel for untruncated sampling.
    assert backend.calls[0][1]["top_k"] in (0, -1)
    assert all(
        item.provenance.sampling_params == SamplingParams() for item in result.examples
    )


def test_stub_seed_replay_preserves_global_rng_and_detaches_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = install_vllm_stub(monkeypatch)
    backend.consume_global_rng = True
    source = _source(tmp_path)
    state = loads_plain(dumps_plain(source.state_dict()))
    rng = dumps_plain((random.getstate(), np.random.get_state()))
    first = source.generate(_spec(), seed=7)
    source.load_state_dict(deepcopy(state))
    replay = source.generate(_spec(), seed=7)
    assert replay.examples == first.examples
    assert replay.generated_tokens == first.generated_tokens
    assert replay.flops == first.flops
    assert dumps_plain((random.getstate(), np.random.get_state())) == rng
    first.examples[0].payload["text"] = "caller mutation"
    source.load_state_dict(deepcopy(state))
    assert all(
        item.payload["text"] != "caller mutation"
        for item in source.generate(_spec(), seed=7).examples
    )
    # Replay is a property of this deterministic stub, never a cache promise.
    assert getattr(source, "is_deterministic", True) is False


@pytest.mark.parametrize(
    "changes",
    [
        {"n": 0},
        {"n": -1},
        {"n": True},
        {"n": 1.5},
        {"conditioning": {"prompt": 12}},
        {"conditioning": {"unknown": "value"}},
        {"conditioning": {"temperature": 0}},
        {"conditioning": {"temperature": float("nan")}},
        {"conditioning": {"temperature": float("inf")}},
        {"conditioning": {"top_p": 1.5}},
        {"conditioning": {"top_p": 0}},
        {"conditioning": {"top_k": -1}},
        {"conditioning": {"top_k": True}},
    ],
)
def test_invalid_requests_fail_before_backend_work_and_preserve_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changes: dict[str, Any]
) -> None:
    backend = install_vllm_stub(monkeypatch)
    source = _source(tmp_path)
    before = dumps_plain(source.state_dict())
    with pytest.raises(
        ValueError, match="(?i)(n|size|conditioning|sampling|temperature|top)"
    ):
        source.generate(_spec(**changes), seed=3)
    assert backend.calls == []
    assert dumps_plain(source.state_dict()) == before


@pytest.mark.parametrize("seed", [True, -1, 1.5, "2"])
def test_invalid_seed_fails_before_backend_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: Any
) -> None:
    backend = install_vllm_stub(monkeypatch)
    source = _source(tmp_path)
    before = dumps_plain(source.state_dict())
    with pytest.raises(ValueError, match="(?i)seed"):
        source.generate(_spec(), seed=seed)
    assert backend.calls == []
    assert dumps_plain(source.state_dict()) == before


def test_unknown_control_state_field_fails_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_vllm_stub(monkeypatch)
    source = _source(tmp_path)
    source.generate(_spec(), seed=4)
    before = dumps_plain(source.state_dict())
    malformed = loads_plain(before) | {"unexpected_state_field": 1}
    with pytest.raises(ValueError, match="(?i)(state|unknown|unexpected|field)"):
        source.load_state_dict(malformed)
    assert dumps_plain(source.state_dict()) == before


@pytest.mark.parametrize(
    "kind",
    [
        "empty_batch",
        "missing_completion",
        "too_many",
        "empty_tokens",
        "negative_token",
        "bool_token",
        "non_text",
    ],
)
def test_invalid_backend_outputs_fail_without_advancing_source_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    backend = install_vllm_stub(monkeypatch)
    source = _source(tmp_path)
    completion = SimpleNamespace(text="completion", token_ids=[20, 21])
    output = SimpleNamespace(
        request_id="0",
        prompt="offline",
        prompt_token_ids=[11],
        outputs=[completion],
        finished=True,
    )
    backend.outputs_override = [output]
    if kind == "empty_batch":
        backend.outputs_override = []
    elif kind == "missing_completion":
        output.outputs = []
    elif kind == "too_many":
        output.outputs = [completion, deepcopy(completion)]
    elif kind == "empty_tokens":
        completion.token_ids = []
    elif kind == "negative_token":
        completion.token_ids = [-1]
    elif kind == "bool_token":
        completion.token_ids = [True]
    else:
        completion.text = None
    before = dumps_plain(source.state_dict())
    with pytest.raises(
        ValueError, match="(?i)(output|completion|token|text|batch|count)"
    ):
        source.generate(_spec(n=1), seed=9)
    assert dumps_plain(source.state_dict()) == before


def test_missing_vllm_reports_install_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module("litl.sources.vllm_source")
    config = module.VLLMSourceConfig.model_validate(vllm_params(tmp_path))
    original_find = importlib.util.find_spec

    def find_spec(name: str, package: str | None = None) -> ModuleSpec | None:
        return None if name == "vllm" else original_find(name, package)

    monkeypatch.delitem(sys.modules, "vllm", raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    with pytest.raises(ImportError, match=r"litl\[vllm\]"):
        module.VLLMSource.from_config(config)


def test_broken_vllm_import_is_not_mislabeled_as_missing_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module("litl.sources.vllm_source")
    config = module.VLLMSourceConfig.model_validate(vllm_params(tmp_path))
    original_find = importlib.util.find_spec
    original_import = builtins.__import__
    failure = ImportError("vLLM native extension ABI mismatch")

    def find_spec(name: str, package: str | None = None) -> ModuleSpec | None:
        return (
            ModuleSpec(name, loader=None)
            if name == "vllm"
            else original_find(name, package)
        )

    def broken_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "vllm" or name.startswith("vllm."):
            raise failure
        return original_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "vllm", raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(builtins, "__import__", broken_import)
    with pytest.raises(ImportError) as caught:
        module.VLLMSource.from_config(config)
    assert caught.value is failure
