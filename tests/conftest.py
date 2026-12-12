"""Deterministic CPU setup without requiring a torch installation."""

import importlib
import importlib.util
import random
import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest


def pytest_configure(config: pytest.Config) -> None:
    # Commit 4 Pass A is tests-only; strict collection still needs this marker.
    config.addinivalue_line(
        "markers", "upstream: paired tests requiring LITL_UPSTREAM_EPIGEN_DIR"
    )
    # Pass A cannot edit pyproject.toml. Permit strict-marker collection while
    # test_torch_marker_is_registered_in_project_config checks the real contract.
    if not any(
        marker.split(":", 1)[0].strip() == "torch"
        for marker in config.getini("markers")
    ):
        config.addinivalue_line(
            "markers", "torch: tests requiring optional PyTorch dependencies"
        )


@pytest.fixture
def deterministic_cpu() -> Iterator[None]:
    """Pin CPU randomness and restore caller state even when a test fails."""
    random_state = random.getstate()
    numpy_state = np.random.get_state()
    torch = (
        importlib.import_module("torch")
        if importlib.util.find_spec("torch") is not None
        else None
    )
    if torch is not None:
        torch_state = torch.get_rng_state()
        torch_threads = torch.get_num_threads()
        torch_deterministic = torch.are_deterministic_algorithms_enabled()
        torch_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()

    try:
        random.seed(0)
        np.random.seed(0)
        if torch is not None:
            torch.manual_seed(0)
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
        yield
    finally:
        random.setstate(random_state)
        np.random.set_state(numpy_state)
        if torch is not None:
            torch.set_rng_state(torch_state)
            torch.set_num_threads(torch_threads)
            torch.use_deterministic_algorithms(
                torch_deterministic, warn_only=torch_warn_only
            )


@pytest.fixture
def epigen_tiny_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    deterministic_cpu: None,
) -> Path:
    """Share local GPT-2 weights with 0.1 dropout and GPT-2-style EOS padding."""
    for name in ("torch", "transformers", "safetensors", "tokenizers"):
        if importlib.util.find_spec(name) is None:
            pytest.fail(f"Commit 4 CPU tests require {name}; install litl[torch]")
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    tokenizers = importlib.import_module("tokenizers")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    def deny_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Commit 4 CPU tests must not access the network")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket, "create_connection", deny_network)
    path = tmp_path / "dropout-gpt2"
    vocabulary = {"[PAD]": 0, "[UNK]": 1, "[EOS]": 2}
    vocabulary.update({f"t{i}": i for i in range(3, 64)})
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocabulary, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[EOS]",
        unk_token="[UNK]",
        bos_token="[EOS]",
        eos_token="[EOS]",
        model_max_length=64,
    ).save_pretrained(path)
    config = transformers.GPT2Config(
        vocab_size=64,
        n_positions=64,
        n_ctx=64,
        n_embd=32,
        n_layer=2,
        n_head=2,
        resid_pdrop=0.1,
        embd_pdrop=0.1,
        attn_pdrop=0.1,
        bos_token_id=2,
        eos_token_id=2,
        pad_token_id=2,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8128)
        transformers.GPT2LMHeadModel(config).save_pretrained(
            path, safe_serialization=True
        )
    return path
