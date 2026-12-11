"""Deterministic CPU setup without requiring a torch installation."""

import importlib
import importlib.util
import random
from collections.abc import Iterator

import numpy as np
import pytest


def pytest_configure(config: pytest.Config) -> None:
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
