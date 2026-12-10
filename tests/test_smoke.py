"""Verify the installed package exposes its initial version."""

import pytest

import litl


@pytest.mark.usefixtures("deterministic_cpu")
def test_import_and_version() -> None:
    assert litl.__version__ == "0.1.0"
