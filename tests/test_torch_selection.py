"""Core/backend selection must work without importing optional ML frameworks."""

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_torch_marker_is_registered_in_project_config() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    markers = config["tool"]["pytest"]["ini_options"]["markers"]
    assert "torch" in {marker.split(":", 1)[0].strip() for marker in markers}, (
        "Register the torch marker in pyproject.toml for core/backend selection"
    )


@pytest.mark.parametrize("expression", ["not torch", "torch"])
def test_torch_marker_selects_backend_tests_without_importing_them(
    expression: str,
) -> None:
    script = f"""
import importlib.abc
import json
import sys

blocked = {{"torch", "transformers", "safetensors"}}
assert not any(name.split(".")[0] in blocked for name in sys.modules)

class NoBackend(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in blocked:
            raise AssertionError("Collection imported optional backend: " + fullname)
        return None

sys.meta_path.insert(0, NoBackend())
import pytest

selected = []

class SelectionReport:
    def pytest_collection_finish(self, session):
        for item in session.items:
            selected.append({{
                "nodeid": item.nodeid,
                "torch": item.get_closest_marker("torch") is not None,
                "fixtures": item.fixturenames,
            }})

status = pytest.main([
    "--collect-only", "-q", "-p", "no:cacheprovider", "-m", {expression!r},
    "tests/unit/test_hf_source.py", "tests/unit/test_hf_learner.py",
    "tests/smoke/test_cpu_smoke.py", "tests/smoke/test_cli.py",
], plugins=[SelectionReport()])
assert status == 0, status
assert not any(name.split(".")[0] in blocked for name in sys.modules)
print("SELECTION:" + json.dumps(selected))
"""
    env = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    env.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    reports = [
        line for line in result.stdout.splitlines() if line.startswith("SELECTION:")
    ]
    assert len(reports) == 1
    selected = json.loads(reports[0].removeprefix("SELECTION:"))
    assert selected and all(
        item["torch"] == (expression == "torch") for item in selected
    )
    names = {item["nodeid"].split("::")[-1].split("[")[0] for item in selected}
    backend_smoke = {
        "test_cpu_smoke_writes_artifacts_and_resumes_bit_exactly",
        "test_cpu_smoke_frozengen_preserves_generator_weights",
        "test_cli_missing_local_hf_model_is_concise_and_leaves_no_output",
    }
    if expression == "torch":
        assert backend_smoke <= names
    else:
        assert backend_smoke.isdisjoint(names)
        assert {
            "test_smoke_recipe_validates_real_slots_and_bounded_cpu_settings",
            "test_smoke_recipe_validation_and_inspection_do_not_import_backends",
            "test_invalid_smoke_recipe_fails_before_output",
            "test_readme_documents_install_slots_flops_and_cpu_smoke",
            "test_cli_import_and_argument_parsing_do_not_load_runtime",
        } <= names
        backend_fixtures = {"tiny_gpt2", "source_factory", "learner_factory"}
        assert all(backend_fixtures.isdisjoint(item["fixtures"]) for item in selected)
