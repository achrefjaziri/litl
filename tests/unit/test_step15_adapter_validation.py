"""Step 15 source discovery/configuration stays independent of every backend.

LADDER 15a-c adds sources, not a Trainer or a CLI command. The importable factory
paths below are local adapter configuration, not upstream SDK arguments. Factory
resolution and execution must wait until runtime construction/generation.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import tomllib
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from litl.core.registry import PluginRegistry, SlotKind

ROOT = Path(__file__).resolve().parents[2]
ADAPTERS = (
    ("vllm", "vllm_source", "VLLMSource"),
    ("distilabel", "distilabel_source", "DistilabelSource"),
    ("datadreamer", "datadreamer_source", "DataDreamerSource"),
)


def _params(name: str, root: Path) -> dict[str, Any]:
    if name == "vllm":
        return {"model": str(root / "model"), "model_num_parameters": 97}
    if name == "distilabel":
        return {"pipeline_factory": "offline_pipeline:build"}
    return {
        "workflow_factory": "offline_pipeline:run",
        "output_dir": str(root / "datadreamer"),
    }


@pytest.mark.parametrize("name,module_name,class_name", ADAPTERS)
def test_step15_entry_point_is_declared_installed_and_discoverable(
    name: str,
    module_name: str,
    class_name: str,
) -> None:
    target = f"litl.sources.{module_name}:{class_name}"
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert project["project"]["entry-points"]["litl.sources"].get(name) == target
    entries = [
        entry
        for entry in metadata.entry_points(group="litl.sources")
        if entry.name == name
    ]
    assert len(entries) == 1
    assert entries[0].value == target
    module = importlib.import_module(f"litl.sources.{module_name}")
    assert PluginRegistry().get(SlotKind.SOURCE, name) is getattr(module, class_name)


@pytest.mark.parametrize("name,module_name,class_name", ADAPTERS)
def test_step15_strict_frozen_schema(
    name: str,
    module_name: str,
    class_name: str,
    tmp_path: Path,
) -> None:
    module = importlib.import_module(f"litl.sources.{module_name}")
    schema = getattr(module, class_name).config_schema
    assert schema.model_config["extra"] == "forbid"
    assert schema.model_config["frozen"] is True
    assert schema.model_config["allow_inf_nan"] is False
    params = _params(name, tmp_path)
    config = schema.model_validate(params)
    field = next(iter(params))
    with pytest.raises(ValidationError, match="frozen"):
        setattr(config, field, params[field])
    with pytest.raises(ValidationError, match="unexpected"):
        schema.model_validate({**params, "unexpected": True})
    for bad in (0, -1, True, "97", float("inf"), float("nan")):
        with pytest.raises(ValidationError, match="model_num_parameters"):
            schema.model_validate({**params, "model_num_parameters": bad})
    assert not list(tmp_path.iterdir()), "Schema validation must not create output"


@pytest.mark.parametrize("name,module_name,class_name", ADAPTERS)
@pytest.mark.parametrize("phase", ["import", "config", "recipe"])
def test_step15_import_validation_and_recipe_loading_never_import_backends(
    name: str,
    module_name: str,
    class_name: str,
    phase: str,
    tmp_path: Path,
) -> None:
    params = _params(name, tmp_path)
    recipe = {
        "name": "offline-step15",
        "loop": {"learner_plan": "rollback"},
        "budget": {"max_steps": 1},
        "source": {"type": name, "params": params},
        "learner": {"type": "hf", "params": {"model": str(tmp_path / "model")}},
        "signal": {"type": "epiplexity"},
        "optimizer": {"type": "ucb_bandit", "params": {"arms": [{"prompt": "t3"}]}},
    }
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    script = f"""
import importlib.abc
import importlib
import json
import socket
import sys
from pathlib import Path
blocked = {{'torch', 'transformers', 'safetensors', 'datasets',
           'vllm', 'distilabel', 'datadreamer', 'offline_pipeline'}}
attempted = []
assert not any(n.split('.')[0] in blocked for n in sys.modules)
class BlockBackend(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in blocked:
            attempted.append(fullname)
            raise AssertionError('Backend imported during {phase}: ' + fullname)
        return None
def deny_network(*args, **kwargs):
    raise AssertionError('Step 15 validation attempted network access')
socket.socket.connect = deny_network
socket.create_connection = deny_network
sys.meta_path.insert(0, BlockBackend())
module = importlib.import_module('litl.sources.{module_name}')
plugin = getattr(module, {class_name!r})
if {phase!r} in ('config', 'recipe'):
    config = plugin.config_schema.model_validate(json.loads({json.dumps(params)!r}))
if {phase!r} == 'recipe':
    from litl.core.config import load_recipe
    from litl.core.registry import PluginRegistry, SlotKind
    registry = PluginRegistry()
    assert registry.get(SlotKind.SOURCE, {name!r}) is plugin
    validated = load_recipe(Path({str(path)!r}), registry=registry)
    assert isinstance(validated.source_params, plugin.config_schema)
    resolved = validated.resolved_recipe()
    assert resolved.source.params == config.model_dump(mode='json')
    assert resolved.loop.learner_plan.value == 'rollback'
    assert validated.trainer_params is None
assert attempted == []
assert not any(n.split('.')[0] in blocked for n in sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == ["recipe.yaml"]
