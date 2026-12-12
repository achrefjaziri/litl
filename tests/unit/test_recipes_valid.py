"""Commit 4 recipe contracts must run in backend-free core CI."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
GATE = "recipes/epigen_124m_gate.yaml"
FULL = "recipes/full_scale/epigen_124m_full.yaml"


def _validate(path: Path, overrides: tuple[str, ...] = ()) -> dict[str, Any]:
    assert path.is_file(), f"Commit 4 requires {path.relative_to(ROOT)}"
    script = """
import importlib.abc
import json
import sys
from pathlib import Path

blocked = {'torch', 'transformers', 'safetensors'}
assert not any(name.split('.')[0] in blocked for name in sys.modules)
class NoBackend(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in blocked:
            raise AssertionError('Recipe validation imported backend: ' + fullname)
        return None
sys.meta_path.insert(0, NoBackend())
from litl.core.config import load_recipe
from litl.core.registry import PluginRegistry
recipe = load_recipe(Path(sys.argv[1]), overrides=sys.argv[2:],
                     registry=PluginRegistry()).resolved_recipe()
assert not any(name.split('.')[0] in blocked for name in sys.modules)
print(recipe.model_dump_json())
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(path), *overrides],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    value = json.loads(result.stdout)
    assert isinstance(value, dict)
    return value


@pytest.mark.parametrize("relative", [GATE, FULL])
def test_required_124m_recipe_exists(relative: str) -> None:
    assert (ROOT / relative).is_file(), f"Commit 4 requires {relative}"


@pytest.mark.parametrize(
    "path",
    sorted((ROOT / "recipes").rglob("*.yaml")),
    ids=lambda path: str(path.relative_to(ROOT)),
)
def test_every_recipe_validates_without_backends(path: Path) -> None:
    _validate(path)


@pytest.mark.parametrize("relative,max_steps", [(GATE, 500), (FULL, 6000)])
def test_124m_pinned_upstream_parameters(relative: str, max_steps: int) -> None:
    recipe = _validate(ROOT / relative)
    for key, value in {
        "learner_plan": "measure_then_persist",
        "rollback_optimizer": "fresh",
        "probe_steps": 10,
        "seed": 42,
    }.items():
        assert recipe["loop"][key] == value, key
    assert recipe["budget"]["max_steps"] == max_steps
    common = {
        "model": "gpt2",
        "dtype": "float32",
        "device": "cuda",
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "gradient_checkpointing": True,
    }
    expected: dict[str, tuple[str, dict[str, Any]]] = {
        "source": (
            "hf",
            {
                **common,
                "lr": 1e-6,
                "max_new_tokens": 512,
                "sampling_params": {"temperature": 1.0, "top_p": 1.0, "top_k": 0},
                "stop_on_eos": False,
                "objective": "epigen_upstream",
            },
        ),
        "learner": (
            "hf",
            {
                **common,
                "lr": 1e-5,
                "sequence_view": "completion_only",
                "eval_micro_batch": 32,
            },
        ),
        "signal": (
            "epiplexity",
            {
                "reduction": "batch_mean_pooled",
                "eval_keys": ["buffer"],
            },
        ),
        "optimizer": (
            "reinforce",
            {
                "batch_size": 32,
                "ema_decay": 0.99,
                "replay_unit": "batch",
                "buffer_size": None,
                "buffer_sample_size": 16,
                "include_generated": True,
                "frozengen": False,
                "nobuffer": False,
            },
        ),
    }
    for slot, (kind, params) in expected.items():
        assert recipe[slot]["type"] == kind
        for key, value in params.items():
            assert recipe[slot]["params"][key] == value, f"{slot}.{key}"


@pytest.mark.parametrize(
    "override,expected",
    [
        ("optimizer.params.frozengen=true", True),
        ("optimizer.params.nobuffer=true", True),
        ("loop.learner_plan=persistent", "persistent"),
        ("budget.max_steps=50", 50),
        ("source.params.model=/tmp/local", "/tmp/local"),
        ("learner.params.model=/tmp/local", "/tmp/local"),
    ],
)
def test_gpu_and_ablation_overrides_are_backend_free(
    override: str,
    expected: object,
) -> None:
    value: Any = _validate(ROOT / GATE, (override,))
    for key in override.split("=", 1)[0].split("."):
        value = value[key]
    assert value == expected
