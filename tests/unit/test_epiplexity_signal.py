"""Analytic and failure contracts for the Step 11 signal prerequisite."""

from __future__ import annotations

import importlib
import math
import subprocess
import sys
import textwrap
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from litl.core.errors import LitlError, RecipeValidationError
from litl.core.interfaces import ArtifactRequest, BatchLoss, LoopContext, ProbeArtifacts
from litl.signals.epiplexity import EpiplexitySignal, EpiplexitySignalConfig
from litl.testing import SignalContractTests

ROOT = Path(__file__).resolve().parents[2]
CONTEXT = LoopContext(step=0, seed=42)


def _signal() -> EpiplexitySignal:
    return EpiplexitySignal.from_config(EpiplexitySignalConfig())


def _artifacts(**overrides: Any) -> ProbeArtifacts:
    values: dict[str, Any] = {
        "pre_eval_losses": {"buffer": 3.0, "held_out": 1.0},
        "post_eval_losses": {"buffer": 1.0, "held_out": 1.5},
        "train_loss_curve": (4.0, 2.0, 1.0),
        "learner_steps": 3,
    }
    values.update(overrides)
    batch_loss = importlib.import_module("litl.core.interfaces").BatchLoss
    for field in ("pre_eval_losses", "post_eval_losses"):
        mapping = values[field]
        if isinstance(mapping, dict):
            values[field] = {
                key: (batch_loss(value, 1),)
                if type(value) is float and math.isfinite(value)
                else value
                for key, value in mapping.items()
            }
    return ProbeArtifacts(**values)


def test_signed_sum_and_trapezoidal_area_preserve_inputs() -> None:
    artifacts = _artifacts()
    original = deepcopy(artifacts)
    signal = _signal()
    result = signal.compute(artifacts, CONTEXT)
    assert result.value == 1.5
    assert result.components == {"loss_reduction": 1.5, "train_loss_auc": 4.5}
    assert artifacts == original
    assert signal.compute(artifacts, CONTEXT) == result
    result.components["loss_reduction"] = -100.0
    assert signal.compute(artifacts, CONTEXT).value == 1.5


def test_first_empty_replay_and_single_training_loss_are_known_zero() -> None:
    result = _signal().compute(
        ProbeArtifacts(train_loss_curve=(2.0,), learner_steps=1), CONTEXT
    )
    assert result.value == 0.0
    assert result.components == {"loss_reduction": 0.0, "train_loss_auc": 0.0}


@pytest.mark.parametrize("curve", [(4.0, 2.0, 1.0), (2.0,), (0.0, -0.0, 1.0)])
def test_training_curve_diagnostic_is_exact_finite_and_detached(
    curve: tuple[float, ...],
) -> None:
    artifacts = _artifacts(train_loss_curve=curve, learner_steps=len(curve))
    signal = _signal()
    result = signal.compute(artifacts, CONTEXT)
    diagnostic = result.diagnostics["train_loss_curve"]
    assert type(diagnostic) is list
    assert all(type(value) is float and math.isfinite(value) for value in diagnostic)
    assert [value.hex() for value in diagnostic] == [value.hex() for value in curve]
    diagnostic[0] = -100.0
    assert artifacts.train_loss_curve == curve
    repeated = signal.compute(artifacts, CONTEXT).diagnostics["train_loss_curve"]
    assert isinstance(repeated, list)
    assert repeated is not diagnostic
    assert [value.hex() for value in repeated] == [value.hex() for value in curve]


def test_explicit_none_evaluation_keys_preserve_all_key_sum() -> None:
    config = EpiplexitySignalConfig.model_validate({"eval_keys": None})
    signal = EpiplexitySignal.from_config(config)
    assert signal.compute(_artifacts(), CONTEXT).value == 1.5


@pytest.mark.parametrize(
    "eval_keys,expected",
    [(("buffer",), 2.0), (("held_out",), -0.5), (("held_out", "buffer"), 1.5)],
)
def test_configured_evaluation_keys_sum_only_selected_losses(
    eval_keys: tuple[str, ...], expected: float
) -> None:
    config = EpiplexitySignalConfig.model_validate({"eval_keys": eval_keys})
    assert config.model_dump()["eval_keys"] == eval_keys
    result = EpiplexitySignal.from_config(config).compute(_artifacts(), CONTEXT)
    assert result.value == result.components["loss_reduction"] == expected
    assert result.components["train_loss_auc"] == 4.5


def test_buffer_scope_ignores_validation_loss_changes() -> None:
    signal = EpiplexitySignal.from_config(
        EpiplexitySignalConfig.model_validate({"eval_keys": ("buffer",)})
    )
    for before, after in ((1000.0, -1000.0), (-1000.0, 1000.0)):
        artifacts = _artifacts(
            pre_eval_losses={"buffer": 3.0, "val": before},
            post_eval_losses={"buffer": 1.0, "val": after},
        )
        result = signal.compute(artifacts, CONTEXT)
        assert result.value == 2.0
        assert result.components == {"loss_reduction": 2.0, "train_loss_auc": 4.5}


@pytest.mark.parametrize(
    "pre,post,error_type",
    [
        ({}, {}, RecipeValidationError),
        ({"val": 3.0}, {"val": 1.0}, RecipeValidationError),
        ({"buffr": 3.0}, {"buffr": 1.0}, RecipeValidationError),
        ({"buffer": 3.0}, {}, ValueError),
        ({}, {"buffer": 1.0}, ValueError),
    ],
)
def test_absent_selected_buffer_key_fails_loudly(
    pre: dict[str, float], post: dict[str, float], error_type: type[Exception]
) -> None:
    signal = EpiplexitySignal.from_config(
        EpiplexitySignalConfig.model_validate({"eval_keys": ("buffer",)})
    )
    with pytest.raises(error_type, match="buffer|keys"):
        signal.compute(_artifacts(pre_eval_losses=pre, post_eval_losses=post), CONTEXT)


@pytest.mark.parametrize("reduction", ["key_sum", "batch_mean_pooled"])
@pytest.mark.parametrize(
    "eval_keys,available_keys",
    [
        (("buffr",), ("buffer",)),
        (("buffr", "held_otu"), ("buffer", "held_out")),
        (("buffer", "held_otu"), ("buffer", "held_out")),
    ],
)
def test_missing_selected_keys_raise_domain_error_listing_missing_and_available(
    reduction: str, eval_keys: tuple[str, ...], available_keys: tuple[str, ...]
) -> None:
    signal = EpiplexitySignal.from_config(
        EpiplexitySignalConfig.model_validate(
            {"eval_keys": eval_keys, "reduction": reduction}
        )
    )
    artifacts = _artifacts(
        pre_eval_losses={key: 3.0 for key in available_keys},
        post_eval_losses={key: 1.0 for key in available_keys},
    )
    original = deepcopy(artifacts)
    with pytest.raises(RecipeValidationError) as caught:
        signal.compute(artifacts, CONTEXT)
    assert isinstance(caught.value, LitlError)
    message = str(caught.value)
    for key in set(eval_keys) - set(available_keys):
        assert key in message, f"Missing selected key {key!r} must be identified"
    for key in available_keys:
        assert key in message, f"Available key {key!r} must be listed"
    assert artifacts == original


@pytest.mark.parametrize(
    "eval_keys", [(), ("",), ("   ",), ("buffer", "buffer"), ("buffer", "\t")]
)
def test_schema_rejects_empty_blank_or_duplicate_evaluation_keys(
    eval_keys: tuple[str, ...],
) -> None:
    # A missing eval_keys field must not masquerade as tuple validation.
    EpiplexitySignalConfig.model_validate({"eval_keys": ("buffer",)})
    with pytest.raises(ValidationError, match="eval_keys"):
        EpiplexitySignalConfig.model_validate({"eval_keys": eval_keys})


def test_worsening_evaluation_loss_produces_negative_reward() -> None:
    result = _signal().compute(
        _artifacts(pre_eval_losses={"buffer": 1.0}, post_eval_losses={"buffer": 3.0}),
        CONTEXT,
    )
    assert result.value == -2.0


def test_schema_and_artifact_request() -> None:
    signal = _signal()
    assert signal.config_schema is EpiplexitySignalConfig
    assert not getattr(signal, "requires_stateful_probe", False)
    assert "requires_stateful_probe" not in vars(EpiplexitySignal)
    assert signal.artifact_request() == ArtifactRequest(
        pre_eval_losses=True, post_eval_losses=True, train_loss_curve=True
    )
    assert set(EpiplexitySignalConfig.model_fields) == {"eval_keys", "reduction"}
    config = EpiplexitySignalConfig.model_validate({})
    assert config.model_dump() == {"eval_keys": None, "reduction": "key_sum"}
    with pytest.raises(ValidationError, match="extra_forbidden"):
        EpiplexitySignalConfig.model_validate({"reward_scale": 1.0})
    with pytest.raises(ValidationError, match="frozen_instance"):
        config.__setattr__("reward_scale", 1.0)

    class WrongConfig(BaseModel):
        pass

    with pytest.raises(TypeError, match="EpiplexitySignalConfig"):
        EpiplexitySignal.from_config(WrongConfig())


@pytest.mark.parametrize("pre,post", [({}, {"buffer": 1.0}), ({"a": 1.0}, {})])
def test_mismatched_evaluation_keys_fail(
    pre: dict[str, float], post: dict[str, float]
) -> None:
    with pytest.raises(ValueError, match="matching keys"):
        _signal().compute(
            _artifacts(pre_eval_losses=pre, post_eval_losses=post), CONTEXT
        )


@pytest.mark.parametrize("curve", [(), [], (True,), ("1.0",), (None,)])
def test_missing_or_malformed_training_curve_fails(curve: object) -> None:
    with pytest.raises(ValueError, match="train_loss_curve|Training loss"):
        _signal().compute(_artifacts(train_loss_curve=curve), CONTEXT)


@pytest.mark.parametrize("field", ["pre_eval_losses", "post_eval_losses", "curve"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_losses_fail_without_mutation(field: str, value: float) -> None:
    updates: dict[str, Any] = (
        {"train_loss_curve": (value,)}
        if field == "curve"
        else {field: {"buffer": value, "held_out": 1.0}}
    )
    artifacts = _artifacts(**updates)
    original = repr(artifacts)
    with pytest.raises(ValueError, match="finite|BatchLoss|batch"):
        _signal().compute(artifacts, CONTEXT)
    assert repr(artifacts) == original


@pytest.mark.parametrize("value", [True, "1.0", None, 10**400])
def test_invalid_evaluation_numbers_fail(value: object) -> None:
    with pytest.raises(ValueError, match="[Pp]re.*loss|BatchLoss|batch"):
        _signal().compute(
            _artifacts(pre_eval_losses={"buffer": value, "held_out": 1.0}), CONTEXT
        )


@pytest.mark.parametrize(
    "updates,diagnostic",
    [
        (
            {
                "pre_eval_losses": {"buffer": 1e308},
                "post_eval_losses": {"buffer": -1e308},
            },
            "Loss reduction",
        ),
        ({"train_loss_curve": (1e308, 1e308, 1e308)}, "Training loss AUC"),
    ],
)
def test_overflowed_results_fail(updates: dict[str, Any], diagnostic: str) -> None:
    with pytest.raises(ValueError, match=diagnostic):
        _signal().compute(_artifacts(**updates), CONTEXT)


def test_malformed_evaluation_maps_fail_actionably() -> None:
    with pytest.raises(ValueError, match="named mappings"):
        _signal().compute(_artifacts(pre_eval_losses=[]), CONTEXT)
    with pytest.raises(ValueError, match="keys must be strings"):
        _signal().compute(
            _artifacts(pre_eval_losses={1: 2.0}, post_eval_losses={1: 1.0}), CONTEXT
        )


def test_import_and_compute_do_not_load_backends_or_numpy() -> None:
    script = """
        import importlib.abc
        import sys
        blocked = {'torch', 'transformers', 'safetensors', 'numpy'}
        class NoBackend(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in blocked:
                    raise AssertionError('Unexpected import: ' + fullname)
                return None
        sys.meta_path.insert(0, NoBackend())
        from litl.core.interfaces import LoopContext, ProbeArtifacts
        from litl.signals.epiplexity import EpiplexitySignal, EpiplexitySignalConfig
        signal = EpiplexitySignal.from_config(EpiplexitySignalConfig())
        assert signal.compute(ProbeArtifacts(train_loss_curve=(1.0,)),
                              LoopContext(step=0, seed=42)).value == 0.0
        assert not blocked.intersection(sys.modules)
    """
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


class TestEpiplexitySignalContract(SignalContractTests):
    make_signal = staticmethod(_signal)
    make_probe_artifacts = staticmethod(_artifacts)

    def make_loop_context(self) -> LoopContext:
        return CONTEXT


@pytest.mark.parametrize(
    "keys,expected", [(None, 2.5), (("buffer",), 3.0), (("held_out",), -0.5)]
)
def test_key_sum_uses_token_weighted_group_means(
    keys: tuple[str, ...] | None,
    expected: float,
) -> None:
    batch_loss = importlib.import_module("litl.core.interfaces").BatchLoss
    artifacts = _artifacts(
        pre_eval_losses={
            "buffer": (batch_loss(18.0, 2), batch_loss(6.0, 6)),
            "held_out": (batch_loss(2.0, 2),),
        },
        post_eval_losses={
            "buffer": (batch_loss(6.0, 2), batch_loss(-6.0, 6)),
            "held_out": (batch_loss(3.0, 2),),
        },
    )
    original = deepcopy(artifacts)
    result = EpiplexitySignal.from_config(
        EpiplexitySignalConfig(eval_keys=keys)
    ).compute(artifacts, CONTEXT)
    assert result.value == expected
    assert artifacts == original


@pytest.mark.parametrize("keys", [None, ("buffer",)])
def test_present_empty_group_contributes_known_zero(
    keys: tuple[str, ...] | None,
) -> None:
    artifacts = _artifacts(
        pre_eval_losses={"buffer": ()}, post_eval_losses={"buffer": ()}
    )
    result = EpiplexitySignal.from_config(
        EpiplexitySignalConfig(eval_keys=keys)
    ).compute(artifacts, CONTEXT)
    assert result.value == result.components["loss_reduction"] == 0.0


@pytest.mark.parametrize("reduction", ["key_sum", "batch_mean_pooled"])
def test_reduction_schema_accepts_only_named_modes(reduction: str) -> None:
    config = EpiplexitySignalConfig.model_validate({"reduction": reduction})
    assert config.model_dump()["reduction"] == reduction
    for invalid in ("mean", "", None, True, 1):
        with pytest.raises(ValidationError, match="reduction"):
            EpiplexitySignalConfig.model_validate({"reduction": invalid})


@pytest.mark.parametrize("replay_count", [0, 1, 3])
def test_pooled_reward_gives_each_replay_and_current_batch_one_vote(
    replay_count: int,
) -> None:
    # Deliberately unequal token counts distinguish batch means from token means.
    pre = tuple(BatchLoss(8.0 * (i + 1), i + 1) for i in range(replay_count))
    post = tuple(BatchLoss(2.0 * (i + 1), i + 1) for i in range(replay_count))
    pre += (BatchLoss(200.0, 100),)
    post += (BatchLoss(300.0, 100),)
    signal = EpiplexitySignal.from_config(
        EpiplexitySignalConfig.model_validate(
            {"reduction": "batch_mean_pooled", "eval_keys": ("buffer",)}
        )
    )
    artifacts = _artifacts(
        pre_eval_losses={"buffer": pre}, post_eval_losses={"buffer": post}
    )
    original = deepcopy(artifacts)
    result = signal.compute(artifacts, LoopContext(replay_count, 42))
    expected = (6.0 * replay_count - 1.0) / (replay_count + 1)
    assert result.value == pytest.approx(expected)
    assert result.components["loss_reduction"] == result.value
    assert artifacts == original


@pytest.mark.parametrize(
    "keys,expected", [(None, 4.0), (("buffer",), 3.0), (("buffer", "other"), 4.0)]
)
def test_pooled_reward_pools_across_keys_not_means_of_key_means(
    keys: tuple[str, ...] | None,
    expected: float,
) -> None:
    signal = EpiplexitySignal.from_config(
        EpiplexitySignalConfig.model_validate(
            {"reduction": "batch_mean_pooled", "eval_keys": keys}
        )
    )
    artifacts = _artifacts(
        pre_eval_losses={
            "buffer": (BatchLoss(20.0, 2), BatchLoss(20.0, 10)),
            "other": (BatchLoss(9.0, 1),),
        },
        post_eval_losses={
            "buffer": (BatchLoss(8.0, 2), BatchLoss(20.0, 10)),
            "other": (BatchLoss(3.0, 1),),
        },
    )
    assert signal.compute(artifacts, CONTEXT).value == pytest.approx(expected)


@pytest.mark.parametrize("keys", [None, ("buffer",)])
def test_pooled_reward_zero_total_batches(keys: tuple[str, ...] | None) -> None:
    signal = EpiplexitySignal.from_config(
        EpiplexitySignalConfig.model_validate(
            {"reduction": "batch_mean_pooled", "eval_keys": keys}
        )
    )
    artifacts = _artifacts(
        pre_eval_losses={"buffer": ()}, post_eval_losses={"buffer": ()}
    )
    assert signal.compute(artifacts, CONTEXT).value == 0.0
    if keys is None:
        assert (
            signal.compute(
                _artifacts(pre_eval_losses={}, post_eval_losses={}), CONTEXT
            ).value
            == 0.0
        )


@pytest.mark.parametrize("swap", [False, True])
def test_pooled_reward_rejects_per_key_count_mismatch_even_if_totals_match(
    swap: bool,
) -> None:
    signal = EpiplexitySignal.from_config(
        EpiplexitySignalConfig.model_validate({"reduction": "batch_mean_pooled"})
    )
    pre = {"buffer": (BatchLoss(2.0, 1),), "other": ()}
    post = {"buffer": (), "other": (BatchLoss(1.0, 1),)}
    if swap:
        pre, post = post, pre
    with pytest.raises(ValueError, match="(?i)(batch|count|length)"):
        signal.compute(_artifacts(pre_eval_losses=pre, post_eval_losses=post), CONTEXT)
