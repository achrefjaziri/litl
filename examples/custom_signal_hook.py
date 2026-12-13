"""Run a custom grouped-loss signal with a read-only derivative diagnostic.

Prepare /tmp/litl-smoke-model with prepare_smoke_model.py, then run:
    python examples/custom_signal_hook.py search recipes/epigen_smoke.yaml \
        --set signal.type=custom_hook --out /tmp/litl-custom-hook-run

Use the Torch extra and the offline/single-thread environment shown in README.
Arbitrary hook work makes total learner FLOPs unknown (None), so use a step or
wall-time budget rather than max_total_flops for this example.
"""

from __future__ import annotations

import importlib
import math
import sys
from typing import ClassVar

from pydantic import BaseModel, ConfigDict

from litl.cli import main as cli_main
from litl.core import (
    ArtifactRequest,
    HookSpec,
    LoopContext,
    PluginRegistry,
    ProbeArtifacts,
    SignalResult,
    SlotKind,
    token_weighted_mean,
)
from litl.learners.hf import ProbeHookContext, TorchProbeHook

HOOK_NAME = "gradient_norm_sq"


def gradient_norm_factory() -> TorchProbeHook:
    """Construct a callback; the backend stays lazy until the learner calls us."""
    torch = importlib.import_module("torch")

    def hook(ctx: ProbeHookContext) -> float:
        gradients = None
        try:
            gradients = torch.autograd.grad(
                ctx.loss, ctx.parameters, create_graph=True, retain_graph=False
            )
            # Detach each derivative before reduction; never write parameter .grad.
            value = sum(
                float(gradient.detach().square().sum()) for gradient in gradients
            )
            if not math.isfinite(value):
                raise ValueError("Gradient-norm hook produced a non-finite value")
            return value
        finally:
            # Keep no context, graph, probe tensor, or handle beyond this call.
            del gradients, ctx

    return hook


class GradientNormConfig(BaseModel):
    """This minimal signal has no tunable parameters."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class GradientNormSignal:
    """Reward grouped loss reduction and record a detached derivative diagnostic."""

    config_schema: ClassVar[type[BaseModel]] = GradientNormConfig

    @classmethod
    def from_config(cls, params: BaseModel) -> GradientNormSignal:
        if not isinstance(params, GradientNormConfig):
            raise TypeError("GradientNormSignal requires GradientNormConfig")
        return cls()

    def artifact_request(self) -> ArtifactRequest:
        return ArtifactRequest(
            pre_eval_losses=True,
            post_eval_losses=True,
            hooks=(HookSpec(HOOK_NAME, "1", "no-parameters", gradient_norm_factory),),
        )

    def compute(self, artifacts: ProbeArtifacts, ctx: LoopContext) -> SignalResult:
        pre, post = artifacts.pre_eval_losses, artifacts.post_eval_losses
        if pre.keys() != post.keys():
            raise ValueError("Pre/post evaluation losses must have matching keys")
        for name in pre:
            if len(pre[name]) != len(post[name]):
                raise ValueError(f"Pre/post batch counts must match for {name!r}")
        # An empty replay group contributes zero; the public helper rejects ().
        before = sum(token_weighted_mean(group) for group in pre.values() if group)
        after = sum(token_weighted_mean(group) for group in post.values() if group)
        diagnostic = artifacts.hook_results[HOOK_NAME]
        if type(diagnostic) is not float or not math.isfinite(diagnostic):
            raise ValueError("Expected a finite Python float from the gradient hook")
        return SignalResult(
            value=before - after,
            diagnostics={HOOK_NAME: diagnostic},
        )


def main() -> int:
    registry = PluginRegistry()
    registry.register(SlotKind.SIGNAL, "custom_hook", GradientNormSignal)
    return cli_main(sys.argv[1:], registry=registry)


if __name__ == "__main__":
    raise SystemExit(main())
