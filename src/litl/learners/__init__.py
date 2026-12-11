"""Built-in learners with backend imports deferred until construction."""

from litl.learners.hf import (
    EvalResult,
    HFLearner,
    HFLearnerConfig,
    ProbeHookContext,
    TorchProbeHook,
)

__all__ = [
    "EvalResult",
    "HFLearner",
    "HFLearnerConfig",
    "ProbeHookContext",
    "TorchProbeHook",
]
