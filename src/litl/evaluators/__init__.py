"""Post-hoc evaluators with optional backends loaded only during evaluation."""

from litl.evaluators.hf import HFPerplexityEvaluator, HFPerplexityEvaluatorConfig

__all__ = ["HFPerplexityEvaluator", "HFPerplexityEvaluatorConfig"]
