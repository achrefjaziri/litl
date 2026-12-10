"""Public exception hierarchy for configuration, plugins, and loop budgets."""


class LitlError(Exception):
    """Base exception for errors reported by litl."""


class RecipeValidationError(LitlError):
    """A recipe violates a configuration or slot compatibility requirement."""


class CapabilityMismatchError(RecipeValidationError):
    """An optimizer requires capabilities its source does not provide."""


class PluginNotFoundError(LitlError):
    """A requested plugin is not registered."""


class PluginConflictError(LitlError):
    """A plugin registration conflicts with an existing name."""


class BudgetExhaustedError(LitlError):
    """A configured compute, step, or time budget has been exhausted."""
