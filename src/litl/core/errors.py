"""Public exception hierarchy for configuration, plugins, and loop budgets."""

__all__ = [
    "BudgetExhaustedError",
    "CapabilityMismatchError",
    "LitlError",
    "PluginConflictError",
    "PluginNotFoundError",
    "RecipeValidationError",
]


class LitlError(Exception):
    """Base for expected litl failures exposed at the CLI boundary.

    The CLI prints these errors and returns 1; unexpected exceptions propagate.
    """


class RecipeValidationError(LitlError):
    """Invalid recipe/slot contract, or unknown compute under a FLOPs cap."""


class CapabilityMismatchError(RecipeValidationError):
    """Required source operations are unavailable.

    Capabilities are independent sets, not levels. Also raised when a driver
    receives an update directive for a non-trainable source.
    """


class PluginNotFoundError(LitlError):
    """A requested slot/name is missing; the message lists available plugin names."""


class PluginConflictError(LitlError):
    """A name is already registered and replacement was not explicitly requested."""


class BudgetExhaustedError(LitlError):
    """An operation cannot proceed within a configured compute, step, or time limit.

    Normal LoopDriver termination returns a RunSummary instead of raising this.
    """
