"""Isolated plugin registries with lazy discovery for each slot."""

from enum import StrEnum
from importlib import metadata
from typing import Any

from litl.core.errors import PluginConflictError, PluginNotFoundError


class SlotKind(StrEnum):
    """Plugin slots and their entry-point namespaces."""

    SOURCE = "sources"
    LEARNER = "learners"
    SIGNAL = "signals"
    OPTIMIZER = "optimizers"
    TRAINER = "trainers"
    EVALUATOR = "evaluators"
    ENV = "envs"
    OBSERVER = "observers"

    @property
    def entrypoint_group(self) -> str:
        return f"litl.{self.value}"


class PluginRegistry:
    """Store plugin classes and discover installed plugins only when requested."""

    def __init__(self) -> None:
        self._plugins: dict[SlotKind, dict[str, type[Any]]] = {
            kind: {} for kind in SlotKind
        }
        self._loaded: set[SlotKind] = set()

    def register(
        self, kind: SlotKind, name: str, cls: type[Any], *, override: bool = False
    ) -> None:
        """Register a class, requiring explicit permission to replace a name."""
        if not name.strip():
            raise ValueError("Plugin name must not be empty or whitespace-only")
        plugins = self._plugins[kind]
        if name in plugins and not override:
            existing = plugins[name]
            raise PluginConflictError(
                f"Plugin {name!r} for slot {kind.value!r} is already registered as "
                f"{existing.__module__}.{existing.__qualname__}; "
                "pass override=True to replace it"
            )
        plugins[name] = cls

    def load_entrypoints(self, kind: SlotKind | None = None) -> None:
        """Load each requested group once, marking it loaded only on success."""
        kinds = (kind,) if kind is not None else tuple(SlotKind)
        for slot in kinds:
            if slot in self._loaded:
                continue
            for ep in metadata.entry_points(group=slot.entrypoint_group):
                self.register(slot, ep.name, ep.load(), override=False)
            self._loaded.add(slot)

    def get(self, kind: SlotKind, name: str) -> type[Any]:
        """Return a plugin class or report the available names for its slot."""
        if kind not in self._loaded:
            self.load_entrypoints(kind)
        plugins = self._plugins[kind]
        if name not in plugins:
            available = ", ".join(sorted(plugins)) or "<none>"
            raise PluginNotFoundError(
                f"Plugin {name!r} not found for slot {kind.value!r}. "
                f"Available plugins: {available}"
            )
        return plugins[name]

    def list_plugins(self, kind: SlotKind) -> tuple[str, ...]:
        """Return sorted names after discovering the requested slot."""
        if kind not in self._loaded:
            self.load_entrypoints(kind)
        return tuple(sorted(self._plugins[kind]))


default_registry = PluginRegistry()
