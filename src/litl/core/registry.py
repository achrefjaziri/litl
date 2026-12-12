"""Isolated plugin registries with lazy discovery for each slot."""

from enum import StrEnum
from importlib import metadata
from typing import Any

from litl.core.errors import PluginConflictError, PluginNotFoundError

__all__ = [
    "PluginRegistry",
    "SlotKind",
    "default_registry",
]


class SlotKind(StrEnum):
    """Public slot identifiers and their installed entry-point namespaces.

    Values are plural registry keys (including envs); entrypoint_group prefixes
    them with litl. Observers retain independent configurations in recipe order.
    """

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
        """Return the installed entry-point group, such as litl.sources."""
        return f"litl.{self.value}"


class PluginRegistry:
    """Isolated class registry with lazy, once-per-slot entry-point discovery.

    Registries never instantiate plugins. get() and list_plugins() may load plugin
    modules; default_registry is the shared process registry. Use a fresh instance
    for isolated tests or application-specific registrations.
    """

    def __init__(self) -> None:
        """Create an empty registry with no discovered entry-point groups."""
        self._plugins: dict[SlotKind, dict[str, type[Any]]] = {
            kind: {} for kind in SlotKind
        }
        self._loaded: set[SlotKind] = set()

    def register(
        self, kind: SlotKind, name: str, cls: type[Any], *, override: bool = False
    ) -> None:
        """Register a class under one slot/name without instantiating it.

        Raises:
            ValueError: The name is empty or whitespace-only.
            PluginConflictError: The name exists and override is False.
        """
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
        """Stage each slot atomically; publish and mark it only on full success.

        Raises:
            PluginConflictError: An entry point collides with a registered name.
            ImportError: A plugin cannot import; other entry-point failures also
                propagate. A failed group retains its prior registrations and
                stays unloaded, allowing retry after the broken entry is repaired.
        """
        kinds = (kind,) if kind is not None else tuple(SlotKind)
        for slot in kinds:
            if slot in self._loaded:
                continue
            staged = dict(self._plugins[slot])
            for ep in metadata.entry_points(group=slot.entrypoint_group):
                cls = ep.load()
                if not ep.name.strip():
                    raise ValueError("Plugin name must not be empty or whitespace-only")
                if ep.name in staged:
                    existing = staged[ep.name]
                    raise PluginConflictError(
                        f"Plugin {ep.name!r} for slot {slot.value!r} is already "
                        f"registered as {existing.__module__}.{existing.__qualname__}"
                    )
                staged[ep.name] = cls
            self._plugins[slot] = staged
            self._loaded.add(slot)

    def get(self, kind: SlotKind, name: str) -> type[Any]:
        """Discover a slot if needed and return the named plugin class.

        Raises:
            PluginNotFoundError: The name is missing; reports sorted available names.
            PluginConflictError: Discovery finds duplicate registrations.
            ImportError: An entry-point module cannot import.
        """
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
        """Discover a slot if needed and return its names in sorted order.

        Raises:
            PluginConflictError: Discovery finds duplicate registrations.
            ImportError: An entry-point module cannot import.
        """
        if kind not in self._loaded:
            self.load_entrypoints(kind)
        return tuple(sorted(self._plugins[kind]))


default_registry = PluginRegistry()
