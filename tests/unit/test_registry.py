"""Step 2 registry behavior with deterministic, isolated plugin discovery."""

import subprocess
import sys
import textwrap
from dataclasses import dataclass
from enum import StrEnum
from importlib import metadata
from typing import Any

import pytest

from litl.core.errors import PluginConflictError, PluginNotFoundError
from litl.core.registry import PluginRegistry, SlotKind, default_registry


class FirstPlugin:
    """An independently registrable plugin class."""


class SecondPlugin:
    """A different plugin class for replacement and collision checks."""


@dataclass
class StubEntryPoint:
    name: str
    cls: type[Any]
    error: Exception | None = None
    load_calls: int = 0

    def load(self) -> type[Any]:
        self.load_calls += 1
        if self.error is not None:
            raise self.error
        return self.cls


Discovery = tuple[dict[str, list[StubEntryPoint]], list[str]]


@pytest.fixture
def discovery(monkeypatch: pytest.MonkeyPatch) -> Discovery:
    groups: dict[str, list[StubEntryPoint]] = {}
    calls: list[str] = []

    def entry_points(*, group: str) -> list[StubEntryPoint]:
        calls.append(group)
        return groups.get(group, [])

    monkeypatch.setattr(metadata, "entry_points", entry_points)
    return groups, calls


def test_slot_kinds_and_entrypoint_groups() -> None:
    expected = {
        "SOURCE": "sources",
        "LEARNER": "learners",
        "SIGNAL": "signals",
        "OPTIMIZER": "optimizers",
        "TRAINER": "trainers",
        "EVALUATOR": "evaluators",
        "ENV": "envs",
        "OBSERVER": "observers",
    }
    assert issubclass(SlotKind, StrEnum)
    assert set(SlotKind.__members__) == set(expected)
    assert len(SlotKind) == 8
    for name, value in expected.items():
        kind = SlotKind[name]
        assert kind.value == value
        assert str(kind) == value
        assert kind.entrypoint_group == f"litl.{value}"


def test_manual_registration_and_sorted_listing(discovery: Discovery) -> None:
    _, calls = discovery
    registry = PluginRegistry()
    registry.register(SlotKind.SOURCE, "zeta", FirstPlugin)
    registry.register(SlotKind.SOURCE, "alpha", SecondPlugin)
    assert calls == []

    assert registry.get(SlotKind.SOURCE, "zeta") is FirstPlugin
    assert registry.get(SlotKind.SOURCE, "alpha") is SecondPlugin
    assert registry.list_plugins(SlotKind.SOURCE) == ("alpha", "zeta")
    assert calls == ["litl.sources"]


def test_registries_and_slots_are_isolated(discovery: Discovery) -> None:
    _, calls = discovery
    first = PluginRegistry()
    second = PluginRegistry()
    assert isinstance(default_registry, PluginRegistry)
    assert first is not second and first is not default_registry
    first.register(SlotKind.SOURCE, "shared", FirstPlugin)
    first.register(SlotKind.SIGNAL, "shared", SecondPlugin)

    assert first.get(SlotKind.SOURCE, "shared") is FirstPlugin
    assert first.get(SlotKind.SIGNAL, "shared") is SecondPlugin
    assert second.list_plugins(SlotKind.SOURCE) == ()
    second.register(SlotKind.SOURCE, "shared", SecondPlugin)
    assert second.get(SlotKind.SOURCE, "shared") is SecondPlugin
    assert first.get(SlotKind.SOURCE, "shared") is FirstPlugin
    assert calls == ["litl.sources", "litl.signals", "litl.sources"]


@pytest.mark.parametrize("override", [False, True])
def test_duplicate_registration_requires_override(
    discovery: Discovery, override: bool
) -> None:
    class ExistingPlugin:
        """A nested class whose qualname differs from its name."""

    registry = PluginRegistry()
    registry.register(SlotKind.SOURCE, "shared", ExistingPlugin)
    if override:
        registry.register(SlotKind.SOURCE, "shared", SecondPlugin, override=True)
        assert registry.get(SlotKind.SOURCE, "shared") is SecondPlugin
    else:
        with pytest.raises(PluginConflictError) as caught:
            registry.register(SlotKind.SOURCE, "shared", SecondPlugin)
        message = str(caught.value)
        assert "shared" in message and "sources" in message
        assert f"{ExistingPlugin.__module__}.{ExistingPlugin.__qualname__}" in message
        assert registry.get(SlotKind.SOURCE, "shared") is ExistingPlugin


def test_registering_the_same_class_twice_conflicts(discovery: Discovery) -> None:
    registry = PluginRegistry()
    registry.register(SlotKind.SOURCE, "shared", FirstPlugin)
    with pytest.raises(PluginConflictError):
        registry.register(SlotKind.SOURCE, "shared", FirstPlugin, override=False)


def test_missing_plugin_lists_sorted_names_for_its_slot(discovery: Discovery) -> None:
    registry = PluginRegistry()
    registry.register(SlotKind.SOURCE, "zeta", FirstPlugin)
    registry.register(SlotKind.SOURCE, "alpha", SecondPlugin)
    registry.register(SlotKind.SIGNAL, "other_slot", FirstPlugin)
    with pytest.raises(PluginNotFoundError) as caught:
        registry.get(SlotKind.SOURCE, "missing")
    message = str(caught.value)
    assert "missing" in message and "sources" in message
    assert "alpha" in message and "zeta" in message
    assert message.index("alpha") < message.index("zeta")
    assert "other_slot" not in message


def test_empty_group_is_loaded_only_once(discovery: Discovery) -> None:
    _, calls = discovery
    registry = PluginRegistry()
    for _ in range(2):
        with pytest.raises(PluginNotFoundError, match="Available plugins: <none>"):
            registry.get(SlotKind.SOURCE, "missing")
        assert registry.list_plugins(SlotKind.SOURCE) == ()
        registry.load_entrypoints(SlotKind.SOURCE)
    assert calls == ["litl.sources"]


@pytest.mark.parametrize("access", ["get", "list", "load"])
def test_entrypoints_load_lazily_per_slot_and_only_once(
    discovery: Discovery, access: str
) -> None:
    groups, calls = discovery
    source = StubEntryPoint("source", FirstPlugin)
    signal = StubEntryPoint("signal", SecondPlugin)
    groups["litl.sources"] = [source]
    groups["litl.signals"] = [signal]
    registry = PluginRegistry()
    assert calls == []
    assert source.load_calls == signal.load_calls == 0

    if access == "get":
        assert registry.get(SlotKind.SOURCE, "source") is FirstPlugin
    elif access == "list":
        assert registry.list_plugins(SlotKind.SOURCE) == ("source",)
    else:
        registry.load_entrypoints(SlotKind.SOURCE)
    registry.load_entrypoints(SlotKind.SOURCE)
    assert registry.get(SlotKind.SOURCE, "source") is FirstPlugin
    assert registry.list_plugins(SlotKind.SOURCE) == ("source",)
    assert calls == ["litl.sources"]
    assert source.load_calls == 1
    assert signal.load_calls == 0

    assert registry.get(SlotKind.SIGNAL, "signal") is SecondPlugin
    assert calls == ["litl.sources", "litl.signals"]
    assert signal.load_calls == 1


def test_load_all_entrypoint_groups_skips_loaded_slots(discovery: Discovery) -> None:
    groups, calls = discovery
    entries = [StubEntryPoint(kind.value, FirstPlugin) for kind in SlotKind]
    for kind, entry in zip(SlotKind, entries, strict=True):
        groups[kind.entrypoint_group] = [entry]
    registry = PluginRegistry()
    registry.load_entrypoints(SlotKind.SIGNAL)
    registry.load_entrypoints()
    registry.load_entrypoints()
    assert len(calls) == len(SlotKind)
    assert set(calls) == {kind.entrypoint_group for kind in SlotKind}
    for kind, entry in zip(SlotKind, entries, strict=True):
        assert registry.get(kind, kind.value) is FirstPlugin
        assert entry.load_calls == 1


@pytest.mark.parametrize("pre_registered", [False, True])
def test_entrypoint_collisions_raise_and_leave_group_unloaded(
    discovery: Discovery, pre_registered: bool
) -> None:
    groups, calls = discovery
    existing = StubEntryPoint("shared", FirstPlugin)
    conflict = StubEntryPoint("shared", SecondPlugin)
    registry = PluginRegistry()
    if pre_registered:
        registry.register(SlotKind.SOURCE, "shared", FirstPlugin)
        groups["litl.sources"] = [conflict]
    else:
        groups["litl.sources"] = [existing, conflict]

    with pytest.raises(PluginConflictError) as caught:
        registry.load_entrypoints(SlotKind.SOURCE)
    assert f"{FirstPlugin.__module__}.{FirstPlugin.__qualname__}" in str(caught.value)
    assert conflict.load_calls == 1

    assert SlotKind.SOURCE not in registry._loaded
    assert registry._plugins[SlotKind.SOURCE] == (
        {"shared": FirstPlugin} if pre_registered else {}
    )
    # Repair only the conflicting entry; the earlier valid entry remains discoverable.
    conflict.name = "repaired"
    assert registry.get(SlotKind.SOURCE, "shared") is FirstPlugin
    assert registry.get(SlotKind.SOURCE, "repaired") is SecondPlugin
    assert calls == ["litl.sources", "litl.sources"]


@pytest.mark.parametrize("error_type", [ImportError, RuntimeError])
def test_entrypoint_load_errors_propagate_and_allow_retry(
    discovery: Discovery, error_type: type[Exception]
) -> None:
    groups, calls = discovery
    error = error_type("broken plugin")
    broken = StubEntryPoint("broken", FirstPlugin, error=error)
    groups["litl.signals"] = [broken]
    registry = PluginRegistry()
    registry.load_entrypoints(SlotKind.SOURCE)
    for attempt in range(1, 3):
        with pytest.raises(error_type) as caught:
            registry.get(SlotKind.SIGNAL, "broken")
        assert caught.value is error
        assert broken.load_calls == attempt
        assert registry.list_plugins(SlotKind.SOURCE) == ()

    broken.error = None
    assert registry.get(SlotKind.SIGNAL, "broken") is FirstPlugin
    assert registry.list_plugins(SlotKind.SIGNAL) == ("broken",)
    assert broken.load_calls == 3
    assert calls == ["litl.sources", "litl.signals", "litl.signals", "litl.signals"]


@pytest.mark.parametrize("error_type", [ImportError, RuntimeError])
def test_group_stays_unloaded_when_a_later_entrypoint_fails(
    discovery: Discovery,
    error_type: type[Exception],
) -> None:
    groups, calls = discovery
    first = StubEntryPoint("first", FirstPlugin)
    later = StubEntryPoint("later", SecondPlugin, error=error_type("later failure"))
    groups["litl.sources"] = [first, later]
    registry = PluginRegistry()
    registry.register(SlotKind.SIGNAL, "unrelated", FirstPlugin)
    registry.load_entrypoints(SlotKind.SIGNAL)
    with pytest.raises(error_type, match="later failure"):
        registry.load_entrypoints(SlotKind.SOURCE)
    assert first.load_calls == later.load_calls == 1

    assert registry._plugins[SlotKind.SOURCE] == {}
    assert SlotKind.SOURCE not in registry._loaded
    assert registry.get(SlotKind.SIGNAL, "unrelated") is FirstPlugin
    assert SlotKind.SIGNAL in registry._loaded
    later.error = None
    assert registry.get(SlotKind.SOURCE, "later") is SecondPlugin
    assert registry.get(SlotKind.SOURCE, "first") is FirstPlugin
    assert calls == ["litl.signals", "litl.sources", "litl.sources"]
    assert first.load_calls == later.load_calls == 2


@pytest.mark.parametrize("name", ["", " ", "\t", "\n", " \t\n"])
@pytest.mark.parametrize("override", [False, True])
def test_blank_plugin_names_are_rejected(
    discovery: Discovery, name: str, override: bool
) -> None:
    _, calls = discovery
    registry = PluginRegistry()
    with pytest.raises(ValueError, match="name"):
        registry.register(SlotKind.SOURCE, name, FirstPlugin, override=override)
    assert calls == []
    assert registry.list_plugins(SlotKind.SOURCE) == ()


def test_import_does_not_load_torch_or_discover_entrypoints() -> None:
    code = textwrap.dedent(
        """
        import sys
        from importlib import metadata

        def unexpected_discovery(*, group):
            raise AssertionError(f"Entry-point discovery during import: {group}")

        metadata.entry_points = unexpected_discovery
        assert "torch" not in sys.modules
        import litl.core.registry
        assert "torch" not in sys.modules
        assert isinstance(
            litl.core.registry.default_registry, litl.core.registry.PluginRegistry
        )
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
