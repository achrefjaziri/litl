"""Persistent content-addressed generation/probe cache with deterministic LRU.

One LoopDriver owns the writer. Entry bytes count toward the cap; the small LRU
index does not. Logical access order is persisted without relying on wall time.
"""

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from litl.core.interfaces import HookSpec, ProbeArtifacts
from litl.core.store import _atomic_write_bytes, _json_text, dumps_plain, loads_plain


@dataclass(frozen=True)
class CachedGeneration:
    """Generation accounting and store references, never Example payloads."""

    example_ids: tuple[str, ...]
    generated_tokens: int = 0
    flops: float | None = None
    metrics: dict[str, float] = field(default_factory=dict)


def make_cache_key(
    *,
    component_type: str,
    cache_version: str,
    canonical_config: dict[str, Any],
    input_hashes: Sequence[str],
    seed: int,
    hook_specs: Sequence[HookSpec] = (),
) -> str:
    """Hash semantic configuration and sorted hook identities, never factories."""
    content = {
        "component_type": component_type,
        "cache_version": cache_version,
        "canonical_config": canonical_config,
        "input_hashes": tuple(input_hashes),
        "seed": seed,
        "hook_specs": sorted(
            (hook.name, hook.version, hook.config_hash) for hook in hook_specs
        ),
    }
    return hashlib.sha256(dumps_plain(content, canonical=True).encode()).hexdigest()


def chain_trajectory_key(
    prev_key: str | None,
    *,
    batch_hash: str,
    learner_config_hash: str,
    cache_version: str = "1",
    seed: int = 0,
    hook_specs: Sequence[HookSpec] = (),
) -> str:
    """Bind a stateful probe to its entire preceding trajectory prefix."""
    return make_cache_key(
        component_type="trajectory",
        cache_version=cache_version,
        canonical_config={
            "previous": prev_key,
            "learner_config_hash": learner_config_hash,
        },
        input_hashes=(batch_hash,),
        seed=seed,
        hook_specs=hook_specs,
    )


class ContentAddressedCache:
    """Atomic entries with an ordered, shared index for both artifact kinds."""

    def __init__(self, root_dir: Path, *, max_cache_gb: float = 10.0) -> None:
        if not math.isfinite(max_cache_gb) or max_cache_gb <= 0:
            raise ValueError("max_cache_gb must be finite and greater than zero")
        # Multiply as integers to avoid overflow for very large finite limits.
        whole = int(max_cache_gb)
        self.max_bytes = whole * 1024**3 + int((max_cache_gb - whole) * 1024**3)
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.root_dir / "index.json"
        self._entries: dict[str, int] = {}
        if self._index_path.exists():
            state = json.loads(self._index_path.read_text())
            if (
                type(state) is not dict
                or state.get("version") != 1
                or type(state.get("entries")) is not list
            ):
                raise ValueError(
                    "Cache index requires version=1 and an ordered entries list"
                )
            for item in state["entries"]:
                if type(item) is not dict:
                    raise ValueError("Invalid cache index entry")
                name, size = item.get("file"), item.get("bytes")
                if (
                    type(name) is not str
                    or Path(name).name != name
                    or not name.endswith(".json")
                    or name == "index.json"
                    or type(size) is not int
                    or size < 0
                    or name in self._entries
                ):
                    raise ValueError(f"Invalid cache index entry: {item!r}")
                actual = (self.root_dir / name).stat().st_size
                if size != actual:
                    raise ValueError(f"Cache entry size mismatch: {name}")
                self._entries[name] = size
            self._evict_to_limit()

    def total_bytes(self) -> int:
        return sum(self._entries.values())

    def entry_count(self) -> int:
        return len(self._entries)

    def get_generation(
        self, key: str, *, is_deterministic: bool = True
    ) -> CachedGeneration | None:
        if not is_deterministic:
            return None
        value = self._get("generation", key)
        return None if value is None else CachedGeneration(**value)

    def put_generation(
        self, key: str, value: CachedGeneration, *, is_deterministic: bool = True
    ) -> None:
        if is_deterministic:
            self._put("generation", key, value)

    def get_probe(
        self, key: str, *, is_deterministic: bool = True
    ) -> ProbeArtifacts | None:
        if not is_deterministic:
            return None
        value = self._get("probe", key)
        return None if value is None else ProbeArtifacts(**value)

    def put_probe(
        self, key: str, value: ProbeArtifacts, *, is_deterministic: bool = True
    ) -> None:
        if is_deterministic:
            self._put("probe", key, value)

    @staticmethod
    def _filename(kind: str, key: str) -> str:
        if type(key) is not str:
            raise TypeError("Cache keys must be strings")
        # Hash again for filenames so any caller key remains safely inside root.
        return f"{kind}-{hashlib.sha256(key.encode()).hexdigest()}.json"

    def _persist_index(self, entries: dict[str, int]) -> None:
        state = {
            "version": 1,
            "entries": [
                {"file": name, "bytes": size} for name, size in entries.items()
            ],
        }
        _atomic_write_bytes(self._index_path, _json_text(state).encode())

    def _get(self, kind: str, key: str) -> dict[str, Any] | None:
        name = self._filename(kind, key)
        if name not in self._entries:
            return None
        data = loads_plain((self.root_dir / name).read_text())
        if type(data) is not dict:
            raise ValueError(f"Cache entry must contain a field mapping: {name}")
        promoted = dict(self._entries)
        size = promoted.pop(name)
        promoted[name] = size
        self._persist_index(promoted)
        self._entries = promoted
        return data

    def _evict_to_limit(
        self, *, reserved: int = 0, replacing: str | None = None
    ) -> None:
        remaining = dict(self._entries)
        removed = []
        if replacing in remaining:
            assert replacing is not None
            remaining.pop(replacing)
            removed.append(replacing)
        total = sum(remaining.values())
        while total + reserved > self.max_bytes and remaining:
            oldest = next(iter(remaining))
            total -= remaining.pop(oldest)
            removed.append(oldest)
        if removed:
            # Commit the view before deletion: interrupted cleanup cannot leave
            # an index pointing at an already deleted file.
            self._persist_index(remaining)
            self._entries = remaining
            for name in removed:
                (self.root_dir / name).unlink()

    def _put(
        self, kind: str, key: str, value: CachedGeneration | ProbeArtifacts
    ) -> None:
        name = self._filename(kind, key)
        expected = CachedGeneration if kind == "generation" else ProbeArtifacts
        if type(value) is not expected:
            raise TypeError(f"{kind} entries require {expected.__name__}")
        data = dumps_plain(
            {item.name: getattr(value, item.name) for item in fields(value)}
        ).encode()
        if len(data) > self.max_bytes:
            return
        # Unindex the old entry before replacing it: a failed/interrupted write
        # becomes a cache miss, never an index pointing at inconsistent bytes.
        self._evict_to_limit(reserved=len(data), replacing=name)
        destination = self.root_dir / name
        committed = False
        try:
            _atomic_write_bytes(destination, data)
            entries = dict(self._entries)
            entries[name] = len(data)
            self._persist_index(entries)
            self._entries = entries
            committed = True
        finally:
            if not committed:
                destination.unlink(missing_ok=True)
