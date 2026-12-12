"""Single-writer content-addressed cache with persistent deterministic LRU.

Successful reads/writes promote entries to most-recent position; eviction removes
least-recent entries in persisted logical order, never filesystem/wall-clock order.
Only entry bytes count toward the cap. Generation entries contain IDs/accounting
and source control state, never payload copies; LoopDriver verifies IDs against
the checkpoint-restored store view and replays post_source_state on cache hits.
Cache contents can outlive rollbacks; immutable store shards and trajectory-aware
keys prevent stale reuse. Concurrent writers are unsupported.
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

__all__ = [
    "CachedGeneration",
    "ContentAddressedCache",
    "chain_trajectory_key",
    "make_cache_key",
]


@dataclass(frozen=True)
class CachedGeneration:
    """Generation accounting, store IDs, and post-generation source control state.

    IDs refer to a particular store view; the driver must confirm they still exist
    before reuse. FLOPs None means unknown, while 0.0 means known zero operations.
    post_source_state holds the plain source.state_dict() after generation, allowing
    LoopDriver to replay deterministic stateful source transitions on cache hits via
    load_state_dict(), without duplicating Example payloads or framework weights.
    None supports entries written before state replay existed.
    """

    example_ids: tuple[str, ...]
    generated_tokens: int = 0
    flops: float | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    post_source_state: dict[str, Any] | None = None


def make_cache_key(
    *,
    component_type: str,
    cache_version: str,
    canonical_config: dict[str, Any],
    input_hashes: Sequence[str],
    seed: int,
    hook_specs: Sequence[HookSpec] = (),
) -> str:
    """Hash semantic inputs and sorted hook identities into a SHA-256 hex key.

    Input hash order is significant; hook order is normalized by name/version/config
    hash. Factories are excluded. Include every state/config detail that can alter
    outputs and bump cache_version for changed semantics.

    Raises:
        TypeError: Configuration contains values unsupported by dumps_plain.
    """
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
    """Bind a transition to its full preceding stateful history.

    prev_key=None starts a trajectory. Batch, config, version, seed, and hook
    identity changes invalidate descendants. The driver also uses this function
    for source updates, passing the source config hash as learner_config_hash.

    Returns:
        SHA-256 hex key suitable for the next transition's prev_key.
    """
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
    """Atomic generation/probe entries sharing a persisted LRU index.

    Assumes one writer. Successful gets and puts promote recency; misses and
    nondeterministic bypasses do not. Entry bytes alone count toward max_cache_gb
    (in units of 1024**3 bytes). Oversized entries are not stored. Corrupt entries
    fail loudly instead of silently turning into misses.
    """

    def __init__(
        self,
        root_dir: Path,
        *,
        max_cache_gb: float = 10.0,
        initialize: bool = True,
    ) -> None:
        """Create/open a cache and evict oldest entries to the configured byte cap.

        initialize=False validates existing entries without creating directories
        or evicting data, for resume preflight. Construct normally before cache use.

        Raises:
            ValueError: The cap is nonpositive/non-finite or index sizes/schema are
            invalid.
            FileNotFoundError: An indexed entry is absent.
        """
        if not math.isfinite(max_cache_gb) or max_cache_gb <= 0:
            raise ValueError("max_cache_gb must be finite and greater than zero")
        # Multiply as integers to avoid overflow for very large finite limits.
        whole = int(max_cache_gb)
        self.max_bytes = whole * 1024**3 + int((max_cache_gb - whole) * 1024**3)
        self.root_dir = Path(root_dir)
        if initialize:
            self.root_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.root_dir / "index.json"
        self._entries: dict[str, int] = {}
        if self._index_path.exists():
            state = json.loads(self._index_path.read_text())
            if (
                type(state) is not dict
                or state.get("version") != 2
                or type(state.get("entries")) is not list
            ):
                raise ValueError(
                    "Cache index requires version=2 and an ordered entries list"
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
            if initialize:
                self._evict_to_limit()

    def total_bytes(self) -> int:
        """Return entry bytes, excluding the LRU index and temporary files."""
        return sum(self._entries.values())

    def entry_count(self) -> int:
        """Return the number of indexed generation and probe entries."""
        return len(self._entries)

    def get_generation(
        self, key: str, *, is_deterministic: bool = True
    ) -> CachedGeneration | None:
        """Read and promote generation accounting, IDs, and source control state.

        Returns:
            Cached accounting, or None on a miss or is_deterministic=False.

        Raises:
            TypeError: A key is not a string or decoded fields are incompatible.
            ValueError: Persisted entry data is malformed.
            OSError: Entry/index I/O fails.
        """
        if not is_deterministic:
            return None
        value = self._get("generation", key)
        return None if value is None else CachedGeneration(**value)

    def put_generation(
        self, key: str, value: CachedGeneration, *, is_deterministic: bool = True
    ) -> None:
        """Write accounting, IDs, and control state; bypass nondeterministic sources.

        Entries larger than the cap are not stored. Eviction uses logical LRU order;
        no Example payload may be duplicated in this cache.

        Raises:
            TypeError: The key/value type or a nested codec value is unsupported.
            OSError: Entry/index I/O fails; temporary files are cleaned.
        """
        if is_deterministic:
            self._put("generation", key, value)

    def get_probe(
        self, key: str, *, is_deterministic: bool = True
    ) -> ProbeArtifacts | None:
        """Read and promote detached probe artifacts.

        Returns:
            Artifacts, or None on a miss or is_deterministic=False. A hit cannot
            substitute for a persistent learner's weight transition.

        Raises:
            TypeError: A key is not a string or decoded fields are incompatible.
            ValueError: Persisted entry data is malformed.
            OSError: Entry/index I/O fails.
        """
        if not is_deterministic:
            return None
        value = self._get("probe", key)
        return None if value is None else ProbeArtifacts(**value)

    def put_probe(
        self, key: str, value: ProbeArtifacts, *, is_deterministic: bool = True
    ) -> None:
        """Write detached artifacts and promote them, unless nondeterministic.

        Entries larger than the cap are not stored. Unknown FLOPs remain None.

        Raises:
            TypeError: The key/value type or a nested codec value is unsupported.
            OSError: Entry/index I/O fails; temporary files are cleaned.
        """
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
            "version": 2,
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
