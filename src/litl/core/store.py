"""Single-writer Parquet storage and a strict plain-value JSON codec.

LoopDriver owns store reads/writes. Immutable shards survive checkpoint index
rollbacks; the index is authoritative, so reopening never resurrects discarded
future rows. Cache generations contain IDs/accounting and source control state,
never payload copies. Persisted payloads and control state must round-trip through
dumps_plain/loads_plain: convert Pydantic models to plain containers, exclude
object-containing NumPy dtypes, and define enums in importable modules, not __main__.
This store does not lock concurrent writers or garbage-collect old shards.
Underscored atomic/codec helpers are internal shared implementation details.
"""

import base64
import importlib
import json
import math
import os
import struct
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from litl.core.interfaces import (
    BatchLoss,
    EvalRequest,
    Example,
    Provenance,
    SamplingParams,
)

__all__ = [
    "ExampleStore",
    "dumps_plain",
    "loads_plain",
]


def _dtype_state(dtype: np.dtype[Any]) -> dict[str, Any]:
    if dtype.hasobject:
        raise TypeError("Object-containing NumPy dtypes cannot be stored")
    state: dict[str, Any] = {
        "metadata": None if dtype.metadata is None else dict(dtype.metadata)
    }
    if dtype.fields is not None:
        state.update(
            fields=[
                [
                    name,
                    _dtype_state(info[0]),
                    info[1],
                    info[2] if len(info) > 2 else None,
                ]
                for name in dtype.names or ()
                for info in (dtype.fields[name],)
            ],
            itemsize=dtype.itemsize,
            aligned=dtype.isalignedstruct,
        )
    elif dtype.subdtype is not None:
        base, shape = dtype.subdtype
        state.update(base=_dtype_state(base), shape=shape)
    else:
        state["str"] = dtype.str
    return state


def _restore_dtype(state: dict[str, Any]) -> np.dtype[Any]:
    if "fields" in state:
        entries = state["fields"]
        dtype = np.dtype(
            {
                "names": [entry[0] for entry in entries],
                "formats": [_restore_dtype(entry[1]) for entry in entries],
                "offsets": [entry[2] for entry in entries],
                "titles": [entry[3] for entry in entries],
                "itemsize": state["itemsize"],
            },
            align=state["aligned"],
        )
    elif "base" in state:
        dtype = np.dtype((_restore_dtype(state["base"]), tuple(state["shape"])))
    else:
        dtype = np.dtype(state["str"])
    if dtype.hasobject:
        raise TypeError("Object-containing NumPy dtypes cannot be restored")
    if state["metadata"] is not None:
        dtype = np.dtype(dtype, metadata=state["metadata"])
    return dtype


def _encode_plain(value: Any, *, canonical: bool) -> Any:
    # Exact type checks intentionally reject arbitrary subclasses and records.
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        return {"type": "float", "bits": struct.pack(">d", value).hex()}
    if type(value) is complex:
        return {
            "type": "complex",
            "bits": struct.pack(">dd", value.real, value.imag).hex(),
        }
    if type(value) is BatchLoss:
        return {
            "type": "batch_loss",
            "loss_sum": _encode_plain(value.loss_sum, canonical=canonical),
            "n_tokens": value.n_tokens,
        }
    if type(value) is EvalRequest:
        return {
            "type": "eval_request",
            "batches": _encode_plain(value.batches, canonical=canonical),
            "include_generated": value.include_generated,
        }
    if isinstance(value, Enum):
        cls = type(value)
        if cls.__module__ == "__main__":
            raise TypeError(
                "Persisted enums must be defined in an importable module, "
                f"not __main__: {cls.__qualname__}"
            )
        if "<locals>" in cls.__qualname__ or value.name is None:
            raise TypeError(
                f"Enum must have an importable class and named member: {cls}"
            )
        return {
            "type": "enum",
            "module": cls.__module__,
            "qualname": cls.__qualname__,
            "name": value.name,
        }
    if type(value) is type(Path()):
        return {"type": "path", "value": str(value)}
    if type(value) is bytes:
        return {"type": "bytes", "data": base64.b64encode(value).decode("ascii")}
    if isinstance(value, np.generic):
        return {
            "type": "npscalar",
            "dtype": _encode_plain(_dtype_state(value.dtype), canonical=canonical),
            "data": base64.b64encode(value.tobytes()).decode("ascii"),
        }
    if type(value) is np.ndarray:
        return {
            "type": "ndarray",
            "dtype": _encode_plain(_dtype_state(value.dtype), canonical=canonical),
            "shape": list(value.shape),
            "data": base64.b64encode(value.tobytes(order="C")).decode("ascii"),
        }
    if type(value) is dict:
        pairs = [
            [
                _encode_plain(key, canonical=canonical),
                _encode_plain(item, canonical=canonical),
            ]
            for key, item in value.items()
        ]
        if canonical:
            pairs.sort(key=lambda pair: _json_text(pair[0]))
        return {"type": "dict", "items": pairs}
    if type(value) in (list, tuple, set, frozenset):
        items = [_encode_plain(item, canonical=canonical) for item in value]
        if type(value) in (set, frozenset):
            items.sort(key=_json_text)
        return {"type": type(value).__name__, "items": items}
    raise TypeError(
        f"Unsupported plain-value codec type: {type(value).__module__}."
        f"{type(value).__qualname__}; use plain Python values, Path, bytes, Enum, "
        "or a NumPy scalar/ndarray without object references"
    )


def _decode_plain(value: Any) -> Any:
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is not dict or "type" not in value:
        raise ValueError("Invalid tagged plain-value JSON")
    kind = value["type"]
    if kind == "batch_loss":
        return BatchLoss(_decode_plain(value["loss_sum"]), value["n_tokens"])
    if kind == "eval_request":
        return EvalRequest(_decode_plain(value["batches"]), value["include_generated"])
    if kind == "float":
        return struct.unpack(">d", bytes.fromhex(value["bits"]))[0]
    if kind == "complex":
        return complex(*struct.unpack(">dd", bytes.fromhex(value["bits"])))
    if kind == "path":
        return Path(value["value"])
    if kind == "bytes":
        return base64.b64decode(value["data"], validate=True)
    if kind == "enum":
        cls: Any = importlib.import_module(value["module"])
        for part in value["qualname"].split("."):
            cls = getattr(cls, part)
        if not isinstance(cls, type) or not issubclass(cls, Enum):
            raise TypeError("Stored Enum reference does not identify an Enum class")
        return cls[value["name"]]
    if kind == "npscalar":
        dtype = _restore_dtype(_decode_plain(value["dtype"]))
        raw = base64.b64decode(value["data"], validate=True)
        if len(raw) != dtype.itemsize:
            raise ValueError("Stored NumPy scalar byte length does not match dtype")
        return np.ndarray((), dtype=dtype, buffer=bytearray(raw))[()]
    if kind == "ndarray":
        dtype = _restore_dtype(_decode_plain(value["dtype"]))
        shape = value["shape"]
        if type(shape) is not list or any(type(n) is not int or n < 0 for n in shape):
            raise ValueError("Invalid ndarray shape in stored JSON")
        raw = base64.b64decode(value["data"], validate=True)
        if len(raw) != math.prod(shape) * dtype.itemsize:
            raise ValueError(
                "Stored ndarray byte length does not match dtype and shape"
            )
        # A bytearray owns independent writable storage and preserves padding bits.
        return np.ndarray(tuple(shape), dtype=dtype, buffer=bytearray(raw))
    if kind == "dict":
        return {_decode_plain(key): _decode_plain(item) for key, item in value["items"]}
    if kind in ("list", "tuple", "set", "frozenset"):
        items = [_decode_plain(item) for item in value["items"]]
        return {"list": list, "tuple": tuple, "set": set, "frozenset": frozenset}[kind](
            items
        )
    raise ValueError(f"Unknown plain-value JSON tag: {kind!r}")


def _json_text(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")
    )


def dumps_plain(value: Any, *, canonical: bool = False) -> str:
    """Encode detached values as tagged JSON without coercion or pickle.

    Preserves Python float/complex bits and NumPy scalar/array dtype, shape, and
    raw bytes, including non-finite bit patterns. Supports plain containers,
    Path, bytes, BatchLoss, EvalRequest, and named Enum members defined in
    importable modules, not __main__.
    Persisted values must round-trip through dumps_plain/loads_plain: convert
    Pydantic models to plain containers and avoid object-containing dtypes in both
    NumPy arrays and scalars. User dictionaries cannot collide with codec tags.

    Args:
        value: Supported plain value; framework objects are forbidden.
        canonical: Sort mapping keys recursively for stable content hashing.

    Returns:
        Strict JSON text, with numeric bits encoded rather than JSON NaN literals.

    Raises:
        TypeError: An object type, NumPy object dtype, or Enum is unsupported.
    """
    return _json_text(_encode_plain(value, canonical=canonical))


def loads_plain(data: str) -> Any:
    """Decode trusted local JSON produced by dumps_plain without losing bits.

    Enum references import their defining modules, so this is not an untrusted
    input format. Unsupported or corrupt records fail rather than being coerced.

    Raises:
        ValueError: JSON, tags, shapes, or encoded byte lengths are invalid.
        TypeError: A dtype contains objects or an Enum reference is not an Enum.
        ImportError: A stored Enum's module is unavailable.
    """
    return _decode_plain(json.loads(data))


@contextmanager
def _atomic_file(destination: Path) -> Iterator[Path]:
    """Commit a closed temporary file beside its destination; always clean up."""
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        yield temporary
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_bytes(destination: Path, data: bytes) -> None:
    with _atomic_file(destination) as temporary:
        temporary.write_bytes(data)


class ExampleStore:
    """Single-writer immutable shards with an atomic ID-to-row index.

    LoopDriver alone resolves IDs and persists batches. Restoring an index changes
    the visible view without rewriting/deleting shards, preserving older checkpoint
    references. Payloads live here; generation caches retain IDs/accounting and
    source control state. Shard files must never change in place: get_by_ids keeps
    Parquet row lists in a bounded 32-shard read LRU. Returned payloads are decoded
    independently, so caller mutations do not alter cached rows. File/index failures
    propagate; concurrent writers are unsupported.
    """

    def __init__(self, root_dir: Path, *, initialize: bool = True) -> None:
        """Create/open root_dir and validate the persisted index if present.

        initialize=False validates an existing view without creating directories,
        for resume preflight. Construct normally before running storage operations.

        Raises:
            ValueError: The index schema or a shard location is invalid.
            FileNotFoundError: An indexed shard is absent.
        """
        self.root_dir = Path(root_dir)
        if initialize:
            self.root_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.root_dir / "index.json"
        self._index: dict[str, tuple[str, int]] = {}
        self._shard_cache: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
        if self._index_path.exists():
            self._index = self._validate_state(json.loads(self._index_path.read_text()))

    def __len__(self) -> int:
        """Return the number of IDs visible in the current index view."""
        return len(self._index)

    def has_id(self, example_id: str) -> bool:
        """Check the current index only, without reading payloads or orphaned shards."""
        return example_id in self._index

    def put_batch(self, examples: Sequence[Example]) -> tuple[str, ...]:
        """Persist a batch atomically and return IDs in input order.

        An empty batch is a no-op. Each successful write creates an immutable shard;
        a failed index commit removes its new shard. Existing payloads are not copied.

        Raises:
            TypeError: An ID is not a string or a payload is unsupported by the codec.
            ValueError: IDs repeat within the batch or already exist in the view.
            OSError: Shard/index I/O fails; the failure is not suppressed.
        """
        if not examples:
            return ()
        ids = tuple(example.id for example in examples)
        seen: set[str] = set()
        duplicates: set[str] = set()
        for example_id in ids:
            if type(example_id) is not str:
                raise TypeError("Example.id must be a string")
            if example_id in seen or example_id in self._index:
                duplicates.add(example_id)
            seen.add(example_id)
        if duplicates:
            raise ValueError(f"Duplicate example IDs: {sorted(duplicates)!r}")
        rows = [self._encode_example(example) for example in examples]
        import pyarrow as pa
        import pyarrow.parquet as pq

        columns: list[tuple[str, pa.DataType]] = [
            ("id", pa.string()),
            ("source", pa.string()),
            ("seed", pa.int64()),
            ("temperature", pa.float64()),
            ("top_p", pa.float64()),
            ("top_k", pa.int64()),
            ("payload", pa.string()),
            ("metadata", pa.string()),
            ("provenance_metadata", pa.string()),
        ]
        table = pa.Table.from_pylist(rows, schema=pa.schema(columns))
        shard = self.root_dir / f"shard-{uuid4().hex}.parquet"
        new_index = dict(self._index)
        new_index.update(
            {example_id: (shard.name, row) for row, example_id in enumerate(ids)}
        )
        committed = False
        try:
            with _atomic_file(shard) as temporary:
                pq.write_table(table, temporary)
            self._persist_index(new_index)
            self._index = new_index
            committed = True
        finally:
            if not committed:
                shard.unlink(missing_ok=True)
        return ids

    def get_by_ids(self, ids: Sequence[str]) -> tuple[Example, ...]:
        """Read examples in requested order, preserving repeated IDs.

        LoopDriver owns this lookup; plugins receive resolved examples or plain IDs.
        An empty request returns an empty tuple. Recent immutable shards are served
        from a 32-shard LRU; a miss reads the full shard. Each returned example has
        independently decoded payload and metadata, including repeated IDs.

        Raises:
            KeyError: Any requested ID is missing from the current view.
            ValueError: An indexed row's ID or encoded contents are inconsistent.
            OSError: A referenced shard cannot be read.
        """
        missing = sorted(set(ids) - self._index.keys())
        if missing:
            raise KeyError(f"Missing example IDs: {missing!r}")
        if not ids:
            return ()
        import pyarrow.parquet as pq

        shards: dict[str, list[dict[str, Any]]] = {}
        for name in dict.fromkeys(self._index[example_id][0] for example_id in ids):
            if name not in self._shard_cache:
                self._shard_cache[name] = pq.read_table(
                    self.root_dir / name
                ).to_pylist()
                if len(self._shard_cache) > 32:
                    self._shard_cache.popitem(last=False)
            self._shard_cache.move_to_end(name)
            shards[name] = self._shard_cache[name]
        result = []
        for example_id in ids:
            name, row = self._index[example_id]
            data = shards[name][row]
            if data["id"] != example_id:
                raise ValueError(
                    f"Store index points to the wrong row for {example_id!r}"
                )
            result.append(self._decode_example(data))
        return tuple(result)

    def state_dict(self) -> dict[str, Any]:
        """Return an independent JSON-safe index checkpoint, without payload copies.

        The referenced immutable shards must remain available for restoration.
        """
        return self._index_state(self._index)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Atomically replace the visible index without modifying immutable shards.

        Discarded future shards remain on disk but are invisible; reopening uses only
        the restored index. Validation completes before the view is changed.
        Cached immutable rows remain valid; lookups always follow the restored index.

        Raises:
            ValueError: The state schema or a shard location is invalid.
            FileNotFoundError: A referenced shard is absent.
            OSError: Persisting the restored index fails.
        """
        index = self._validate_state(state)
        self._persist_index(index)
        self._index = index

    @staticmethod
    def _index_state(index: dict[str, tuple[str, int]]) -> dict[str, Any]:
        return {
            "version": 1,
            "ids": {
                key: {"shard": shard, "row": row} for key, (shard, row) in index.items()
            },
        }

    def _persist_index(self, index: dict[str, tuple[str, int]]) -> None:
        _atomic_write_bytes(
            self._index_path, _json_text(self._index_state(index)).encode()
        )

    def _validate_state(self, state: dict[str, Any]) -> dict[str, tuple[str, int]]:
        if (
            type(state) is not dict
            or state.get("version") != 1
            or type(state.get("ids")) is not dict
        ):
            raise ValueError("ExampleStore state requires version=1 and an ids mapping")
        index: dict[str, tuple[str, int]] = {}
        for example_id, location in state["ids"].items():
            if type(example_id) is not str or type(location) is not dict:
                raise ValueError(
                    "Store index requires string IDs and location mappings"
                )
            shard, row = location.get("shard"), location.get("row")
            if (
                type(shard) is not str
                or Path(shard).name != shard
                or not shard.endswith(".parquet")
                or type(row) is not int
                or row < 0
            ):
                raise ValueError(f"Invalid store index location for {example_id!r}")
            if not (self.root_dir / shard).is_file():
                raise FileNotFoundError(
                    f"Missing store shard for {example_id!r}: {shard}"
                )
            index[example_id] = (shard, row)
        return index

    @staticmethod
    def _encode_example(example: Example) -> dict[str, Any]:
        params = example.provenance.sampling_params
        return {
            "id": example.id,
            "source": example.provenance.source,
            "seed": example.provenance.seed,
            "temperature": params.temperature if params is not None else None,
            "top_p": params.top_p if params is not None else None,
            "top_k": params.top_k if params is not None else None,
            "payload": dumps_plain(example.payload),
            "metadata": dumps_plain(example.metadata),
            "provenance_metadata": dumps_plain(example.provenance.metadata),
        }

    @staticmethod
    def _decode_example(row: dict[str, Any]) -> Example:
        sampling = (row["temperature"], row["top_p"], row["top_k"])
        if any(value is None for value in sampling) and not all(
            value is None for value in sampling
        ):
            raise ValueError("Store row has partially null SamplingParams")
        return Example(
            id=row["id"],
            payload=loads_plain(row["payload"]),
            provenance=Provenance(
                source=row["source"],
                seed=row["seed"],
                sampling_params=None
                if sampling[0] is None
                else SamplingParams(*sampling),
                metadata=loads_plain(row["provenance_metadata"]),
            ),
            metadata=loads_plain(row["metadata"]),
        )
