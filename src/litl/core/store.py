"""Atomic Parquet example storage and a strict, shared plain-value JSON codec.

Stores have one writer, owned by LoopDriver. Immutable shards may outlive the
current index so older checkpoints remain restorable. The index is authoritative;
reopening never resurrects rows from a discarded checkpoint future.
"""

import base64
import importlib
import json
import math
import os
import struct
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from litl.core.interfaces import Example, Provenance, SamplingParams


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
    if isinstance(value, Enum):
        cls = type(value)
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
    """Encode supported values without coercion or arbitrary object serialization.

    Dicts are tagged too, so user keys can never collide with codec tags.
    Canonical mode sorts mapping keys recursively for content-addressed hashing.
    Enum classes must remain importable when reading trusted local artifacts.
    """
    return _json_text(_encode_plain(value, canonical=canonical))


def loads_plain(data: str) -> Any:
    """Decode an artifact written by dumps_plain; malformed data fails loudly."""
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
    """Immutable Parquet shards and an atomically persisted ID-to-row index."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.root_dir / "index.json"
        self._index: dict[str, tuple[str, int]] = {}
        if self._index_path.exists():
            self._index = self._validate_state(json.loads(self._index_path.read_text()))

    def __len__(self) -> int:
        return len(self._index)

    def has_id(self, example_id: str) -> bool:
        return example_id in self._index

    def put_batch(self, examples: Sequence[Example]) -> tuple[str, ...]:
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
        missing = sorted(set(ids) - self._index.keys())
        if missing:
            raise KeyError(f"Missing example IDs: {missing!r}")
        if not ids:
            return ()
        import pyarrow.parquet as pq

        shards = {
            name: pq.read_table(self.root_dir / name).to_pylist()
            for name in dict.fromkeys(self._index[example_id][0] for example_id in ids)
        }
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
        """Return an independent JSON-compatible checkpoint of the current view."""
        return self._index_state(self._index)

    def load_state_dict(self, state: dict[str, Any]) -> None:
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
