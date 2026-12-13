"""Local JSONL telemetry and atomic, periodically sampled Parquet output."""

import json
import math
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from litl.core.interfaces import EvalEvent, Example, SignalResult, StepEvent
from litl.core.store import (
    _atomic_file,
    _atomic_write_bytes,
    _json_text,
    dumps_plain,
    loads_plain,
)

__all__ = [
    "JsonlObserver",
    "JsonlObserverConfig",
]


class JsonlObserverConfig(BaseModel):
    """Frozen output location and optional positive sample interval.

    sample_log_every=None disables sample writes; extra fields are forbidden.

    Raises:
        pydantic.ValidationError: Fields or the positive interval are invalid.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_dir: Path
    sample_log_every: int | None = Field(default=None, gt=0)


class JsonlObserver:
    """Single-writer, read-only telemetry with flushed schema-versioned JSON lines.

    Every callback closes its files; non-finite JSON numbers fail and None FLOPs
    remain null. StepEvent v2 BatchLoss tuples become ordered arrays of
    loss_sum/n_tokens objects; empty groups remain empty arrays. Split learner
    FLOPs and persistent step counts remain flat event fields. Periodic samples
    and rewind operations use sibling .tmp files
    committed by os.replace. Inputs and random streams are never mutated.
    """

    config_schema: ClassVar[type[BaseModel]] = JsonlObserverConfig

    def __init__(self, run_dir: Path, *, sample_log_every: int | None = None) -> None:
        """Validate output settings without opening persistent file handles.

        Raises:
            pydantic.ValidationError: The directory or sample interval is invalid.
        """
        config = JsonlObserverConfig(run_dir=run_dir, sample_log_every=sample_log_every)
        self.run_dir = config.run_dir
        self.sample_log_every = config.sample_log_every

    def on_run_start(self, manifest: dict[str, Any]) -> None:
        """Create the directory and event file without truncating existing records."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "events.jsonl").touch(exist_ok=True)

    def _append(self, event_type: str, event: StepEvent | EvalEvent) -> None:
        line = _json_text({"event_type": event_type, **asdict(event)}) + "\n"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with (self.run_dir / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(line)
            stream.flush()

    def on_step(self, event: StepEvent) -> None:
        """Append and flush a schema-versioned step line, preserving null FLOPs.

        Raises:
            ValueError: An event contains a non-finite JSON number.
            TypeError: An event contains a value not supported by JSON.
            OSError: Writing the event fails.
        """
        self._append("step", event)

    def on_eval(self, event: EvalEvent) -> None:
        """Append and flush a schema-versioned evaluation line.

        Raises:
            ValueError: An event contains a non-finite JSON number.
            TypeError: An event contains a value not supported by JSON.
            OSError: Writing the event fails.
        """
        self._append("eval", event)

    def on_run_end(self, summary: dict[str, Any]) -> None:
        # Every write is already flushed and closed, including exceptional exits.
        """Complete the lifecycle; all writes are already flushed and closed."""
        pass

    def record_samples(
        self, step: int, examples: Sequence[Example], signal: SignalResult
    ) -> None:
        """Append snapshots when (step + 1) is a configured sample interval multiple.

        Disabled/off-interval calls do not write. The atomic Parquet replacement keeps
        step, ID, provenance, dumps_plain payload, and scalar signal_value per example.
        A nullable UTF-8 text column exposes string payload text without decoding;
        other payloads retain None. signal_value is shared step credit.

        Raises:
            ValueError: step is invalid or a logged signal is non-finite.
            TypeError: A logged payload is unsupported by the plain codec.
            OSError: Reading/writing samples fails; temporary files are cleaned.
        """
        if type(step) is not int or step < 0:
            raise ValueError("Sample step must be a non-negative integer")
        if self.sample_log_every is None or (step + 1) % self.sample_log_every:
            return
        if not math.isfinite(signal.value):
            raise ValueError("Sample signal_value must be finite")
        import pyarrow as pa
        import pyarrow.parquet as pq

        columns: list[tuple[str, pa.DataType]] = [
            ("step", pa.int64()),
            ("example_id", pa.string()),
            ("source", pa.string()),
            ("seed", pa.int64()),
            ("payload", pa.string()),
            ("text", pa.string()),
            ("signal_value", pa.float64()),
        ]
        schema = pa.schema(columns)
        rows = [
            {
                "step": step,
                "example_id": example.id,
                "source": example.provenance.source,
                "seed": example.provenance.seed,
                "payload": dumps_plain(example.payload),
                "text": example.payload.get("text")
                if isinstance(example.payload.get("text"), str)
                else None,
                "signal_value": signal.value,
            }
            for example in examples
        ]
        table = pa.Table.from_pylist(rows, schema=schema)
        destination = self.run_dir / "samples.parquet"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            recorded = pq.read_table(destination)
            if "text" not in recorded.column_names:
                texts: list[str | None] = []
                for encoded in recorded.column("payload").to_pylist():
                    if not isinstance(encoded, str):
                        raise ValueError("Recorded sample payload must be a string")
                    payload = loads_plain(encoded)
                    if not isinstance(payload, dict):
                        raise ValueError("Recorded sample payload must be a mapping")
                    value = payload.get("text")
                    texts.append(value if isinstance(value, str) else None)
                recorded = recorded.add_column(
                    schema.get_field_index("text"),
                    schema.field("text"),
                    pa.array(texts, type=pa.string()),
                )
            table = pa.concat_tables([recorded, table])
        with _atomic_file(destination) as temporary:
            pq.write_table(table, temporary)

    def rewind(self, completed_steps: int) -> None:
        """Drop events and samples with step >= completed_steps for checkpoint resume.

        Each changed file is replaced atomically; this is not a transaction across
        both files. Retained event lines keep their exact bytes. Missing files need
        no action; failed replacements clean their temporary files.

        Raises:
            ValueError: The step count or recorded event JSON/step is invalid.
            OSError: Reading or replacing telemetry fails.
        """
        if type(completed_steps) is not int or completed_steps < 0:
            raise ValueError("completed_steps must be a non-negative integer")
        events = self.run_dir / "events.jsonl"
        if events.exists():
            lines = events.read_bytes().splitlines(keepends=True)
            retained = []
            for line in lines:
                event = json.loads(line)
                if type(event.get("step")) is not int or event["step"] < 0:
                    raise ValueError("Recorded event requires a non-negative step")
                if event["step"] < completed_steps:
                    retained.append(line)
            if len(retained) != len(lines):
                _atomic_write_bytes(events, b"".join(retained))
        samples = self.run_dir / "samples.parquet"
        if samples.exists():
            import pyarrow as pa
            import pyarrow.compute as pc
            import pyarrow.parquet as pq

            table = pq.read_table(samples)
            retained_table = table.filter(
                pc.less(table["step"], pa.scalar(completed_steps))
            )
            if retained_table.num_rows != table.num_rows:
                with _atomic_file(samples) as temporary:
                    pq.write_table(retained_table, temporary)
