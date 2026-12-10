"""Local JSONL telemetry and atomic, periodically sampled Parquet output."""

import json
import math
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from litl.core.interfaces import EvalEvent, Example, SignalResult, StepEvent
from litl.core.store import _atomic_file, _atomic_write_bytes, _json_text, dumps_plain


class JsonlObserverConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_dir: Path
    sample_log_every: int | None = Field(default=None, gt=0)


class JsonlObserver:
    """Append complete, flushed event lines; keep no open file across callbacks."""

    config_schema: ClassVar[type[BaseModel]] = JsonlObserverConfig

    def __init__(self, run_dir: Path, *, sample_log_every: int | None = None) -> None:
        config = JsonlObserverConfig(run_dir=run_dir, sample_log_every=sample_log_every)
        self.run_dir = config.run_dir
        self.sample_log_every = config.sample_log_every

    def on_run_start(self, manifest: dict[str, Any]) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "events.jsonl").touch(exist_ok=True)

    def _append(self, event_type: str, event: StepEvent | EvalEvent) -> None:
        line = _json_text({"event_type": event_type, **asdict(event)}) + "\n"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with (self.run_dir / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(line)
            stream.flush()

    def on_step(self, event: StepEvent) -> None:
        self._append("step", event)

    def on_eval(self, event: EvalEvent) -> None:
        self._append("eval", event)

    def on_run_end(self, summary: dict[str, Any]) -> None:
        # Every write is already flushed and closed, including exceptional exits.
        pass

    def record_samples(
        self, step: int, examples: Sequence[Example], signal: SignalResult
    ) -> None:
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
                "signal_value": signal.value,
            }
            for example in examples
        ]
        table = pa.Table.from_pylist(rows, schema=schema)
        destination = self.run_dir / "samples.parquet"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            table = pa.concat_tables([pq.read_table(destination), table])
        with _atomic_file(destination) as temporary:
            pq.write_table(table, temporary)

    def rewind(self, completed_steps: int) -> None:
        """Discard abandoned future records while retaining earlier event bytes."""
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
