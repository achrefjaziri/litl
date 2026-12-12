"""Deterministic held-out causal perplexity for HF and litl checkpoints."""

from __future__ import annotations

import gc
import importlib.util
import json
import math
import random
import traceback
from collections.abc import Callable, Generator
from contextlib import closing
from pathlib import Path
from typing import Any, ClassVar, Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from litl.core.interfaces import CheckpointRef

__all__ = ["HFPerplexityEvaluator", "HFPerplexityEvaluatorConfig"]


class HFPerplexityEvaluatorConfig(BaseModel):
    """Frozen slice definition; leakage is rejected without loading any backend."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    dataset_source: Literal["fineweb", "local_text", "local_tokens"] = "fineweb"
    dataset_path: str | None = None
    dataset_name: str = "HuggingFaceFW/fineweb"
    dataset_config: str = "sample-10BT"
    dataset_split: str = "train"
    dataset_revision: str | None = None
    tokenizer: str | None = None
    eval_tokens: int = Field(default=1_000_000, gt=0, strict=True)
    seq_len: int = Field(default=512, gt=1, strict=True)
    eval_offset: int = Field(default=0, ge=0, strict=True)
    real_train_tokens: int = Field(default=0, ge=0, strict=True)
    eval_micro_batch: int | None = Field(default=32, gt=0, strict=True)
    device: str = "cpu"
    dtype: Literal["float32"] = "float32"

    @model_validator(mode="after")
    def validate_slice(self) -> Self:
        """Require a local path when needed and an unconditionally held-out slice."""
        if self.eval_offset < self.real_train_tokens:
            raise ValueError(
                "Leakage invariant requires eval_offset >= real_train_tokens "
                f"(got eval_offset={self.eval_offset}, "
                f"real_train_tokens={self.real_train_tokens})"
            )
        if self.dataset_source == "fineweb":
            if self.dataset_path is not None:
                raise ValueError("dataset_path is not supported for fineweb")
        elif self.dataset_path is None or not self.dataset_path.strip():
            raise ValueError("dataset_path is required for local_text/local_tokens")
        return self


class HFPerplexityEvaluator:
    """Score read-only checkpoint weights on a cached, exactly sized token slice.

    Construction and from_config are backend-free. Text records are encoded
    without special tokens or separators. Final partial chunks are retained;
    their padding is never a loss target. Cached chunks contain only Python ints.
    """

    config_schema: ClassVar[type[BaseModel]] = HFPerplexityEvaluatorConfig

    def __init__(self, config: HFPerplexityEvaluatorConfig) -> None:
        self._config = config
        self._cache_key: str | None = None
        self._chunks: tuple[tuple[int, ...], ...] = ()

    @classmethod
    def from_config(cls, params: BaseModel) -> HFPerplexityEvaluator:
        """Construct from validated parameters without touching models or data."""
        if not isinstance(params, HFPerplexityEvaluatorConfig):
            raise TypeError(
                "HFPerplexityEvaluator requires HFPerplexityEvaluatorConfig"
            )
        return cls(params)

    def _texts(self) -> Generator[str, None, None]:
        config = self._config
        if config.dataset_source == "local_text":
            assert config.dataset_path is not None
            path = Path(config.dataset_path)
            with path.open(encoding="utf-8") as stream:
                for number, line in enumerate(stream, 1):
                    if path.suffix.lower() == ".jsonl":
                        record = json.loads(line)
                        if not isinstance(record, dict) or not isinstance(
                            record.get("text"), str
                        ):
                            raise ValueError(f"{path}:{number} requires a text string")
                        yield record["text"]
                    else:
                        yield line.rstrip("\r\n")
            return
        if importlib.util.find_spec("datasets") is None:
            raise ImportError(
                "FineWeb evaluation requires datasets; install datasets or use "
                "dataset_source=local_text/local_tokens"
            )
        from datasets import load_dataset

        dataset = load_dataset(
            config.dataset_name,
            name=config.dataset_config,
            split=config.dataset_split,
            streaming=True,
            revision=config.dataset_revision,
        )
        records = iter(dataset)
        try:
            for record in records:
                if not isinstance(record, dict) or not isinstance(
                    record.get("text"), str
                ):
                    raise ValueError("FineWeb records require a text string")
                yield record["text"]
        finally:
            close = getattr(records, "close", None)
            if close is not None:
                close()

    def _tokens(self, tokenizer: Any) -> Generator[int, None, None]:
        config = self._config
        if config.dataset_source == "local_tokens":
            assert config.dataset_path is not None
            path = Path(config.dataset_path)
            if path.suffix.lower() == ".npy":
                import numpy as np

                with path.open("rb") as stream:
                    array = np.load(stream, allow_pickle=False)
                if not isinstance(array, np.ndarray):
                    array.close()
                    raise ValueError("local_tokens .npy must contain one integer array")
                if array.ndim != 1 or array.dtype.kind not in "iu":
                    raise ValueError("local_tokens .npy must be a 1D integer array")
                yield from (int(token) for token in array)
            else:
                tokens = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(tokens, list) or any(
                    type(token) is not int for token in tokens
                ):
                    raise ValueError("local_tokens JSON must be a list of integer IDs")
                yield from tokens
            return
        with closing(self._texts()) as texts:
            for text in texts:
                yield from tokenizer.encode(text, add_special_tokens=False)

    def _slice(self, tokenizer: Any) -> tuple[tuple[int, ...], ...]:
        from litl.sources.hf import _tokenizer_fingerprint

        key = (
            "local_tokens"
            if self._config.dataset_source == "local_tokens"
            else _tokenizer_fingerprint(tokenizer)
        )
        if self._cache_key == key:
            return self._chunks
        config = self._config
        selected: list[int] = []
        required = config.eval_offset + config.eval_tokens
        seen = 0
        with closing(self._tokens(tokenizer)) as tokens:
            for token in tokens:
                if type(token) is not int or token < 0:
                    raise ValueError(
                        "Evaluation tokens must be nonnegative integer IDs"
                    )
                if seen >= config.eval_offset:
                    selected.append(token)
                seen += 1
                if seen == required:
                    break
        if seen < required:
            raise ValueError(
                f"Evaluation token stream is short: need {required} tokens "
                f"(eval_offset={config.eval_offset} + "
                f"eval_tokens={config.eval_tokens}), "
                f"found {seen}"
            )
        chunks = tuple(
            tuple(selected[start : start + config.seq_len])
            for start in range(0, len(selected), config.seq_len)
        )
        if not any(len(chunk) > 1 for chunk in chunks):
            raise ValueError("Evaluation slice needs at least two tokens for a target")
        self._cache_key, self._chunks = key, chunks
        return chunks

    def _score(
        self, model: Any, chunks: tuple[tuple[int, ...], ...]
    ) -> dict[str, float]:
        # Optional third-party imports: absent in core-only installs; allow these
        # suppressions to be unused when the Torch extra supplies its types.
        import torch  # type: ignore[import-not-found, unused-ignore]
        from torch.nn.functional import cross_entropy  # type: ignore[import-not-found, unused-ignore]

        size = self._config.eval_micro_batch or len(chunks)
        loss_sum, target_count = 0.0, 0
        ids = attention = logits = targets = losses = None
        try:
            for start in range(0, len(chunks), size):
                rows = chunks[start : start + size]
                width = max(map(len, rows))
                if width < 2:
                    continue  # A singleton tail contains no next-token target.
                ids = torch.zeros(
                    (len(rows), width), dtype=torch.long, device=self._config.device
                )
                attention = torch.zeros_like(ids)
                for index, row in enumerate(rows):
                    ids[index, : len(row)] = torch.tensor(row, device=ids.device)
                    attention[index, : len(row)] = 1
                logits = model(
                    input_ids=ids[:, :-1],
                    attention_mask=attention[:, :-1],
                    use_cache=False,
                ).logits
                targets = ids[:, 1:].masked_fill(~attention[:, 1:].bool(), -100)
                losses = cross_entropy(
                    logits.reshape(-1, logits.size(-1)).float(),
                    targets.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                )
                loss_sum += float(losses.sum(dtype=torch.float64))
                target_count += sum(len(row) - 1 for row in rows)
                ids = attention = logits = targets = losses = None
            loss = loss_sum / target_count
            try:
                perplexity = math.exp(loss)
            except OverflowError as exc:
                raise ValueError("Non-finite evaluation perplexity") from exc
            if not math.isfinite(loss) or not math.isfinite(perplexity):
                raise ValueError("Non-finite evaluation loss/perplexity")
            return {
                "loss": loss,
                "perplexity": perplexity,
                "eval_tokens": float(self._config.eval_tokens),
                "num_chunks": float(len(chunks)),
            }
        finally:
            del model, ids, attention, logits, targets, losses

    def evaluate(self, checkpoint: CheckpointRef) -> dict[str, float]:
        """Load, score, and free a model without modifying checkpoint files or RNGs.

        Raises:
            FileNotFoundError: Checkpoint/config/weights/data files are missing.
            ValueError: Checkpoint, token slice, context length, or metrics are invalid.
            ImportError: An optional backend is absent or has a broken installation.
        """
        for dependency in ("torch", "transformers", "safetensors"):
            if importlib.util.find_spec(dependency) is None:
                raise ImportError(
                    f"HFPerplexityEvaluator requires {dependency}; install litl[torch]"
                )
        import numpy as np
        import torch

        # Optional third-party imports: absent in core-only installs; allow these
        # suppressions to be unused when the Torch extra supplies the package.
        from safetensors import SafetensorError  # type: ignore[import-not-found, unused-ignore]
        from safetensors.torch import load_file  # type: ignore[import-not-found, unused-ignore]
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        path = checkpoint.path
        if (path / "learner" / "hf").is_dir():
            path = path / "learner" / "hf"
        if not path.is_dir():
            raise FileNotFoundError(
                f"Evaluation checkpoint directory does not exist: {path}"
            )
        try:
            device = torch.device(self._config.device)
        except RuntimeError as exc:
            raise ValueError(
                f"Invalid evaluator device: {self._config.device!r}"
            ) from exc
        if device.type not in ("cpu", "cuda"):
            raise ValueError("HFPerplexityEvaluator supports cpu or cuda devices")
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable; use device=cpu")
        devices = (
            [device.index if device.index is not None else torch.cuda.current_device()]
            if device.type == "cuda"
            else []
        )
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        # Transformers factories expose heterogeneous, partly untyped model APIs.
        # Keep that third-party boundary local to the evaluator.
        model: Any = None
        tokenizer: Any = None
        weights = None
        try:
            with torch.random.fork_rng(devices=devices), torch.no_grad():
                revision: dict[str, str] = {}
                base = str(path)
                snapshot = (path / "snapshot.json").is_file()
                if snapshot:
                    metadata = json.loads(
                        (path / "snapshot.json").read_text(encoding="utf-8")
                    )
                    if not isinstance(metadata, dict) or metadata.get("version") != 1:
                        raise ValueError(f"Invalid learner snapshot metadata at {path}")
                    saved = metadata.get("config")
                    if not isinstance(saved, dict) or not isinstance(
                        saved.get("model"), str
                    ):
                        raise ValueError(f"Snapshot config requires model at {path}")
                    base = saved["model"]
                    if saved.get("revision") is not None:
                        if not isinstance(saved["revision"], str):
                            raise ValueError("Snapshot revision must be a string")
                        revision = {"revision": saved["revision"]}
                    weight_path = path / "model.safetensors"
                    if not weight_path.is_file():
                        raise FileNotFoundError(
                            f"Snapshot weights are missing: {weight_path}"
                        )
                elif not (path / "config.json").is_file():
                    raise FileNotFoundError(
                        f"Checkpoint requires config.json or snapshot.json: {path}"
                    )
                try:
                    if snapshot:
                        architecture = AutoConfig.from_pretrained(base, **revision)
                        build_model = cast(
                            Callable[..., Any], AutoModelForCausalLM.from_config
                        )
                        model = build_model(architecture, dtype=torch.float32)
                        weights = load_file(path / "model.safetensors", device="cpu")
                        model.load_state_dict(weights, strict=True)
                        weights = None
                    else:
                        model = AutoModelForCausalLM.from_pretrained(
                            path, dtype=torch.float32
                        )
                    if self._config.dataset_source != "local_tokens":
                        load_tokenizer = cast(
                            Callable[..., Any], AutoTokenizer.from_pretrained
                        )
                        tokenizer = load_tokenizer(
                            self._config.tokenizer or base,
                            **(revision if self._config.tokenizer is None else {}),
                        )
                except (OSError, ValueError, RuntimeError, SafetensorError) as exc:
                    raise ValueError(
                        f"Cannot load evaluation checkpoint {path}: {exc}"
                    ) from exc
                chunks = self._slice(tokenizer)
                vocab = model.get_input_embeddings().num_embeddings
                if any(token >= vocab for row in chunks for token in row):
                    raise ValueError(
                        "Evaluation token IDs exceed the checkpoint vocabulary"
                    )
                context = getattr(model.config, "max_position_embeddings", None)
                if context is not None and max(map(len, chunks)) > context:
                    raise ValueError(
                        "Evaluation seq_len exceeds the model context length"
                    )
                model.to(device=device, dtype=torch.float32)
                model.eval()
                return self._score(model, chunks)
        except BaseException as exc:
            # Completed backend frames must not keep model tensors alive on error.
            error: BaseException | None = exc
            while error is not None:
                traceback.clear_frames(error.__traceback__)
                error = error.__cause__
            raise
        finally:
            model = tokenizer = weights = None
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)
            gc.collect()
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
