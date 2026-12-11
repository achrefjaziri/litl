"""Prepare the deterministic, local GPT-2 used by the CPU smoke recipe."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import shutil
import tempfile
from pathlib import Path
from types import ModuleType


def _backend(name: str) -> ModuleType:
    if importlib.util.find_spec(name) is None:
        raise RuntimeError(
            f"Preparing the CPU smoke model requires {name}; "
            "run `uv sync --extra torch` or `pip install -e '.[torch]'`."
        )
    # An installed but broken backend must expose its original import failure.
    return importlib.import_module(name)


def prepare_model(output: Path) -> int:
    """Publish a local model atomically, refusing to replace existing files."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(
            f"Model destination already exists: {output}. "
            "Reuse that model or choose a new --out directory."
        )
    torch, transformers, tokenizers = (
        _backend(name) for name in ("torch", "transformers", "tokenizers")
    )
    _backend("safetensors")
    import pyarrow.parquet as pq

    corpus = Path(__file__).resolve().parents[1] / "tests/fixtures/smoke_corpus.parquet"
    rows = pq.read_table(corpus).to_pylist()
    if len(rows) != 200 or any(not isinstance(row.get("text"), str) for row in rows):
        raise ValueError(f"Expected 200 text rows in the smoke corpus: {corpus}")
    vocabulary = {"[PAD]": 0, "[UNK]": 1, "[BOS]": 2}
    words = sorted({word for row in rows for word in row["text"].split()})
    vocabulary.update({word: index + 3 for index, word in enumerate(words)})
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocabulary, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    config = transformers.GPT2Config(
        vocab_size=len(vocabulary),
        n_positions=128,
        n_ctx=128,
        n_embd=192,
        n_layer=2,
        n_head=3,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        bos_token_id=2,
        eos_token_id=None,
        pad_token_id=0,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    previous_threads = torch.get_num_threads()
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        torch.set_num_threads(1)
        transformers.PreTrainedTokenizerFast(
            tokenizer_object=tokenizer,
            pad_token="[PAD]",
            unk_token="[UNK]",
            bos_token="[BOS]",
            model_max_length=128,
        ).save_pretrained(staging)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(8128)
            model = transformers.GPT2LMHeadModel(config)
            parameter_count = int(sum(p.numel() for p in model.parameters()))
            if not 800_000 <= parameter_count <= 1_500_000:
                raise ValueError(
                    f"Expected roughly 1M smoke-model parameters, got {parameter_count}"
                )
            model.save_pretrained(staging, safe_serialization=True)
        if output.exists() or output.is_symlink():
            raise FileExistsError(
                f"Model destination appeared during preparation: {output}"
            )
        staging.rename(output)
    finally:
        try:
            torch.set_num_threads(previous_threads)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    return parameter_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New model directory")
    args = parser.parse_args()
    output = Path(args.out).expanduser().absolute()
    parameter_count = prepare_model(output)
    print(f"Prepared CPU smoke model: {output} ({parameter_count:,} parameters)")


if __name__ == "__main__":
    main()
