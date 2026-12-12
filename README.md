# litl

`litl` is a learner-in-the-loop synthetic-data framework. A YAML recipe connects
generation, learner updates, feedback, and optimization. `LoopDriver` owns
execution, storage, compute accounting, telemetry, and checkpoints.

## Install

From a checkout, with Python 3.11 or newer:

```bash
uv sync                 # Core library and development tools; no ML frameworks
uv sync --extra torch   # Also install Torch, Transformers, and safetensors
```

With pip, use `pip install -e .` for core or `pip install -e '.[torch]'` for HF
execution. The optional `litl[torch]` dependencies load when an HF source or
learner is constructed, or when an HF evaluator runs. CLI help and recipe validation work without them. Core installation
does not run HF models; other extras are currently placeholders.

## Six-slot architecture

| Slot | Responsibility |
| --- | --- |
| Source | Generate examples; optionally condition generation or update weights. |
| Learner | Evaluate examples, probe with rollback, or retain training updates. |
| Signal | Turn learner measurements into a scalar reward and diagnostics. |
| Optimizer | Choose generation requests and return updates referencing example IDs. |
| Trainer | Train a final model from a dataset or RL environment. |
| Evaluator | Measure a model on an evaluation task. |

The search loop uses the first four slots. `hf_perplexity` evaluates saved
checkpoints through `litl eval`; trainer/scaling commands remain later steps. Observers consume events without changing the
run. Slots exchange plain Python, NumPy, or Pydantic values, never framework
tensors. Source capabilities are sets checked against optimizer requirements.

## FLOPs accounting

Generation/forward work is estimated as `2 * N * D`; training as `6 * N * D`,
where `N` is parameter count and `D` is processed tokens. Events report generation,
source training, and learner FLOPs separately. The current HF source counts
completion tokens; long prompt processing is not yet included in its estimate.

`0.0` means known zero work, such as a skipped generator update. `None` means
unknown work and becomes JSON `null`; any unknown slot makes total FLOPs unknown.
Cache hits retain cached FLOPs as logical work for comparable budgets; they do
not measure physical compute performed on the hit. A FLOPs budget rejects unknown compute. Steps, generated tokens, learner updates,
and elapsed seconds are tracked separately.

## Offline CPU smoke

Run from the repository root after installing the Torch extra. Prepare the local
model once; this creates a deterministic two-layer GPT-2 of roughly 1M parameters
and a tokenizer from the committed synthetic corpus, with no network download:

```bash
uv run --extra torch python examples/prepare_smoke_model.py --out /tmp/litl-smoke-model
```

The preparation command refuses to overwrite an existing directory. Reuse the
prepared model on later runs. For a different model directory, pass matching
`--set source.params.model=PATH --set learner.params.model=PATH` to search.

Run four CPU steps, with single-threaded math and offline model loading:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
uv run --extra torch litl search recipes/epigen_smoke.yaml --out /tmp/litl-smoke-run
```

`recipes/epigen_smoke.yaml` links to `examples/epigen_smoke.yaml`; either path
works. A fresh run accepts a missing or empty output directory. Existing files
and nonempty directories are rejected before model construction or writes; choose
a new `--out` or use `--resume`. Expect four JSONL step
events, eight generated examples and logged samples, and committed checkpoints
at steps 2 and 4. Tests require summed four-step execution below 15 seconds and use a
180-second subprocess guard to accommodate startup variability. The CLI currently
has no success summary; inspect
`manifest.json`, `events.jsonl`, `samples.parquet`, and `checkpoints/` in `--out`.

To exercise resume manually, first run into a fresh output directory with
`--set budget.max_steps=2`. Repeat the command with
`--resume /path/to/run/checkpoints/step_000002` and omit that budget override.
Keep the same output directory, seed, and model paths. Only budget changes are
allowed on resume; the initial manifest stays unchanged and continuation details
go to `resume_history.jsonl`. A checkpoint needs its owning run's store shards.

The smoke uses `hf` source/learner, `epiplexity`, and `reinforce`. Its signal sums
evaluation loss drops and reports training-loss AUC separately. The initial empty
replay buffer gives zero reward. Upstream current-plus-replay reward fidelity and
the GPU health gate remain unverified; this run establishes CPU integration.

## HF configuration

Trainable `hf` source and learner slots accept only `dtype: float32`; 16-bit
master weights are unsupported. `optimizer.params.batch_size` controls generation
size, and `loop.probe_steps` controls learner updates. The removed fields
`loop.batch_size` and `learner.params.inner_steps` are rejected. Direct Python
calls to `probe()` and `train_step()` require an explicit positive integer `steps`.

`learner.params.eval_micro_batch` defaults to 32 rows per evaluation forward.
Set it to another positive integer, or YAML `null` to evaluate in one batch.
Evaluation preserves token weighting, example order, and logical FLOPs across
chunks. Failed hooks restore their pre-hook weights and clear stray gradients;
`train_step()` keeps successful earlier updates, while `probe()` rolls back all
updates. Plugin discovery and source snapshot validation publish state only on
success, and REINFORCE rejects duplicate replay IDs.

## Checks

```bash
uv sync --frozen --all-groups
make check
uv run --frozen --extra torch env UV_NO_SYNC=1 make check-torch
```

The core-only CI job checks lint and strict types over all files, then runs tests
that do not require HF execution. The opt-in Torch job (`workflow_dispatch` with
`run_torch_tests=true`) runs the full suite, including offline smoke,
frozen-generator weights, and bit-exact resume checks.

See [FIDELITY](docs/FIDELITY.md) for planned upstream parity and deliberate
framework deviations. See [DESIGN](docs/DESIGN.md), [LADDER](docs/LADDER.md), and
[PROGRESS](docs/PROGRESS.md) for invariants, scope, and verification evidence.

## Learner plans and grouped evaluation

`loop.learner_plan` accepts `persistent` (default), `rollback`, or
`measure_then_persist`. The last plan measures with a rollback probe, then
trains without evaluation or hooks using a distinct deterministic seed. With
`probe_steps: S`, it reports `learner_steps: 2S` and
`persistent_learner_steps: S`. `loop.rollback_optimizer` chooses `carry`
(default) or `fresh`; fresh probe AdamW state never changes persistent moments.
Both settings must remain unchanged on resume. `ProbeMode` and `probe_mode`
have been removed.

Plugins request grouped evaluations through
`GenerationSpec.evals: dict[str, EvalRequest]`. Each request holds nested ID
tuples and may append the generated batch with `include_generated=True`.
Learners return ordered `BatchLoss(loss_sum, n_tokens)` tuples per group;
`.mean` is the token-weighted batch loss, and an empty group is `()`.
Epiplexity sums the token-weighted group loss drops. `StepEvent` v2 records
these groups plus `measure_learner_flops`, `update_learner_flops`, and
`persistent_learner_steps`; combined FLOPs propagate unknown (`None`) values.
Cache and checkpoint records use schema v2. The CPU smoke uses `persistent`.


## Post-hoc perplexity

Evaluate all completed learner checkpoints in a run, a single `step_XXXXXX`, a
`learner/hf` snapshot, or an upstream Hugging Face `save_pretrained` directory:

```bash
uv run --extra torch litl eval runs/smoke --config local_eval.yaml --out eval.jsonl
uv run --extra torch litl eval /path/to/hf-checkpoint --config local_eval.yaml
```

A flat, offline `local_eval.yaml` can contain:

```yaml
dataset_source: local_text
dataset_path: /path/to/heldout.txt
eval_tokens: 10000
seq_len: 512
eval_offset: 0
real_train_tokens: 0
eval_micro_batch: 32
device: cpu
dtype: float32
```

The default evaluator is `--type hf_perplexity`. Repeat `--set eval_offset=...`
to override flat configuration fields. `local_text` accepts UTF-8 lines or `.jsonl`
records with a `text` string; `local_tokens` accepts a JSON integer list or a 1D
integer `.npy` array. The checkpoint's tokenizer is used unless `tokenizer` is set.
Text is tokenized in order without added special tokens or record separators.

For FineWeb, use `dataset_source: fineweb` and omit `dataset_path`. Defaults are
`dataset_name: HuggingFaceFW/fineweb`, `dataset_config: sample-10BT`,
`dataset_split: train`, and `eval_tokens: 1000000`. Set `dataset_revision` to a
pinned dataset commit for reproducible comparisons. FineWeb requires the optional
Hugging Face `datasets` package (for example, run with
`uv run --extra torch --with datasets litl eval ...`); local evaluation does not.

Evaluation consumes exactly `[eval_offset, eval_offset + eval_tokens)` from the
token stream and fails if it is short. Configuration must satisfy
`eval_offset >= real_train_tokens` before any model load or output creation.
Declare real training token counts in the same stream/tokenizer; this guard does
not detect undeclared overlap. Chunks are non-overlapping, at most `seq_len`
tokens, including the final partial chunk. Loss averages next-token targets,
excluding padding and cross-chunk transitions; a singleton tail has no target.
`eval_tokens` counts input tokens, and `perplexity = exp(loss)`. Only float32 is
supported; `eval_micro_batch: null` evaluates all chunks in one forward.

Output is EvalEvent v1 JSONL, ordered by completed checkpoint step. FLOPs and wall
time are copied from training checkpoint state; standalone checkpoints without
run state report step 0, null FLOPs, and 0.0 seconds. `--out` is atomically replaced
after all evaluations succeed; omit it for flushed stdout records. Checkpoint
files are read-only. CPU verification does not imply live FineWeb or GPU results.
