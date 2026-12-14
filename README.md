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
does not run HF models. The `vllm`, `distilabel`, and `datadreamer` extras are
dependency placeholders: their source adapters are included, but a compatible
backend must be installed separately (see below).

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

## External generation sources

`vllm`, `distilabel`, and `datadreamer` provide `{CONDITIONABLE}` sources under
`litl.sources`. Their schemas validate without importing backend packages or user
factories. They work with existing learners, signals, optimizers and `litl search`;
they do not add a trainer, CLI command, or recipe.

For `vllm`, configure a model path/identifier and its actual parameter count:

```yaml
source:
  type: vllm
  params:
    model: /models/generator
    model_num_parameters: 124000000
    max_new_tokens: 128
    prompt_template: "{prompt}"
    sampling_params: {temperature: 1.0, top_p: 1.0, top_k: 0}
```

Conditioning accepts `prompt`, `temperature`, `top_p`, and `top_k`. Generated
examples contain completion text; provenance records the effective policy and
model identity. Token counts come from completion token IDs, excluding prompts.
Install a vLLM release compatible with your device and Torch stack separately.

`distilabel` requires `pipeline_factory: my_module:build_pipeline`; the callable
receives `(spec, seed)` and returns a pipeline with `run(use_cache=False)`.
Every leaf and dataset split contributes rows. `datadreamer` requires
`workflow_factory: my_module:run_workflow` and `output_dir: /path/to/workspaces`;
the callable receives `(spec, seed)` inside a DataDreamer context and returns
exported rows. Factories receive a copied request and must export exactly `spec.n`
rows with nonblank `text` and measured integer `generated_tokens >= 0`.
Conditioning and optional exported `metadata` use finite JSON-compatible values.

Both pipeline adapters accept `model_num_parameters`, defaulting to `null` for
unknown FLOPs. Set it only when one parameter count describes all exported model
work; then generation FLOPs are `2 * N * D`. vLLM and DataDreamer declare
nondeterministic execution. Distilabel also defaults to false; set
`is_deterministic: true` only for a reproducible pipeline. All adapters preserve
caller Python, NumPy and already-loaded Torch RNGs; this does not guarantee
determinism in backend workers. DataDreamer workspaces are separated by config,
seed and conditioning, and remain SDK-owned files even if export validation fails.

Installed SDK signatures were checked against Distilabel **1.5.3** and DataDreamer
**0.46.0**. DataDreamer's `datadreamer-dev` wheel does not declare its dependencies;
follow its [pinned setup requirements](https://github.com/datadreamer-dev/DataDreamer/blob/4d232497a17b4e5f7392c1b06e2f8a7ad289ecd4/src/requirements.txt)
in a separate environment. Those requirements include datasets `<4` and
Transformers `<4.50`, conflicting with this repository's locked Torch environment.
Do not assume `pip install 'litl[datadreamer]'` installs a working SDK. Offline
tests cover adapter contracts and real SDK export/context shapes; live GPU/model
execution remains dependent on the selected backend and factory.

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

`StepEvent.wall_clock_seconds` starts just before `optimizer.ask()` and ends
after the source update and trajectory bookkeeping. It includes generation,
store/cache work, learner work, and signal computation, but excludes observer
callbacks, sample writes, and checkpoint writes. Budget wall time is different:
it adds the restored offset to the larger of elapsed monotonic time since tracker
creation/restoration and summed step durations, so it includes intervening I/O
and excludes resume downtime. Process wall time also includes CLI startup, model
loading, and teardown. Summed step durations are not end-to-end throughput.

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
180-second subprocess guard to accommodate startup variability. Successful search
prints one stdout line with completed steps, stop reason, run directory, and the
last committed checkpoint. SIGINT exits 130 with one stderr line naming that
checkpoint, if available. Inspect `manifest.json`, `events.jsonl`,
`samples.parquet`, and `checkpoints/` in `--out` for detailed results.

To exercise resume manually, first run into a fresh output directory with
`--set budget.max_steps=2`. Repeat the command with
`--resume /path/to/run/checkpoints/step_000002` and omit that budget override.
Keep the same output directory, seed, and model paths. Only budget changes are
allowed on resume; the initial manifest stays unchanged and continuation details
go to `resume_history.jsonl`. A mismatch identifies changed fields, such as
`loop.seed`, before modifying run files. A checkpoint needs its owning run's
store shards.

The smoke uses `hf` source/learner, `epiplexity`, and `reinforce`. Its signal sums
evaluation loss drops and reports training-loss AUC separately. The initial empty
replay buffer gives zero reward. This run establishes CPU integration; upstream
current-plus-replay comparisons and GPU health evidence are recorded separately
in [FIDELITY](docs/FIDELITY.md).

## Local corpus selection

`mixture` samples local Parquet domains with replacement. Each file needs a
nonblank string `text` column and may include a nonblank string `id` column.
Construction loads the domain text into memory and validates every row.
`ucb_bandit` chooses among discrete conditioning configurations using UCB1;
its scalar reward comes from the configured signal. These slots require no ML
backend themselves. For example, combine these selections with an `hf` learner
pointing to a local model and an `epiplexity` signal:

```yaml
source:
  type: mixture
  params:
    domains:
      science: /data/science.parquet
      history: /data/history.parquet
optimizer:
  type: ucb_bandit
  params:
    batch_size: 32
    arms:
      - weights: {science: 1.0, history: 0.0}
      - weights: {science: 0.0, history: 1.0}
loop:
  learner_plan: rollback
  rollback_optimizer: fresh
  probe_steps: 2
```

Every weight mapping must name all configured domains, use finite nonnegative
values, and have positive total mass. Direct generation without conditioning
samples domains uniformly. Source capabilities are exactly `{CONDITIONABLE}`;
sampling reports zero generation FLOPs and zero generated tokens because it
does not tokenize or generate new text. Provenance retains the domain, row index,
and optional original ID; repeated draws receive unique emitted IDs.

The bandit tries each arm once, then selects the largest
`mean_reward + sqrt(exploration * log(total_count) / arm_count)`, using seeded
tie breaking. `exploration` defaults to `2.0`; `include_generated: true` requests
the `generated` evaluation group so the default loss-drop signal has feedback.
Set it to false when using fixed driver evaluations instead. The optimizer
updates its own statistics and returns no source weight update. Checkpoints
preserve arm statistics and the source emission counter; corpus content changes
reject source restoration and invalidate generation cache keys. These are local
UCB defaults, not EpiSelect scaling-law forecasting or Track B transfer results.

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

Both HF roles default to `allow_tf32: false`. Opt in explicitly with
`--set source.params.allow_tf32=true --set learner.params.allow_tf32=true` for
CUDA matmul TF32; each call restores the previous global backend setting on
success or error. This changes recipe/cache/resume identity. The 124M gate/full
recipes default to `gradient_checkpointing: false` for throughput and retain
`allow_tf32: false` for FP32 parity. Enable checkpointing explicitly when memory
requires it.

For GPU runs, point `--out` at node-local scratch, for example
`--out /local/scratch/$USER/litl-gate-run`, and copy artifacts to shared storage
afterward. NFS checkpoint writes can stall between steps even when recorded step
durations look healthy.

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

See [FIDELITY](docs/FIDELITY.md) for upstream parity evidence and deliberate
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
Use `litl.core.token_weighted_mean(batches)` to reduce a nonempty group by
`sum(loss_sum) / sum(n_tokens)`; it raises `ValueError` for an empty sequence.
Epiplexity sums the token-weighted group loss drops. `StepEvent` v2 records
these groups plus `measure_learner_flops`, `update_learner_flops`, and
`persistent_learner_steps`; combined FLOPs propagate unknown (`None`) values.
Cache and checkpoint records use schema v2. The CPU smoke uses `persistent`.

`signal.params.eval_keys` selects named groups. A misspelling raises a concise
domain error listing missing and available names; known names are checked before
learner work. `EvalEvent.step` counts completed steps, so join an evaluation at
step `N` with `StepEvent.step == N - 1`.

## Reading samples

`samples.parquet` includes a nullable UTF-8 `text` column alongside the existing
tagged `payload`. Text is copied from a string `example.payload["text"]`; missing
or non-string values become null. Standalone PyArrow scripts need no payload
decoder to read it:

```python
import pyarrow.parquet as pq

for row in pq.read_table("/tmp/litl-smoke-run/samples.parquet").to_pylist():
    print(row["step"], row["text"], row["signal_value"])
```

`signal_value` is shared step credit: all generated examples in that step receive
the same logged signal. It is not an individually measured example reward.
Rewinding a resumed run preserves both text and tagged payloads for retained rows.
Appending to an older sample file backfills `text` from its existing payloads.

## Custom signals and hooks

[examples/custom_signal_hook.py](examples/custom_signal_hook.py) is a runnable
custom signal using grouped loss reduction and a read-only gradient-norm hook.
After preparing the offline model above, run it with a fresh output directory:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
uv run --extra torch python examples/custom_signal_hook.py search \
  recipes/epigen_smoke.yaml --set signal.type=custom_hook \
  --out /tmp/litl-custom-hook-run
```

`HookSpec.factory()` returns a `TorchProbeHook` callback taking a
`ProbeHookContext`, both from `litl.learners.hf`. Its backend-local context
contains an isolated loss graph, parameters, and a dedicated random generator.
Use `torch.autograd.grad(..., create_graph=True)`, detach results, and release
graph/probe references in `finally`; never write weights or `.grad`, retain the
context, or call `backward()`. Remove any handles in `finally` too. This example
installs no handles. Retrieve the plain result from
`artifacts.hook_results[hook_name]` and place it in `SignalResult.diagnostics`.
Arbitrary derivative work makes total learner `flops=None`; use a step or wall
time budget, since a total-FLOPs cap requires known compute.

To package it externally, copy the example to `my_signal.py` next to this
`pyproject.toml` and install the directory with `pip install -e /path/to/plugin`:

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "litl-custom-hook"
version = "0.1.0"
dependencies = ["litl[torch]"]

[project.entry-points."litl.signals"]
custom_hook = "my_signal:GradientNormSignal"

[tool.setuptools]
py-modules = ["my_signal"]
```

The installed entry point makes `signal.type: custom_hook` discoverable by
ordinary `litl search`. For local development without an entry point, this
seven-line launcher registers the class explicitly and forwards CLI arguments:

```python
from litl.cli import main
from litl.core.registry import PluginRegistry, SlotKind
from my_signal import GradientNormSignal

registry = PluginRegistry()
registry.register(SlotKind.SIGNAL, "custom_hook", GradientNormSignal)
raise SystemExit(main(registry=registry))
```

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
files are read-only. With `--out`, an atomic `<out>.provenance.json` sidecar records
the target, evaluator type, resolved configuration and its SHA-256, local dataset
SHA-256 when applicable, and evaluated checkpoint paths/completed steps. Invalid
configuration or a leaking offset creates neither output nor provenance. CPU
verification does not imply live FineWeb or GPU results.
