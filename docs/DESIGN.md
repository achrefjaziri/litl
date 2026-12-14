# litl — Locked Design

## Step 15 implementation contract

Step 15 is the three conditioning-only source adapters: `vllm`, `distilabel`,
and `datadreamer`, registered under `[project.entry-points."litl.sources"]`.
Modules live in `litl.sources.{vllm_source,distilabel_source,datadreamer_source}`,
superseding historical `litl.plugins.*` paths. They implement `Source`, not
`Trainer`; `SourceContractTests` is the applicable exported mixin. No CLI,
trainer, evaluator, or recipe changes are needed. Track B corpus recipes
and transfer remain Step 19. Existing LoopDriver ownership, capability subsets,
learner plans, grouped losses, StepEvent v2, and checkpoint evaluation remain
unchanged. Pass A tests are preserved byte-for-byte during implementation.

One missing core capability is required by the Pass A shared-store/cache-bypass
test: fresh generation may reproduce an already-stored stable example ID.
LoopDriver must still call the source, then reuse the existing row only when its
complete canonical plain-value content matches. Conflicting content and repeated
IDs within one batch fail before any new row is written. Only new rows are
inserted, preserving result order and logical compute. ExampleStore's strict
duplicate-write semantics and all public core contracts remain unchanged.

All three schemas are frozen, forbid extra fields and non-finite numbers, and
validate without loading backend or user-factory modules. Imports are lazy;
missing optional packages produce actionable ImportErrors, while installed but
broken imports propagate unchanged. Per-call RNG scopes restore Python, NumPy,
and already-loaded Torch CPU/initialized CUDA RNGs in finally, including failures.
Backend processes retain their own execution semantics: seeded stub equality is
not a claim of deterministic live vLLM or DataDreamer. Both declare
`is_deterministic=False`; Distilabel defaults to false and allows an explicit
`is_deterministic=True` for a reproducible local pipeline.

`VLLMSourceConfig` requires `model` and a positive integer
`model_num_parameters`. Local defaults are `prompt_template="{prompt}"`,
`max_new_tokens=128`, and core `SamplingParams()` (temperature=1, top_p=1,
top_k=0). Conditioning may supply `prompt`, `temperature`, `top_p`, `top_k`;
other keys fail. The adapter sends one completion per prompt with the operation
seed, counts actual completion token IDs (excluding prompts), and reports
logical generation FLOPs as `2 * N * D`. Payloads contain exported completion
text, not token IDs from a potentially different learner tokenizer. Sampling
policy, model identity and declared parameter count remain in provenance.

The Pass A local factory convention is retained: Distilabel's
`pipeline_factory="module:callable"` receives `(spec, seed)` and returns a
pipeline; its `run(use_cache=False)` result maps every leaf name to iterable
rows or a split-to-dataset mapping, as returned by Distilabel's Distiset.
DataDreamer's `workflow_factory="module:callable"` receives `(spec, seed)`
inside a DataDreamer context and returns exported rows. Factories receive copies
of requests, own SDK-specific generation/configuration, and must export nonblank
`text` with measured nonnegative integer `generated_tokens` for every row.
The aggregate must contain exactly `spec.n` examples. The adapters never infer
token counts from text length. Optional `model_num_parameters=None` means unknown
generation FLOPs; a supplied positive count enables `2 * N * D` and must describe
all model work represented by those token counts. Arbitrary multi-model workflows
without that accounting remain unknown. User factories must not hide extra work.

DataDreamer requires a nonblank `output_dir`. Its SDK work directory is namespaced
by resolved config hash, seed, and request conditioning. Backend cache files are
SDK-owned workspace, not a published litl checkpoint or result. The adapter
publishes examples and advances its generation counter only after the context
has closed and every export validates; context cleanup also runs on exceptions.
No adapter writes learner checkpoints. Their plain state v1 binds a config
fingerprint to a nonnegative generation counter, rejects malformed or mismatched
state atomically, and generates stable unique IDs from config/request/seed/count.
A small private source helper shares validation, state, accounting and RNG
functions without adding a slot or changing core contracts.
Adapter requests and exported metadata must contain finite JSON values.

Pass A inspected Distilabel 1.5.3 at
`1b6c101c3012c9d1306227566ed9ad8dd463309b`,
`src/distilabel/pipeline/local.py`: `run(self, parameters=None, load_groups=None,
use_cache=True, storage_parameters=None, use_fs_to_pass_data=False, dataset=None,
dataset_batch_size=50, logging_handlers=None)`. There is no SDK seed argument.
DataDreamer 0.46.0 at `4d232497a17b4e5f7392c1b06e2f8a7ad289ecd4`,
`src/datadreamer.py`, has `__init__(self, output_folder_path, verbose=None,
log_level=None, log_date=False, hf_log=False)` and context-manager cleanup.
Both signatures were verified against installed pinned SDKs in a separate
temporary environment before completion. DataDreamer 0.46.0 requires older
datasets/Transformers versions than this project's locked Torch environment;
its empty optional extra does not install a compatible backend. Installation
constraints and verification limits are documented in README and PROGRESS.

## Step 14 implementation contract and pinned defaults

Step 14 adds `litl.optimizers.episelect:EpiSelectOptimizer`, registered as
`episelect`, and its unit/contract/offline integration tests. No core edits or
new recipes are required: Track B corpus-scale recipes and 124M -> 350M transfer
remain Step 19. The live UCB module is `litl.optimizers.bandit`, not
`ucb_bandit.py`; historical `litl.plugins.*` paths remain superseded.

### Upstream verification before implementation

The clean EpiGen checkout is pinned to
`473ee8cc8eca16db28e16a4a06f362bfda18dff6`; it contains no scaling/forecast/domain
selection defaults. The companion [EpiSelect repository](https://github.com/eysu35/EpiSelect/tree/2ad74c021d5545cac40ae72c5c3a21b5c492d5b7)
is pinned to `2ad74c021d5545cac40ae72c5c3a21b5c492d5b7`.
Exact `configs/loader/commonpile_episelect.yaml` values are:

```yaml
ignore_steps: 1000
start_step: 1000
update_interval: 1000
use_same_step_size: false
use_prior: false
use_credit_assignment: false
do_global_avg: true
ema: 0.9
tau: 1.0
fit_freq: 20
window_length: 101
polyorder: 3
diag_gamma: false
```

`configs/main.yaml` composes `model: 124M`, `loader: commonpile_episelect`, then
`_self_`; exact token-budget settings are `batch_size: 256`, `block_size: 1024`,
`g_accum_iters: 1`, `max_steps: 60000`, `seed: 0` (262144 input tokens/update,
15728640000 over the configured run). `configs/experiment/124M/EpiSelect.yaml`
only selects these model/loader configs; `EpiSelect_diag.yaml` additionally sets
`loader.diag_gamma: true`. No forecast-horizon or rollback-probe token-spacing
parameter exists upstream. The fitter uses cumulative sequence counts; its fixed
block size supplies conversion to tokens. Domain identities/counts come from the
corpus, not a YAML probability vector. Initial probabilities follow corpus counts.

`src/scaling_law.py` uses log-Huber delta=0.001, 729 starts combining
alpha=0:0.1:0.8, log_beta=-2:1:6, log_eps=-2:0.5:2, a tilted Dirichlet gamma draw
(tilt=10, JAX key=21), and LBFGS tol=1e-5/maxiter=200. Its soft penalties are
`max(alpha-.8,0)-min(alpha,.001)+max(log_beta-6.5,0)-min(log_eps-.5,0)`;
the last bound is on log entropy, despite the source's entropy-unit comment.
`src/data_selectors/episelect.py` exponentiates epiplexity gradients/tau, blends
with `ema*p_avg`, clips probabilities at 1e-8 then normalizes, and updates the
running average with 1/(iteration+1) when `do_global_avg=true`.

### Scoped rollback adapter

The per-domain scope follows the explicit diagonal-gamma ablation, not the full
cross-domain transfer matrix. It uses deterministic bounded least squares with
NumPy (no SciPy/JAX/backend dependency), rather than reproducing the upstream
persistent-history smoothing, log-Huber solver, or TPU execution. No upstream
numerical parity or Track B transfer result is claimed.

The frozen strict schema requires unique nonblank `domains`, positive integer
`initial_tokens`, `tokens_per_step`, and `forecast_tokens`. These three token
settings are caller-declared modeling coordinates, never inferred from row counts
or reported as measured tokens/FLOPs. The pre-update training losses use
n_i = initial_tokens + i*tokens_per_step. Forecasting evaluates the marginal
score alpha*amplitude*n^(-alpha) at the last observed n plus forecast_tokens;
this is the diagonal epiplexity derivative, not the loss derivative divided by n.
Rollback observations always restart this coordinate; successive probes are
refits, never concatenated into a fictional persistent training trajectory.

Local adapter defaults: `batch_size=32`, `alpha_min=0.001`, `alpha_max=0.8` and
`min_points=3`. Upstream weighting defaults retained: `tau=1.0`, `ema=0.9`,
`do_global_avg=true`; probability clipping is fixed at upstream 1e-8.
Entropy and amplitude are constrained nonnegative; degenerate/flat/increasing,
missing, too-short, non-finite, or unrepresentable curves fail loudly. A bounded
profile search fits amplitude/entropy analytically for each exponent and refines
the best exponent. Residual RMSE and parameter/forecast telemetry are finite.

`EpiplexitySignal` already forwards detached `train_loss_curve` diagnostics.
EpiSelect consumes that list, validates it, and fits the selected domain. Each
initial domain is probed once in config order. The local adapter starts with
uniform probabilities and a uniform running average (it has no corpus counts).
Thereafter a local seeded RNG
selects a domain according to learned probabilities; `ask()` emits one-hot
MixtureSource weights for the entire batch so its aggregate loss curve has
unambiguous domain attribution. Thus reweighting is at batch granularity.
`tell()` returns None; only the driver samples sources and owns learner work.
No store/source/learner handle crosses into the optimizer. The UCB baseline uses
the same source, signal, and rollback learner contracts.

Public `fit_curve(losses)` returns detached float parameters `entropy`,
`amplitude`, `exponent`, `rmse`, `observed_tokens`, `forecast_tokens`, and
`marginal_gain`. `domain_weights()` returns a detached name/probability mapping.
`ask()` is read-only and carries domain index, completed round, step and seed;
`tell()` validates the exact reconstructed spec, aligned unique IDs and finite
signal before mutation. State v1 binds a config fingerprint to counts, per-domain
fits, probabilities and running-average probabilities; complete validation and
copying precede mutation. Restored probabilities respect the clipped support and
normalization; without global averaging the saved average equals the distribution.
State omits disposable last-call metrics. All RNGs are isolated; logical FLOPs
remain entirely learner/source supplied.

### Deferred Scaling Boundaries

- Stream MixtureSource Arrow batches for multi-GB corpora, with file-byte hashing
  and bounded row indexes instead of eager Python row materialization.
- Persist ExampleStore and cache metadata incrementally so each write does not
  rewrite a corpus-sized index; preserve atomic recovery and single-writer rules.
- Stage checkpoints on node-local scratch before transferring to NFS or remote
  storage; define publication/recovery semantics before distributed staging.
- Add FP32-master mixed precision with explicit optimizer/scaler snapshot contracts
  and numerical fidelity gates before enabling lower precision training.
- Add DDP only with coordinated RNG, reductions, checkpoint ownership, and
  distributed parity tests; no distributed behavior is implied by this prototype.

## Step 13 implementation contract

This task follows LADDER Step 13: `MixtureSource` and `UCBBanditOptimizer`.
It supersedes PROGRESS's provisional renumbering of EpiSelect. Scaling-law
forecasting remains Step 14; its upstream-default review is recorded above.

`litl.sources.mixture:MixtureSource` registers as `mixture`. Its frozen config
requires `domains`, a nonempty mapping of nonblank domain names to local Parquet
file paths. Every domain contains nonempty UTF-8 `text` rows and optionally
nonblank string `id` values. Sampling is with replacement: choose a domain by
`conditioning["weights"]` (an exact name-to-finite-nonnegative-weight mapping,
with positive mass), then a uniform row using a per-call local seeded RNG.
Absent conditioning means uniform domains. Unknown conditioning keys fail.
Only `CONDITIONABLE` is declared: no filtering API or source training is added.
Original domain, row index, and optional original ID remain in provenance;
emission IDs incorporate corpus identity, call counter, request and seed.
Sampling reports `flops=0.0` and `generated_tokens=0` (no tokenizer is invoked).
Plain state v1 carries `corpus_fingerprint` and nonnegative `generation_count`;
restoration rejects changed corpora and malformed state before mutation.
Construction wraps corrupt Parquet and invalid corpus contents in a chained
`RecipeValidationError` identifying the source, domain and local file path, so
`litl search` reports one concise stderr line before creating run output.
Missing files retain `FileNotFoundError`; imports and unexpected failures propagate.

`litl.optimizers.bandit:UCBBanditOptimizer` registers as `ucb_bandit`, requiring
only `CONDITIONABLE`. Frozen config requires nonempty, distinct JSON conditioning
`arms`; `batch_size=32`, `exploration=2.0`, and `include_generated=True` are local
algorithm defaults, not EpiGen defaults. Each arm is tried once in index order,
then maximizes `mean_reward + sqrt(exploration * log(total_count) / arm_count)`;
exact ties use a local RNG seeded by `LoopContext.seed`. `ask()` is read-only.
Specs carry arm index and completed-round metadata, and optionally request the
`generated` evaluation group using `EvalRequest(include_generated=True)`.
`tell()` validates the request, unique aligned IDs and finite reward before
updating counts/means, and returns `None`. Stale/duplicate rounds fail. State v1
carries a config fingerprint, counts and means; loading validates exact keys,
types, lengths, nonnegative counts, finite means, and zero means for untried arms
atomically. Total observations are bounded by `2**53 - 1` for exact float count
telemetry. `last_metrics()` exposes detached arm/count/mean/reward floats.

Both plugins preserve global RNG streams and detach mutable configuration,
state, requests and outputs. No core contract changes or backend dependencies
are needed. Tests precede implementation, use only local fixtures, and exercise
rollback, both rollback optimizer initializations, cache replay and checkpoints.

## Step 12.5 implementation contract

This amendment supersedes the older UX/default descriptions below. Pass A tests
remain unchanged. Public `token_weighted_mean` reduces a nonempty sequence of
`BatchLoss` by total loss/total targets. Hook factories return callbacks accepting
`ProbeHookContext`; diagnostics live at `ProbeArtifacts.hook_results[spec.name]`,
and arbitrary derivative work leaves total FLOPs unknown. `EvalEvent.step` counts
completed steps: join it to `StepEvent.step + 1`.

Missing selected evaluation groups raise `RecipeValidationError` with missing
and sorted available names, before learner work when group names are known.
Sample Parquet retains tagged payloads and adds nullable UTF-8 `text`; a sample's
signal is shared step credit, not an individual-example reward.

Search completion reports cumulative steps, stop reason, run directory, and last
committed checkpoint on stdout. SIGINT returns 130 with one stderr line and the
last committed checkpoint. Resume errors identify non-budget dot-path differences
when the original resolved recipe is available, before changing run files.
Successful file evaluation publishes `<out>.provenance.json` atomically, recording
resolved parameters, canonical config/local-dataset SHA-256, and evaluated paths
and completed steps; validation failure publishes neither output nor provenance.

Both HF roles default to strict `allow_tf32=False`; each execution scopes the
matmul flag and restores the caller's setting in `finally`, including errors.
The 124M gate/full recipes disable gradient checkpointing by default. These knobs
participate in resolved recipe, cache, and resume identity. GPU runs should use
local scratch for output to avoid NFS checkpoint stalls. Step timers cover work
through the source update and exclude observer/sample/checkpoint writes; process
wall time includes startup, output, and teardown. Step 12 sign-off and verification
results belong in PROGRESS and FIDELITY; no later algorithm is implemented here.

## 1. Locked Architecture and Core Invariants

`litl` is a learner-in-the-loop synthetic-data framework and hotswap benchmarking harness. It sits above open-loop generation tools (`vLLM`, `HuggingFace`, `distilabel`, `DataDreamer`) and RL/training libraries (`TRL`, `PyTorch FSDP2`) without replacing them.

### Core Slots and Ownership

A declarative YAML **Recipe** composes six primary slots (`Source`, `Learner`, `Signal`, `Optimizer`, `Trainer`, `Evaluator`), plus a shared `RLEnvironment` protocol and read-only `Observer` plugins.

* **Loop ownership:** `LoopDriver` is the sole owner of `Source`, `Learner`, `ExampleStore`, `ContentAddressedCache`, `ComputeBudgetTracker`, and `Observer`s.
1. `spec = optimizer.ask(ctx)`
2. Driver resolves each ID batch in `spec.evals` via `ExampleStore`, preserving group boundaries and rejecting collisions with fixed evaluation names
3. `batch = source.generate(...)` → persisted via `generated_ids: tuple[str, ...] = store.put_batch(batch)`
4. `loop.learner_plan` selects rollback measurement, persistent training (default), or measurement followed by persistent training. `EvalRequest.include_generated` appends the generated examples to its evaluation group before learner execution.
5. `sig = signal.compute(artifacts, ctx)`
6. `directive = optimizer.tell(spec, generated_ids, sig)`
7. If `directive` is not `None`, driver resolves `directive.example_ids` via `ExampleStore` into `WeightUpdate(examples, advantages, metadata)` and calls `source.update_weights(update)`.


* **Tensor-free boundaries:** No raw framework tensors cross slot boundaries. `Example`, `UpdateDirective`, `WeightUpdate`, `SignalResult`, `StepEvent`, and `EvalEvent` contain only plain Python/NumPy/Pydantic types.
* **Capability sets (no linear ranking):** `Source` declares `capabilities: ClassVar[frozenset[Capability]]` from `{FILTERABLE, CONDITIONABLE, TRAINABLE}`. `Optimizer` declares `required_capabilities`. Load-time validation checks subset compatibility (`required_capabilities ⊆ capabilities`), raising `CapabilityMismatchError` on failure.
* **Validated recipe parameters:** `validate_recipe()` returns a frozen `ValidatedRecipe` whose `recipe` preserves the original parsed recipe. Call `resolved_recipe()` to include schema-resolved plugin defaults, as used by CLI manifests, cache keys, and resume fingerprints. `observer_params: tuple[BaseModel, ...]` preserves one validated model per observer in recipe order (empty when absent). `load_recipe()` and `validate_recipe()` reject non-finite floats (`.inf`, `-.inf`, `.nan`), including nested plugin parameters, with `RecipeValidationError` before run output is written.
* **Phase 0 configuration:** `optimizer.params.batch_size` owns generation size; `loop.batch_size` is removed and rejected. `loop.probe_steps` owns the explicit positive integer `steps` passed to both learner update verbs; `learner.params.inner_steps` is removed and rejected. Trainable HF source and learner parameters accept only `dtype="float32"`: 16-bit master weights are unsupported. `HFLearnerConfig.eval_micro_batch` defaults to 32, accepts a positive integer or `None` for an unchunked forward, and rejects booleans. Evaluation accumulates token-weighted loss and ordered per-example losses across chunks. Causal loss forwards only the positions with next-token targets and masks invalid targets with `ignore_index=-100`, avoiding a boolean-indexed vocabulary-sized logits copy. Logical token/FLOPs accounting remains unchanged.
* **Atomic validation:** Plugin entry-point discovery stages each group and publishes it only after every entry succeeds; a failed group retains its prior registrations and stays unloaded. REINFORCE rejects duplicate generated IDs, IDs already in replay, and duplicate restored replay IDs before changing its baseline or buffer. HFSource snapshots validate AdamW settings, parameter IDs, exact state fields, scalar finite nonnegative integer steps, and moment shape/dtype/finiteness/nonnegative variance before committing live weights or optimizer state; serialized dtypes are checked before AdamW can cast them.
* **Protocol purity:** No class-level default attributes on `typing.Protocol` definitions so structurally matched third-party plugins never break. Optional flags (`is_deterministic`, `cache_version`) are read via `getattr(cls, ..., default)`.
* **Explicit probe timing:** `ProbeArtifacts` carries `pre_eval_losses: dict[str, tuple[BatchLoss, ...]]`, `post_eval_losses: dict[str, tuple[BatchLoss, ...]]`, and `train_loss_curve: tuple[float, ...]` so loss-drop rewards (EpiGen) and scaling-law curves (EpiSelect) are first-class.
* **Explicit learner verbs:** A single `Learner` exposes `evaluate`, `probe`, and `train_step`, plus plain control state and snapshots. There is no `Learner.mode` or HF mode subclass/configuration. `evaluate()` preserves weights, optimizer state, gradients, module modes, and RNGs; core `EvalResult` reports token-weighted batch loss, ordered per-example losses, and nullable forward FLOPs. `probe()` always restores weights, buffers, and control state in `finally`. `RollbackOptimizerInit.CARRY` rolls back the persistent optimizer too; `FRESH` uses a temporary AdamW over the same parameters without copying or touching persistent moments. `train_step()` persists updates without a full model/AdamW backup; both verbs share the HF update loop, restore gradients/module modes in `finally`, and run each hook only before the final inner update. `ProbeArtifacts.train_flops` and `eval_flops` report known model work separately; total `flops` remains unknown with arbitrary derivative hooks.
* **Unbiased policy gradients:** `Example.provenance` records `SamplingParams(temperature, top_p, top_k)`. The default `HFSource.update_weights()` recorded-policy objective recomputes sequence log-probs under the exact recorded `temperature` and rejects truncated sampling (`top_p` below `1.0` or `top_k` above `0`) loudly.
* **Gradient-safe `HookSpec` isolation:** Custom research hooks (e.g., spectral geometry, Hutchinson traces) are declared as `HookSpec(name, version, config_hash, factory)` so cache keys hash `(name, version, config_hash)`. Hooks are strictly read-only, receive an isolated `torch.Generator` RNG stream, must use `torch.autograd.grad(..., create_graph=True)` (never `.backward()`), use `retain_graph=True` only when needed for subsequent derivative computation, explicitly detach results and free all hook-owned graph references and probe tensors before `probe()` exits (including exceptional exits), remove all handles in `finally`, restore pre-hook parameter bytes and clear stray gradients on hook failure (including `train_step()`, preserving earlier successful updates), and preserve parameter `.grad` tensors and post-step weights bit-identically on CPU (and within numerical tolerance on GPU).
* **Unified trainer input:** `Trainer.train(target: DatasetRef | RLEnvironment, output_dir: Path)` supports both dataset-based pretraining/SFT and environment-based RL fine-tuning.
* **Verified upstream defaults:** Before the implementation prompt for each of Steps 10 and 14, extract and paste exact defaults from a pinned `eysu35/EpiGen` checkout’s configs, including commit, config paths, keys, values, and resolved overrides. Never code hyperparameters from memory; explicitly resolve missing upstream settings before implementation.
* **Budget normalization:** `ComputeBudgetTracker` tracks per-slot estimated FLOPs (`2 * N * D` forward/generation, `6 * N * D` training), learner steps, generated tokens, and wall-clock seconds separately. FLOPs fields on `ComputeBudgetTracker`, `StepEvent` (`source_gen_flops`, `source_train_flops`, `learner_flops`), and `EvalEvent` (`cumulative_flops`) are typed `float | None`. Propagate `None` to totals whenever any slot has unknown FLOPs; never coerce unknown FLOPs to `0.0`. Raise `RecipeValidationError` loudly if `max_total_flops` is configured while any slot reports unknown FLOPs.
* **Telemetry & run directory schema:** Core ships zero plotting or external tracking dependencies. `LoopDriver` emits `StepEvent` to registered read-only `Observer`s, which also accept `EvalEvent` from evaluation callers. Built-in `JsonlObserver` writes the layout shown in "Runtime Flow & On-Disk Run Schema" below.


`SignalResult.diagnostics` accepts `dict[str, float | list[float]]` so external plugins can persist 1D spectra or layer norms automatically.

REINFORCE directive metadata records the pre-update EMA `baseline`, `advantage`,
and post-append capped `buffer_size` as Python floats. The driver owns forwarding
finite float metadata into `StepEvent.optimizer_metrics`; absent directives or
metadata without float metrics produce `{}` unless the optimizer exposes the optional
read-only `last_metrics()` hook for a skipped source update. Non-float values pass through to
`WeightUpdate` unchanged; non-finite floats or float values with non-string keys
raise `ValueError` before the source update. Epiplexity diagnostics include an
independent `train_loss_curve` list for auditing unit-spaced trapezoidal AUC.
Optional `eval_keys` selects matching named evaluation losses for reward; `None`
retains the sum over all keys. Keys must be nonempty, unique, and nonblank, and
pre/post key sets and per-key batch counts must still match. Missing selected keys
raise ValueError; present empty groups contribute zero. `reduction="key_sum"`
retains token-weighted group means; `batch_mean_pooled` averages individual batch
means across selected keys, giving every batch equal weight.

Persisted examples, control state, and hook results must round-trip through
`dumps_plain`/`loads_plain`: convert Pydantic models to plain containers, avoid
object-containing NumPy dtypes (arrays and scalars), and define persisted enums
in importable modules, never `__main__`. Strictly typed plugins annotate class
metadata as `capabilities: ClassVar[frozenset[Capability]]` and
`config_schema: ClassVar[type[BaseModel]]`. Backend contract subclasses can opt
into RNG isolation checks via `LearnerContractTests.capture_backend_rng_state()`,
returning detached plain/NumPy state; backend authors still own autograd
graph-lifetime tests.

### Runtime Flow & On-Disk Run Schema

`litl.core` re-exports the plugin records, protocols, errors, and registry API.
Configuration, storage, execution, and telemetry APIs live in their named modules;
`__all__` defines each public surface, and `_...` helpers are internal. Importing
`litl.core` does not load NumPy, PyArrow, Torch, or runtime orchestration modules.
CLI import, help, and argument-error handling use only the standard library.
Core interfaces, Pydantic, and the default plugin registry load only after
successful argument parsing selects search or eval; an explicitly supplied registry
retains the same search behavior.

HF construction keeps backend imports lazy and reports missing local model paths
or expected load failures as slot-specific `RecipeValidationError`s. The CLI
prints expected domain errors on one stderr line. Fresh runs reject existing files
and nonempty `--out` directories before slot construction or any file writes,
with guidance to choose a new directory or use `--resume`. Missing paths and empty
directories are valid. Run output is created only after slot construction;
unexpected implementation errors continue to propagate.
`make check` and core CI select `pytest -m "not torch"`; `make check-torch` and
the optional Torch CI job run the full suite. Both targets retain Ruff and strict
mypy over all source and tests; backend-free validation and README tests remain
in the core selection.

The driver alone resolves store IDs, generates examples, and updates source
weights. Steps are zero-based; intervals and checkpoint names count completed
steps. Before each step the driver checks the cumulative budget:

```text
 1. LoopContext(step, seed=recipe.loop.seed + step)
    |
 2. optimizer.ask(ctx) -> GenerationSpec
    |
 3. resolve spec.evals[name].batches -> ordered groups; reject fixed-name collisions
    |
 4. generation cache lookup -> source.generate(spec, seed) on miss
    |                         -> store.put_batch(examples) -> generated_ids
    |
 5. append generated batches where requested; signal.artifact_request()
    | -> rollback probe (cacheable), persistent train, or probe then train
    |
 6. signal.compute(artifacts, ctx) -> SignalResult
    |
 7. optimizer.tell(spec, generated_ids, signal) -> UpdateDirective | None
    |
 8. directive -> store.get_by_ids(ids) -> WeightUpdate -> source.update_weights()
    |           (None skips the update and reports exactly 0.0 training FLOPs)
    |
 9. budget.record_step(compute, tokens, learner_steps, elapsed seconds)
    |
10. observer.on_step(StepEvent); periodic JsonlObserver.record_samples()
    |
11. periodic checkpoint: step_XXXXXX.tmp/ -> os.replace -> step_XXXXXX/
```

Cache hits retain the cached generation/probe FLOPs and token/step accounting as
logical work for budget/comparison purposes; these are not measurements of physical
compute saved or wall time. This is a deliberate deviation recorded in
[FIDELITY](FIDELITY.md).

A generation cache hit is usable only if every cached ID is in the current store
view; payloads are read from the store, never duplicated in the cache.
`CachedGeneration.post_source_state` records plain post-generation control state;
cache hits replay it through `source.load_state_dict()` when present, preserving
deterministic stateful source transitions. Plans that persist updates always
execute `train_step()` without reading or writing probe artifacts in the cache:
`trajectory_key` chains their batch/config/hook
history because cached artifacts cannot replay weight transitions. Independent
`source_trajectory_key` chains successful source updates, invalidating generation
keys even with rollback probing and a shared cache. Both keys enter generation
configuration and survive checkpoints. Optional flags use explicit defaults:
`is_deterministic=True`, `cache_version="1"`.

Direct Python `LoopDriver` callers also receive schema-resolved cache keys and
resume fingerprints for the source, learner, signal, and optimizer. Resolution
validates recipe parameters against each slot class's `config_schema`; it does
not introspect arbitrary mutated instance attributes.

```text
runs/<run_id>/
|-- manifest.json                   # Immutable initial resolved recipe/hash and provenance
|-- resume_history.jsonl            # Appended continuation checkpoint/hash, budget, git state
|-- events.jsonl                    # Flushed schema-versioned step/eval records
|-- samples.parquet                 # Created on a configured sample interval
|-- store/
|   |-- index.json                  # Authoritative ID -> shard/row view
|   `-- shard-<uuid>.parquet         # Immutable payloads; retained across rollbacks
|-- cache/
|   |-- index.json                  # Persistent least-to-most-recent access order
|   |-- generation-<sha256>.json     # IDs, accounting, post-source control state; no payloads
|   `-- probe-<sha256>.json          # Detached probe artifacts
`-- checkpoints/
    `-- step_XXXXXX/                # Six-digit completed-step count
        |-- state.json             # Control state and snapshot references
        |-- learner/               # Plugin-defined snapshot layout
        `-- source/                # Trainable sources only; plugin-defined layout
```

Checkpoint `state.json` version 2 contains completed steps, both trajectory keys,
`recipe_fingerprint`, `recipe_canonical_hash`, budget state, store index view,
source/optimizer control state, Python/NumPy and optional Torch CPU RNG state,
and relative learner/source snapshot references.
Control state uses the plain-value JSON codec; framework weights stay in plugin
snapshot files. For trainable sources, `state_dict()`/`load_state_dict()` own plain
control state and `snapshot()`/`restore()` own on-disk framework weights. Both
`LoopDriver` and `TrainableSourceContractTests` restore control state alongside
the weight snapshot. Snapshot paths must stay inside the staging directory; `.tmp`
files/directories are cleaned on failure. Checkpoints reference store shards and
are not standalone copies of the run. Storage/cache assume one writer; shard
immutability preserves old checkpoint views. `ExampleStore` keeps at most 32
Parquet shard row lists in a read LRU; shard files must never be edited in place.
Returned examples are decoded independently, so caller mutations do not alter
cached rows. Content-addressed cache eviction uses persisted logical access
order, independent of wall-clock time.

Resume preflight rejects missing recipe fingerprints and compares the resolved
recipe's `resume_fingerprint()`, which excludes only `budget`. Budget-only
extensions may continue a run; seed, slot, plugin-parameter, or
`LoopConfig.learner_plan` or `rollback_optimizer` changes require a new run.
Both fields participate in canonical hashes and resume fingerprints. Checkpoints
require their owning run directory's `store/` shards:
resuming into a different `--out` without those shards fails before creating the
destination. An older checkpoint also fails preflight if future `step_*`
checkpoint directories exist, before any telemetry rewind. The CLI preserves
the initial `manifest.json` and appends `resumed_from`, `canonical_hash`, `budget`,
and `git` to `resume_history.jsonl`; observers receive the original manifest.

On resume the driver restores store/budget/control state, learner/source snapshots,
and trajectory keys, then rewinds built-in events and samples to completed steps.
It invokes `on_run_start` and restores RNG streams **last**, after all restoration
and startup I/O, before the next step. After preflight succeeds, `on_run_end` runs
in `finally`, including error exits; rejected preflight calls no observers.
Unknown FLOPs remain `None` (JSON `null`); `0.0` means known zero work.
Unknown compute under a FLOPs cap raises before budget counters change.

### Commit 2 core contracts

`BatchLoss(loss_sum, n_tokens)` is frozen, requires a finite non-boolean numeric
sum and a positive integer token count, and exposes `mean`. `EvalRequest` is
frozen and contains ordered nested ID tuples plus `include_generated=False`.
An empty group is `()`. `GenerationSpec.evals` replaces `eval_example_ids`.
Fixed driver batches are wrapped as single-batch groups; already grouped input
is preserved. Group names may not collide with optimizer requests.

`LearnerPlan` replaces `ProbeMode`: `rollback` measures with rollback,
`persistent` trains once, and `measure_then_persist` probes then trains with
empty evaluations and `ArtifactRequest()`. The two phases use distinct
deterministically derived 64-bit seeds. Only rollback artifacts may be cached;
its key includes `RollbackOptimizerInit` (`carry` by default, or `fresh`).
Persistent transitions chain the trajectory once per outer step. Signals consume
measurement artifacts in the two-phase plan, regardless of update artifacts.

`StepEvent` v2 reports grouped losses, `measure_learner_flops`,
`update_learner_flops`, and `persistent_learner_steps`. For S inner updates,
rollback reports S physical updates and zero persistent updates; persistent
reports S of each; measure-then-persist reports 2S physical and S persistent
updates. Total learner FLOPs sum both phases and remain unknown if either is
unknown. Cache-hit accounting retains the existing logical-work convention.
Cache record schema is v2; unchanged example-store indices remain v1.

Epiplexity is independent of the learner plan. Commit 3 adds batch-mean pooling
alongside the default key-sum reduction. REINFORCE defaults to example replay;
`replay_unit="batch"` preserves whole batches and measures capacity/sample size in
batches. `buffer_size=None` is unbounded, and `include_generated=True` requests the
current batch even with `nobuffer=True`. State v2 records `replay_unit`, `baseline`,
and FIFO `buffer`; restore validates shape, capacity, and global ID uniqueness
before mutation. `last_metrics()` returns detached old-baseline telemetry even
when frozen generation produces no directive.

`WeightUpdate.seed` is optional and accepts only plain integers. LoopDriver derives
an independent 64-bit source-update seed from the recipe seed and step, distinct
from generation and learner streams. HFSource retains `recorded_policy` by default;
`epigen_upstream` slices away prompt context and the prompt-to-first-completion
transition, uses train-mode dropout inside isolated seeded RNG, and normalizes
advantage-weighted log probabilities by the total completion next-token targets.
It restores module modes individually on every exit. `stop_on_eos=False` retains
exactly `max_new_tokens` completion tokens, including interior EOS tokens.

Both HF roles accept `revision`, `gradient_checkpointing`, and strict
`allow_tf32=False`; resolved defaults participate in recipe/cache identity.
The 124M gate/full recipes disable checkpointing by default. A shared,
backend-lazy context manager applies the matmul TF32 setting during execution
and restores the prior global setting in `finally`. A shared helper fingerprints
tokenizer vocabulary, special tokens, and available backend tokenization rules,
independently of filesystem location. Sources persist `tokenizer_id`; learners
reject a supplied mismatched identity while accepting legacy examples without it.
`sequence_view="full"` remains the learner default; `completion_only` requires a
valid `prompt_len` and slices before context/target validation and forwarding.
These are Commit 3 implementation contracts; verification is tracked in PROGRESS.


### Explicit Non-Goals (Deferred to v1.1 / v2)

* Full paper Table 1 reproductions across many seeds (replaced by short-horizon 4-GPU validation runs; full-scale configs ship in `recipes/full_scale/` for cluster users).
* Montessori-Instruct (DPO + local influence), `RayExecutor`, `DataEnvGym` full suite (v1.1).
* Post-training a tool-using LLM to author and execute `DataDreamer`/`distilabel` DAGs (v2).

---

## 2. Final Test Datasets and 4-GPU Validation Budget

Total v1 GPU compute stays under roughly one day on a 4-GPU node while validating every paradigm and adapter.

| Track | Purpose | Training / Seed Data | Evaluation & Validation Bar |
| --- | --- | --- | --- |
| **Track A: Trainable + Stateful (EpiGen)** | Early M2.5 gate proving `TRAINABLE` + `STATEFUL` loop health | Self-generated streams from pretrained GPT-2 124M ($H=500\text{–}1000$ steps, $32 \times 512$ tokens/step) | Held-out perplexity on a fixed 1M-token slice of **FineWeb**; First match upstream `eysu35/EpiGen` rewards, buffer losses, and generator loss for N=20–50 steps with identical config, initial weights, and seed, within declared tolerance; then a short 4-GPU soak verifies flat memory, finite reward variance, and trajectory-equivalent resume. Held-out perplexity is diagnostic, with no short-seed baseline-win gate |
| **Track B: Domain Selection (EpiSelect)** | Prove `CONDITIONABLE` scaling-law reweighting and probe-to-scale transfer | 3–5 balanced open-licensed domains from **Common Pile** (arXiv, GitHub, Wikipedia, Scientific, Web) at ~50M tokens, 124M probe → 350M transfer | Held-out perplexity on fixed 1M-token slices of **FineWeb** and **OpenWebText**; end-to-end 124M → 350M execution and directional sanity: shifts weight mass off flat/noisy domains; report uniform-mixing comparisons without requiring a short-seed win |
| **Track C: Open-Loop vs. Closed-Loop Matrix** | Prove `distilabel` and `DataDreamer` adapters and `litl bench` FLOPs comparison | Seed prompts from **GSM8K `train`** or **ARC-Challenge `train`** generating 1k–2k synthetic examples for a 0.5B–1.5B SFT student, using a local open-weight teacher with known parameter count | Official held-out **GSM8K `test`** (exact match) or **ARC-Challenge `test`** (accuracy); complete end-to-end execution and FLOPs-normalized `bench_summary.md`, without a short-seed baseline-win requirement |
| **Track D: CI CPU Smoke** | Fast deterministic CI verification (under 30 seconds, zero network) | Committed 200-row synthetic Parquet fixture (`tests/fixtures/smoke_corpus.parquet`) + 2-layer GPT-2 (~1M params) | Finite loss drop, bit-exact CPU resume, all plugin contract invariants |

**Track C teacher constraint:** Use a local open-weight teacher with a known parameter count `N` and measured generated tokens `D`, so generation FLOPs are `2 * N * D`. Record model identity, revision, and parameter count. Closed API models, if included as supplementary comparisons, must record `flops=None` and must never be plotted on the FLOPs axis; do not treat unknown FLOPs as zero or fabricate a FLOPs-normalized total. Report their quality and wall time separately.

**Leakage invariant:** Held-out perplexity streams start at an explicit `eval_offset`, and startup asserts `eval_offset` is at least `real_train_tokens`. Track C forbids test splits as seeds.


### Commit 5 post-hoc perplexity

`hf_perplexity` implements `Evaluator.evaluate(CheckpointRef) -> dict[str, float]`.
Importing its module, validating its frozen config, and constructing the evaluator
load no Torch, Transformers, safetensors, or datasets. Evaluation accepts a litl
`step_XXXXXX` directory, its `learner/hf` snapshot, or an HF `save_pretrained`
directory. Snapshots load the base architecture/tokenizer from their recorded
`model` and optional `revision`, then strictly load the saved weights; AdamW is
not restored. Files and caller RNGs are preserved; only plain chunks are cached.

The default source is streaming `HuggingFaceFW/fineweb`, config `sample-10BT`,
split `train`, with optional `dataset_revision`. Records retain source order;
text is encoded with `add_special_tokens=False`, without inserted separators or
EOS. `local_text` reads UTF-8 lines (removing line terminators) or JSONL `text`
fields; `local_tokens` reads a JSON integer list or 1D integer `.npy` array.
Local sources require `dataset_path`; FineWeb does not accept a local path.
`tokenizer` optionally overrides the checkpoint tokenizer.

Skip exactly `eval_offset` tokens and require exactly `eval_tokens` subsequent
input tokens (default 1,000,000); short streams fail. Non-overlap is unconditional:
`eval_offset >= real_train_tokens`, both defaulting to zero, is validated before
model loading or output creation. Counts refer to this same tokenized stream;
the check cannot detect undeclared training overlap. Pin dataset revisions and
use the same tokenizer and source ordering for comparisons.

The slice is cached per evaluator/tokenizer content fingerprint and split into
non-overlapping chunks of at most `seq_len=512` tokens, retaining the final
partial chunk. No target crosses a chunk boundary. A singleton tail has no target;
a slice with no next-token targets fails. `eval_tokens` counts input tokens and
`num_chunks` includes a partial tail. Loss is the sum of FP32 next-token cross
entropies accumulated in FP64 divided by the number of unmasked targets;
`perplexity=exp(loss)`. `eval_micro_batch=32` bounds chunks per forward (`None`
means all chunks), and only `dtype=float32` is supported. Evaluation uses eval
mode, no gradients, isolated RNGs, and finally-based model/device-memory cleanup.

`litl eval TARGET --config eval.yaml [--type hf_perplexity] [--set k=v ...]
[--out eval.jsonl]` validates a flat plugin-parameter YAML before runtime work.
Runs evaluate completed checkpoints in ascending completed-step order. EvalEvent
v1 records use the checkpoint's completed step, summed nullable budget FLOPs,
and recorded wall time, without adding evaluation work. A standalone checkpoint
without run state reports step 0, unknown FLOPs, and 0.0 seconds. A learner snapshot
inside a completed step inherits that step's state. File output is flushed to a
temporary sibling and atomically replaced only after all evaluations succeed.
With `--out`, `<out>.provenance.json` records `schema_version: 1`, `target`,
`evaluator_type`, `resolved_config`, canonical `config_sha256`, local-file
`dataset_sha256` (otherwise null), and `checkpoints` entries with `step` and
`path`. Both files are staged before publication; each replacement is atomic,
without a transaction across the pair. Validation failure publishes neither.
Stdout flushes each record as it completes. CLI help and syntax errors remain
stdlib-only. The evaluation implementation alone establishes no GPU fidelity;
the recorded Step 12 evidence and acceptance scope are in FIDELITY and PROGRESS.
