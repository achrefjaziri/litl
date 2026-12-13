# litl — Build Ladder

Authoritative Step 0–21 implementation sequence. Each step is scoped separately; Step 0 does not authorize implementation of later steps. See `DESIGN.md` for locked invariants and `PROGRESS.md` for verified status.

## Current API amendments (supersede historical prompts below)

The current Step 13 request follows this ladder's `MixtureSource` and
`UCBBanditOptimizer` scope, superseding PROGRESS's provisional EpiSelect
renumbering. Use `src/litl/sources/mixture.py` and
`src/litl/optimizers/bandit.py`, registered as `mixture` and `ucb_bandit` in
`pyproject.toml`. Source sampling implements conditioning only, so it declares
`{CONDITIONABLE}` rather than claiming the historical unimplemented `FILTERABLE`.
See DESIGN's Step 13 contract for schema, sampling, UCB and state semantics.
EpiSelect forecasting remains Step 14; Track B execution/transfer remains Step 19.

Steps 8–11 retain their original prompts as history. Their older
`litl.plugins.*`, `hf_causal_lm`, `hf_stateful`, and learner-mode references are
superseded by `litl.sources.hf`, `litl.learners.hf`, the `hf` entry points, and
explicit `evaluate`/`probe`/`train_step` verbs selected by `loop.learner_plan`.
`LearnerPlan` and `RollbackOptimizerInit` supersede `ProbeMode`; signals are
independent of learner persistence. `EvalRequest` replaces `eval_example_ids`,
grouped `BatchLoss` uses `token_weighted_mean`, and telemetry is `StepEvent` v2.

Commit 1 / Phase 0 removes `loop.batch_size` and `learner.params.inner_steps`:
`optimizer.params.batch_size` owns generation size and `loop.probe_steps` supplies
required positive `steps` to the learner. Trainable HF weights are float32 only;
`eval_micro_batch=32` bounds evaluation rows per forward (`None` disables it).
Causal loss omits the unused final input position. Failed hooks restore pre-hook
parameters even during `train_step()`. Fresh `--out` paths must be missing or
empty; registry discovery and rejected source snapshots are atomic, and replay
IDs must be unique. Cache hits retain logical FLOPs accounting.

The current smoke recipe is `examples/epigen_smoke.yaml`, also exposed through
`recipes/epigen_smoke.yaml`, and tested in `tests/smoke/test_cpu_smoke.py`.
Step 11.5 supersedes startup timing claims below: subprocesses have a 180-second
guard, while summed four-step work must be finite, nonnegative, and below 15s.
`make check` runs `pytest -m "not torch"`; `make check-torch` runs the full suite.
Both keep lint, formatting, and strict typing gates.

The Step 10/11 signal currently implements the documented smoke loss-drop sum;
it does not establish upstream EpiGen reward fidelity. The algorithm changes
listed in [FIDELITY](FIDELITY.md) are planned for Commits 2–4. This Phase 0 work
does not implement Step 12 or authorize 124M recipes or the fidelity/GPU gates.

## 3. AI-Assisted Engineering Workflow

Every step below is **one prompt, one diff review, one git commit**.

- **Universal mechanical gate (`make check`):**
```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy --strict src tests && uv run pytest -m "not torch"

```

* **Diff review checklist (after `make check` is green):**
1. Did the agent touch only the requested files and avoid unrequested abstractions?
2. Do tests cover failure modes (mismatched capabilities, missing IDs, corrupted hooks), not only the happy path?
3. Are all `# type: ignore[code]` comments justified and confined to third-party boundaries?


* **Reset rule:** If a diff is bloated or off-spec, tighten the prompt and regenerate only the task-owned changes. Preserve unrelated work; never run a blanket destructive checkout without explicit authorization.

---

## 4. Incremental Build Ladder

### Milestone 1: Core Harness, Store, Cache, and Contracts

#### Step 0: Repository Scaffold, Guardrails, and Typing Overrides

* **Files:** `AGENTS.md`, `docs/DESIGN.md`, `docs/LADDER.md`, `docs/PROGRESS.md`, `pyproject.toml`, `Makefile`, `.github/workflows/ci.yml`, `src/litl/__init__.py`, `src/litl/py.typed`, `tests/conftest.py`, `tests/test_smoke.py`
* **Core prompt:**
> Before writing code, create the four repository control docs (`AGENTS.md`, `docs/DESIGN.md`, `docs/LADDER.md`, `docs/PROGRESS.md`) with all mandatory patches and Step 0 pending until verified. Initialize a `src`-layout Python 3.11+ library named `litl` using `uv` and `hatchling`. Core deps: `pydantic>=2`, `pyyaml`, `pyarrow`, `numpy`. Dev deps: `pytest`, `pytest-randomly`, `pytest-cov`, `ruff`, `mypy`, `types-PyYAML`. Optional extras placeholders: `torch`, `vllm`, `trl`, `distilabel`, `datadreamer`, `eval`, `trackio`, `wandb`, `viz`. Configure `ruff` (`target-version = "py311"`, `lint.select = ["E", "F", "I", "UP", "B"]`), `pytest` (`addopts = "--strict-markers"`, registering `integration` and `gpu` markers), and `mypy` (`strict = true` with per-module `ignore_missing_imports = true` overrides for untyped third-party packages: `transformers.*`, `datasets.*`, `trl.*`, `vllm.*`, `distilabel.*`, `datadreamer.*`, `lm_eval.*`, `trackio.*`). Add a `Makefile` with `check` running ruff check, ruff format check, mypy strict, and pytest, plus a GitHub Actions workflow. In `tests/conftest.py`, add a `deterministic_cpu` fixture pinning `random`, `numpy`, and (when installed) `torch.set_num_threads(1)` and `torch.use_deterministic_algorithms(True)`. Write `AGENTS.md` enforcing: touch only requested files, no silent `try/except` fallbacks, never weaken tests, no raw tensors across slot boundaries, and every `# type: ignore[code]` requires an explicit error code and justification comment.


* **Automated tests:** Dummy import test; full `make check` passes.
* **Manual check:** Confirm zero heavy ML or plotting deps in core; confirm `mypy` overrides never target `litl.*`.
* **Code run:** `uv sync --all-groups && make check`

#### Step 1: Errors, Typed Interfaces, and Observer Events

* **Files:** `src/litl/core/errors.py`, `src/litl/core/interfaces.py`, `tests/unit/test_interfaces.py`
* **Core prompt:**
> Implement `errors.py` (`LitlError`, `RecipeValidationError`, `CapabilityMismatchError`, `PluginNotFoundError`, `PluginConflictError`, `BudgetExhaustedError`) and `interfaces.py`. Use `Capability(str, Enum)` (`FILTERABLE`, `CONDITIONABLE`, `TRAINABLE`) with subset checking (no linear ordering) and `ProbeMode(str, Enum)` (`STATELESS`, `STATEFUL`). Define frozen dataclasses: `SamplingParams(temperature=1.0, top_p=1.0, top_k=0)`, `Provenance` (including `sampling_params: SamplingParams | None`), `Example`, `Trajectory`, `CheckpointRef`, `DatasetRef`, `GenerationSpec(id: str, n: int, conditioning: dict[str, Any] | None = None, eval_example_ids: tuple[str, ...] = (), metadata: dict[str, Any] = ...)`, `UpdateDirective(example_ids: tuple[str, ...], advantages: tuple[float, ...], metadata: dict[str, Any] = ...)`, `WeightUpdate(examples: tuple[Example, ...], advantages: tuple[float, ...], metadata: dict[str, Any] = ...)` (zero raw tensors), `LoopContext`, `HookSpec(name, version, config_hash, factory)`, `ArtifactRequest`, `ProbeArtifacts` (explicit `pre_eval_losses: dict[str, float]`, `post_eval_losses: dict[str, float]`, `train_loss_curve: tuple[float, ...]`), `SignalResult` (with `diagnostics: dict[str, float | list[float]]`), `StepEvent` (with nullable FLOPs fields `source_gen_flops: float | None`, `source_train_flops: float | None`, `learner_flops: float | None`), and `EvalEvent` (with `cumulative_flops: float | None`). Define `@runtime_checkable` `Protocol`s for `Source`, `TrainableSource`, `Learner`, `Signal`, `Optimizer` (`tell(spec: GenerationSpec, generated_ids: tuple[str, ...], signal: SignalResult) -> UpdateDirective | None`), `Trainer` (`train(target: DatasetRef | RLEnvironment, output_dir: Path)`), `Evaluator`, `RLEnvironment`, and `Observer` (`on_run_start`, `on_step`, `on_eval`, `on_run_end`), with NO class-level defaults on any `Protocol`. Write unit tests for immutability, capability subsets, nullable FLOPs typing, and duck-typed structural conformance.


* **Automated tests:** Frozen dataclasses reject mutation; duck-typed mocks satisfy `isinstance(..., Protocol)` without inheritance; `TRAINABLE` without `CONDITIONABLE` fails subset check; `StepEvent`/`EvalEvent` accept `None` FLOPs.
* **Manual check:** Zero `torch` imports; zero tensors on `UpdateDirective`/`WeightUpdate`; zero class-level defaults on `Protocol`s; `Optimizer.tell` accepts `(spec, generated_ids, signal)`.
* **Code run:** `make check && uv run pytest tests/unit/test_interfaces.py -v`

#### Step 2: Entry-Point Plugin Registry

* **Files:** `src/litl/core/registry.py`, `tests/unit/test_registry.py`
* **Core prompt:**
> Implement `PluginRegistry` and `SlotKind` (`sources`, `learners`, `signals`, `optimizers`, `trainers`, `evaluators`, `envs`, `observers`) backed by `importlib.metadata.entry_points(group=f"litl.{kind.value}")`. Support `register(override=False)`, lazy `load_entrypoints()`, `get()`, and `list_plugins()`. Raise `PluginConflictError` on duplicates when `override=False` and `PluginNotFoundError` listing available names on miss. Let broken entry-point imports fail loudly. Write unit tests with isolated registries and monkeypatched entry points.


* **Automated tests:** Discovery, duplicate conflict, override, miss listing, loud import failure.
* **Manual check:** No `try/except` swallowing import errors inside `load_entrypoints()`.
* **Code run:** `make check && uv run pytest tests/unit/test_registry.py -v`

#### Step 3: Declarative Config and Load-Time Validation

* **Files:** `src/litl/core/config.py`, `tests/unit/test_config.py`
* **Core prompt:**
> Implement frozen Pydantic v2 models (`extra="forbid"`) for `SlotConfig`, `BudgetConfig` (`max_steps`, `max_total_flops`, `max_wall_clock_seconds`—at least one required), `LoopConfig` (including `sample_log_every: int | None = None`), and `RecipeConfig` (including `observers: list[SlotConfig] = []`) with `canonical_hash() -> str`. Implement `validate_recipe(recipe, registry) -> ValidatedRecipe`, returning a small frozen dataclass with `observer_params: tuple[BaseModel, ...]` containing one validated model per observer in recipe order (empty when no observers are configured), rather than returning a single `dict[SlotKind, BaseModel]` that collapses multiple observers. Implement `load_recipe(path, overrides, registry)` with typed dot overrides (`loop.seed=7`). Enforce at load time: (1) every slot's `params` validates against `cls.config_schema`, (2) `optimizer.required_capabilities` is a subset of `source.capabilities` (else `CapabilityMismatchError`), (3) if `getattr(signal_cls, "requires_stateful_probe", False)`, then `learner_cls.mode == ProbeMode.STATEFUL` (else `RecipeValidationError`). Write unit tests covering every failure path and hash determinism.


* **Automated tests:** Extra keys fail; capability and statefulness mismatches fail at load time; dot overrides alter `canonical_hash()`. Validate zero, one, and multiple observers with distinct schemas/params; preserve their order and validate every observer independently, including failure in a later observer; `ValidatedRecipe` rejects field reassignment and passes strict typing.
* **Manual check:** Optional flags read via `getattr(..., default)`.
* **Code run:** `make check && uv run pytest tests/unit/test_config.py -v`

#### Step 4: Exported Plugin Contract Suite

* **Files:** `src/litl/testing/__init__.py`, `src/litl/testing/contracts.py`, `tests/contracts/test_mocks.py`
* **Core prompt:**
> Create reusable pytest mixins in `litl.testing.contracts`: `SourceContractTests`, `TrainableSourceContractTests`, `LearnerContractTests`, `SignalContractTests`, `OptimizerContractTests`, and `ObserverContractTests`. Verify: (1) `Source` determinism when `getattr(src, "is_deterministic", True)` is True, provenance completeness, and `state_dict` round-trip; (2) `Learner` stateless reset invariance, `snapshot()`/`restore()` round-trip, and hook-isolation contract (read-only hooks, dedicated RNG stream, zero leaked handles, no `.backward()`, bit-identical parameter `.grad` tensors and post-step weights on CPU, `create_graph=True` for derivative hooks, and explicit release of hook graphs and probe tensors before `probe()` exits); (3) `Signal` purity; (4) `Optimizer` `state_dict` round-trip; (5) `Observer` read-only non-interference. Add in-memory mocks in `tests/contracts/test_mocks.py` passing all mixins plus a negative test proving a mutating hook fails the contract.


* **Automated tests:** All mixins green on mocks; negative hook-corruption test catches violations.
* **Manual check:** External authors can subclass any mixin in under 15 lines.
* **Code run:** `make check && uv run pytest tests/contracts/ -v`

#### Step 5: `ExampleStore` and Content-Addressed Cache

* **Files:** `pyproject.toml` (dev dep `pyarrow-stubs` if needed for `mypy --strict`), `src/litl/core/store.py`, `src/litl/core/cache.py`, `tests/unit/test_store_cache.py`
* **Core prompt:**
> Implement `ExampleStore` backed by Parquet shards with an ID-to-location index supporting `put_batch(examples) -> tuple[str, ...]` and `get_by_ids(ids) -> tuple[Example, ...]` (raising `KeyError` loudly on missing IDs), preserving `Provenance` and `SamplingParams`. Implement `ContentAddressedCache` storing generation and probe artifacts keyed by SHA-256 over `(component_type, cache_version, canonical_config, input_hashes, seed, sorted_hook_specs)`. Support stateless lookup, stateful trajectory prefix chaining (`key_t = sha256(key_{t-1}, batch_t_hash, learner_config_hash)`), `is_deterministic=False` bypass, atomic writes (`tmp` then `os.replace`), and configurable LRU eviction (`max_cache_gb`). Write unit tests for ID round-trips, missing-ID errors, prefix invalidation, `HookSpec` version invalidation, and LRU eviction.


* **Automated tests:** Round-trip fidelity on `Example` + `SamplingParams`, loud `KeyError` on missing ID, prefix invalidation, LRU eviction under cap.
* **Manual check:** Zero `pickle` usage; shared Parquet storage with no payload duplication.
* **Code run:** `make check && uv run pytest tests/unit/test_store_cache.py -v`

#### Step 6: Compute Budget, `JsonlObserver`, Unified Loop Driver, and Atomic Checkpointing

* **Files:** `src/litl/core/budget.py`, `src/litl/core/observers.py`, `src/litl/core/loop.py`, `tests/unit/test_loop.py`
* **Core prompt:**
> Implement `ComputeBudgetTracker` tracking per-slot estimated FLOPs (`float | None`, `2 * N * D` forward/gen, `6 * N * D` train), learner steps, generated tokens, and wall-clock seconds, with serialization. Propagate `None` to total FLOPs whenever any slot reports unknown (`None`) FLOPs—never coerce `None` to `0.0`—and raise `RecipeValidationError` loudly if `max_total_flops` is configured while a slot reports `None` FLOPs. Implement built-in `JsonlObserver` writing `events.jsonl` (flushed per step) and periodic `samples.parquet` snapshots when `sample_log_every` is set. Implement `LoopDriver` owning `Source`, `Learner`, `Signal`, `Optimizer`, `ExampleStore`, `ContentAddressedCache`, `ComputeBudgetTracker`, and `observers: Sequence[Observer]`. Execute the strict ownership flow (`spec = optimizer.ask(ctx)` → resolve `spec.eval_example_ids` → `batch = source.generate(...)` → `generated_ids = store.put_batch(batch)` → `artifacts = learner.probe(...)` → `sig = signal.compute(artifacts, ctx)` → `directive = optimizer.tell(spec, generated_ids, sig)` → resolve `directive.example_ids` into `WeightUpdate` → `source.update_weights(update)` → emit `StepEvent` to observers). Write atomic checkpoints (`step_XXXXXX.tmp` → `os.replace`) capturing `random`, `numpy`, and `torch` (when present) RNG states, budget, store index, and slot states. Write unit tests verifying full loop, FLOPs termination, `None`-FLOPs propagation and cap rejection, observer non-interference, and bit-exact CPU interrupt-and-resume using `deterministic_cpu`.


* **Automated tests:** Uninterrupted 6-step run matches interrupted-at-3/resumed-to-6 bit-for-bit; `events.jsonl` and `samples.parquet` are valid; FLOPs cap halts cleanly; `None` FLOPs propagates cleanly and raises when `max_total_flops` is set.
* **Manual check:** Confirm `LoopDriver` is the sole caller of `ExampleStore.get_by_ids()`, `source.generate()`, and `source.update_weights()`.
* **Code run:** `make check && uv run pytest tests/unit/test_loop.py -v`

#### Step 7: `LocalExecutor`, Reproducibility Manifest, and CLI Smoke

* **Files:** `src/litl/core/executor.py`, `src/litl/core/manifest.py`, `src/litl/cli.py`, `tests/fixtures/smoke_corpus.parquet`, `tests/smoke/test_cli.py`
* **Core prompt:**
> Implement `Executor` protocol (`submit`, `map`, `barrier`) and `LocalExecutor`. Implement `write_manifest()` recording resolved config, canonical hash, git SHA + dirty diff, installed plugin versions, Python version, and seed. Implement `litl` CLI (`litl search recipe.yaml [--set k=v] [--resume dir]`). Commit a deterministic 200-row synthetic Parquet fixture in `tests/fixtures/smoke_corpus.parquet`. Write an end-to-end CLI smoke test running a 5-step mock recipe verifying `manifest.json`, `events.jsonl`, `samples.parquet`, and `--resume`.


* **Automated tests:** CLI exits 0, writes valid run directory artifacts, resumes cleanly.
* **Manual check:** `litl --help` runs in under 1 second without importing `torch`.
* **Code run:** `make check && uv run litl --help`

---

### Milestone 2: Trainable + Stateful Path (EpiGen)

#### Step 8: `HFSource` (`TRAINABLE` + `CONDITIONABLE`) with Unbiased Log-Prob Recomputation

* **Files:** `src/litl/plugins/sources/hf.py`, `tests/contracts/test_hf_source.py`
* **Core prompt:**
> Implement `HFSource` (`litl[torch]`), `capabilities = frozenset({Capability.TRAINABLE, Capability.CONDITIONABLE})`. Support loading `AutoModelForCausalLM` or initializing a tiny config-only GPT-2 for CPU tests. In `generate()`, record exact `SamplingParams(temperature, top_p, top_k)` into `Example.provenance`, count generated tokens for `2 * N * D` FLOPs, and return immutable `Example`s. In `update_weights(update: WeightUpdate)`: validate every example has `top_p == 1.0` and `top_k == 0` (raise `ValueError` loudly if truncated sampling was used), recompute sequence log-probs under the exact recorded `temperature` (scaling logits by `1 / temperature` before `log_softmax`, masking pad tokens), apply the REINFORCE step with grad clipping, and report `6 * N * D` `update_flops`. Register as `hf_causal_lm`. Pass `TrainableSourceContractTests` on 2-layer GPT-2 CPU, plus tests verifying recomputed log-probs match generation-time log-probs within `1e-5` at temperatures `0.7`, `1.0`, `1.3` and rejecting truncated sampling.


* **Automated tests:** Contract tests pass; log-prob equivalence holds across temperatures; truncated sampling raises `ValueError`; checkpoint round-trip restores exact weights.
* **Manual check:** No autograd graph retained between `generate()` and `update_weights()`; padding tokens strictly masked.
* **Code run:** `uv sync --extra torch && make check && uv run pytest tests/contracts/test_hf_source.py -v`

#### Step 9: `HFLearner` (`STATEFUL` / `STATELESS`) with Gradient-Safe `HookSpec` Isolation

* **Files:** `src/litl/plugins/learners/hf_learner.py`, `tests/contracts/test_hf_learner.py`
* **Core prompt:**
> Implement `HFLearner` registered as `hf_stateless` (`ProbeMode.STATELESS`) and `hf_stateful` (`ProbeMode.STATEFUL`). In `probe(batch, eval_batches, steps, request)`: (1) compute `pre_eval_losses` under `torch.no_grad()`, (2) attach requested `hidden_states`, `grad_hooks`, and `HookSpec` callbacks inside `try/finally` removing all handles on exit, passing each `HookSpec` a dedicated `torch.Generator` seeded from `(step, hook.name)`, (3) run `steps` gradient updates recording `train_loss_curve` and `6 * N * D` FLOPs, (4) compute `post_eval_losses`. Document and test that derivative hooks MUST use `torch.autograd.grad(..., create_graph=True)` and NEVER `.backward()`. Use `retain_graph=True` only when further derivative computation requires it. Explicitly detach hook results and free every hook-owned graph reference and probe tensor before `probe()` exits, including exceptions; retain only tensor-free diagnostics. Pass `LearnerContractTests` on CPU with `deterministic_cpu`, including: (a) a Hutchinson spectral-trace `HookSpec` using `torch.autograd.grad` proving bit-identical **parameter `.grad` tensors AND post-step weights** with vs. without the hook, and (b) a negative test proving a rogue `.backward()` hook fails the gradient-equality check.


* **Automated tests:** Contract tests pass; gradient + weight bit-identity with Hutchinson hook; negative `.backward()` test fails; zero leaked handles, graph references, or probe tensors on normal and exceptional exits.
* **Manual check:** `eval()` / `train()` modes restored accurately around pre/post evals.
* **Code run:** `make check && uv run pytest tests/contracts/test_hf_learner.py -v`

#### Step 10: `EpiplexitySignal` and `ReinforceOptimizer`

* **Mandatory pre-prompt hyperparameter verification:** Before writing the implementation prompt or code, inspect a pinned checkout of `eysu35/EpiGen`. Extract and paste the exact buffer, EMA baseline, reward, and sampling defaults from its repository configs into the prompt, with repository commit, config paths, keys, values, and any config inheritance/override resolution. Do not code defaults from memory. If a relevant default is absent, explicitly document that absence and resolve the intended value before implementation; never invent an upstream default.
* **Files:** `src/litl/plugins/signals/epiplexity.py`, `src/litl/plugins/optimizers/reinforce.py`, `tests/unit/test_epigen_components.py`
* **Core prompt:**
> Using the verified `eysu35/EpiGen` defaults pasted above, implement `EpiplexitySignal` (`requires_stateful_probe = True`) computing buffer loss reduction `sum(pre_eval_losses[k] - post_eval_losses[k])` plus AUC of `train_loss_curve` in `components`. Implement `ReinforceOptimizer` (`required_capabilities = frozenset({Capability.TRAINABLE})`) maintaining a bounded replay buffer of `Example` IDs, EMA baseline `b`, and `frozengen`/`nobuffer` ablation flags. `ask()` emits a `GenerationSpec` with sampled buffer IDs in `eval_example_ids`; `tell(spec, generated_ids, sig)` updates the EMA baseline, appends `generated_ids` to the replay buffer, and returns `UpdateDirective(example_ids=generated_ids, advantages=...)` (or `None` when `frozengen=True`). Pass `SignalContractTests` and `OptimizerContractTests`.


* **Automated tests:** Reward sign and EMA updates verified analytically; `nobuffer` evaluates only current batch; `frozengen` returns `None`; `state_dict` preserves buffer and baseline.
* **Manual check:** Matches the reward formula and exact hyperparameter defaults extracted from the pinned `eysu35/EpiGen` repository configs.
* **Code run:** `make check && uv run pytest tests/unit/test_epigen_components.py -v`

#### Step 11: EpiGen End-to-End CPU Smoke and Resume Test

* **Files:** `recipes/epigen_smoke.yaml`, `tests/smoke/test_epigen_smoke.py`
* **Core prompt:**
> Add `recipes/epigen_smoke.yaml` wiring `hf_causal_lm` + `hf_stateful` + `epiplexity` + `reinforce` on a 2-layer GPT-2 for 4 loop steps. Write `tests/smoke/test_epigen_smoke.py` using `deterministic_cpu` verifying runtime under 30 seconds, per-slot FLOPs logging in `events.jsonl`, `frozengen=true` leaving generator weights unchanged, and bit-exact interrupt-at-step-2 / resume-to-step-4 equivalence on weights and metrics.


* **Automated tests:** Full EpiGen smoke + bit-exact CPU resume passes in CI.
* **Manual check:** Inspect `events.jsonl` and `samples.parquet` to confirm readability and per-slot FLOPs separation.
* **Code run:** `make check && uv run pytest tests/smoke/test_epigen_smoke.py -v --durations=5`

---

### Milestone 2.5: Early 4-GPU Validation Gate (Before Building M3)

#### Step 12: EpiGen Fidelity and 4-GPU Health Gate (Track A)

* **Files:** `recipes/epigen_124m_gate.yaml`, `recipes/full_scale/epigen_124m_full.yaml`, `tests/unit/test_recipes_valid.py`
* **Core prompt:**
> Create `recipes/epigen_124m_gate.yaml` (GPT-2 124M, $H=500\text{–}1000$ steps, $S=10$, batch `32x512`, held-out perplexity on a fixed 1M-token slice of FineWeb with `eval_offset` leakage assertion) and `recipes/full_scale/epigen_124m_full.yaml` (full paper $H=6000$ spec for cluster users). Add `tests/unit/test_recipes_valid.py` ensuring every YAML under `recipes/` passes `load_recipe()` in CI without GPUs. Specify a reference fidelity run of $N=20\text{–}50$ steps against a pinned `eysu35/EpiGen` checkout with identical resolved config, initial generator and learner weights, seed, inputs, and sampling settings. Declare numerical tolerances before execution and compare per-step rewards, buffer losses, and generator loss. Follow with the short 4-GPU soak; do not use short-horizon baseline wins as a gate.


* **Automated tests:** All recipes validate in CI; leakage assertion tested negatively.
* **Manual check (on 4-GPU node — mandatory gate before M3, ~2–4 hours):**
1. Run upstream `eysu35/EpiGen` and the `litl` EpiGen recipe for the same $N=20\text{–}50$ steps with identical config, initial weights, and seed. Record the pinned upstream commit, resolved configs, initialization identity, tolerances, and per-step rewards, buffer losses, and generator loss; all three traces must match within the predeclared tolerances.
2. Only after fidelity passes, run a short 4-GPU soak with `epigen_124m_gate.yaml`. Confirm flat memory after warm-up over hundreds of steps, finite reward variance, and trajectory-equivalent checkpoint resume within declared numerical tolerance.
3. Record held-out FineWeb perplexity and optional `frozengen` comparisons as diagnostics. No requirement to beat a baseline on a single short seed; do not begin M3 until both fidelity and health gates pass.


* **Code run:**

```bash
uv run pytest tests/unit/test_recipes_valid.py -v
# First complete and record the paired upstream/litl N=20-50-step fidelity check.
# Then, on the 4-GPU node, run the health soak:
uv run litl search recipes/epigen_124m_gate.yaml --out runs/m2_gate_epigen
# Optional diagnostic comparison (not a win gate):
uv run litl search recipes/epigen_124m_gate.yaml --set optimizer.params.frozengen=true --out runs/m2_gate_frozengen

```

---

### Milestone 3: Conditioning, External Adapters, Benchmarking, and Scale

#### Step 13: `MixtureSource` and `UCBBanditOptimizer`

* **Files:** `src/litl/plugins/sources/mixture.py`, `src/litl/plugins/optimizers/bandit.py`, `tests/unit/test_mixture_bandit.py`
* **Core prompt:**
> Implement `MixtureSource` (`capabilities = frozenset({Capability.CONDITIONABLE, Capability.FILTERABLE})`) sampling deterministically from named Parquet domains according to `conditioning["weights"]`, preserving original domain ID in `Provenance` and failing loudly on negative or zero-sum weights. Implement `UCBBanditOptimizer` (`required_capabilities = frozenset({Capability.CONDITIONABLE})`) over discrete conditioning configs. Pass `SourceContractTests` and `OptimizerContractTests`.


* **Automated tests:** Proportions match weights; deterministic seeding; bandit converges on a synthetic noisy reward test.
* **Manual check:** Confirm `MixtureSource` fails loudly on invalid weight vectors.
* **Code run:** `make check && uv run pytest tests/unit/test_mixture_bandit.py -v`

#### Step 14: `EpiSelectOptimizer` (Scaling-Law Epiplexity Forecasting)

* **Mandatory pre-prompt hyperparameter verification:** Before writing the implementation prompt or code, inspect a pinned checkout of `eysu35/EpiGen` (or its companion EpiSelect configs). Extract and paste the exact scaling-curve, forecasting, token-budget, and domain-weighting defaults into the prompt, with repository commit, config paths, keys, values, and any config inheritance/override resolution. Do not code defaults from memory. If a relevant default is absent, explicitly document that absence and resolve the intended value before implementation; never invent an upstream default.
* **Files:** `src/litl/plugins/optimizers/episelect.py`, `tests/unit/test_episelect.py`
* **Core prompt:**
> Using the verified scaling-law and weighting defaults pasted above, implement `EpiSelectOptimizer` (`required_capabilities = frozenset({Capability.CONDITIONABLE})`) following Su et al. (2026) (`arXiv:2608.11746`): fit parametric per-domain loss scaling curves from observed probe loss trajectories, forecast marginal epiplexity gain per domain for the upcoming token budget, and update `MixtureSource` domain weights accordingly. Pass `OptimizerContractTests`. Write a quantitative unit test generating synthetic power-law loss curves for 5 domains with known ground-truth exponents and asymptotic entropies, asserting parameter recovery within tolerance and verifying that probability mass concentrates on high-epiplexity (steep reducible loss) rather than high-entropy (flat irreducible loss) domains.


* **Automated tests:** Recovers synthetic scaling-law parameters; distinguishes high-epiplexity from high-entropy domains; `state_dict` round-trips cleanly.
* **Manual check:** Verify numerical stability (bounded least-squares / log-space) on short or noisy early trajectories.
* **Code run:** `make check && uv run pytest tests/unit/test_episelect.py -v`

#### Step 15a: `VLLMSource` Adapter

* **Files:** `src/litl/plugins/sources/vllm_source.py`, `tests/contracts/test_vllm_source.py`
* **Core prompt:**
> Implement `VLLMSource` (`litl[vllm]`), `capabilities = frozenset({Capability.CONDITIONABLE})`, `is_deterministic = False`. Map `conditioning` to prompt templates and `vllm.SamplingParams`, record `SamplingParams` in `Provenance`, and report exact generated token counts for `2 * N * D` FLOPs. Write stub contract tests for CI plus `@pytest.mark.integration` tests for live vLLM.


* **Automated tests:** Stub contract tests pass; clean `ImportError` when extra is missing; cache bypasses due to `is_deterministic = False`.
* **Manual check:** Zero top-level `import vllm` outside `vllm_source.py`.
* **Code run:** `make check && uv run pytest tests/contracts/test_vllm_source.py -v`

#### Step 15b: `DistilabelSource` Adapter

* **Files:** `src/litl/plugins/sources/distilabel_source.py`, `tests/contracts/test_distilabel_source.py`
* **Pre-prompt verification run (mandatory before prompting):**

```bash
uv run --extra distilabel python -c "import inspect, distilabel.pipeline; print(inspect.signature(distilabel.pipeline.Pipeline.run))"

```

* **Core prompt:**
> Using the verified `Pipeline.run` signature pasted above, implement `DistilabelSource` (`litl[distilabel]`), `capabilities = frozenset({Capability.CONDITIONABLE})`, `is_deterministic = False` (configurable for deterministic local pipelines). Disable `distilabel`'s internal caching so `litl` owns caching/seeding, and map leaf `Distiset` rows to immutable `Example`s with provenance and token counts (reporting `flops=None` when backed by a closed API model). Test with stub pipeline in CI plus `@pytest.mark.integration`.


* **Automated tests:** Stub contract tests pass; changing conditioning/seed never returns stale rows.
* **Manual check:** Matches verified installed `distilabel` signature.
* **Code run:** `make check && uv run pytest tests/contracts/test_distilabel_source.py -v`

#### Step 15c: `DataDreamerSource` Adapter

* **Files:** `src/litl/plugins/sources/datadreamer_source.py`, `tests/contracts/test_datadreamer_source.py`
* **Pre-prompt verification run (mandatory before prompting):**

```bash
uv run --extra datadreamer python -c "import inspect, datadreamer; print(inspect.signature(datadreamer.DataDreamer.__init__))"

```

* **Core prompt:**
> Using the verified `DataDreamer` signature pasted above, implement `DataDreamerSource` (`litl[datadreamer]`), `capabilities = frozenset({Capability.CONDITIONABLE})`, `is_deterministic = False`. Namespace `DataDreamer`'s output folder by `(config_hash, seed)` so its disk cache never collides with `litl`'s cache. Map exported rows to immutable `Example`s with provenance and token counts (reporting `flops=None` when backed by a closed API model). Test with stubs in CI plus `@pytest.mark.integration`.


* **Automated tests:** Stub contract tests pass; isolated output folder per `(config_hash, seed)`.
* **Manual check:** Confirm clean isolation if `datadreamer` pins older `transformers`.
* **Code run:** `make check && uv run pytest tests/contracts/test_datadreamer_source.py -v`

#### Step 16: Multi-Seed Benchmark Matrix Runner (`litl bench`)

* **Files:** `src/litl/core/bench.py`, `src/litl/cli.py`, `tests/unit/test_bench.py`
* **Core prompt:**
> Implement `BenchMatrixConfig` fixing `(learner, evaluator, budget, seeds: list[int])` and sweeping over named `(source, signal, optimizer)` entries. Execute every entry across all `seeds`, computing mean, std, and 95% bootstrap CI for evaluation metrics alongside per-slot estimated FLOPs (`source_gen_flops`, `source_train_flops`, `learner_flops`) and wall-clock seconds. Write `bench_results.parquet` and `bench_summary.md`. Preserve unknown closed-API compute as `flops=None`, exclude it from FLOPs-axis plots and FLOPs-normalized comparisons, and report quality/wall time separately. Expose via `litl bench matrix.yaml`. Test on 2 mock methods across 3 seeds.


* **Automated tests:** All `entries × seeds` execute; CIs are finite and ordered; Markdown separates FLOPs and wall-clock columns cleanly.
* **Manual check:** Inspect `bench_summary.md` formatting.
* **Code run:** `make check && uv run pytest tests/unit/test_bench.py -v`

#### Step 17: Transfer Check and Recipe Export (`litl transfer`, `litl export`)

* **Files:** `src/litl/core/transfer.py`, `src/litl/cli.py`, `tests/unit/test_transfer.py`
* **Core prompt:**
> Implement `run_transfer_check(search_report, target_learners, top_k, num_controls)` computing Spearman $\rho$, Kendall's $\tau$, and top-1 regret as diagnostics (emitting a statistical-power warning when total evaluated candidates is under 10 rather than enforcing a hard gate on tiny sample sizes). Implement `export_recipe()` writing a frozen `ScaledRecipe` YAML. Expose via `litl transfer` and `litl export`. Test monotonic, inverted, and low-$n$ warning cases plus export round-trip loading.


* **Automated tests:** Exact $\rho$ and $\tau$ values on synthetic rankings; low-$n$ warning emitted; exported YAML passes `load_recipe()`.
* **Manual check:** No rigid pass/fail gate on small $n$.
* **Code run:** `make check && uv run pytest tests/unit/test_transfer.py -v`

#### Step 18a: `TRLTrainer` and `LMEvalEvaluator` (`litl scale`)

* **Files:** `src/litl/plugins/trainers/trl_trainer.py`, `src/litl/plugins/evaluators/lm_eval.py`, `src/litl/cli.py`, `tests/smoke/test_scale_smoke.py`
* **Core prompt:**
> Implement `TRLTrainer` (`litl[trl]`) accepting `DatasetRef | RLEnvironment` (failing loudly on unsupported types) and `LMEvalEvaluator` (`litl[eval]`) supporting `lm-eval-harness` tasks and held-out perplexity over Parquet/token streams (with `eval_offset` leakage assertion). Expose `litl scale scaled_recipe.yaml`. Write a CPU smoke test running a tiny 2-layer GPT-2 `TRLTrainer` + held-out perplexity eval on `tests/fixtures/smoke_corpus.parquet`.


* **Automated tests:** CPU smoke produces checkpoint + finite perplexity; leakage violation raises `ValueError`.
* **Manual check:** Clean dispatch between `DatasetRef` SFT and `RLEnvironment` RL fine-tuning.
* **Code run:** `make check && uv run pytest tests/smoke/test_scale_smoke.py -v`

#### Step 18b: `FSDPTrainer` (GPU-Only Integration Step)

* **Files:** `src/litl/plugins/trainers/fsdp_trainer.py`, `tests/integration/test_fsdp_trainer.py`
* **Core prompt:**
> Implement `FSDPTrainer` using PyTorch FSDP2 (`torch.distributed.fsdp.fully_shard`) launched via `torchrun` through `LocalExecutor` for 1B–8B runs on 4–8 GPUs. Add a `@pytest.mark.gpu` multi-GPU integration test (skipped in CPU CI) verifying 2-GPU sharded training + checkpoint save/reload on a small Llama/GPT-2 model.


* **Automated tests:** Passes `mypy --strict` in CPU CI; passes `@pytest.mark.gpu` on 2+ GPUs.
* **Manual check:** Distributed checkpoint saving avoids rank-0 OOM.
* **Code run:** `make check` (CPU) and `uv run pytest -m gpu tests/integration/test_fsdp_trainer.py -v` (4-GPU node).

---

### Milestone 4: 4-GPU Demo Validation, External Plugin Proof, and Docs

#### Step 19: Short-Horizon 4-GPU Validation Recipes (Tracks B & C) + Full-Scale Templates

* **Files:** `recipes/episelect_commonpile_124m_to_350m.yaml`, `recipes/bench_track_c_gsm8k_arc.yaml`, `recipes/full_scale/episelect_1b_full.yaml`
* **Core prompt:**
> Create short-horizon 4-GPU validation recipes for Track B (3–5 Common Pile domains, ~50M tokens, 124M probe → 350M transfer vs. uniform) and Track C (`litl bench` comparing open-loop `distilabel` and `DataDreamer` vs. closed-loop conditioning on 1k–2k synthetic GSM8K/ARC examples for a 0.5B–1.5B SFT student), plus full-scale cluster templates in `recipes/full_scale/`. Track C MUST use a local open-weight teacher with known parameter count `N`, record its identity/revision/count and generated token count `D`, and count generation as `2 * N * D`. Supplementary closed API models must record `flops=None` and never appear on the FLOPs axis. Gate on end-to-end execution and directional sanity, with no requirement to beat baselines on a single short seed. Ensure all pass `tests/unit/test_recipes_valid.py`.


* **Automated tests:** All recipes validate cleanly in CPU CI.
* **Manual check (4-GPU node, under ~1 day total across Tracks A–C):**
* Track B: Verify end-to-end domain selection and 124M → 350M transfer; EpiSelect shifts weight mass off flat domains. Report FineWeb/OpenWebText perplexity and the uniform control without requiring a single-short-seed win.
* Track C: Verify all open-loop and closed-loop entries execute end-to-end and produce a complete FLOPs-normalized `bench_summary.md` with held-out accuracy, per-slot FLOPs, wall time, and configured seeds. Verify the local open-weight teacher has a known parameter count, generation uses `2 * N * D`, and any supplementary closed API entry records `flops=None` and is excluded from the FLOPs axis. No short-seed baseline-win requirement.


* **Code run:**

```bash
uv run pytest tests/unit/test_recipes_valid.py -v
uv run litl bench recipes/bench_track_c_gsm8k_arc.yaml --out runs/v1_track_c

```

#### Step 20: External Geometric-Proxy Plugin Proof and Documentation

* **Files:** Separate repo `litl-geo-demo/` (`pyproject.toml`, `src/litl_geo_demo/signal.py`, `tests/test_plugin.py`), plus `docs/concepts.md`, `docs/recipes.md`, `docs/writing-a-plugin.md`
* **Core prompt:**
> Create a standalone external package `litl-geo-demo` registering a Hutchinson spectral-geometry signal via `[project.entry-points."litl.signals"]` using `HookSpec` (`torch.autograd.grad(..., create_graph=True)`, never `.backward()`, explicit detachment and release of hook graphs/probe tensors before `probe()` exits, bit-identical parameter `.grad` tensors and post-step weights on CPU, dedicated RNG stream, emitting top-$k$ spectral diagnostics via `SignalResult.diagnostics`). Verify it passes `SignalContractTests` and executes inside `litl search` with ZERO edits to `src/litl/`. Write concise docs covering the 6-slot model, capability sets, `HookSpec` isolation, the Track A/B/C recipe gallery (explicitly noting 4-GPU reduced-horizon validation vs. full-scale templates), and the plugin authoring checklist.


* **Automated tests:** External plugin passes contract tests and runs end-to-end via entry-point discovery.
* **Manual check:** `git status` inside `litl` shows zero edits to `src/litl/` while `litl-geo-demo` runs and logs spectral diagnostics into `events.jsonl`.
* **Code run:** `uv pip install -e ./litl-geo-demo && uv run pytest ./litl-geo-demo/tests -v && make check`

---

### Post-v1 Extension (Zero Core Edits)

#### Step 21: Live Tracking Observers and Automatic Reports (`litl[trackio]`, `litl[wandb]`, `litl[viz]`)

* **Files:** `src/litl/plugins/observers/trackio_observer.py`, `src/litl/plugins/observers/wandb_observer.py`, `src/litl/viz/report.py`, `src/litl/cli.py`, `tests/unit/test_viz_observers.py`
* **Core prompt:**
> Implement `TrackioObserver` (`litl[trackio]`) and `WandbObserver` (`litl[wandb]`) consuming `StepEvent` and `EvalEvent` while keeping `JsonlObserver` active as the local source of truth. Implement `litl report run_or_bench_dir` (`litl[viz]`) reading strictly from `manifest.json`, `events.jsonl`, `samples.parquet`, and `bench_results.parquet` to generate an HTML/PNG dashboard: FLOPs-normalized Pareto curves with CI bands (excluding closed API entries with `flops=None` from the FLOPs axis), per-slot FLOPs breakdown, loop health (reward vs. EMA baseline, grad norm, pre/post loss delta), conditioning weight drift, transfer scatter, and early/mid/late sample diff tables.


* **Automated tests:** Observers pass `ObserverContractTests` with stubs; `litl report` renders a valid HTML report from the Step 11 smoke run artifacts.
* **Manual check:** Open the generated HTML report in a browser and confirm every chart renders cleanly from real `events.jsonl` data.
* **Code run:** `uv sync --extra viz && make check && uv run litl report runs/smoke_test --out runs/smoke_report.html`
