# litl — Progress

- [x] Step 13 — **COMPLETE, verified and uncommitted**: the current request explicitly
  selects LADDER Step 13 (`MixtureSource` + `UCBBanditOptimizer`). This supersedes
  the provisional EpiSelect renumbering below. The implementation contract is in
  DESIGN; EpiSelect remains a separate Step 14. All requested gates exited 0;
  detailed TDD and verification results are recorded at the end of this file.

- [x] Step 12.5 — **COMPLETE**. All Pass A assertions are preserved; the UX fixes,
  public group reducer/hook contracts, scoped TF32, 124M checkpointing defaults,
  and runnable external-plugin example are verified. All three required gates
  exited 0. **Step 12 is COMPLETE** within the recorded GPU evidence scope,
  unblocking **Step 13 (EpiSelect)**. No later algorithm or commit is included.

Only verified work is complete. Step 0 was verified with `uv sync --all-groups && make check` (Ruff lint/format, strict mypy, and pytest all passed). Later GPU gates require their recorded evidence; scaffold checks do not satisfy them.

Earlier verification notes retain their status at the time they were written.
The Step 12 / 12.5 entry below supersedes their pending-GPU statements and records
the current acceptance scope.

- [x] Step 0 — Repository scaffold, control docs, guardrails, and typing overrides (verified).
  - Reverified with Ruff `E/F/I/UP/B`, strict pytest markers, generated-ID handoff, and nullable FLOPs documentation.
- [x] Step 1 — Errors, typed interfaces, and observer events (verified).
  - `make check` passed: Ruff lint/format, strict mypy, and 90 tests; all 89 unchanged Pass A tests also passed separately.
  - Amendment verified: StrEnum, ClassVar plugin metadata, generation/update accounting, probe controls and accounting, source checkpoints, paired-length validation, and step telemetry; `make check` passed (Ruff lint/format, strict mypy, 134 tests).
  - Polish verified: modality-agnostic `Example.payload` with text/chat/time-series coverage, preserved generated-token accounting, recipe-error inheritance, and pinned plugin lifecycle methods; `make check` passed (Ruff lint/format, strict mypy, 141 tests).
- [x] Step 2 — Entry-point plugin registry (verified).
  - `make check` passed (Ruff lint/format, strict mypy, 169 tests); `uv run pytest tests/unit/test_registry.py -v` passed all 28 cases, covering lazy discovery, isolation, collisions/overrides, sorted misses, invalid names, uncaught load failures, and import without torch.
- [x] Step 3 — Declarative config and load-time validation (verified).
  - Design clarified before implementation: return a frozen `ValidatedRecipe` with ordered `observer_params: tuple[BaseModel, ...]` so multiple observers retain their separately validated parameters.
  - `make check` passed (Ruff lint/format, strict mypy, 335 tests); `uv run pytest tests/unit/test_config.py -v` passed all 166 unchanged Pass A cases. Verified frozen models, canonical hashing, typed overrides, ordered observer parameters, and class-only schema/capability/statefulness validation with chained errors.
- [x] Step 4 — Exported plugin contract suite (verified).
  - Six framework-independent pytest mixins use the locked Step 1 interfaces; Python/NumPy mocks cover both learner modes, with every test subclass under 15 lines. Negative checks cover determinism, state/checkpoint restoration, hook gradient/weight/RNG isolation and exceptional cleanup, signal purity, observer non-interference, and invalid FLOPs/state. Fresh-subprocess and AST checks verify zero torch imports.
  - `make check` passed (Ruff lint/format, strict mypy, 405 tests); `uv run pytest tests/contracts/ -v` passed all 70 contract tests.
- [x] Step 5 — ExampleStore and content-addressed cache (verified).
  - Atomic Parquet shards and checkpoint-restorable indexes share a strict plain/NumPy JSON codec with persistent LRU caching; verified exact array bits, ID-only generations, hook/prefix invalidation, deterministic bypass, and no pickle or torch imports. Added `pyarrow-stubs` after strict mypy required it.
  - `make check` passed (Ruff lint/format, strict mypy, 464 tests); `uv run pytest tests/unit/test_store_cache.py -v` passed all 50 unchanged Pass A cases. Additional temporary-directory checks verified replacement caps and failed-write cleanup.
  - NumPy scalar codec amendment verified: dtype/raw-byte encoding preserves scalar types and bits through store/cache round-trips, including signed zero and NaN payloads; malformed byte lengths and object-containing dtypes fail loudly. `make check` passed (473 tests), and the store/cache suite passed all 59 cases; the original 50 acceptance tests are unchanged.
- [x] Step 6 — Compute budget, JsonlObserver, loop driver, and atomic checkpoints (verified).
  - Nullable FLOPs accounting, driver-owned slot/cache flow, flushed JSONL and atomic Parquet telemetry, and atomic checkpoints using the shared plain-value codec. Verified RNG-last, bit-exact CPU resume and crash rewind, observer non-interference, failed-snapshot cleanup, and imports without torch.
  - `make check` passed (Ruff lint/format, strict mypy, 568 tests); `uv run pytest tests/unit/test_loop.py -v` passed all 95 unchanged Pass A cases. No test files modified.
  - Hardening verified: source-update trajectory keys invalidate shared generation caches independently of learner mode and survive checkpoint resume; malformed keys fail loudly. Unknown FLOPs under a cap are rejected before mutating budget counters. `make check` passed (571 tests), and the Step 6 suite passed all 98 cases.
- [x] Step 7 — LocalExecutor, reproducibility manifest, and CLI smoke (verified).
  - Synchronous Future execution, atomic manifests with git state and unloaded entry-point metadata, and lazy argparse search with typed plugin construction, built-in telemetry, and checkpoint/run-directory resume. Non-finite recipe values fail before manifest replacement.
  - `uv sync --all-groups` installed the console script; `make check` passed (Ruff lint/format, strict mypy, 600 tests), `uv run litl --help` succeeded, and `uv run pytest tests/smoke/test_cli.py -v` passed all 29 unchanged Pass A cases. Console/module help measured about 0.09 seconds; fresh imports load neither torch nor pyarrow. No test files modified.
- [x] Step 7.5 — Public API clarity and docstrings (verified).
  - Explicit module exports and lightweight `litl.core` plugin re-exports; documented ownership, state/snapshots, nullable FLOPs, hooks, cache/rollback semantics, and the 11-step runtime/on-disk schema, with a ten-line external contract guide.
  - `make check` passed (Ruff lint/format, strict mypy, 600 tests). AST comparison confirmed unchanged existing runtime bodies, imports, signatures, and defaults; tests are unchanged. Fresh core/CLI imports load no NumPy, PyArrow, Torch, or storage/execution modules.
- [x] Milestone 1.5 — Dogfood blocker fixes and bounded guards (verified).
  - Fixed H1/H2/H3/M1/M2/M3/M4/M6/L1: resolved defaults and finite config validation, cached source-state replay, nonmutating resume preflight, preserved manifests with resume history, and aligned persistence/snapshot contracts. Checkpoints now carry recipe identity; non-budget changes and legacy checkpoints without fingerprints fail before restoration.
  - Added a 32-shard immutable read LRU and optional framework-independent backend RNG isolation hook. Regression tests cover cache hits/eviction, contract failures, and rejected resumes without file/slot/observer mutation.
  - `uv run --frozen env UV_FROZEN=1 UV_NO_SYNC=1 PYTHONDONTWRITEBYTECODE=1 make check` passed: Ruff lint/format, strict mypy (25 files), and 735 tests (11.24 s). Only the 12 authorized files changed; `dogfood/`, dependency files, and later ladder steps remain untouched.
  - Documentation sync verified: docstrings and DESIGN now cover resolved recipes, resume provenance, split source state, persistence/typing rules, backend RNG checks, and the 32-shard read cache; `make check` passed (Ruff lint/format, strict mypy, 735 tests), with unchanged runtime ASTs/signatures and test bytes.
- [x] Step 8 — HFSource and unbiased log-probability recomputation (verified).
  - Registered lazy `litl.sources.hf:HFSource` as `hf`, using the Pass A API recorded before implementation and superseding LADDER's older path/name. Frozen configuration, recorded-temperature completion updates, exact FLOPs, plain control state, and atomic safetensors/AdamW checkpoints; truncated-policy updates fail as required by DESIGN.
  - Added `torch>=2.6,<3`, `transformers>=4.57,<5`, and `safetensors>=0.5,<1` (no previous bounds in DESIGN/LADDER). `uv sync --all-groups --extra torch` resolved Torch 2.15.0, Transformers 4.57.6, and safetensors 0.8.0 with a clean lock update.
  - `make check && uv run pytest tests/unit/test_hf_source.py -v` passed: Ruff lint/format, strict mypy (28 files), all 783 tests, and all 48 unchanged Pass A cases. Verified exact temperature recomputation, bit-exact AdamW continuation, safe checkpoint loading, and lazy core/CLI imports. An additional CPU check confirmed updates preserve Python/NumPy/Torch RNG, restore model mode, and clear gradients. No test files modified.
  - Review amendment verified on CPU: AdamW checkpoints load with `map_location="cpu"`, allowing optimizer restoration to place parameter moments on the model device while retaining CPU step counters. `make check && uv run pytest tests/unit/test_hf_source.py -v` passed again (783 full-suite tests, 48 HFSource cases), including fresh-process core/manifest/CLI import isolation; tests remain unchanged.
  - FLOPs currently count completion tokens as required by Step 8 tests; future long conditional prompts need accounting for the prompt tokens processed during forward/backward passes.
- [x] Step 9 — HFLearner and second-order hook isolation with explicit graph cleanup (verified on CPU).
  - Registered lazy `litl.learners.hf:HFLearner` as `hf`, using the nine-field Pass A API recorded before implementation and superseding LADDER's older path/names. Added both probe modes, token-sum loss/nonpadding FLOPs, typed hooks on isolated math-SDPA forwards, and atomic safetensors/CPU AdamW checkpoints including plain control state. Arbitrary hook derivative compute remains unknown (`flops=None`).
  - `uv sync --all-groups --extra torch` and `make check && uv run pytest tests/unit/test_hf_learner.py -v` passed: Ruff lint/format, strict mypy (31 files), all 870 tests, and all 87 unchanged Pass A cases. Verified bit-identical hook isolation/resume, 20-probe graph/tensor cleanup in both modes, rogue-hook rollback, and lazy imports. Additional offline checks verified malformed AdamW moments leave live state unchanged and failed snapshot writes remove staging files. No test files modified.
  - Review amendment verified: hooks now run once before the final inner update, and byte comparisons handle strided parameters. The full check and all 87 learner tests passed again; offline three-update checks verified call count, timing/seed, and late-failure rollback in both modes. Kept whole-probe backups and honest unknown hook FLOPs; `HANDOFF.md` records memory optimization before 1B+ runs and typed hook compute reporting before Step 20. Tests remain unchanged.
- [x] Step 9.5 — Minimal learner verb split and Step 9 audit cleanup (verified on CPU).
  - Added explicit `evaluate`/`probe`/`train_step`, ordered per-example losses, split model FLOPs, unconditional probe rollback, and persistent updates without full model/AdamW backups through one shared update helper. `LoopConfig.probe_mode` defaults to stateful and owns routing, cache behavior, and resume identity; one learner fixture exercises every verb.
  - Pass A test files remain unchanged. The authorized follow-up adds the `EvalResult` export in `src/litl/core/__init__.py` and migrates the obsolete `Learner.mode` metadata case in `tests/unit/test_interfaces.py` to `Learner.config_schema`. `make check && uv run pytest tests/unit/test_hf_learner.py -v` passed: Ruff lint/format, strict mypy (31 files), all 922 tests, and all 116 HF learner tests, including loss fidelity, clone avoidance, hook isolation, 20-step graph cleanup, rollback, exact resume, and lazy imports.
- [ ] Step 10 — EpiplexitySignal and ReinforceOptimizer (optimizer and smoke signal verified; full upstream reward fidelity pending).
  - CI split verified locally: automatic `check` stays Torch-free and checks lint/types over all files; its base pytest suite excludes the two HF modules covered by the opt-in `torch` job. Manual `workflow_dispatch` input `run_torch_tests` enables the full suite with `--extra torch`, including HF, REINFORCE, and Torch checkpoint paths. Both job commands passed Ruff and strict mypy (34 files): 836 tests without Torch (26.67 s), and all 1,000 tests with Torch (74.38 s). Workflow YAML and whitespace checks passed; tests and library code are unchanged. `tests/smoke/test_cpu_smoke.py` does not exist yet; the full suite will discover it when added.
  - HF optional-dependency typing repair verified: reproduced and fixed 13 strict-mypy errors with Torch, Transformers, and safetensors absent. Narrow, justified third-party import/base suppressions preserve the Tensor hook API; callable boundary casts replace the three untyped Transformers call suppressions. Strict mypy passed in separate core-only and Torch-enabled environments (34 files each); Torch-enabled `make check` passed Ruff lint/format and all 1,000 tests (94.49 s). All 78 optimizer tests also passed without Torch. The targeted HF hook-type test confirmed that HF runtime tests need the extra, motivating the separate CI job recorded above; tests were unchanged.
  - [x] ReinforceOptimizer: registered the framework-free plugin with zero-initialized EMA, ID-only bounded FIFO, local seeded sampling, both ablations, and atomic validated control-state loading. `uv sync --all-groups --extra torch` and `make check && uv run pytest tests/unit/test_reinforce_optimizer.py -v` passed: Ruff lint/format (39 files), strict mypy (34 files), all 1,000 tests (100.49 s), and all 78 optimizer tests (24.61 s). Verified recipe capabilities, import/RNG isolation, exact math, malformed-state rejection, and bit-exact three-step checkpoint continuation. Pass A test bytes are unchanged; LoopDriver and dependency lock are unchanged.
  - Pass A verified before implementation: 78 tests collected and failed only for the missing module; test-only Ruff and strict mypy passed. Pass B freezes `tests/unit/test_reinforce_optimizer.py` (SHA-256 `feb5ec5dcbda1be10b4cbe4b7342e8c561068b0af00963685051792cdb02742d`). The requested API is `litl.optimizers.reinforce:ReinforceOptimizer`, entry point `litl.optimizers/reinforce`, superseding LADDER's older path.
  - Upstream defaults verified from pinned `eysu35/EpiGen` commit `473ee8cc8eca16db28e16a4a06f362bfda18dff6`: `configs/glue_table/epigen.yaml` has `H: 6000`, `S: 10`, `batch_size: 32`, `seq_len: 512`, `lr_learner: 1e-5`, `lr_generator: 1e-6`, `tau: 1.0`, `beta: 0.99`, `sample_from_buffer: 16`, `reward_mode: epiplexity`, `freeze_generator: false`, `seed: 42`, `prompt: ""`. Configs are standalone, with no inheritance; `frozengen.yaml` changes `freeze_generator` to `true`, and `nobuffer.yaml` changes `reward_mode` to `no_buffer`. `launch_all.sh` adds no overrides; the two-rank `train.slurm` resolves local batch size to 16 and local replay sample to 8 whole batches. `launch_seeds.sh` defaults to seed 1 and tag/output/checkpoint-interval overrides, without changing optimizer defaults.
  - Preimplementation resolution: upstream `datagen/buffer.py` uses `Buffer(maxlen=None)`, samples whole batches, and defines no bounded capacity or individual-ID sample default. Require explicit `buffer_size` and `buffer_sample_size` (nonnegative ID counts); default only `batch_size=32`, `ema_decay=0.99`, `frozengen=False`, `nobuffer=False`. No conditioning or advantage-normalization knobs. `datagen/train.py` starts baseline at `0.0`, computes `reward - old_baseline`, then updates the EMA; frozen generation retains bookkeeping, while `nobuffer` retains no IDs. Use local seeded sampling and a bounded FIFO of IDs; state contains only version, baseline, and IDs. Keep LoopDriver and its empty optimizer metrics unchanged.
  - Fidelity boundary: upstream full-softmax sampling uses temperature `tau` (no top-k/top-p config); its reward is the decrease in mean sampled-batch loss including the current batch, using a copied learner. This optimizer consumes the supplied scalar signal only. Step 11 supplies LADDER's named-evaluation loss-drop sum; current-plus-replay reward aggregation and full upstream fidelity remain future work.
- [x] Step 11 — EpiGen CPU smoke and bit-exact resume (verified on CPU).
  - Pass B scope recorded before implementation: retain the Pass A tests unchanged; add root README/package metadata, `examples/epigen_smoke.yaml` and an offline model-preparation script. Preserve LADDER/Pass A's `recipes/epigen_smoke.yaml` path as a symlink to the example, using the established `hf`/`hf`/`epiplexity`/`reinforce` names.
  - Required prerequisite: supply the missing framework-free `EpiplexitySignal` with the documented sum of pre/post evaluation loss drops and unit-spaced trapezoidal training-loss AUC in components. Empty replay has zero reward; matching empty pre/post maps are valid on the first step. Reject mismatched maps, missing curves, non-finite losses/results, and invalid configuration. This smoke calculation does not establish upstream reward-aggregation fidelity; Step 12 remains pending. The pinned Step 10 defaults above are unchanged; smoke batch/token/step sizes are explicitly reduced for CPU verification.
  - Verification plan: test the full suite with the Torch extra and the existing core-only CI selection without it, adding the two HF smoke execution cases to the Torch job's coverage. Keep smoke schema/README/lazy-import checks in the core-only job and strict typing over all source/tests in both environments. Record direct CLI time, artifacts, and friction before marking completion.
  - Dogfooding 1: prepared the 987,072-parameter local model with `uv run --extra torch python examples/prepare_smoke_model.py --out /tmp/litl-smoke-model`. From the repository root, `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --extra torch litl search recipes/epigen_smoke.yaml --out /tmp/litl-smoke-run` exited 0 in **23.93 seconds**, measured by `/usr/bin/time` including startup. Artifact-derived summary: 4 loop steps, 8 examples, 8 sample rows, 64 generated tokens, 8 learner updates, checkpoints `step_000002`/`step_000004`, and no staging leftovers. Estimated FLOPs: source generation 126,345,216; source training 379,035,648; learner 1,066,037,760; total 1,571,418,624. Rewards were `[0.0, -0.19227385520935059, 0.09834718704223633, -0.3830995559692383]`; this verifies finite measurements and a positive loss drop, not a quality-win claim.
  - Friction resolved/documented: the requested `examples/` location conflicted with the tested `recipes/` path (one YAML plus symlink); the real signal prerequisite was missing (added without changing LoopDriver/HF slots); offline execution needs a one-time local model preparation, and the helper refuses overwrites; use single-threaded CPU math for the small workload. The CLI currently prints no success summary, so README points to run artifacts. Full Torch CI remains opt-in via `workflow_dispatch`/`run_torch_tests=true`.
  - Final verification: `uv run --extra torch pytest tests/smoke/test_cpu_smoke.py -v` passed all 7 unchanged tests (106.85 s across model preparation and four separate CLI executions). Torch-enabled `make check` passed Ruff lint/format, strict mypy over all 38 source/test files, and all **1,040 tests** (148.90 s). Core-only `make check` passed the same lint/type gates and **874 tests** (18.66 s), using the CI matrix: the two HF smoke execution cases were deselected and the existing two HF modules excluded; all are covered by the full Torch run. Torch/Transformers/safetensors absence was explicitly verified in an isolated core environment, with separate mypy caches for the two environments. No HF implementation or typing changes were needed.
  - Existing tests are unchanged from Pass A, including smoke SHA-256 `6661775abc29aa84708f669bea057b0b59a2fbc2b817785599d75c15fb9e8227`; only a new 30-case signal unit/contract suite was added. The offline preparation helper also passed standalone strict mypy and manual absent-dependency, overwrite-refusal, and failed-serialization cleanup checks. Step 12 fidelity/GPU gates remain pending.
- [x] CLI startup profiling follow-up — repair and timing-gate follow-up verified.
  - Profiles under `dogfood/import_profile_20261211T150902Z/` found unnecessary Pydantic/core-interface and registry imports before help parsing; PyArrow/NumPy/Torch were already absent. CLI import, help, and parser errors now stay within the standard library, resolving core imports/default registry only for search. Four new import-blocker regressions failed before the repair and passed afterward; all pre-existing tests and timeouts are unchanged.
  - Warm three-run help medians fell from 158–162ms to 59–61ms for the direct console script, and about 194ms to 90–95ms for `uv run --no-sync`, across bytecode-write settings. Eight profiled four-step CPU runs completed with bit-identical events except elapsed time. Required backend imports and other off-CPU delays still vary; populated bytecode is read even with `PYTHONDONTWRITEBYTECODE=1`. The measurements do not establish NFS plus disabled bytecode as the sole cause of earlier delays.
  - With bytecode writes enabled, core-CI `make check` passed Ruff/format, strict mypy (38 files), and 878 tests (2 existing deselections). Full Torch `make check` passed the same lint/type gates and 1,042 tests, but console help hit its existing 1s timeout and frozen-generator smoke hit its existing 30s timeout. The timing-gate follow-up is verified in Step 11.5 Part 2 below.
- [x] Step 11.5 Part 2 — Decouple functional gates from host/NFS startup jitter.
  - Test-gate rule: help and backend-free HF validation use 30s deadlock guards; CPU smoke uses a 180s subprocess guard plus a finite, nonnegative sum of per-step `wall_clock_seconds` below 15s. Existing stdlib-only import blockers enforce CLI import isolation; functional, artifact, FLOPs, frozengen, and bitwise-resume assertions remain unchanged. No `src/` changes.
  - Verification: core-only `make check` passed 878 tests (2 CI deselections, 12.66s); full Torch `make check` via `uv run --extra torch` passed all 1,044 tests (193.53s). Both passed Ruff lint/format (45 files) and `mypy --strict src tests` (38 files), exited 0, and had no timing failures. Recorded four-step totals were 0.496s reference, 0.608s resumed, and 0.413s frozen. Logs, commands, events, and assertion-preservation review: `dogfood/step11_5_part2_20261211T153156Z/`.
- [x] Step 11.5 Part 3 — Dogfooding library fixes (verified on CPU).
  - Added slot-specific HF model-load errors, shared marker-based core/full-Torch gates, old-baseline REINFORCE telemetry, auditable training curves, and optional evaluation-key reward scoping. LoopDriver rejects non-finite floats and float values with non-string keys before source updates; non-float metadata passes through unchanged and stays out of metrics. The user-authorized correction updates only the conflicting block in `tests/unit/test_loop.py`; all other Pass A test files remain byte-identical. No Step 12 fidelity claim.
  - Both required gates exited 0: Torch-free `make check` passed 957 tests (125 deselected, 36.50s); `uv run --frozen --extra torch env UV_NO_SYNC=1 make check-torch` passed all 1,082 tests (244.48s). Both passed Ruff lint/format (46 files) and strict mypy (39 files), with no timing failures; CPU smoke retained artifact, FLOPs, frozen-generator, exact telemetry, and bitwise-resume checks. Final logs, commands, environment checks, events, and test-scope audit: `dogfood/step11_5_part3_final_20261211T222156Z/`. Earlier invalid-path CLI and 24 offline load-boundary checks: `dogfood/step11_5_part3_pass_b_20261211T155626Z/`.
- [ ] Commit 1 / Phase 0 — Independent fixes, scale safety, and config cleanup (Pass B verification pending).
  - Scope fixed before implementation: protect fresh `--out` before construction/writes; recover pre-hook weights/gradients on failure; validate HFSource AdamW snapshots atomically; reject duplicate REINFORCE IDs; stage registry groups atomically; chunk HF evaluation with shifted, zero-copy logits loss; require float32 trainable master weights; remove `loop.batch_size` and `inner_steps`, requiring explicit positive learner steps.
  - Keep Pass A assertions unchanged. The sole contract-suite adjustment gives sequential optimizer transitions distinct step-scoped IDs and reuses the same continuation IDs after restoring state. Clean up the smoke recipe and record logical FLOPs on cache hits without changing accounting behavior.
  - Reconcile historical API guidance in DESIGN, LADDER, HANDOFF, and README; [FIDELITY](FIDELITY.md) separates planned Commit 2–4 parity from deliberate deviations using the clean pinned upstream checkout. No Step 12 algorithms, 124M recipes, paired-run result, or GPU health claim is authorized here.
  - Verification attempted with Pass A test bytes unchanged: Torch-free `make check` passed Ruff/format and strict mypy, then reported 980 passed, 1 failed, 173 deselected (39.55s). Torch/Transformers/safetensors absence was explicitly checked. `uv run --frozen --extra torch env UV_NO_SYNC=1 make check-torch` passed the same static gates, then reported 1,153 passed and 1 failed (431.98s), including passing HF numerical/rollback/snapshot tests and all seven smoke cases.
  - Both gates are blocked by the same stale Pass A assertion in `test_loop_accepts_positive_intervals_and_optional_sample_logging`: it still expects `LoopConfig.model_validate({})` to fail for the former required batch size. The migrated schema/default tests require that empty configuration to succeed. Approval requested to replace only this obsolete rejection input with `{"batch_size": 1}`, preserving removed-field rejection coverage. Do not mark Phase 0 verified until that conflict is resolved and both gates exit 0.
  - The initial focused run exposed two per-example evaluation differences of 1.11e-6 against the unchanged 1e-6 tolerance. Accumulating FP32 token losses in FP64 resolved them; all 20 targeted reduction/config cases and all 165 HF learner cases in the full gate passed. No test threshold was relaxed.
- [x] Step 12 — **COMPLETE**: controlled CUDA parity, 4×1-GPU health soak,
  isolated resume evidence, external dogfooding and Step 12.5 fixes accepted.
- [x] Step 13 — MixtureSource/UCBBanditOptimizer, all requested gates passed.
  The current request selects LADDER's numbering and supersedes the Step 12.5
  handoff's provisional EpiSelect renumbering.
- [ ] Step 14 — EpiSelectOptimizer; requires separate upstream-default verification
  and authorization before implementation.
- [ ] Step 15a — VLLMSource adapter.
- [ ] Step 15b — DistilabelSource adapter; verify installed signature first.
- [ ] Step 15c — DataDreamerSource adapter; verify installed signature first.
- [ ] Step 16 — Multi-seed benchmark matrix runner.
- [ ] Step 17 — Transfer diagnostics and recipe export.
- [ ] Step 18a — TRLTrainer, LMEvalEvaluator, and scale CLI.
- [ ] Step 18b — FSDPTrainer GPU integration.
- [ ] Step 19 — Tracks B/C execution and directional sanity; local open-weight teacher and FLOPs accounting.
- [ ] Step 20 — External geometric-proxy plugin proof and documentation.
- [ ] Step 21 — Post-v1 tracking observers and automatic reports.

- [x] Commit 2 — Core contracts (Pass B verified on CPU; uncommitted).
  - Preserve the nine Pass A files and their assertions. Implement frozen BatchLoss/EvalRequest, learner plans and rollback optimizer initialization, grouped evaluations, StepEvent/cache/checkpoint v2, and required HF/signal/optimizer/contract adapters. Migrate remaining obsolete test fixtures only where required by these contracts.
  - Rollback is cacheable; persistent and measure-then-persist execute updates and chain trajectory state. Two-phase accounting records 2S total updates and S persistent updates; fresh probes leave persistent AdamW state untouched.
  - Both required gates exited 0: Torch-free `make check` passed **1,060 tests, 181 deselected (34.18s)**; `uv run --frozen --extra torch env UV_NO_SYNC=1 make check-torch` passed **all 1,241 tests (310.78s)**. Both passed Ruff, formatting (47 files), and `mypy --strict src tests` (39 files). Core used `UV_PROJECT_ENVIRONMENT=/tmp/litl-commit2-core-venv` and a separate mypy cache; explicit discovery confirmed Torch, Transformers, and safetensors absent. Logs: `/tmp/litl-commit2-pass-b-core-final.log` and `/tmp/litl-commit2-pass-b-torch.log`.
  - Targeted HF learner/CPU smoke verification also passed **180 tests (200.21s)**. Exact grouped loss sums/counts, zero-FLOP empty groups, fresh AdamW isolation on success/failure, and measurably different carried/fresh losses pass. Both persistent plans resume bitwise on CPU; two-phase events/budgets count 2S total updates and S persistent updates, split FLOPs, and propagate unknown totals.
  - All nine Pass A test files remain byte-identical to their Pass B starting state. Required additional migrations: remove obsolete ProbeMode metadata/import in `tests/unit/test_hf_source.py`; use BatchLoss tuples in `tests/unit/test_store_cache.py` fixtures/LRU sizing and add codec/cache round-trip plus v1 rejection coverage. Contract mixins now validate grouped BatchLoss cardinality/persistence, pass rollback optimizer initialization, and exercise v2 observer accounting.
  - No Commit 3 features, 124M recipes, or upstream parity claim. `git diff --check` passes; no commit created.


- [x] Commit 3 — Plugin and HF parity (Pass B verified on CPU; uncommitted).
  - Implemented batch-mean pooled rewards, strict selected-key validation, whole-batch/unbounded replay, v2 replay state, and frozen-generator telemetry via optional `last_metrics()`.
  - Added independently seeded source updates, completion-only upstream token-mean gradients with isolated train-mode dropout, fixed-length EOS sampling, shared tokenizer fingerprints, learner sequence views, revisions, and gradient checkpointing.
  - Pass B specifies `last_metrics`, state `buffer`, and content fingerprints in place of Pass A's provisional `metrics`, `buffer_ids`, and path IDs. Migrated those expectations and exact resolved defaults, preserving equality, error, atomicity, and numerical assertions. The frozen smoke case now applies the same exact baseline/advantage/buffer assertions as active generation, replacing its obsolete empty-metrics expectation. No Commit 4 paired tests, 124M recipes, or upstream/GPU parity claim.
  - Both required gates exited 0: Torch-free `make check` passed **1,127 tests, 232 deselected (19.69s)**; `uv run --frozen --extra torch env UV_NO_SYNC=1 make check-torch` passed **all 1,359 tests (363.63s)**. Both passed `ruff check .`, `ruff format --check .` (47 files), and `mypy --strict src tests` (39 files). Core used `UV_PROJECT_ENVIRONMENT=/tmp/litl-commit2-core-venv` and a separate mypy cache; explicit discovery confirmed Torch, Transformers, and safetensors absent. Logs: `/tmp/litl-commit3-pass-b-core-final.log` and `/tmp/litl-commit3-pass-b-torch-final.log`.
  - Manual completion-only loss/gradient references cover equal and unequal completion lengths. Seeded dropout updates preserve caller RNGs and restore individual module modes on success/failure; fixed-length generation retains early EOS tokens. Learner completion-only references, tokenizer compatibility, revision forwarding/cache identity, both checkpointing paths, replay atomicity, pooled rewards, and frozen telemetry pass. Both persistent learner plans resume bitwise on CPU. `git diff --check` passes; no commit created.

- [x] Commit 4 — Paired upstream CPU parity and 124M recipes (Pass B verified; uncommitted).
  - Registered `upstream`; added identical pinned algorithm settings in the
    500-step/50-checkpoint gate and 6000-step/250-checkpoint full 124M recipes.
    All Pass A tests and shared fixtures remain byte-identical; no tests changed.
  - Fixed the live oracle's generator mismatch: per-example forwards assigned
    the seeded dropout stream differently from upstream's complete-batch forward.
    The upstream objective now uses one completion-only batch forward/backward
    and upstream's mean-before-shared-advantage reduction order. Ragged completion
    masks, distinct advantages, gradient checkpointing, RNG/mode isolation, and
    failure cleanup remain supported. AdamW settings are unchanged.
  - The first full gate also exposed a frozen-source serialization mismatch:
    GPT-2 pretrained safetensors omit the tied `lm_head.weight` alias, while old
    source snapshots duplicate it. Shared weight values were identical. Upstream
    snapshots now save canonical parameter names; restore expands known aliases
    before strict validation. Recorded-policy snapshot layout and legacy full
    snapshots remain compatible. A separate audit verified compact/legacy restores
    and atomic rejection of missing canonical or inconsistent tied weights.
  - All three final gates exited 0:
    - Torch-free `make check`: **1,140 passed, 247 deselected (38.45s)**.
      Used `UV_PROJECT_ENVIRONMENT=/tmp/litl-commit2-core-venv` and a separate mypy
      cache; explicitly verified Torch, Transformers, and safetensors absent.
    - `uv run --frozen --extra torch env UV_NO_SYNC=1 make check-torch`, with
      `LITL_UPSTREAM_EPIGEN_DIR` unset: **1,375 passed, 12 skipped (477.75s)**.
    - `LITL_UPSTREAM_EPIGEN_DIR=/tmp/litl-step10-epigen-upstream uv run --frozen
      --extra torch env UV_NO_SYNC=1 pytest -m upstream`: **12 passed,
      1,375 deselected (37.02s)**; one upstream dependency deprecation warning.
    - Both make gates passed Ruff, formatting (50 files), and strict mypy
      (42 files). Focused HF source plus gate-recipe smoke: **85 passed (224.71s)**.
  - The live oracle imports pinned commit
    `473ee8cc8eca16db28e16a4a06f362bfda18dff6` directly, using local tiny GPT-2,
    dropout 0.1, EOS, gradient checkpointing, identical batches, and aligned
    operation seeds. At absolute tolerance 1e-6, maximum standalone reward error
    was **2.384185791015625e-7**; persistent learner weights/AdamW moments and
    generator loss/pre-clip/post-clip gradients/post-step weights had **zero**
    maximum absolute error. Four-step loops (including both ablations) passed
    1e-5: maximum reward **5.165735883494449e-7**, learner weights **0**,
    generator weights **1.1920928955078125e-7**, EMA **9.414354964842149e-9**,
    advantage **5.122820539238751e-7**. Fresh probes preserve persistent state
    bitwise; all three gate-recipe ablations resume bitwise from step 2 to 4.
  - One earlier full rerun hit the older measure-then-persist smoke's unchanged
    15s wall-time gate: 19.557s total, with 19.241s in step 0 and 0.102–0.111s in
    later steps. The final isolated rerun passed unchanged; older reference/resume
    loop totals were 1.246–1.544s. No timing threshold or assertion was relaxed.
  - Final logs: `/tmp/litl-commit4-pass-b-core-final.log`,
    `/tmp/litl-commit4-pass-b-torch-final-serial.log`, and
    `/tmp/litl-commit4-pass-b-upstream-final.log`. A temporary observer outside
    the repository recorded test-local errors without changing computations or
    assertions: `/tmp/litl-commit4-pass-b-metrics.json`. Snapshot audit:
    `/tmp/litl-commit4-pass-b-snapshot-audit.log`.
  - Ready for Commit 5: FineWeb Evaluator and 4×1-GPU dogfooding. No Evaluator code,
    GPU result, distributed parity, or longer 20–50-step comparison is claimed.
    `git diff --check` passes; no commit created.


- [x] Commit 5 — Post-hoc perplexity Evaluator and CLI (Pass B verified on CPU; uncommitted).
  - Implemented the lazy `hf_perplexity` evaluator, entry point, `litl eval`, and
    requested docs. Both Pass A files remain byte-identical: evaluator tests
    SHA-256 `087af5d1fab68cec208e12e37f70f39bd29335da05f3116a3697c882cbd2d1a5`,
    CLI tests `0263d523a9989e87430732048aad0134bdd73f548104867f9c1fa5b7d4eb9fa3`.
  - Exact input-token intervals and the unconditional leakage invariant validate
    before backend loading/output. Local text/JSONL, JSON/NumPy tokens, and lazy
    streaming FineWeb share cached plain chunks keyed by tokenizer content.
    Partial chunks retain their valid targets; singleton tails add no targets.
  - Pretrained and litl snapshot weights use the same isolated FP32 path, without
    restoring AdamW. Checkpoint files/RNGs are preserved. Atomic EvalEvent JSONL
    preserves completed-step order and exact recorded training budgets; stdout
    flushes each event. CLI import/help/syntax errors remain stdlib-only.
  - All three final gates exited 0:
    - Torch-free `make check`: **1,199 passed, 275 deselected (28.83s)**. Used
      `UV_PROJECT_ENVIRONMENT=/tmp/litl-commit2-core-venv` and a separate mypy cache;
      explicitly confirmed Torch, Transformers, safetensors, and datasets absent.
    - `uv run --frozen --extra torch env UV_NO_SYNC=1 make check-torch`:
      **1,462 passed, 12 skipped (632.67s)**. The optional live oracle is covered
      by the separate gate below.
    - `LITL_UPSTREAM_EPIGEN_DIR=/tmp/litl-step10-epigen-upstream uv run --frozen
      --extra torch env UV_NO_SYNC=1 pytest -m upstream`: **12 passed,
      1,462 deselected (39.09s)**; one upstream dependency deprecation warning.
      Checkout remains pinned to `473ee8cc8eca16db28e16a4a06f362bfda18dff6`.
    - Both make gates passed Ruff, formatting (53 files), and strict mypy
      (45 source/test files). Torch-installed factory typing was corrected at
      the third-party boundary before the final gates; no test was weakened.
  - Targeted evaluator/CLI suite: **156 passed (195.66s)**. Fresh-process blockers
    verify lazy discovery/config and stdlib-only help/errors. Checkpoint formats,
    micro-batches 1/2/32/None, offsets, short streams, corruption, and read-only
    RNG/file behavior pass. Standalone/snapshot CLI metrics were exactly equal:
    loss **4.1669251850673135**, perplexity **64.51676968126968**, 40 input tokens,
    5 chunks. Numerical acceptance remains absolute 1e-6.
  - Additional offline checks passed for JSONL/NumPy inputs, partial/singleton
    tails, cache reuse, malformed arrays, mocked FineWeb arguments/order/closure,
    stdout events, unknown FLOPs, and atomic output preservation/temporary cleanup
    after a later checkpoint failure. No live FineWeb or GPU measurement was run.
  - Logs: `/tmp/litl-commit5-pass-b-core.log`,
    `/tmp/litl-commit5-pass-b-torch.log`, `/tmp/litl-commit5-pass-b-upstream.log`,
    `/tmp/litl-commit5-pass-b-targeted.log`, `/tmp/litl-commit5-extra-checks.log`,
    and `/tmp/litl-commit5-cli-extra-checks.log`. No GPU dogfooding or new
    distributed/long-run fidelity claim. `git diff --check` passes; no commit.

- [x] Step 12 / 12.5 — **COMPLETE**: GPU evidence acceptance and dogfooding fixes.
  - Verified the recorded 25-step controlled CUDA packet at litl `e99c4c9`
    against upstream `473ee8cc8eca16db28e16a4a06f362bfda18dff6`: maximum reward
    difference **3.66e-7**, paired FineWeb perplexity difference **9.37e-10**.
    The declared absolute tolerance was **1e-4** (rtol 0); the optional stricter
    1e-5 learner-weight diagnostic did not pass. See [FIDELITY](FIDELITY.md)
    for pinned weights/dataset, exact scope and artifact links.
  - The **500-step 4×1-GPU soak** completed with **0.00 MiB allocated/reserved
    VRAM drift across all three litl arms** after warm-up, finite rewards, and
    **42/42 FineWeb evaluations**. Process-local allocator health is supported;
    externally observed GPU workloads prevent isolated throughput claims.
  - The isolated CUDA resume packet at `e99c4c9` reports **0 / 0 maximum
    absolute / relative difference, bit-exact across Parts A, B and C**:
    immediate checkpoint restoration, deterministic 4 versus 2+2 steps, and
    independent default-CUDA continuations from a shared checkpoint. The reduced
    workload used batch 8, 64 generated tokens, 4 probe steps, and 2 replay
    batches. B/C exclude elapsed time, random shard filenames and ambient global
    RNG snapshots; A excludes none of its requested state. It did not rerun
    the original failed 20 versus 10+10 comparison. The original report's
    profiling/performance-isolation failures remain recorded; this acceptance
    combines the supplied evidence without changing that historical verdict.
  - External-researcher dogfooding completed four CPU workflows. Step 12.5 fixes
    F01/F02/F03/F04/F08/F09/F12/F14: public BatchLoss reduction and hook/indexing
    docs, early eval-key domain errors, plain sample text with tagged payload
    and rewind retained, atomic evaluation provenance, resume field differences,
    and concise completion/SIGINT output. Both HF roles scope strict opt-in
    TF32 with finally-based restoration; 124M gate/full defaults disable
    gradient checkpointing and TF32. Cache/recipe identity includes both knobs.
  - The runnable `examples/custom_signal_hook.py` uses read-only derivative
    hooks and `token_weighted_mean`; its offline four-step run exited **0**,
    produced finite gradient diagnostics, retained unknown learner FLOPs, and
    committed `step_000004` in `/tmp/litl-custom-hook-step125-demo-20261213`.
    README includes external entry points, the seven-line launcher, shared
    step-credit semantics, timer windows, and node-local output guidance.
  - All seven Step 12.5 Pass A test files are preserved byte-for-byte. The
    existing CPU fidelity fixture explicitly enables gradient checkpointing,
    retaining every assertion and its intended checkpointing coverage after
    the GPU recipe default changes. No later algorithm or commit is included.
  - All three final gates exited **0**:
    - Torch-free `make check`: **1,246 passed, 299 deselected (55.56s)**. Used
      `UV_PROJECT_ENVIRONMENT=/tmp/litl-commit2-core-venv`, `UV_NO_SYNC=1`, and
      a separate mypy cache; explicitly confirmed Torch, Transformers,
      safetensors and datasets absent.
    - `uv run --frozen --extra torch env UV_NO_SYNC=1 make check-torch`:
      **1,533 passed, 12 skipped (788.85s)**. The 12 opt-in upstream cases are
      covered by the separate gate below.
    - `LITL_UPSTREAM_EPIGEN_DIR=/tmp/litl-step10-epigen-upstream uv run --frozen
      --extra torch env UV_NO_SYNC=1 pytest -m upstream`: **12 passed,
      1,533 deselected, 1 dependency deprecation warning (40.08s)**. The
      upstream checkout is clean and pinned to
      `473ee8cc8eca16db28e16a4a06f362bfda18dff6`.
    - Both make gates passed Ruff, formatting (**54 files**) and strict mypy
      (**45 source/test files**). The example also passed standalone strict
      mypy. Final logs: `/tmp/litl-step125-passb-core.log`,
      `/tmp/litl-step125-passb-torch.log`, and
      `/tmp/litl-step125-passb-upstream.log`.
  - The first full Torch run reported **1 failed, 1,532 passed, 12 skipped
    (895.07s)**: the backend-free signal import subprocess hit its existing
    10-second guard. The unchanged test passed alone in **0.32s**, and the
    unchanged full gate then passed above. No assertion or timeout was relaxed.
    The initial result remains in `/tmp/litl-step125-passb-torch-first.log`.
  - Targeted HF source/learner/recipe verification passed **352 tests (125.91s)**.
    Existing sample files without `text` are backfilled on append while keeping
    tagged payload strings intact. Sample/rewind regressions and manual legacy
  append/rewind checks pass; malformed legacy payloads leave original Parquet
  bytes unchanged. Final Pass A checksum and `git diff --check` audits pass.

- [x] Step 13 — Local corpus mixtures and discrete UCB conditioning.
  - Registered `mixture` at `litl.sources.mixture:MixtureSource` and `ucb_bandit`
    at `litl.optimizers.bandit:UCBBanditOptimizer` using the live package layout.
    Mixture sampling uses local seeded RNG, exact domain weight validation,
    original domain/row provenance, unique emitted IDs, and known zero generation
    FLOPs/tokens. Plain state binds the emission counter to corpus content.
  - UCB tries every arm, then selects by empirical mean plus exploration bonus;
    seeded ties, stable mean updates, read-only asks, atomic request/state
    validation and detached metrics are covered. It requires only CONDITIONABLE
    and returns no source update. Both plugins declare strict frozen schemas and
    explicit ClassVar metadata. No core, learner, signal or evaluator changes.
  - Reconciled historical `litl.plugins.*`, FILTERABLE without a filtering API,
    removed probe/evaluation fields, and provisional Step 13/14 numbering.
    DESIGN was amended before code. README documents the public config surface.
    EpiSelect forecasting and full Track B transfer remain separately deferred;
    no new upstream algorithm defaults or GPU/transfer claims are introduced.
  - Pass A: `make check` passed Ruff, format and strict mypy, collected cleanly,
    then reported **177 failed, 1,246 passed, 301 deselected (39.87s)**. All new
    failures were absent Step 13 modules/entry points; all existing tests passed.
    Two new rejection-test fixtures subsequently replaced invalid `BaseModel()`
    construction with a trivial model subclass, preserving their exact rejection
    assertions. No pre-existing test or Pass A assertion was weakened.
  - Review added two regressions before fixing array-valued fingerprint acceptance
    and mutated empty domain configuration: **2 failed, 63 deselected (0.36s)**.
    The import-blocker subprocess also exposed PyArrow background I/O shutdown;
    explicitly closed synchronous Parquet reads fixed it. Final targeted tests:
    **179 passed, 2 deselected (1.35s)**, including both contract mixins, proportions,
    noisy-reward convergence, malformed inputs/state, codec continuation, exact
    rollback resume, and warm cache replay. All fixtures and tests are offline.
  - All final gates exited **0**:
    - Torch-free `make check`: **1,425 passed, 301 deselected (41.67s)**.
      Used `UV_PROJECT_ENVIRONMENT=/tmp/litl-commit2-core-venv`, `UV_NO_SYNC=1`,
      and `/tmp/litl-step13-mypy-core`; Torch, Transformers, safetensors and
      datasets were explicitly confirmed absent. A fresh-process `sys.meta_path`
      blocker covers imports, schema validation, discovery and actual sampling.
    - `uv run --frozen --extra torch env UV_NO_SYNC=1 make check-torch`:
      **1,714 passed, 12 skipped (721.81s)**. Includes both new tiny local HF
      rollback modes preserving weights, gradients, optimizer state and RNGs.
    - `LITL_UPSTREAM_EPIGEN_DIR=/tmp/litl-step10-epigen-upstream uv run --frozen
      --extra torch env UV_NO_SYNC=1 pytest -m upstream`: **12 passed,
      1,714 deselected, 1 dependency deprecation warning (33.90s)**. Checkout
      remains clean at `473ee8cc8eca16db28e16a4a06f362bfda18dff6`.
    - Both make gates passed Ruff, formatting (**59 files**) and strict mypy
      (**50 source/test files**). `git diff --check` passed. No commit created.
  - Logs: `/tmp/litl-step13-red.log`, `/tmp/litl-step13-review-red.log`,
    `/tmp/litl-step13-targeted.log`, `/tmp/litl-step13-core.log`,
    `/tmp/litl-step13-torch.log`, and `/tmp/litl-step13-upstream.log`.
