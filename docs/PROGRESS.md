# litl — Progress

Only verified work is complete. Step 0 was verified with `uv sync --all-groups && make check` (Ruff lint/format, strict mypy, and pytest all passed). Later GPU gates require their recorded evidence; scaffold checks do not satisfy them.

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
- [ ] Step 5 — ExampleStore and content-addressed cache.
- [ ] Step 6 — Compute budget, JsonlObserver, loop driver, and atomic checkpoints.
- [ ] Step 7 — LocalExecutor, reproducibility manifest, and CLI smoke.
- [ ] Step 8 — HFSource and unbiased log-probability recomputation.
- [ ] Step 9 — HFLearner and second-order hook isolation with explicit graph cleanup.
- [ ] Step 10 — EpiplexitySignal and ReinforceOptimizer; mandatory upstream-default verification first.
- [ ] Step 11 — EpiGen CPU smoke and bit-exact resume.
- [ ] Step 12 — M2.5: 20–50-step upstream fidelity comparison, then 4-GPU health soak.
- [ ] Step 13 — MixtureSource and UCBBanditOptimizer.
- [ ] Step 14 — EpiSelectOptimizer; mandatory upstream-default verification first.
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
