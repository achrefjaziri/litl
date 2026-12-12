# Step 9 review decisions and deferred work

## Current guidance (supersedes the historical Step 9 decisions below)

Step 9.5 introduced explicit `evaluate`, `probe`, and `train_step` verbs. Only
`probe()` keeps a full rollback copy; `train_step()` retains successful updates.
Phase 0 restores hook-local parameter snapshots and clears stray gradients when
a hook fails, including during persistent training. Earlier successful inner
updates remain intact in `train_step()`; a failed `probe()` rolls back everything.

Trainable HF weights are float32 only. Evaluation defaults to chunks of 32 rows
(`eval_micro_batch=None` disables chunking), with shifted causal forwards and no
boolean-indexed logits copy. `loop.probe_steps` supplies required explicit
`steps`; `inner_steps` and `loop.batch_size` are rejected. Generation size belongs
to the optimizer. Fresh CLI runs require a missing or empty output directory.
Cached work retains logical FLOPs accounting. See [DESIGN](docs/DESIGN.md) and
[FIDELITY](docs/FIDELITY.md) for current contracts and pending parity targets.

The large-model rollback-memory and unknown-hook-FLOPs concerns below remain
open. The Step 10 default extraction is recorded in PROGRESS and FIDELITY; Step 12
paired fidelity and GPU health gates remain pending.

## Historical Step 9 decisions (superseded where noted above)

- Keep full rollback in both learner modes. Weights and AdamW are copied once
  per `probe()`, before its inner-update loop, and remain resident throughout
  that loop. A failed late hook must restore the entire probe, including earlier
  updates and optimizer moments. `_run_hook()` currently detects parameter
  mutation; its local copies do not perform restoration.
- Run each hook factory/callback once, immediately before the final inner update,
  preserving the existing returned diagnostic's timing and final-step seed.
  Earlier hook results were discarded.
- Make both operands contiguous before viewing parameter bytes for mutation
  checks, including strided parameters.
- Keep `flops=None` for probes with arbitrary hooks. Unknown compute must not be
  represented as zero or bypass `max_total_flops` checks.

## Before 1B+ learner runs

Replace the full-device rollback copies with a memory-conscious strategy that
preserves whole-probe rollback, gradients, control state, and exact AdamW resume.
For untied float32 weights and two float32 moment buffers, backup storage alone
is approximately 12 bytes per parameter. Tied state-dict entries, saved gradients,
and the additional hook-local parameter copies can increase that overhead.
Keep the current behavior for GPT-2 Step 12, measure peak GPU memory there, and
profile the replacement before authorizing larger runs. No GPU memory figures
have been measured for this implementation yet.

## Before Step 20 geometric runs under FLOPs caps

Design typed optional hook FLOPs reporting (or a validated compute multiplier)
without leaking framework tensors across slot boundaries. Account for the
isolated forward and callback derivative work, and retain `None` when a hook
cannot report its compute. Until then, geometric HookSpec runs cannot use
`max_total_flops` and must stay off FLOPs-normalized comparison axes. This also
applies to any Track C geometric rows using these hooks.

Step 10 still requires the pinned EpiGen default extraction specified in
`docs/LADDER.md`; this review does not implement that step.

## Historical verification (Step 9 only)

`make check && uv run pytest tests/unit/test_hf_learner.py -v` passed Ruff,
strict mypy, all 870 tests, and all 87 unchanged learner tests. Additional offline
three-update checks in both modes verified a single factory/callback invocation,
the final-update timing/seed, strided parameters, identical training results,
and complete rollback when the final hook mutates a parameter.
