# EpiGen fidelity boundary

Reference: `eysu35/EpiGen` commit
`473ee8cc8eca16db28e16a4a06f362bfda18dff6`. Rechecked against a clean local
checkout before Phase 0 implementation. Immutable upstream sources:
[configuration](https://github.com/eysu35/EpiGen/blob/473ee8cc8eca16db28e16a4a06f362bfda18dff6/configs/glue_table/epigen.yaml),
[training](https://github.com/eysu35/EpiGen/blob/473ee8cc8eca16db28e16a4a06f362bfda18dff6/datagen/train.py),
[reward](https://github.com/eysu35/EpiGen/blob/473ee8cc8eca16db28e16a4a06f362bfda18dff6/datagen/reward.py),
and [buffer](https://github.com/eysu35/EpiGen/blob/473ee8cc8eca16db28e16a4a06f362bfda18dff6/datagen/buffer.py).

Phase 0 fixes independent correctness and memory issues. It does not establish
upstream algorithm parity. The table distinguishes future comparison targets
from framework choices; planned entries are not implementation or verification
claims. No `BatchLoss`, `EvalRequest`, `learner_plan`, `epigen_upstream`, 124M
recipe, or paired-run/GPU result is introduced in Commit 1.

## Pinned comparison table

| Item | Pinned upstream behavior | litl status / comparison boundary | Classification |
| --- | --- | --- | --- |
| Experiment defaults | `H=6000`, `S=10`, `batch_size=32`, `seq_len=512`, `lr_learner=1e-5`, `lr_generator=1e-6`, `tau=1.0`, `beta=0.99`, `sample_from_buffer=16`, `seed=42`, empty prompt. | Reproduce resolved defaults in future parity configuration; the four-step CPU smoke deliberately uses small sizes. Generation size belongs to the optimizer; update count belongs to `loop.probe_steps`. | planned parity target (Commits 2–4) |
| Reward evaluation population and reduction | Sample whole historical batches without replacement, append the current batch, average the mean causal losses of those batches, then subtract post-training loss from pre-training loss. | Current smoke sums named evaluation loss drops and has zero reward with empty replay. Commit 2 supports grouped requests and optional generated-batch inclusion. Commit 3 adds `batch_mean_pooled` and configurable current-batch inclusion. | planned parity target (Commits 2–4) |
| Temporary reward learner | Deep-copy learner weights; use fresh AdamW with `weight_decay=0.01`; take `S` updates for the reward, then discard the copy. | Commit 2 supports `rollback_optimizer=fresh` with isolated temporary AdamW; carried moments remain the default. Commit 3 supplies completion-only sequence semantics; paired configuration verification remains pending. | planned parity target (Commits 2–4) |
| Persistent learner and update order | Compute reward first, then take `S` persistent learner updates, update generator using `reward - old_baseline`, update EMA, and append current tokens to replay. | Commit 2 supports `learner_plan=measure_then_persist` with separate deterministic seeds and split compute accounting. Baseline arithmetic agrees for a supplied scalar reward; end-to-end upstream parity remains pending. | planned parity target (Commits 2–4) |
| Replay sampling unit | `Buffer(maxlen=None)` stores tensors for entire generated batches; `sample_from_buffer=16` counts batches at world size 1. | Commit 3 adds whole-batch FIFO replay with unbounded capacity when `buffer_size=None`; example replay remains the default. | planned parity target (Commits 2–4) |
| Generator objective, token boundaries, and modes | Generation conditions on EOS for an empty prompt and returns only `seq_len` sampled tokens. REINFORCE averages next-token log-probabilities over returned tokens, runs in train mode, clips at 1.0, and uses AdamW with weight decay 0.01. | Current HFSource retains prompt tokens, sums completion log-probabilities per example and averages over examples, disables dropout during recomputation, and applies recorded temperature. Commit 3 adds `epigen_upstream` train-mode completion-only token-mean updates and fixed-length generation; paired verification at `tau=1` remains pending. | planned parity target (Commits 2–4) |
| Sampling and ablations | Untruncated full-softmax sampling with temperature; `frozengen.yaml` sets `freeze_generator=true`; `nobuffer.yaml` sets `reward_mode=no_buffer` and evaluates current tokens. | Full-softmax provenance and frozen-generator updates are supported. Commit 3 supports current-batch-only no-buffer requests and frozen-generator metrics. Non-unit-temperature comparisons must declare policy/objective treatment. | planned parity target (Commits 2–4) |
| FP32 trainable master weights | `GPT2LMHeadModel.from_pretrained` and `GPT2Config()` construction use the standard FP32 default; the pinned training/reward code supplies no reduced-precision dtype, casts, or autocast. FP32 default confirmed by code inspection, not a GPU experiment. | Phase 0 enforces `dtype="float32"` for both trainable roles and rejects 16-bit master weights. The restriction is a deliberate API policy; FP32 itself matches upstream's default. | deliberate litl deviation |
| Randomness | Seed global Torch, NumPy, and Python streams with `seed + rank`; sampling consumes those streams. | Source/learner preserve caller RNGs; optimizer and hooks use local/scoped streams. Paired comparisons must explicitly control inputs and RNG alignment instead of assuming seed equality gives identical trajectories. | deliberate litl deviation |
| Slot boundaries | Upstream functions exchange Torch models and token tensors directly. | Slots exchange plain Python, NumPy, or Pydantic values. No raw framework tensors cross boundaries. | deliberate litl deviation |
| Payload ownership and retention | The upstream buffer retains detached batch tensors with unbounded default capacity. | ExampleStore owns payloads, with unique IDs referenced by replay/cache. Bounded replay is explicit; a parity run must avoid eviction during its comparison horizon. | deliberate litl deviation |
| Resume | Periodic saves contain learner pretrained files; final saves contain learner and generator weights. The training loop does not restore full optimizer/buffer/RNG continuation state. | Atomic checkpoints preserve weights, AdamW, buffer, control, store view, RNG, budget and trajectory identity for exact CPU resume. | deliberate litl deviation |
| Cached FLOPs | No litl-style content-addressed generation/probe cache or logical cache-hit budget. | Cached generation/probe work retains logical FLOPs and counters for comparisons. Wall time records execution; logical FLOPs do not claim physical work was recomputed on a hit. | deliberate litl deviation |
| Held-out data and leakage | OpenWebText evaluation defaults to 500,000 tokens. `eval_offset >= real_train_tokens` is asserted only when a real-data learner contribution is active. | Track A plans a fixed 1M-token FineWeb slice with an unconditional startup non-overlap check against declared real training tokens. The stronger check and dataset change remain future Step 12 work. | deliberate litl deviation |
| Paired reference topology | The entry point supports distributed training, splits batch/replay counts per rank, and synchronizes rewards for the EMA. | First paired reference uses `world_size=1` to isolate algorithm behavior; it makes no distributed equivalence claim. The four-GPU health soak is a separate later gate. | deliberate litl deviation |

The three YAML configs are standalone; no inheritance supplies hidden defaults.
Their tags/output directories also differ. `train.slurm` launches two ranks, so
its default local generation batch is 16 and its replay sample is 8 whole batches;
these are distinct from the world-size-1 paired target. The fresh AdamW instances
in reward computation and both persistent optimizers specify weight decay 0.01
in code, not in the YAML. No reduced-precision dtype is specified there either.

## Completion gates

Before claiming parity, declare resolved configs, initial weights, token inputs,
sampling/RNG alignment, and numerical tolerances for a world-size-1 paired run
of 20–50 steps. Compare per-step rewards, buffer losses, and generator objective.
Only after that passes, run the four-GPU memory/reward/resume health soak.
FineWeb perplexity and frozen-generator comparisons are diagnostics; a short-seed
baseline win is not a gate. Both gates remain pending after Commit 3; local unit verification is not a paired upstream or GPU result.

## Commit 2 contract boundary

Core grouped evaluation uses frozen `EvalRequest` and per-batch `BatchLoss`
(sum and valid target count). `LearnerPlan` separates rollback measurement,
persistent updates, and measurement followed by persistence;
`RollbackOptimizerInit` chooses carried or fresh probe AdamW state.
`StepEvent` v2 splits measurement/update FLOPs and persistent step counts, while
budgets include both phases. Fresh probes preserve persistent optimizer moments.

These contracts enable later fidelity work but do not establish parity.
The original key-sum/example-replay defaults remain available. Commit 3 adds
batch-mean pooling, whole-batch replay, generated-batch inclusion, upstream source
objectives, and completion-only learner views. The upstream objective uses raw
logits (unit-temperature objective), advantage-weighted token sums divided by all
completion next-token targets, and isolated seeded dropout. Non-unit sampling
temperatures require an explicit comparison-policy declaration. Tokenizer content
fingerprints guard token compatibility; revision pins and gradient checkpointing
are supported by both HF roles. Local verification status is in PROGRESS.
124M recipes, paired upstream comparisons, and GPU gates remain deferred.
Cache-hit FLOPs retain logical-work accounting.
