# EpiGen fidelity boundary

Reference: `eysu35/EpiGen` commit
`473ee8cc8eca16db28e16a4a06f362bfda18dff6`. Rechecked against a clean local
checkout before Phase 0 implementation. Immutable upstream sources:
[configuration](https://github.com/eysu35/EpiGen/blob/473ee8cc8eca16db28e16a4a06f362bfda18dff6/configs/glue_table/epigen.yaml),
[training](https://github.com/eysu35/EpiGen/blob/473ee8cc8eca16db28e16a4a06f362bfda18dff6/datagen/train.py),
[reward](https://github.com/eysu35/EpiGen/blob/473ee8cc8eca16db28e16a4a06f362bfda18dff6/datagen/reward.py),
and [buffer](https://github.com/eysu35/EpiGen/blob/473ee8cc8eca16db28e16a4a06f362bfda18dff6/datagen/buffer.py).

Commit 4 verifies the controlled-input, world-size-1 paired CPU oracle on a tiny
GPT-2 with dropout 0.1 and gradient checkpointing. The table separates this
bounded numerical comparison from deliberate framework differences. The Step 12
GPU evidence and Step 12.5 acceptance scope are recorded below; they include a
25-step controlled CUDA comparison, live FineWeb evaluation, a 500-step soak,
and an isolated CUDA restore/continuation check.

## Pinned comparison table

| Item | Pinned upstream behavior | litl status / comparison boundary | Classification |
| --- | --- | --- | --- |
| Experiment defaults | `H=6000`, `S=10`, `batch_size=32`, `seq_len=512`, `lr_learner=1e-5`, `lr_generator=1e-6`, `tau=1.0`, `beta=0.99`, `sample_from_buffer=16`, `seed=42`, empty prompt. | The gate/full 124M recipes pin these settings, with 500/6000 outer steps and checkpoint intervals 50/250. CPU tests override local model/device and workload/checkpoint sizes. Generation size belongs to the optimizer; update count belongs to `loop.probe_steps`. | paired CPU scope (Commit 4) |
| Reward evaluation population and reduction | Sample whole historical batches without replacement, append the current batch, average the mean causal losses of those batches, then subtract post-training loss from pre-training loss. | The 124M recipes select `batch_mean_pooled`, `eval_keys=[buffer]`, and `include_generated=true`. The paired oracle verifies current-only and current-plus-replay reward, including after persistent AdamW has non-zero moments. The older `examples/epigen_smoke.yaml` retains its distinct smoke settings. | paired CPU scope (Commit 4) |
| Temporary reward learner | Deep-copy learner weights; use fresh AdamW with `weight_decay=0.01`; take `S` updates for the reward, then discard the copy. | `rollback_optimizer=fresh` uses temporary AdamW over the persistent parameters with weight rollback. Paired completion-only probes match upstream reward within 1e-6 and preserve persistent weights and AdamW state bitwise. | paired CPU scope (Commit 4) |
| Persistent learner and update order | Compute reward first, then take `S` persistent learner updates, update generator using `reward - old_baseline`, update EMA, and append current tokens to replay. | `measure_then_persist` with aligned per-operation seeds matches persistent learner weights/moments within 1e-6. Four-step paired loops match reward, EMA, advantage, learner weights, and generator weights within 1e-5; accounting separates measurement and persistent work. | paired CPU scope (Commit 4) |
| Replay sampling unit | `Buffer(maxlen=None)` stores tensors for entire generated batches; `sample_from_buffer=16` counts batches at world size 1. | Both 124M recipes use `replay_unit=batch`, `buffer_size=null`, and `buffer_sample_size=16`. Paired loops feed matching historical batch indices to the real upstream Buffer; example replay remains available. | paired CPU scope (Commit 4) |
| Generator objective, token boundaries, and modes | Generation conditions on EOS for an empty prompt and returns only `seq_len` sampled tokens. REINFORCE averages next-token log-probabilities over returned tokens, runs in train mode, clips at 1.0, and uses AdamW with weight decay 0.01. | `epigen_upstream` slices completions before one batched train-mode forward, uses the upstream token mean and shared advantage reduction order, clips at 1.0, and applies AdamW with weight decay 0.01. Loss, gradients before/after clipping, and post-step weights match within 1e-6 with dropout 0.1. `stop_on_eos=false` retains fixed-length completions. The recorded-policy objective retains its separate behavior. | paired CPU scope (Commit 4) |
| Sampling and ablations | Untruncated full-softmax sampling with temperature; `frozengen.yaml` sets `freeze_generator=true`; `nobuffer.yaml` sets `reward_mode=no_buffer` and evaluates current tokens. | Full-softmax provenance, current-only no-buffer reward, and frozen-generator bookkeeping pass paired four-step CPU checks. Non-unit-temperature comparisons still require a declared policy/objective treatment. | paired CPU scope (Commit 4) |
| FP32 trainable master weights | `GPT2LMHeadModel.from_pretrained` and `GPT2Config()` construction use the standard FP32 default; the pinned training/reward code supplies no reduced-precision dtype, casts, or autocast. FP32 default confirmed by code inspection, not a GPU experiment. | Phase 0 enforces `dtype="float32"` for both trainable roles and rejects 16-bit master weights. The restriction is a deliberate API policy; FP32 itself matches upstream's default. | deliberate litl deviation |
| Randomness | Seed global Torch, NumPy, and Python streams with `seed + rank`; sampling consumes those streams. | Source/learner preserve caller RNGs; optimizer and hooks use local/scoped streams. Paired comparisons must explicitly control inputs and RNG alignment instead of assuming seed equality gives identical trajectories. | deliberate litl deviation |
| Slot boundaries | Upstream functions exchange Torch models and token tensors directly. | Slots exchange plain Python, NumPy, or Pydantic values. No raw framework tensors cross boundaries. | deliberate litl deviation |
| Payload ownership and retention | The upstream buffer retains detached batch tensors with unbounded default capacity. | ExampleStore owns payloads, with unique IDs referenced by replay/cache. Bounded replay is explicit; a parity run must avoid eviction during its comparison horizon. | deliberate litl deviation |
| Resume | Periodic saves contain learner pretrained files; final saves contain learner and generator weights. The training loop does not restore full optimizer/buffer/RNG continuation state. | Atomic checkpoints preserve weights, AdamW, buffer, control, store view, RNG, budget and trajectory identity for exact CPU resume. | deliberate litl deviation |
| Cached FLOPs | No litl-style content-addressed generation/probe cache or logical cache-hit budget. | Cached generation/probe work retains logical FLOPs and counters for comparisons. Wall time records execution; logical FLOPs do not claim physical work was recomputed on a hit. | deliberate litl deviation |
| Held-out data and leakage | OpenWebText evaluation defaults to 500,000 tokens. `eval_offset >= real_train_tokens` is asserted only when a real-data learner contribution is active. | Commit 5 supplies a fixed 1M-input-token FineWeb slice and unconditional startup non-overlap check (`eval_offset >= real_train_tokens`). Step 12 records the pinned live slice and comparisons below. Dataset revisions, tokenizers, and source order must match across comparisons. | deliberate litl deviation |
| Paired reference topology | The entry point supports distributed training, splits batch/replay counts per rank, and synchronizes rewards for the EMA. | CPU and CUDA paired references use `world_size=1`. The soak ran four independent 1-GPU arms; it does not establish distributed equivalence. | deliberate litl deviation |

The three YAML configs are standalone; no inheritance supplies hidden defaults.
Their tags/output directories also differ. `train.slurm` launches two ranks, so
its default local generation batch is 16 and its replay sample is 8 whole batches;
these are distinct from the world-size-1 paired target. The fresh AdamW instances
in reward computation and both persistent optimizers specify weight decay 0.01
in code, not in the YAML. No reduced-precision dtype is specified there either.

## Completion gates

**Step 12 is COMPLETE.** The Step 12.5 sign-off accepts the combined evidence
packet below; all three current software gates exited 0, as recorded in
[PROGRESS](PROGRESS.md): core **1,246 passed**, full Torch **1,533 passed / 12
skipped**, and pinned upstream **12 passed**. This unblocks **Step 13
(EpiSelect)**, with upstream-default verification required before implementation.
FineWeb perplexity and frozen-generator comparisons are diagnostics; a short-seed
baseline win is not a gate. The evidence supports the measured world-size-1
workloads, without a full-paper or distributed claim.

## Step 12 GPU evidence and Step 12.5 acceptance

The GPU packet ran at litl `e99c4c94bbafe2121dc6871cf8cd00b24d40e972`
against upstream `473ee8cc8eca16db28e16a4a06f362bfda18dff6`, using GPT-2
revision `607a30d783dfa663caf39e06633721c8d4cfcd7e` (124,439,808 parameters),
four A100-SXM4-40GB GPUs, and Torch 2.15.0 / CUDA 13.2. These are recorded
experiments from before the Step 12.5 implementation, not GPU reruns of this diff.

| Evidence | Verified result | Scope |
| --- | --- | --- |
| Controlled CUDA comparison | 25 steps; maximum reward difference **3.66e-7**; buffer pre/post differences **6.95e-7 / 7.40e-7**; generator-loss difference **1.65e-6**. | Predeclared absolute tolerance **1e-4**, relative tolerance 0. Maximum learner/source weight differences **3.20e-5 / 1.94e-7**; the optional stricter 1e-5 weight diagnostic did not pass. |
| Paired FineWeb evaluation | Step-25 perplexity **37.16594052513504** (litl) versus **37.16594052419796** (upstream), absolute difference **9.37e-10**. | Same pinned 1M-input-token slice and evaluation path. |
| 500-step 4×1-GPU soak | All four arms completed; all three litl arms had **0.00 MiB allocated and reserved VRAM drift**, measured from step 50 to 500; finite rewards; **42/42 FineWeb evaluations** completed. | litl EpiGen, frozen-generator, no-buffer, and upstream arms. The zero-drift statement covers the three litl arms, using process-local allocator statistics. |
| Isolated CUDA resume follow-up | Parts A, B, and C each report **0 / 0 maximum absolute / relative difference**, bit-exact at `e99c4c9`. | A: immediate live/restored weights, AdamW, buffer, store, budget, controls and trajectory. B: deterministic 4 versus 2+2 steps. C: independent default-CUDA continuations from the same checkpoint and reference. Workload: batch 8, 64 generated tokens, 4 probe steps, 2 replay batches. B/C exclude elapsed time, random shard filenames and ambient global RNG snapshots; A excludes none of its requested state. |
| External-researcher dogfooding | Four CPU workflows completed; plugin, artifact inspection, evaluation, SIGINT, and resume friction recorded. | Step 12.5 addresses F01/F02/F03/F04/F08/F09/F12/F14 and adds the runnable external hook example. |

FineWeb revision is `9bb295ddab0e05d785b879661af7260fed5140fc`; the fixed
offset-0 slice has SHA-256
`2283cd2fb071b1462d1049bd5b14a3d7ae1a63deb6a6441400ebf9fa91439453`.
Local evidence: [GPU report](../dogfood/step12_gpu_dogfood_20261212T161724Z/REPORT.md),
[controlled metrics](../dogfood/step12_gpu_dogfood_20261212T161724Z/parity/controlled/summary.json),
[isolated resume report](../dogfood/step12_cuda_resume_check_20261213T101538Z/REPORT.md),
and [researcher report](../dogfood/dogfood_value_20261213T103604Z/VALUE_AND_FRICTION_REPORT.md).

The requested Step 12 acceptance combines these packets. It does not rewrite
the original GPU report's overall **FAIL**: profiling/performance isolation
checks failed, foreign processes were observed on GPUs 0, 1, and 3, and its
20 versus 10+10 resume comparison diverged. The isolated follow-up establishes
exact restoration and the measured short continuations; it did not rerun the
longer failed comparison. Part B permitted a nondeterministic attention kernel
warning, and Part C observed zero branch variance only for its workload. There
is no general guarantee of bitwise CUDA trajectories or isolated throughput.
These limits remain visible with the Step 12 sign-off and do not authorize a
later algorithm's implementation.

Step 12.5 retains strict FP32 master weights and defaults `allow_tf32=false` in
both HF roles. Calls scope the matmul policy and restore it even on errors.
Both 124M recipes now default to `gradient_checkpointing=false`; the paired CPU
fixture explicitly enables checkpointing to retain its existing coverage. These
settings enter recipe/cache/resume identity. The GPU measurements above remain
associated with their recorded configurations; opting into TF32 requires a new
numerical comparison. Search output, sample text, resume field differences,
evaluation provenance, hook contracts and timer definitions are documented in
[README](../README.md) and [DESIGN](DESIGN.md).

## Commit 2 contract boundary

Core grouped evaluation uses frozen `EvalRequest` and per-batch `BatchLoss`
(sum and valid target count). `LearnerPlan` separates rollback measurement,
persistent updates, and measurement followed by persistence;
`RollbackOptimizerInit` chooses carried or fresh probe AdamW state.
`StepEvent` v2 splits measurement/update FLOPs and persistent step counts, while
budgets include both phases. Fresh probes preserve persistent optimizer moments.

These contracts enabled the bounded Commit 4 CPU comparison; the contracts alone
do not establish numerical parity.
The original key-sum/example-replay defaults remain available. Commit 3 adds
batch-mean pooling, whole-batch replay, generated-batch inclusion, upstream source
objectives, and completion-only learner views. The upstream objective uses raw
logits (unit-temperature objective), advantage-weighted token sums divided by all
completion next-token targets, and isolated seeded dropout. Non-unit sampling
temperatures require an explicit comparison-policy declaration. Tokenizer content
fingerprints guard token compatibility; revision pins and gradient checkpointing
are supported by both HF roles. Local verification status is in PROGRESS.
Commit 4 supplies the [gate recipe](../recipes/epigen_124m_gate.yaml),
[full recipe](../recipes/full_scale/epigen_124m_full.yaml), and paired CPU oracle.
The later GPU evidence is recorded in the Step 12 section above.
Cache-hit FLOPs retain logical-work accounting.

## Commit 4 paired CPU oracle

The paired CPU oracle uses the pinned upstream functions directly, identical
tiny GPT-2 weights and completion batches, EOS targets, dropout 0.1 in all three
GPT-2 dropout settings, gradient checkpointing, and explicit per-operation RNG
alignment. Standalone reward, persistent learner, and generator comparisons use
absolute tolerance 1e-6; four-step loop comparisons use 1e-5, including frozen
generation and no-buffer ablations. Fresh probes preserve persistent weights
and AdamW state bitwise. Gate-recipe CPU tests pass bitwise resume from step 2
to 4 across telemetry (excluding elapsed time), both model weights, and AdamW state
in the default, frozen-generator, and no-buffer configurations.

Pass A found generator loss/pre-clip/post-clip/weight errors of 0.0148410797 /
0.952441126 / 0.077064842 / 2.00048089e-6. Per-example forwards consumed the
seeded dropout stream layer-by-layer for each example, while upstream consumed
it layer-by-layer for the entire batch. Seeding alone could not align the masks.
The fix uses one batched completion forward/backward and preserves upstream's
mean-before-shared-advantage reduction order. Ragged completion masks and distinct
per-example advantages remain supported. AdamW settings, gradient checkpointing,
RNG isolation, and finally-based gradient/mode cleanup are unchanged.

Upstream-profile source snapshots store tied parameters once under their first
named-parameter key (GPT-2's embedding, as in its pretrained safetensors file).
Restore expands known aliases before strict validation/loading and accepts older
full-state snapshots. The recorded-policy snapshot layout remains unchanged.
This resolves a frozen-source file comparison mismatch without changing weights.

The pinned 124M CUDA recipes use 500/6000 outer steps and checkpoint intervals
50/250 respectively. Final gate results and measured errors are recorded in
[PROGRESS](PROGRESS.md). FineWeb evaluation and 4×1-GPU dogfooding belong to Commit 5.

Measured maximum absolute errors against the pinned checkout, on CPU with
Python 3.12.3, Torch 2.15.0, Transformers 4.57.6, and safetensors 0.8.0:

| Comparison | Maximum error | Absolute tolerance |
| --- | ---: | ---: |
| Standalone reward, including warm AdamW histories | 2.384185791015625e-7 | 1e-6 |
| Persistent learner weights and AdamW moments | 0 | 1e-6 |
| Generator loss, pre-clip/post-clip gradients, post-step weights | 0 | 1e-6 |
| Four-step loop reward (all ablations) | 5.165735883494449e-7 | 1e-5 |
| Four-step loop learner weights | 0 | 1e-5 |
| Four-step loop generator weights | 1.1920928955078125e-7 | 1e-5 |
| Four-step loop EMA baseline (before/after) | 9.414354964842149e-9 | 1e-5 |
| Four-step loop advantage | 5.122820539238751e-7 | 1e-5 |

The small reward differences reflect litl's FP64 accumulation of FP32 token
losses versus upstream's FP32 batch means. Shared-advantage generator checks are
exact on this CPU fixture; different measured loop rewards explain the small
subsequent generator weight differences. These values are observations for the
pinned local environment, not universal bitwise guarantees across backends.

All three Commit 4 gates pass; see [PROGRESS](PROGRESS.md) for counts and logs.
Commit 5 implements the evaluation path below; subsequent 4×1-GPU dogfooding
is recorded in the Step 12 section above.


## Commit 5 evaluation boundary

`hf_perplexity` and `litl eval` score litl learner snapshots and upstream HF
`save_pretrained` checkpoints through the same FP32 causal-loss path. The default
is `HuggingFaceFW/fineweb` / `sample-10BT` / `train`, streaming in source order,
with optional `dataset_revision`. Tokenization adds no special tokens or record
separators. The exact input-token interval is
`[eval_offset, eval_offset + eval_tokens)`, default length 1,000,000; exhaustion
is an error. The unconditional validation `eval_offset >= real_train_tokens`
uses declared counts in this same stream and does not discover undeclared overlap.
Local UTF-8/JSONL text and JSON/NumPy token fixtures provide offline verification.

Non-overlapping chunks contain at most 512 tokens, including a partial tail;
loss excludes cross-chunk transitions and padding. Singleton tails have no target.
FP32 cross-entropies are accumulated in FP64 over valid next-token targets;
perplexity is their mean's exponential. Reported `eval_tokens` is the input count,
not the target count. These dataset/chunking choices are explicit litl evaluation
contracts, not a claim of equivalence to upstream OpenWebText preprocessing.
Chunk caches follow tokenizer content identity. EvalEvents preserve training
checkpoint FLOPs and wall time; post-hoc evaluation cost is not added to them.

The CPU checkpoint-format and micro-batch comparisons are tracked in PROGRESS.
The subsequent live FineWeb and 4×1-GPU packet is recorded above. Step 12.5 adds
an atomic `<out>.provenance.json` with resolved evaluator config and SHA-256,
local dataset SHA-256 when applicable, target, type and evaluated paths/steps.
Validation failure publishes neither output nor provenance. Existing paired
upstream algorithm tests remain unchanged; distributed fidelity is unclaimed.
