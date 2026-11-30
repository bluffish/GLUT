# Three extensions to GLUT: a lookup output head, a faster lookup kernel, and training tables after conversion

Do they make the lookup drafter faster or more accurate? Each one does. The kernel is 2.1× faster on the
same machine, the output head is 4.5× faster for 0.1 to 0.4 points of acceptance, and training the
tables of the last 14 layers adds 5.2 points of acceptance (0.381 to 0.432). Training all 28 layers
fails. No drafter, lookup or exact, beats the target alone in the PyTorch harness on this model pair.

| Change | Before | After | What it costs |
| --- | --- | --- | --- |
| Lookup output head | 4.38 ms and 311 MB read per token | 0.98 ms and 41 MB | 0.13 points of acceptance on the exact drafter, 0.42 on the lookup drafter |
| Lookup kernel, same tables | 12.8 ms per token | 8.6 ms | nothing: identical outputs |
| Lookup kernel, integer tables | 12.8 ms per token | 6.1 ms | 0.5 points of acceptance, if the tables are quantized inside the conversion |
| Training tables after conversion | acceptance 0.381 | 0.432 | 32 GPU-minutes; works only for the last layers |

Setup for every number below. Drafter Qwen3-0.6B, target Qwen3-1.7B, wikitext-103. Acceptance is
α = E[Σ min(p_target, q_draft)] on 128 held-out sequences of 256 tokens that follow `prepare.py`'s test
set in the test split, with 95% bootstrap intervals over sequences. Differences are paired on the
same sequences. Times are on one 16-core Sapphire Rapids machine (AWS r7i.8xlarge), 8 kernel threads.

The starting point is the conversion of the base weights with `drafter.py` as committed and 572
calibration sequences, tables only, no target-feature head:

| Drafter | Acceptance, 128 held-out sequences | Acceptance, `prepare.py` test (16 sequences) |
| --- | --- | --- |
| Exact Qwen3-0.6B | 0.626 | 0.649 (README: 0.650) |
| 4-bit RTN, groups of 128 | 0.535 | 0.564 (README: 0.565) |
| GLUT, 60 calibration sequences | 0.241 | 0.218 |
| GLUT, 572 calibration sequences | 0.386 | 0.450 |
| GLUT, 572 sequences, power-of-two table steps (the start for training) | 0.381 | 0.450 |
| GLUT, 572 sequences, power-of-two steps, tables trained (this work) | 0.432 | 0.502 |

The 16-sequence test set runs 6 to 7 points high for the lookup drafters and has intervals of ±2
points, so the 128-sequence numbers are the ones to compare.

## 1. Lookup output head

**Why.** The lookup drafter's projections read 124 MB per token. Its 16-bit output head reads 311 MB,
which is 71% of the drafter and is outside GLUT's byte budget.

**How.** Each row of the vocabulary matrix is stored as 4-bit codes, one per chunk of 2 hidden
dimensions (16 prototypes per chunk, k-means in a basis rescaled by the rms of each hidden dimension).
Per token: build one 16-entry table per chunk from the hidden state, score all 151,936 tokens by
lookups and adds (`pshufb`, 32 tokens per instruction), take the top 1,024, and compute their logits
exactly from the 16-bit matrix. The drafter samples from the softmax over those 1,024 tokens.
Speculative sampling is exact for any proposal distribution, so the output distribution is unchanged.
Only acceptance can move.

| Head | MB read per token | ms per token | Exact top token in shortlist | Acceptance change, exact drafter | Acceptance change, lookup drafter |
| --- | --- | --- | --- | --- | --- |
| 16-bit (original) | 311 | 4.38 | | 0 | 0 |
| chunks of 4, shortlist 64 | 20 | 0.58 | 96.0% | −2.13 | −2.80 |
| chunks of 4, shortlist 1,024 | 22 | 0.82 | 99.9% | −0.22 | −0.64 |
| chunks of 2, shortlist 256 | 39 | 0.77 | 99.98% | −0.31 | −0.85 |
| **chunks of 2, shortlist 1,024** | **41** | **0.98** | **>99.99%** | **−0.13 [−0.16, −0.10]** | **−0.42 [−0.45, −0.40]** |
| chunks of 2, shortlist 4,096 | 47 | 2.12 | >99.99% | −0.06 | −0.17 |

Changes are in points of acceptance against the full 16-bit head (0.626 exact, 0.386 lookup).

1. **A shortlist of 64 is not enough.** I had set 99.5% recall at 64 as the bar. Chunks of 4 reach
   96.0%. Widening the shortlist is cheap, because rescoring 1,024 rows reads 2 MB.
2. **Most of the remaining loss is truncation, not missed tokens.** The exact top-1,024 tokens (no
   lookup error at all) already cost the lookup drafter 0.32 points. Its distribution is flatter than
   the exact drafter's, so cutting the tail matters more.
3. **The loss is the same on the trained drafter:** −0.43 [−0.46, −0.40] at shortlist 1,024.

## 2. Lookup kernel

Per-token time of all 196 drafter projections at batch 1, random weights at real sizes, median over
passes. "Called from Python" is `bench_kernels.py`'s protocol. "Inside C" runs the whole pass in one
C call. Unlike `bench_kernels.py`, the input changes between passes, so a pass does not re-read the
table rows left in cache by the previous one.

| Projections | Called from Python, 8 threads | Inside C, 8 threads | Called from Python, 16 threads |
| --- | --- | --- | --- |
| 16-bit | 15.4 ms | 13.2 ms | 9.6 ms |
| 4-bit (`qk_fwd`, unchanged) | 15.1 | 12.4 | 9.3 |
| 2-bit (`qk_fwd`, unchanged) | 15.0 | 12.4 | 9.4 |
| Lookup, original kernel | 12.8 | 10.5 | 11.4 |
| Lookup, new kernel, same tables | 8.6 | 6.5 | 7.9 |
| Lookup, new kernel, integer tables | 6.1 | 4.0 | 6.6 |
| Target, 16-bit | 46.0 | 41.9 | 25.7 |

1. **Reading whole rows per thread gives the first 1.5×.** The original kernel has every thread read a
   128-byte piece of every table row. The new one gives each thread a range of codebooks and reads its
   rows end to end. Outputs match the original to rounding.
2. **Integer accumulation gives another 1.4×.** The original inner loop converts each int8 entry to
   float and multiplies it by a per-codebook step, so it is not multiplication-free. If every codebook's
   step is a power-of-two multiple of one step, rows add as int16 and are shifted.
3. **Power-of-two steps must be applied inside the conversion.** Re-quantizing a finished drafter costs
   5.2 points (0.241 to 0.189, on the 60-sequence drafter). Quantizing each table as it is installed, so
   later layers calibrate on it, costs 0.5 points (0.386 to 0.381, interval [−1.0, −0.05]).
4. **Prefetching, huge pages and sharing codes between q/k/v each change the time by under 4%.** I
   expected them to matter most. They do not.
5. **The lookup kernels stop scaling at 8 threads.** At 16 threads the 16-bit drafter takes 9.6 ms and
   the integer lookup drafter 6.6 ms. The lookup pass is now limited by 196 small parallel regions, not
   by bytes: it reads 7× fewer bytes than 16-bit and is 2.5× faster at 8 threads, 1.5× at 16.

These times are about 3× lower than `speed/kernels.json` for every format (16-bit 15.4 ms here, 41.1
there), which I take to be the machine. The ratios differ too: here the 4-bit and 2-bit kernels are no
faster than 16-bit.

## 3. Training the tables after conversion

**What is trained.** The int8 table entries themselves, with the prototypes and the table steps fixed,
so the trained drafter has the same format and bytes as the start. Each entry is a real number in units
of its own int8 step, rounded in the forward pass with a straight-through gradient. The loss is total
variation distance to the target (1 − acceptance), with the target run on the same batch. The reported
numbers come from the exported int8 `lib.LUTLinear` drafter.

**Training the output tables of the last 14 layers adds 5.2 points.** Acceptance goes from 0.381 to
0.432 on the held-out set (paired difference +5.17 [+4.88, +5.47]), with 4M training tokens.

| Check | Result |
| --- | --- |
| Second seed (different data order and rounding offsets) | 0.432 again; difference −0.0003 [−0.0016, +0.0010] |
| `prepare.py` test, 16 sequences | 0.450 to 0.502 |
| On text sampled from the target (64 continuations of 128 tokens) | +4.4 [+3.8, +5.0], from 0.376 to 0.420 |
| Inside real speculative sampling, draft length 1, 4,096 generated tokens per drafter | fraction accepted 0.357 to 0.386: +2.9 points, about ±2.5 at this sample size, so smaller than the line above but within its noise |
| Against 4-bit RTN | still 10.3 points behind (0.432 against 0.535) |
| Table entries changed | 12% of the trained tables' entries |

**Training all 28 layers fails.** Start: 0.393 on 64 validation sequences. Each row differs from the
row it is compared with in one setting.

| Run (0.5M to 1M tokens) | Acceptance after | What it shows |
| --- | --- | --- |
| KL to the target, last table only | 0.372 | KL falls from 3.03 to 2.41 and acceptance falls 2 points: KL buys coverage at the cost of agreement. Total variation gives 0.414 in the same run. |
| KL to the target, output tables of all layers | 0.09 after 30 steps | Collapse with 0.4% of entries changed. |
| Total variation, input gradient from the dense weight (as `joint/common.py`) | 0.345 | A table layer has no gradient with respect to its input. With this estimate the drafter gets worse; the same run without it stays at 0.389. |
| Total variation, input gradient from the slope of each table | 0.351 | Also worse; without it, 0.384. |
| Total variation, no input gradient, output tables of all 28 layers | 0.261 | Collapses when the first 4 layers are included (table below). |

One more problem I fixed without isolating it. In the first runs every entry started exactly on its
int8 value. Adam moves each entry by about the learning rate per step, so all entries reach a rounding
boundary on the same step. Those runs collapsed at about the step this predicts (step 30 at one rate,
step 100 at a rate 10× lower). Every later run starts each entry at a random offset inside its rounding
cell, which leaves the forward pass unchanged at the start. The early runs also used KL and the dense
input gradient, so I cannot say how much of their collapse this caused.

**Why the last layers work.** With every code held fixed, the final hidden state is the embedding plus
a sum of `o_proj` and `down_proj` table rows, so the gradient for those rows is exact. It stays right as
long as the update does not move codes downstream. That holds for late layers and fails for early ones:

| Layers whose `o_proj` and `down_proj` tables are trained (1M tokens) | Acceptance, 64 validation sequences |
| --- | --- |
| none | 0.393 |
| last 1 (`down_proj` only) | 0.418 |
| last 4 | 0.422 |
| last 8, 14, 20 or 24 | 0.425 |
| all 28 | 0.261 |

Two measurements that explain the fragility:

- **The drafter is numerically chaotic.** The training modules and `lib.LUTLinear` agree layer by layer
  to 2e-6 on the same input, and their outputs differ by a mean total variation of 0.31. Acceptance is
  the same (0.417 for both, 16 sequences). Rounding-level differences flip codes, and the flips cascade.
- **The int8 tables are coarse.** Between 16% and 37% of entries are 4 steps or fewer from zero
  (measured on the 60-sequence conversion).

Not done: the 2-bit baseline was left untrained, as the assignment requires. The target-feature head
and the jointly trained weights are not stacked on these results.

## 4. Speed with all three

Speedup from the kernel times above (8 threads) and the standard formula, at the best draft length:

| Drafter | ms per draft token | Acceptance | Speedup over the target alone |
| --- | --- | --- | --- |
| Exact, 16-bit head | 19.8 | 0.626 | 1.20× |
| Exact, lookup head | 16.4 | 0.625 | 1.26× |
| 4-bit RTN, 16-bit head | 19.5 | 0.535 | 1.13× |
| GLUT as converted: original kernel, 16-bit head | 17.2 | 0.386 | 1.06× |
| GLUT, new kernel, same tables | 13.0 | 0.386 | 1.12× |
| GLUT, integer kernel and lookup head | 7.1 | 0.376 | 1.22× |
| GLUT, integer kernel, lookup head, trained tables | 7.1 | 0.428 | 1.28× |

The target takes 54.9 ms per token. The formula ignores that verifying several tokens costs more
than one target step.

**In the PyTorch harness (`speed/e2e2.py`), no drafter is a net speedup.** The target alone takes 80.7
ms per token (three runs: 80.7, 81.1, 80.7). The best drafter, exact with the lookup head, takes 86.0.
The lookup drafter with all three changes takes 86 to 91 (two runs of 1,024 and 4,096 tokens; acceptance varies
between runs of this length). A draft step with every projection and the head
replaced by zeros still costs 18.6 ms, so the 28 layers of framework work per step outweigh the 7 ms of
kernels. A draft step costs 51 ms for the exact drafter, 41 ms for GLUT on the original kernel and 30 ms
with the new kernel and head.

## What this means

- The lookup drafter with all three changes roughly ties the exact drafter with the lookup head (1.28×
  against 1.26× by kernel times). It does not clearly beat it.
- The lookup output head helps every drafter and needs no retraining.
- The pair is the limit. The target is only 2.8× the drafter, so a draft step costs a third of a target
  step before any framework cost. A larger target or a C decode loop would change the result more than
  further kernel work.
- More calibration data is still the largest lever on acceptance: 60 to 572 sequences is +14.5 points
  on the base weights, against +5.2 for training.

## Usage

```bash
python prepare.py && python xlib.py                 # data: prepare.py's sets plus larger held-out and training sets
python xbuild.py runs/base572.pt 512                # conversion with 572 calibration sequences (CPU, 30 min, 23 GB)
python xbuild.py runs/base572p2.pt 512 pow2         # the same with power-of-two table steps
python qat/score.py runs/base572p2.pt               # acceptance on every set, per sequence
python qat/train.py --init runs/base572p2.pt --out runs/tail14 --train-tokens 4000000   # GPU, 32 min; defaults are the run reported here
python vocab/run.py --drafter exact --drafter runs/tail14/lut.pt     # lookup head: recall and acceptance
bash speed/build.sh && python speed/test2.py        # kernels, and their checks against the PyTorch definitions
THREADS=8 python speed/bench2.py                    # per-token kernel times
THREADS=8 TT=8 python speed/e2e2.py --drafter lut2 --mode int --lut runs/tail14/lut.pt \
    --head pq:runs/vocab/head_tail14_L2.pt --k 1024 --gamma 1 2
python qat/gen_check.py out.json exact runs/base572p2.pt runs/tail14/lut.pt   # acceptance on target samples
```

New files: `xlib.py`, `xbuild.py`, `vocab/` (head), `qat/` (training, scoring), `speed/kernels2.c`,
`speed/fast2.py`, `speed/bench2.py`, `speed/e2e2.py`, `speed/test2.py`. Result files, logs and
per-sequence acceptance are in `results/ext/`.
