# GLUT: lookup-table drafters for speculative decoding

CS 2420 (Harvard, Fall 2026) course project.

## Overview

Speculative decoding speeds up a large language model: a small *drafter* model proposes the next few tokens, and the large *target* model checks them all in one pass. The speedup depends on how many proposals the target accepts and on how cheap the drafter is.

GLUT makes the drafter as cheap as possible to read from memory. Every weight matrix in the drafter is replaced by **table lookups**. Each input vector is split into short chunks, each chunk is matched to its nearest stored prototype, and the output is the sum of precomputed table rows. At run time the drafter does no weight multiplications.

- Drafter: Qwen3-0.6B. Target: Qwen3-1.7B (same tokenizer).
- All 196 projections (q, k, v, o, gate, up, down × 28 layers) are lookup tables.
- Main budget: bytes read per token ≤ **0.1406 × fp16**. That is exactly what 2-bit weights with group size 128 read. Table storage is at most 4× the weight count.
- Metric: acceptance rate α = E[Σ_v min(p_target, q_draft)], the expected probability that a drafted token is accepted. Data is wikitext-103.

## Method

**1. Lookup-table conversion** (`drafter.py`)

- *Product quantization.* The input to each projection is split into chunks of L dims (L = 4), and each chunk is encoded as one of K = 16 prototypes. The prototypes come from k-means, using the better of a random and a k-means++ start for each codebook. The tables are int8.
- *Ridge-refit tables.* With the codes fixed, the tables are fit by ridge regression to the exact layer outputs. The prior is centered on the per-cell mean of the exact input.
- *Sequential calibration.* The exact model and the partially converted model run side by side, layer by layer. Codes come from the converted model's inputs, and targets come from the exact model, so each table also corrects error from earlier layers.
- *Residual-drift correction.* The two projections that write into the residual stream (o, down) are also fit to cancel the drift that has built up between the two streams. The drift is clipped per token, so the few massive-activation "attention sink" tokens do not dominate the fit.
- *Free reparametrizations* of the MLP's intermediate dimension. A channel permutation forms balanced groups (OPQ-style), and a per-channel scaling makes the encoder use output-weighted distance. Neither changes the dense model.
- *Output temperature.* The temperature is chosen on held-out calibration sequences to match the target's distribution.

**2. Target-feature head** (`head/`)

After each verification step, the target's hidden states for the accepted positions are available for free. A small lookup head encodes the target's last hidden state with the same product quantization: 2-dim chunks, K = 64 prototypes, on standardized features. It adds a correction to the drafter's final hidden state. The head is trained as a dense map with per-lag gains and dropout, then exported exactly as int8 tables. It reads about 1.3 MB per token, roughly 1% of the drafter.

**3. Joint training, then conversion** (`joint/`, `convert/`)

The dense drafter is first fine-tuned toward the target. Every projection gets rank-16 LoRA, and all RMSNorm gains are trained. The drafter is then converted with step 1 on 572 calibration sequences, and the head is refit on the converted drafter. `joint/` also contains EAGLE-3 / SD²-style injection of target features into the drafter's residual stream.

## Results

All numbers are acceptance rate α. Lag-mean is the average over draft positions 1–4. test2 (48 held-out sequences) is the main held-out number.

**Lookup drafter alone vs weight quantization at about the same bytes**

| Drafter | Bytes vs fp16 | val α | test α |
| --- | --- | --- | --- |
| Exact Qwen3-0.6B | 1.00 | 0.665 | 0.650 |
| 4-bit RTN, g128 | 0.266 | 0.575 | 0.565 |
| 3-bit GPTQ, g128 | 0.203 | 0.548 | 0.527 |
| 3-bit RTN, g128 | 0.203 | 0.279 | 0.289 |
| 2-bit GPTQ, g64 | 0.156 | 0.142 | 0.163 |
| 2-bit GPTQ, g128 | 0.141 | 0.061 | 0.066 |
| 2-bit RTN, g128 | 0.141 | 0.008 | 0.020 |
| **GLUT, L=4 K=16** | **0.137** | **0.367** | **0.318** |
| GLUT, L=2 K=8 (0.25 budget) | 0.249 | 0.382 | 0.342 |

At 2-bit size, GLUT gets about 5× the acceptance of GPTQ, and it beats 3-bit RTN while reading 33% fewer bytes. At 4-bit size, ordinary 4-bit quantization is still better.

**With the target-feature head and joint training** (lag-mean α, still lookup-only and within budget)

| Drafter | Head | val2 | test2 | test |
| --- | --- | --- | --- | --- |
| GLUT (base weights) | none | 0.287 | 0.275 | 0.307 |
| GLUT (base weights) | target-feature head | 0.335 | 0.321 | 0.388 |
| GLUT (joint-trained weights) | none | 0.321 | 0.308 | 0.341 |
| GLUT (joint-trained weights) | target-feature head | 0.341 | 0.330 | 0.398 |
| **GLUT (joint-trained, 572 calibration seqs)** | **target-feature head** | **0.394** | **0.390** | **0.478** |

**Joint training variants** (`results/joint/`, lag-mean test2)

| Run | Dense drafter | After lookup conversion |
| --- | --- | --- |
| No training | 0.611 | 0.274 |
| Feature injection at layer 0 | 0.615 | 0.274 |
| Injection at layers 0/7/14/21 | 0.644 | 0.279 |
| Injection 0/7/14/21 + joint LoRA/norms | 0.672 | 0.308 |
| Joint LoRA/norms, no injection | 0.695 | 0.305 |

Most of the gain comes from joint fine-tuning rather than from the injected features. Lookup conversion keeps only part of the dense gain, which is why more calibration data and a weaker ridge prior help most at that step.

## Repository layout

| Path | Contents |
| --- | --- |
| `lib.py` | `LUTLinear` layer, byte accounting, spec installation, α evaluation |
| `prepare.py` | Builds the calibration, val and test token sets and the target probabilities |
| `drafter.py` | Lookup-table conversion (method 1) |
| `run_eval.py` | Builds a drafter from base Qwen3-0.6B, checks it is lookup-only, scores val (and test with `--outdir` and `GLUT_TEST=1`) |
| `baselines.py`, `gptq.py` | RTN and GPTQ baselines |
| `head/` | Target-feature head (`head.py`), its evaluator, drafter feature extraction |
| `feat/` | Target hidden-state extraction |
| `joint/` | Joint training, feature injection, conversion of trained drafters (Slurm scripts) |
| `convert/` | Conversion of the joint-trained drafter plus head refit (`run.sbatch`) |
| `speed/` | CPU kernels for lookup, 2-bit and bf16 projections; end-to-end speculative sampling |
| `bench/` | GPU speculative-decoding benchmark |
| `results/` | Baselines and final scores as JSON |
| `EXTENSIONS.md`, `xlib.py`, `xbuild.py`, `vocab/`, `qat/`, `speed/*2*` | Extensions: lookup output head, second lookup kernel, table training after conversion (results in `results/ext/`) |
| `hillclimb/`, `hold_probs.py`, `diag_l2.py` | Hill-climb of the base-weights conversion (`hillclimb/HILLCLIMB.md`); its options are off by default and set through `GLUT_HP` |

## Running

```bash
pip install torch transformers datasets scipy
python prepare.py                    # data/ (wikitext-103 + target probabilities)
python baselines.py                  # RTN baselines; gptq.py for GPTQ
GLUT_TEST=1 python run_eval.py drafter.py --outdir runs/base   # without GLUT_TEST=1 only val is scored
```

Conversion of the joint-trained drafter plus the head refit ran as one 32-core, 180 GB CPU job of about 25 minutes. Joint training needs one GPU. The `.sbatch` files are for a Slurm cluster; run them from the repo root after editing `joint/env.sh`. Data, feature caches and checkpoints (~10 GB) are not included.

`drafter.py` defaults are set for the joint-trained drafter with 572 calibration sequences. The base-weight rows above used a stronger ridge prior and the 60 base calibration sequences.
