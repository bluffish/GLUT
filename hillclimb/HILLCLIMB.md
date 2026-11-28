# GLUT hillclimb: base-weights lookup drafter (Nov 28, 2026)

Rebuilt from scratch: Qwen3-0.6B, Qwen3-1.7B and wikitext-103 were downloaded fresh, and `prepare.py` regenerated `data/`. The machine had 2 CPU cores and a 6 GB memory cap, with about 40 minutes per build.

- **Data check:** the exact fp32 Qwen3-0.6B scores val α 0.6654 (repo baseline, fp16: 0.6648), with identical greedy agreement (0.6709).
- **Setting:** the base-weights drafter as built by `run_eval.py`, L=4 K=16, the 60 base calibration sequences plus 4 held out for the temperature. Every run passes `run_eval.py`'s checks: lookup-only, bytes ≤ 0.1406, storage ≤ 4×.
- **Selection:** made on val (8 sequences). Test (16 sequences) was opened once, after the pick. Val is only 2,048 tokens, so differences under about 0.01 are noise.

## Results

| Run | Change (each row adds to the one above unless noted) | val α | test α | bytes |
|---|---|---|---|---|
| `base` | repo `drafter.py` defaults (tuned for the joint-trained drafter) | 0.2598 | n/a | 0.1371 |
| `b16` | 16-bit tables, no midrange centering, on the sink-writing `down_proj` of layers 2, 26, 27 | 0.2733 | n/a | 0.1398 |
| `b16_late3` | ridge prior ×3 for layers ≥ 3 | 0.2954 | n/a | 0.1398 |
| `late9` | ×9 | 0.3126 | n/a | 0.1398 |
| `late27` | ×27 | 0.3366 | n/a | 0.1398 |
| `late81` | ×81 (too strong) | 0.3282 | n/a | 0.1398 |
| `late27_px` | `late27` + prior centre excludes position-0 tokens (neutral) | 0.3368 | 0.2745 | 0.1398 |
| `late27_had` | `late27` + Hadamard rotation in the q/k/v, o, gate/up encoders | 0.3503 | **0.3212** | 0.1398 |
| **`had_insc` (selected on val)** | + output-weighted `in_scale` in the same encoders | **0.3566** | 0.3155 | 0.1403 |
| `had_insc_down` | + Hadamard on the `down_proj` input too (hurts) | 0.3233 | 0.2895 | 0.1403 |
| README base row | for reference | 0.367 | 0.318 | 0.137 |

**Stopped early because the error after layer 2 stayed 4–20×:**
- ×3 prior on all layers, with and without the 16-bit fix
- ×27 prior on layers 0–1 as well

Compared with the repo's current defaults, val α improved from 0.2598 to 0.3566. On test, the best runs (0.3155–0.3212) match the README's base row (0.318). On val they're still about 0.01 below it. The README's base-row settings aren't in the repo, so that row couldn't be reproduced directly.

## What mattered

1. **Attention-sink tables need more than int8.** Layer 2's `down_proj` writes Qwen3's sink activation, about 7,400 at position 0 against about 5 elsewhere. Layer 27 writes about 5,200 against about 280. `LUTLinear`'s int8 tables use one scale per output column, so every other token's entries in those columns were quantized in steps of about 50. That added an error vector of norm about 95 to every token, whose true hidden-state norm is about 13. With fp16 tables for those three projections, and no midrange centering (centering pushes ordinary entries far from 0, where fp16 is coarse), the layer-2 error on ordinary tokens drops from 38.9× to 0.15×. Cost: about 0.0009 of the budget per projection.
2. **A much stronger ridge prior, but only after the sink layer.** The tables have about 12.6M entries fit on 15k tokens, so a strong pull toward the prior (cell-mean exact input × W) generalizes much better. The best strength is about 27× `BETA` for layers ≥ 3. Applied to layers 0–2, the same prior breaks the sink: cells shared with the position-0 token get a prior centre dragged toward it.
3. **Hadamard rotation of encoder inputs.** `LUTLinear` already supported `had_block` (additions only, no bytes). Rotating the q/k/v, o and gate/up inputs before product quantization gave +0.014 on val and +0.047 on test. It's the most robust gain. Rotating the `down_proj` input hurts, because it undoes the balanced channel grouping `drafter.py` already applies there.
4. **Output-weighted `in_scale` (s_j ∝ ‖W[:, j]‖) is noise-level:** +0.006 on val, −0.006 on test. The selection rule picked `had_insc`, but `late27_had` is the safer default.

## Best configurations

Selected on val (`had_insc`):

```json
{"BITS": {"model.layers.2.mlp.down_proj": 16, "model.layers.26.mlp.down_proj": 16, "model.layers.27.mlp.down_proj": 16},
 "LATE_BETA_SCALE": 27,
 "HAD": {"q_proj": 1024, "gate_proj": 1024, "o_proj": 2048},
 "INSCALE": ["q_proj", "gate_proj", "o_proj"]}
```

Rotation only (`late27_had`): the same without `INSCALE`.

## Running it

```bash
export GLUT_DRAFT=/path/Qwen3-0.6B GLUT_TARGET=/path/Qwen3-1.7B GLUT_WIKITEXT=/path/wikitext-103-raw-v1   # optional local paths
python prepare.py && python hold_probs.py
GLUT_HP='<json above>' GLUT_TEST=1 python run_eval.py drafter.py --outdir runs/best
```

`drafter.py`'s defaults are unchanged. Every new option is off unless set through `GLUT_HP`:

| Option | What it does |
|---|---|
| `BITS` by full projection name | per-projection table bits |
| `LATE_BETA_SCALE`, `LATE_FROM`, `SINK_KEEP` | per-layer ridge prior strength |
| `HAD` | Hadamard block size per encoder group |
| `INSCALE` | output-weighted encoder input scale |
| `PRIOR_EXCL_POS0` | leave position-0 tokens out of the prior centre |
| `PRIOR_ONLY` | the λ→∞ limit of the ridge fit |
| `KM_IT` | Lloyd iterations for k-means |
| `BETA_SCALE` | multiplies every BETA |

## Harness changes (results unaffected; needed for 6 GB of RAM)

**`run_eval.py`:**
- `del projs`: the dict kept all 1.76 GB of replaced fp32 weights alive.
- The temperature step reads cached Qwen3-1.7B probabilities for the 4 held-out calibration sequences (`hold_probs.py`) instead of loading the target next to the drafter.
- Writes `val.json`.
- Scores test only when `GLUT_TEST=1`.

**`drafter.py`:**
- The Gram matrix is mirrored in place.
- Cholesky runs in place with LAPACK `spotrf` when a group has a single λ. It matches the original fit to 5e-7.
- k-means assignment is computed in codebook blocks, with identical results.
- `malloc_trim` runs after each layer.

**`lib.py` / `prepare.py`:** optional local model and dataset paths (`GLUT_DRAFT`, `GLUT_TARGET`, `GLUT_WIKITEXT`).

**`diag_l2.py`:** compares converted and exact residual streams per token after layers 1–3. This is how the sink issue was found.

## Next steps

- **More calibration data.** Your README says it helps most, but it didn't fit in 6 GB here.
- **Retune the prior strength with the rotation on.** The best strength may shift.
- **Use the leftover byte budget.** About 0.0003–0.0008 remains.
- **Score more val sequences.** Steps under 0.01 can't be told apart from noise right now.
