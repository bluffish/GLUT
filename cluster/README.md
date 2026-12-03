# Slurm jobs for the combined results

The jobs behind the combined drafter (1.7B target) and the move to a Qwen3-8B target. Copy
`env.example.sh` to `env.sh`, then submit from the repo root, e.g.
`sbatch -J glut-j_default --export=ALL,TAG=j_default cluster/convert.sbatch`.
Runs read their options from `runs/<TAG>/hp.json` (`hp/` has the ones used); `drafter.py` reads them via `GLUT_HP`.

**1.7B target** (`GLUT_TARGET=Qwen/Qwen3-1.7B`)

| Script | What it does |
| --- | --- |
| `rep_p2.sbatch` | Phase 2 loop best with the phase 1-2 evaluator (needs `drafter_best_p2.py` and that evaluator in `rep_p2/`, from the private repo) |
| `data.sbatch` | `xlib.py`: extra calibration, training and 64/128-sequence held-out sets |
| `base.sbatch` | Base-weights conversion with 60 calibration sequences via `run_eval.py` |
| `convert.sbatch` | Joint-trained drafter to lookup tables (572 sequences), then the target-feature head |
| `head.sbatch` | Target-feature head on a saved drafter |
| `score.sbatch` | Drafter-alone acceptance on val, test, valbig, testbig |
| `qat.sbatch` | `qat/train.py`: train the last 14 layers' output tables |
| `vocab.sbatch` | Lookup output head, shortlist 1,024 |
| `xbuild.sbatch` | EXTENSIONS.md's starting drafter (base weights, 572 sequences, power-of-two steps) |

**8B target** (`GLUT_TARGET=Qwen/Qwen3-8B`)

| Script | What it does |
| --- | --- |
| `download.sbatch` | Fetch Qwen3-4B, 8B, 14B |
| `ceil.sbatch` | Exact, joint-trained and lookup drafters (trained against the 1.7B) scored against 1.7B/4B/8B/14B |
| `extract.sbatch` | `pair/extract_target.py`: the 8B's top-k probabilities on the training and evaluation splits |
| `joint.sbatch` | Joint fine-tuning toward the 8B, settings of run d_j0 |
| `convert8.sbatch` | Conversion with power-of-two steps (`POW2=1`) |
| `qat8.sbatch` | Table training against the 8B |
| `final8.sbatch` | Every stage scored against the 8B; lookup output heads |
| `build.sbatch` | Build the CPU kernels |
| `time.sbatch`, `e2e8.sbatch` | Wall-clock speculative sampling on CPU (`speed/e2e2.py`, PyTorch models), 8 threads |
| `fe2e.sbatch` | The same with the fused C decoder (`speed/e2e3.py`, `speed/decode.c`) on a whole node, configurations interleaved over `ROUNDS` rounds |
| `prof.sbatch`, `prof2.sbatch` | Where a draft step's time goes (`speed/prof.py`), 1–16 threads; `prof2` compares the old and column-split lookup kernels (`GLUT_LUTCOL=0`) and reruns the end-to-end timing |

On Sapphire Rapids nodes with an old assembler, build with `bash speed/build.sh -mno-avx512fp16`
(gcc 13 emits `vmovw`, which binutils there rejects).
