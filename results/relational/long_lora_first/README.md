# H18: long LoRA-first runs (H15 / H16 at LoRA epochs 1–4, Abstractor trainable)

Qwen3-VL-2B, Dec 5–13, 2026. The H15 (20% data) and H16 (5% data) LoRA-first hybrids, restarted from the LoRA saved
after each of its epochs 1–4, trained much longer than before, with the Abstractor, connector and LoRA all
training. Every hybrid has an equal-steps control that sees no branch.

**Status:** all 16 runs finished. These are validation numbers (1,000 puzzles, ±2.5 points, also used to pick
best.pt). The 5,000-puzzle test scores are running (`experiments/diag_5k/diag_5k.sbatch`, names `cv*`) and will be
added here when they finish.

## Setup

| | 20% runs (H15 recipe) | 5% runs (H16 recipe) |
| --- | --- | --- |
| Starting LoRA | 20% LoRA after epoch 1, 2, 3, 4 (`qwen_pc_recipe_e1/final_e{1-4}`) | 5% LoRA rerun after epoch 1, 2, 3, 4 (`qwen_pc_neutral5pct_ep`) |
| Branch | step-636k branch + its alignment (`init_align_q_int_L6ft636k_lr3e-4_step2000.pt`) | 60k-only branch + its alignment (`init_align_q_int_L6ft60k_lr3e-4_step2000.pt`) |
| Training data | all 240k puzzles | the same 60k puzzles as the 5% LoRA |
| Steps | 45,000 (3 passes) | 22,500 (6 passes) |
| Learning-rate anneal | cosine to 10% over the last 5,000 steps | cosine to 10% over the last 2,500 steps |

Shared settings: interleave, 1 pooled relation token; LoRA r16 / α32 / dropout 0.05 at 5e-5 (held at 0 for the first
500 steps); Abstractor 1e-4 (trainable); connector 1e-4; slot attention frozen; warmup 1,000 steps; 16 puzzles per
step; weight decay 0.01; gradient clip 1.0; validation every 1,000 steps. Control = the same run with
`--branch_dropout 1.0` (relation token always zero in training and validation).

Launcher: `experiments/auto/launch_cv.sh <20|5> <epoch> <hyb|ctrl>`. Trainer flags added for these runs:
`--plateau_steps --plateau_acc --plateau_ce --anneal_steps` (here the step cap starts the anneal) and `llm_ce` in
validation records. Records: `run_records/lora_cv*` (args, best step, anneal start, metrics).

On Dec 8 the chains stopped when scratch reached its 1M-file limit; they were resumed from their last `state.pt` on
Dec 10 with unchanged settings (`experiments/auto/resume_cv.py`), losing at most 500 steps each.

## Validation accuracy (%)

### 20% data

| LoRA epoch | Run | 1k | 10k | 20k | 30k | 40k | Best (step) | Final | Final CE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | hybrid | 66.8 | 68.4 | 71.5 | 74.0 | 75.9 | 77.0 (44k) | 76.8 | 0.630 |
| 1 | control | 58.3 | 65.1 | 70.3 | 73.8 | 76.6 | 79.3 (44k) | 78.8 | 0.536 |
| 2 | hybrid | 72.7 | 75.1 | 76.3 | 77.7 | 77.2 | 80.5 (44k) | 79.6 | 0.583 |
| 2 | control | 70.3 | 74.0 | 75.4 | 77.6 | 78.7 | 81.3 (45k) | 81.3 | 0.524 |
| 3 | hybrid | 78.0 | 79.3 | 79.9 | 81.0 | 81.4 | 82.6 (45k) | 82.6 | 0.539 |
| 3 | control | 77.5 | 78.4 | 79.2 | 79.1 | 79.7 | 81.8 (45k) | 81.8 | 0.514 |
| 4 | hybrid | 79.3 | 79.5 | 80.6 | 81.0 | 80.9 | 83.2 (45k) | 83.2 | 0.568 |
| 4 | control | 80.6 | 78.3 | 81.5 | 79.2 | 81.9 | 81.9 (40k) | 81.8 | 0.561 |

### 5% data

| LoRA epoch | Run | 1k | 5k | 10k | 15k | 20k | Best (step) | Final | Final CE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | hybrid | 34.1 | 39.0 | 44.9 | 45.8 | 42.4 | 45.8 (15k) | 44.8 | 2.742 |
| 1 | control | 34.0 | 38.4 | 42.8 | 43.5 | 41.2 | 44.2 (13k) | 43.6 | 2.658 |
| 2 | hybrid | 43.9 | 45.2 | 46.0 | 43.6 | 43.5 | 46.7 (11k) | 42.4 | 4.072 |
| 2 | control | 41.8 | 44.2 | 42.9 | 44.4 | 43.4 | 46.0 (8k) | 43.6 | 4.431 |
| 3 | hybrid | 46.5 | 48.5 | 48.5 | 48.2 | 48.7 | 50.2 (6k) | 48.1 | 5.744 |
| 3 | control | 46.6 | 47.5 | 47.2 | 46.6 | 46.1 | 49.6 (11k) | 47.7 | 5.166 |
| 4 | hybrid | 50.1 | 48.1 | 45.7 | 47.8 | 48.2 | 50.8 (2k) | 47.9 | 6.076 |
| 4 | control | 49.8 | 47.8 | 47.7 | 46.1 | 47.1 | 50.2 (3k) | 47.6 | 5.587 |

## What the validation shows so far

- **20%: long training helped every run.** All eight rose through the run and peaked at or near the end; the anneal
  added 1–3 points. The epoch-1 pair went from about 58–67% to 77–79%.
- **20%: hybrid vs control flips with the LoRA's training.** The control is ahead at LoRA epochs 1 and 2 (about
  −2 points final), the hybrid at epochs 3 and 4 (+0.8 / +1.4 final). All gaps are within validation noise.
- **5%: no benefit from long training.** Every 5% run peaked early (steps 2k–15k) and ended 1–4 points lower, with
  validation CE climbing to 2.7–6.1: overfitting from 6 passes over 60k puzzles. Hybrid vs control gaps are about
  ±1 point.
- Test-set scoring (hybrid, the hybrid with its branch off, and the control, all on the same GPU, with McNemar tests)
  will decide which of these gaps are real.
