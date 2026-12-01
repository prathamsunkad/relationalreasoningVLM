# Status (Dec 1, 2026)

**Finished since Nov 25:** InternVL H15 is final on the test set (hybrid 66.2% vs equal-steps control 60.3%, +5.8,
p = 5e-24; `results/internvl_h15/`). H16 on InternVL ran on the 5% LoRA after epochs 1 and 2 with the 5% Slot
Abstractor (+2.3, p = 9e-5 at epoch 1; +1.1, p = 0.03 at epoch 2; `results/internvl_h16/`). The 5% Slot Abstractor (I2)
finished at 34.7% val. Zero-shot with the per-candidate protocol is final on all 200k (14.59% Qwen, 13.66% InternVL;
Kun-Lin, `pgm_zeroshot_pc/`). The sections below are as of Nov 25 except where marked Dec 1.

## Status as of Nov 25, 2026, 6 pm EST

**Finished since Nov 24:** H16 (the 5%-only branch on the 5% LoRA after epochs 1, 2, 4), H17 (H15 with the Abstractor
unfrozen), the Stage 2 arm of H14, the 5% branch smoke runs (B8), the 6-layer 50-epoch branch (B6), the hybrid-vs-ensemble
check (E1), and InternVL phase 1 (I1). **Training:** the Slot Abstractor retrained on our 5% (I2) and the InternVL 5% LoRA
kept per epoch (I3), both for H16 on InternVL. Every experiment, run and test score with its exact settings:
[`docs/relvlm_experiments.xlsx`](../docs/relvlm_experiments.xlsx); narrative write-up:
[`docs/relvlm_results_H1_H15.md`](../docs/relvlm_results_H1_H15.md).

## Finished experiments (headline numbers)

| # | Result | Test (5,000) or val |
|---|---|---|
| Zero-shot | Near chance on PGM | Letter answers: 12.48% Qwen (187,315 puzzles), 13.75% InternVL (200k). Candidate scoring (the LoRA protocol, Kun-Lin, `pgm_zeroshot_pc/`): **Dec 1, all 200k: 14.59% Qwen, 13.66% InternVL** (partial 128,574 / 200k: 14.57% / 13.74%) |
| LoRA alone, 20% | Main baseline | 81.50% Qwen (200k test); on `test5000`: epoch 1 / 2 / 4 = 55.2 / 68.1 / 81.2% |
| LoRA alone, 5% | Low-data baseline | 52.6% test; rerun per epoch: 31.1 / 40.3 / 45.7 / 51.3% after epochs 1-4 |
| H1-H3, H6 | Branch trained through a frozen LLM: memorises only with 6 layers, generalises slowly | 16-27% val |
| H4, H5 | Hybrids at full data and on the mixture: no gain | 81.3-81.4% val vs 81.6%; family 87.2 vs control 87.6 |
| H7 | Alignment: the frozen LLM reads the branch within 1-3k steps | = branch accuracy (step 636k: 62.1% test) |
| H8 / H9 / H10 | Stage 2 at 5%: shortcut, fixed by dropout, flat with a stronger branch | 49.1/38.8; 55.2/54.1; 55.1/55.3% |
| H11 / H12 | LoRA-first at 5%, steps 204k / 276k branch | 55.1/54.9; 56.5/56.4% (controls 53.2/52.9); H12 ties a calibrated ensemble |
| H13 | Everything at matched 5% data (60k-only branch, 28.1% alone) | LoRA-first 53.8/53.4% vs control 53.2/52.9 (n.s.) |
| A1 / A1b | The branch solves puzzles LoRA misses; averaging gain shrinks as LoRA trains | A1b: +10.2 (5%), +8.7 / +2.3 / -0.1 (20% epochs 1 / 2 / 4) |
| H14 | Step-636k branch on the 5% LoRA | LoRA-first 63.2/62.9% vs control 53.2/52.9 (+1.2/+0.9 over the branch alone); Stage 2 arm 62.4/61.7%, branch off 33.5/20.0% |
| **H15** | Same on the 20% LoRA (matched data) | **Epoch 1: 65.5/65.9%** vs control 60.2, LoRA 55.2, branch 62.0, ensemble 64.1. Epoch 4: 81.4/81.3% vs 81.2 (n.s.) |
| H16 | 60k-only branch on weaker 5% LoRAs | Epoch 1: 36.0 vs control 36.0; epoch 2: 44.1 vs 43.6 (n.s.); number puzzles at epoch 1: +7.1 (p = 3e-4) |
| H17 | H15 epoch 1 with the Abstractor unfrozen (3e-5) | 66.0% vs 65.8% frozen (p = 0.5); the Abstractor barely moved |
| B6 | 50-epoch branch, 6 layers, finished | Step 746k (best val, 67.2%): 64.8% test; final 750k: 65.3% test |
| B8 | 5% branch smoke runs (fewer layers, dropout, row swap, frozen slots) | Best 31.6% val vs the old 30.8%: no clear gain; limited by data |
| E1 | Hybrid vs calibrated ensemble of the same two checkpoints | Ties for H12 and H14; H15 epoch 1 beats it by +1.4/+1.8 (p <= 6e-4) |
| A3 | Relation-token ablation (19 runs) | H14 / H15 ep 1: shuffled across candidates 32.2 / 18.8%; H15 ep 4 and H17 as expected |
| **H15 (InternVL), Dec 1** | Final test (5,000), matched 240k data | **Hybrid 66.2% vs equal-steps control 60.3% (+5.8, p = 5e-24)**; token zeroed 59.8% (= control, p = 0.26); Slot Abstractor alone 61.0%; ensemble 67.0%; shuffled across candidates / puzzles 49.6 / 52.1%. [`report.md`](../results/internvl_h15/report.md) |
| **H16 (InternVL), Dec 1** | 5% LoRA after epochs 1 / 2 + the 5% Slot Abstractor (30.6% val), matched 60k data | Test: **epoch 1 31.6% vs control 29.3% (+2.3, p = 9e-5)**; epoch 2 37.0% vs 35.9% (+1.1, p = 0.03); token zeroed = control. [`report.md`](../results/internvl_h16/report.md) |
| H15 (InternVL, Yiran), Nov 25 | LoRA-first interleaving on the InternVL 20% epoch-6 LoRA with the shared Slot Abstractor (1 pooled token; 15,000 updates planned) | **In progress, validation:** 5,832 training updates; latest validation 66.7% / CE 1.0575 at 5,500; selected min-CE checkpoint 66.8% / CE 1.0007 at 3,500 (highest accuracy 67.2% at 1,500). [Logs and marked curves](../results/internvl_interleave/2026-11-24-two-gpu/README.md). Earlier Exp2 comparison at 3,500: 66.8% vs LoRA alone 60.5% (+6.3, p = 2e-6) and Slot Abstractor alone 60.2% (+6.6, p = 2e-6); ties the ensemble (66.3%, p = 0.68). `results/internvl_interleave/comparisons/`. Running: equal-steps control (`tools/train_distributed_interleave.py`, control=branch_off), test5000 + ablations (`tools/eval_interleave_checkpoint.py`) |
| I1b (InternVL, Yiran) | Frozen epoch-6 LoRA + shared Abstractor; untuned averaging, same 1,000 validation IDs | **Validation:** LoRA 61.6%, Abstractor 61.7%, equal log-probability average 66.7% (probability average 66.9%), hybrid update 3,500 66.8%; hybrid vs primary average p=1.0. Separate native-input H200 scoring from the Exp2 comparison above; no equal-update control or test claim. [Verified scores and logs](../results/internvl_interleave/2026-11-25-average-control/README.md). |
| **I1** | InternVL: shared 20% Slot Abstractor vs InternVL LoRA alone | SA 61.0%; InternVL LoRA 38.3% (5%), 40.1 / 48.4 / 57.9 / 60.3% (20% ep 1/2/4/6); ensembles 61.2-67.0%: complementary even at epoch 6 |

Pairs are interleave / fusion.

## Running (Dec 1)

| Run(s) | What it is | Progress |
|---|---|---|
| `sa5_test` (I2) | Test scoring of the 5% Slot Abstractor's best checkpoint (34.7% val) | Queued |

## Running (Nov 25, 3 pm; superseded)

| Run(s) | What it is | Progress |
|---|---|---|
| `ivl1b_pc_neutral5pct_ep` (I3) | InternVL 5% LoRA rerun keeping each epoch | ~1k / 15k steps |
| `sa5_ae`, `sa5_train`, `sa5_test` (I2) | Slot Abstractor retrained on our 5%: slot AE (300k steps), Abstractor (80 epochs), test | AE at ~20k steps; ~1.5-2 days in total |
| `aux_ft_q_L24_lr8e-5_ep50` | 50-epoch branch, 24 layers | **Paused** Nov 25 at ~636k to free a GPU; resumable |

## Open decisions

| Decision | What it would answer |
|---|---|
| ~~H16 on InternVL~~ | Done Dec 1 for epochs 1 and 2. The finished-LoRA (epoch 4) pair was cancelled; the 5% Slot Abstractor also stayed below the 37.7% gate (best 34.7%) |
| ~~Add the teammate's InternVL H15 results~~ | Done Dec 1: `results/internvl_h15/` |
| Stage 2 at 20% (LoRA from scratch + branch + dropout, Qwen and InternVL) | Whether the branch speeds up LoRA learning epoch by epoch |
| Longer LoRA-first on H15 epoch 1; seeds; single-job re-score | Robustness of the headline result |

## Known caveats

- One seed everywhere.
- H8-H12 and H14 use a branch trained on all 240k labelled puzzles (4x the 5% LoRA's data); H13, H15, H16 are at matched data.
- InternVL uses a different relational module (the paper's pixel-based Slot Abstractor) from the Qwen H-series (ViT-feature branch).
- Scoring jobs ran on different GPU types; cross-job gaps under ~1 point are not settled. `diag_5k/analyze5k.py` currently fails on the newest result names, so `results/relational/test5000/report.md` lags; the spreadsheet is computed from the per-puzzle files directly.
- Validation puzzles were also used to choose checkpoints; quote the test numbers.
