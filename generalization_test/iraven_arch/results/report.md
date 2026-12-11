# Zero-shot I-RAVEN: LoRA vs Slot Abstractor vs hybrid (full)

## I-RAVEN test (14,000 puzzles, 2,000 per configuration; chance 12.5%)

| I-RAVEN configuration | n | InternVL3.5-1B + LoRA ep6 | Slot Abstractor (20%) | Hybrid H15 (LoRA ep6 + SA) | Hybrid, relation token zeroed |
|---|---|---|---|---|---|
| center_single | 2,000 | 34.9% | 21.1% | 32.6% | 34.2% |
| distribute_four | 2,000 | 31.8% | 17.5% | 30.9% | 32.4% |
| distribute_nine | 2,000 | 26.9% | 17.5% | 27.1% | 26.7% |
| left_center_single_right_center_single | 2,000 | 20.2% | 15.0% | 18.6% | 19.6% |
| up_center_single_down_center_single | 2,000 | 22.1% | 14.4% | 22.1% | 22.7% |
| in_center_single_out_center_single | 2,000 | 24.3% | 15.7% | 23.8% | 23.8% |
| in_distribute_four_out_center_single | 2,000 | 20.1% | 17.8% | 22.9% | 21.1% |
| **All** | 14,000 | **25.76%** (25.0-26.5) | **17.01%** (16.4-17.6) | **25.41%** (24.7-26.1) | **25.79%** (25.1-26.5) |

Paired exact McNemar tests on the same 14,000 puzzles (b = first right & second wrong, c = the reverse):

| Comparison | Accuracy difference | b | c | p |
|---|---|---|---|---|
| Hybrid H15 (LoRA ep6 + SA) vs InternVL3.5-1B + LoRA ep6 | -0.35 points | 1511 | 1560 | 0.39 |
| Hybrid H15 (LoRA ep6 + SA) vs Slot Abstractor (20%) | +8.40 points | 2051 | 875 | 1.4e-107 |
| Slot Abstractor (20%) vs InternVL3.5-1B + LoRA ep6 | -8.75 points | 1653 | 2878 | 8.7e-75 |
| Hybrid H15 (LoRA ep6 + SA) vs Hybrid, relation token zeroed | -0.38 points | 1365 | 1418 | 0.32 |

Slot Abstractor slot-initialisation seeds on I-RAVEN: 0: 16.49%, 1: 16.09%, 20261123: 17.01% (mean 16.53%, sd 0.47 points). The table uses 20261123, the seed of the hybrid branch.

Predicted answer position on I-RAVEN (share of puzzles per choice A-H; the answers are near-uniform):

| Model | A | B | C | D | E | F | G | H |
|---|---|---|---|---|---|---|---|---|
| Answer key | 12.3% | 12.8% | 12.6% | 12.7% | 12.1% | 12.5% | 12.7% | 12.3% |
| InternVL3.5-1B + LoRA ep6 | 12.2% | 12.7% | 12.8% | 12.6% | 12.6% | 12.7% | 12.4% | 12.2% |
| Slot Abstractor (20%) | 11.9% | 12.8% | 12.6% | 12.5% | 12.3% | 12.7% | 12.7% | 12.4% |
| Hybrid H15 (LoRA ep6 + SA) | 11.8% | 13.1% | 12.7% | 12.5% | 12.5% | 12.3% | 12.2% | 12.8% |
| Hybrid, relation token zeroed | 12.2% | 12.8% | 12.8% | 12.5% | 12.6% | 12.6% | 12.4% | 12.1% |

## Pipeline check: PGM neutral test, the hybrid's 5,000-puzzle subset (in distribution)

| PGM check | n | InternVL3.5-1B + LoRA ep6 | Slot Abstractor (20%) | Hybrid H15 (LoRA ep6 + SA) | Hybrid, relation token zeroed |
|---|---|---|---|---|---|
| PGM part 0 | 1,000 | 63.0% | 58.8% | 66.2% | 60.8% |
| PGM part 1 | 1,000 | 61.0% | 63.2% | 68.3% | 59.5% |
| PGM part 2 | 1,000 | 60.8% | 62.7% | 67.4% | 61.0% |
| PGM part 3 | 1,000 | 58.6% | 58.4% | 62.3% | 58.8% |
| PGM part 4 | 1,000 | 59.5% | 59.7% | 67.6% | 59.2% |
| **All** | 5,000 | **60.58%** (59.2-61.9) | **60.56%** (59.2-61.9) | **66.36%** (65.0-67.7) | **59.86%** (58.5-61.2) |

| Model | This run | Published (same 5,000 puzzles) |
|---|---|---|
| InternVL3.5-1B + LoRA ep6 | 60.58% | 60.3% |
| Slot Abstractor (20%) | 60.56% | 61.0% |
| Hybrid H15 (LoRA ep6 + SA) | 66.36% | 66.2% |
| Hybrid, relation token zeroed | 59.86% | 59.8% |

