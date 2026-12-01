# InternVL H15: LoRA-first hybrid on the epoch-6 LoRA, 20% data (test, 5,000 puzzles)

LoRA and Slot Abstractor both trained on the same 240k puzzles. Hybrid = Yiran's run, selected at update 3,500. Control = the same recipe with the relation token always zero; it selected update 0 (validation loss never improved), so its weights are the starting LoRA and its score is the VLM-alone column of `results/internvl_sa/complement_test5000_e6`. Slot Abstractor alone: 61.0%; cross-fitted score ensemble of LoRA and Slot Abstractor: 67.0% (same folder).

### Test

| Model | Accuracy | 95% CI | n |
|---|---|---|---|
| Hybrid | 66.16% | 64.8-67.5% | 5000 |
| Control (= starting epoch-6 LoRA) | 60.34% | 59.0-61.7% | 5000 |
| Hybrid, token zeroed | 59.84% | 58.5-61.2% | 5000 |
| Hybrid, shuffled across candidates | 49.56% | 48.2-50.9% | 5000 |
| Hybrid, shuffled across puzzles | 52.12% | 50.7-53.5% | 5000 |

| Comparison | Difference | Only A right | Only B right | McNemar p |
|---|---|---|---|---|
| Hybrid vs Control (= starting epoch-6 LoRA) | +5.82 | 566 | 275 | 5.4e-24 |
| Hybrid, token zeroed vs Control (= starting epoch-6 LoRA) | -0.50 | 214 | 239 | 0.26 |
| Hybrid vs Hybrid, token zeroed | +6.32 | 554 | 238 | 7.5e-30 |
| Hybrid, token zeroed vs Hybrid, shuffled across candidates | +10.28 | 789 | 275 | 4.9e-58 |
| Hybrid, token zeroed vs Hybrid, shuffled across puzzles | +7.72 | 704 | 318 | 3.4e-34 |

### Validation (1,000 puzzles; the hybrid was selected on these)

| Model | Accuracy | 95% CI | n |
|---|---|---|---|
| Hybrid | 66.70% | 63.7-69.6% | 1000 |
| Hybrid, token zeroed | 59.60% | 56.5-62.6% | 1000 |
| Hybrid, shuffled across candidates | 50.30% | 47.2-53.4% | 1000 |
| Hybrid, shuffled across puzzles | 51.60% | 48.5-54.7% | 1000 |

| Comparison | Difference | Only A right | Only B right | McNemar p |
|---|---|---|---|---|
| Hybrid vs Hybrid, token zeroed | +7.10 | 118 | 47 | 3.1e-08 |

