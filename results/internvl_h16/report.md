# InternVL H16: LoRA-first hybrid at 5% data (test, 5,000 puzzles)

LoRA and Slot Abstractor both trained on the same 60k puzzles. Branch: the 5% Slot Abstractor at epoch index 24 (30.6% val alone; `teacher/`). Each pair starts from the 5% LoRA after epoch 1 or 2 and trains one pass over the 60k (3,750 updates); the control is the same recipe with the relation token always zero. All scored on NVIDIA L40S.

### Epoch-1 LoRA

| Model | Accuracy | 95% CI | n |
|---|---|---|---|
| Starting LoRA | 27.00% | 25.8-28.2% | 5000 |
| Control | 29.28% | 28.0-30.6% | 5000 |
| Hybrid | 31.58% | 30.3-32.9% | 5000 |
| Hybrid, token zeroed | 28.78% | 27.5-30.1% | 5000 |

| Comparison | Difference | Only A right | Only B right | McNemar p |
|---|---|---|---|---|
| Hybrid vs Control | +2.30 | 482 | 367 | 8.9e-05 |
| Hybrid, token zeroed vs Control | -0.50 | 201 | 226 | 0.25 |
| Control vs Starting LoRA | +2.28 | 398 | 284 | 1.4e-05 |
| Hybrid vs Starting LoRA | +4.58 | 610 | 381 | 3.5e-13 |

### Epoch-2 LoRA

| Model | Accuracy | 95% CI | n |
|---|---|---|---|
| Starting LoRA | 32.94% | 31.7-34.3% | 5000 |
| Control | 35.92% | 34.6-37.3% | 5000 |
| Hybrid | 37.00% | 35.7-38.3% | 5000 |
| Hybrid, token zeroed | 35.36% | 34.0-36.7% | 5000 |

| Comparison | Difference | Only A right | Only B right | McNemar p |
|---|---|---|---|---|
| Hybrid vs Control | +1.08 | 314 | 260 | 0.027 |
| Hybrid, token zeroed vs Control | -0.56 | 195 | 223 | 0.19 |
| Control vs Starting LoRA | +2.98 | 432 | 283 | 2.8e-08 |
| Hybrid vs Starting LoRA | +4.06 | 480 | 277 | 1.5e-13 |

