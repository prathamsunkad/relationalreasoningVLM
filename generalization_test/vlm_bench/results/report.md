# Zero-shot standard VLM benchmarks: base vs PGM LoRA vs hybrid (full)

Accuracy (95% Wilson interval). Same images, prompts and letter / Yes-No logit readout for every model. The paper column is VLMEvalKit with generated answers, so it is a reference for the base model, not an exact match.

| Task | n | InternVL3.5-1B (base) | + PGM LoRA ep6 | + hybrid H15 LoRA | Published base (paper) |
|---|---|---|---|---|---|
| POPE adversarial | 3,000 | 76.20% (74.6-77.7) | 50.20% (48.4-52.0) | 49.03% (47.2-50.8) | 86.8 (POPE avg) |
| POPE popular | 3,000 | 80.80% (79.4-82.2) | 49.80% (48.0-51.6) | 47.97% (46.2-49.8) | 86.8 (POPE avg) |
| POPE random | 3,000 | 91.37% (90.3-92.3) | 50.50% (48.7-52.3) | 49.03% (47.2-50.8) | 86.8 (POPE avg) |
| MMBench v1.1 EN dev (CircularEval) | 1,292 | 68.34% (65.8-70.8) | 0.00% (0.0-0.3) | 0.00% (0.0-0.3) | 69.9 (MMB v1.1 EN) |
| MMStar | 1,500 | 48.67% (46.1-51.2) | 28.60% (26.4-30.9) | 28.60% (26.4-30.9) | 51.9 |
| AI2D test | 3,088 | 68.13% (66.5-69.8) | 24.55% (23.1-26.1) | 24.55% (23.1-26.1) | 71.1 w/ mask, 81.8 w/o |

POPE detail (F1 / yes-ratio; the yes-ratio is 50% in the answer key):

| Task | InternVL3.5-1B (base) | + PGM LoRA ep6 | + hybrid H15 LoRA |
|---|---|---|---|
| POPE adversarial | 80.0 / 69.2% | 10.9 / 5.9% | 34.2 / 27.4% |
| POPE popular | 83.2 / 64.5% | 10.9 / 6.3% | 33.5 / 28.2% |
| POPE random | 91.7 / 54.0% | 11.0 / 5.6% | 34.0 / 27.2% |

MMBench v1.1 single pass (original option order only) vs CircularEval:

| Score | InternVL3.5-1B (base) | + PGM LoRA ep6 | + hybrid H15 LoRA |
|---|---|---|---|
| Single pass | 77.01% | 32.12% | 32.12% |
| CircularEval | 68.34% | 0.00% | 0.00% |

Answer format: share of questions where the single most likely next token (whole vocabulary) is a valid option letter or Yes/No. A drop means the model drifted from answering in the asked format:

| Task | InternVL3.5-1B (base) | + PGM LoRA ep6 | + hybrid H15 LoRA |
|---|---|---|---|
| POPE adversarial | 100.0% | 0.0% | 0.0% |
| POPE popular | 100.0% | 0.0% | 0.0% |
| POPE random | 100.0% | 0.0% | 0.0% |
| MMBench v1.1 EN dev (CircularEval) | 100.0% | 0.0% | 0.0% |
| MMStar | 99.7% | 0.0% | 0.0% |
| AI2D test | 100.0% | 0.0% | 0.0% |

Paired exact McNemar tests on the same questions (b = first right & second wrong, c = the reverse):

| Task | Comparison | Accuracy difference | b | c | p |
|---|---|---|---|---|---|
| POPE adversarial | + PGM LoRA ep6 vs InternVL3.5-1B (base) | -26.00 points | 615 | 1395 | 2.3e-69 |
| POPE adversarial | + hybrid H15 LoRA vs InternVL3.5-1B (base) | -27.17 points | 485 | 1300 | 9e-86 |
| POPE adversarial | + hybrid H15 LoRA vs + PGM LoRA ep6 | -1.17 points | 316 | 351 | 0.19 |
| POPE popular | + PGM LoRA ep6 vs InternVL3.5-1B (base) | -31.00 points | 481 | 1411 | 1.2e-105 |
| POPE popular | + hybrid H15 LoRA vs InternVL3.5-1B (base) | -32.83 points | 373 | 1358 | 3.1e-131 |
| POPE popular | + hybrid H15 LoRA vs + PGM LoRA ep6 | -1.83 points | 308 | 363 | 0.037 |
| POPE random | + PGM LoRA ep6 vs InternVL3.5-1B (base) | -40.87 points | 183 | 1409 | 1.8e-234 |
| POPE random | + hybrid H15 LoRA vs InternVL3.5-1B (base) | -42.33 points | 163 | 1433 | 9.6e-254 |
| POPE random | + hybrid H15 LoRA vs + PGM LoRA ep6 | -1.47 points | 310 | 354 | 0.095 |
| MMBench v1.1 EN dev (CircularEval) | + PGM LoRA ep6 vs InternVL3.5-1B (base) | -68.34 points | 0 | 883 | 3.1e-266 |
| MMBench v1.1 EN dev (CircularEval) | + hybrid H15 LoRA vs InternVL3.5-1B (base) | -68.34 points | 0 | 883 | 3.1e-266 |
| MMBench v1.1 EN dev (CircularEval) | + hybrid H15 LoRA vs + PGM LoRA ep6 | +0.00 points | 0 | 0 | 1 |
| MMStar | + PGM LoRA ep6 vs InternVL3.5-1B (base) | -20.07 points | 248 | 549 | 5.4e-27 |
| MMStar | + hybrid H15 LoRA vs InternVL3.5-1B (base) | -20.07 points | 248 | 549 | 5.4e-27 |
| MMStar | + hybrid H15 LoRA vs + PGM LoRA ep6 | +0.00 points | 0 | 0 | 1 |
| AI2D test | + PGM LoRA ep6 vs InternVL3.5-1B (base) | -43.59 points | 263 | 1609 | 1.7e-235 |
| AI2D test | + hybrid H15 LoRA vs InternVL3.5-1B (base) | -43.59 points | 263 | 1609 | 1.7e-235 |
| AI2D test | + hybrid H15 LoRA vs + PGM LoRA ep6 | +0.00 points | 0 | 0 | 1 |

GPUs: ai2d=NVIDIA H100 80GB HBM3, mmbench11=NVIDIA H100 80GB HBM3, mmstar=NVIDIA H200, pope_adversarial=NVIDIA H100 80GB HBM3, pope_popular=NVIDIA H100 80GB HBM3, pope_random=NVIDIA H100 80GB HBM3

