# InternVL interleaving with a frozen or trainable Abstractor

Both runs reached **67.2%** at update 1,500 on the same 1,000 PGM neutral
validation questions. Equal-weight averaging scored **66.7%** and had lower
cross-entropy than either run at every recorded validation. The small accuracy
differences give no clear evidence that unfreezing the Abstractor helped.

![Validation cross-entropy and accuracy, with aligned and full training ranges](figures/validation.png)

[Vector PDF](figures/validation.pdf) · [Curve values and paired counts](comparison.json) · [Averaging records](../2026-11-25-average-control/)

## Validation results

Selection uses minimum validation cross-entropy (CE). Peak accuracy is shown
separately. These estimates use the same validation set for selection and
comparison. There is no held-out test result in this archive.

| Method | Selected update | CE | Accuracy | Peak accuracy (update) | Last validation (update) |
|---|---:|---:|---:|---:|---:|
| Frozen Abstractor | 3,500 | 1.0007 | 66.8% | 67.4% (7,000) | 66.2% (9,500) |
| Trainable Abstractor | 1,500 | 1.0243 | 67.2% | 67.2% (1,500) | 66.4% (2,500) |
| Equal-weight log-probability average | — | 0.8789 | 66.7% | — | — |

The baseline averages the eight log probabilities from the original epoch-6
LoRA and standalone pretrained Abstractor, then renormalizes. The frozen
hybrid alone got 32 questions right that averaging missed, while averaging
alone got 31 right. The trainable comparison was 57 versus 52. Descriptive
two-sided exact McNemar p-values were 1.00 and 0.70 respectively.

## What changed

Both runs started with InternVL3.5-1B, the same epoch-6 LoRA and pretrained
Abstractor, a fresh connector and one pooled relation token. They used the
same 240,000-question training pool and eight-way candidate-scoring CE.
The base VLM and slot encoder stayed frozen. Each update used 16 questions.
Step zero includes the new connector.

- **Frozen** trained the connector alone for 500 updates, then the connector
  and LoRA. The run stopped by request at 9,641 updates (154,256 questions).
- **Trainable** updated the Abstractor, connector and LoRA jointly from the
  start. The standalone classifier stayed frozen. The three allocations
  ended at 2,809 updates (44,944 questions), short of the 5,000-update cap.

Training duration, the initial connector-only phase and learning-rate decay
onset also differed. The curves compare two recipes. The left panels align
the observed update range, and the right panels retain every validation.
Neither curve extrapolates to the final training step.

## Records and verification

- [Frozen epoch 6](records/frozen/epoch6/) and [trainable epoch 6](records/trainable/train/)
  contain the training, stopping and validation logs, resolved configuration,
  summaries, checkpoint metadata and saved best/latest per-question scores.
- [Frozen campaign](records/frozen/) includes its companion epoch-4 run,
  excluded from the plot. Job 7305940 failed during wrapper cleanup after
  epoch-4 training stopped. The manual decisions document the remaining cancellations.
- [Initial submission](records/trainable-initial/) failed the storage preflight.
  The [retry](records/trainable/) passed pilot 7650311. Jobs 7650312–7650314
  finished their allocations and saved a resumable checkpoint on ICE.
- [Provenance](PROVENANCE.json) records SHA-256 hashes of original and archived
  files. The trainable run's [source manifest](records/trainable/PROVENANCE.json)
  identifies the launch snapshot by file hash. Its parent commit alone does
  not reproduce the uncommitted training changes. Model weights, optimizer
  states, images and feature caches are excluded.

Run from this folder with Python 3. The first command uses the standard library.
The second requires Matplotlib and regenerates the PNG, PDF and comparison JSON.

```sh
python3 verify.py
MPLBACKEND=Agg python3 plot_curves.py
```

Verification checks both archives and the baseline, continuous training steps,
data and model hashes, and the IDs and labels of each saved prediction set.
It recomputes losses, accuracies and paired counts for selected and latest
checkpoints. Other validation points come from the logged aggregate metrics.
