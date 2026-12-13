# Generalization test: PGM-trained LoRA vs Slot Abstractor vs hybrid

Two zero-shot tests of the three models trained on 20% of PGM:

| Name here | Model | Bundle on ICE |
|---|---|---|
| `lora` | InternVL3.5-1B + LoRA, epoch 6 | `~/scratch/pgm-lora-v1` |
| `sa` | Slot Abstractor alone (20% PGM) | `~/scratch/slotabstractor-pgm20-2026-11-18-v1` |
| `hybrid` | Hybrid H15: ep6 LoRA + frozen Slot Abstractor + connector | `~/scratch/ivl_h15_ep6_hybrid` |
| `hybrid_zero` | The same hybrid with its relation token set to zeros (the bundle's own `--ablate zero`) | same |

1. **I-RAVEN** (`iraven_arch/`): out-of-distribution abstract reasoning. Does the architecture that wins on PGM also generalize better?
2. **Standard VLM benchmarks** (`vlm_bench/`): POPE, MMBench v1.1, MMStar, AI2D. Do the PGM-tuned models keep their general vision-language ability?

Nothing was trained, calibrated or tuned on any of these test sets.

## Results

### I-RAVEN, 14,000 test puzzles (7 configurations x 2,000; chance 12.5%)

| Model | Accuracy (95% Wilson) |
|---|---|
| LoRA ep6 | 25.76% (25.0-26.5) |
| Hybrid | 25.41% (24.7-26.1) |
| Hybrid, relation token zeroed | 25.79% (25.1-26.5) |
| Slot Abstractor | 17.01% (16.4-17.6) |

Paired exact McNemar tests on the same puzzles: hybrid vs LoRA -0.35 points (p = 0.39); hybrid vs hybrid_zero -0.38 (p = 0.32); hybrid vs SA +8.40 (p = 1.4e-107); SA vs LoRA -8.75 (p = 8.7e-75). Slot Abstractor seeds 20261123 / 0 / 1: 17.01% / 16.49% / 16.09%. Per-configuration numbers and predicted-answer positions are in `iraven_arch/results/report.md`.

### PGM pipeline check, the hybrid's 5,000-puzzle PGM test subset (in distribution)

| Model | This run | Published |
|---|---|---|
| LoRA ep6 | 60.58% | 60.3% |
| Slot Abstractor | 60.56% | 61.0% |
| Hybrid | 66.36% | 66.2% |
| Hybrid, relation token zeroed | 59.86% | 59.8% |

Every model reproduces its published score, so each pipeline is run correctly. On PGM the hybrid beats LoRA by +5.78 points (p = 6.7e-24) and the Slot Abstractor input is worth +6.5 points; on I-RAVEN both gaps vanish.

### Standard VLM benchmarks (base InternVL3.5-1B vs the two PGM-tuned adapters)

| Task | n | Base | LoRA ep6 | Hybrid LoRA | Paper (base) |
|---|---|---|---|---|---|
| POPE adversarial | 3,000 | 76.20% | 50.20% | 49.03% | 86.8 (avg F1) |
| POPE popular | 3,000 | 80.80% | 49.80% | 47.97% | |
| POPE random | 3,000 | 91.37% | 50.50% | 49.03% | |
| POPE average F1 | | 85.0 | 10.9 | 33.9 | 86.8 |
| MMBench v1.1 EN dev, CircularEval | 1,292 | 68.34% | 0.00% | 0.00% | 69.9 |
| MMStar | 1,500 | 48.67% | 28.60% | 28.60% | 51.9 |
| AI2D test | 3,088 | 68.13% | 24.55% | 24.55% | 71.1 (masked) |

The base model lands within a few points of its paper scores (the paper scores generated answers with VLMEvalKit; here answers are read from logits). Both PGM-tuned models are at chance on POPE, answer "A" on every MMBench, MMStar and AI2D question, and their most likely next token is never a valid answer (0% in format vs 100% for the base). `vlm_bench/scripts/pgm_toptoken_check.py` (log in `vlm_bench/results/run_logs/toptoken-*.log.gz`) shows they still solve PGM puzzles while their top token is unrelated text: PGM training only widened the Yes-minus-No gap.

**Conclusion.** The hybrid's PGM advantage comes from its Slot Abstractor input but does not transfer to I-RAVEN, where LoRA and hybrid tie and the Slot Abstractor alone is about 9 points worse. Both PGM-tuned language models have lost general VLM ability.

## How it was run

- **I-RAVEN puzzles**: the same 14,000 test puzzles as `iraven_eval/` (authors' generator, seed 1234), 16 panels of 160x160 like PGM. `iraven_arch/scripts/pack_data.py` (job `prep_data.sbatch`) packs them and the 5 PGM check parts into `.npz` packs under `~/scratch/iraven-arch-eval/packs` (not committed); `results/packs.json` and `results/index.tsv.gz` list every puzzle, its configuration and its answer.
- **Evaluation**: `iraven_arch/jobs/eval.sbatch` (array 0-11: 7 I-RAVEN configurations, 5 PGM parts) runs each model through its own bundle's code, unchanged. LoRA and hybrid score a Yes/No question for each of the 8 candidate-completed grids; `scripts/sa_eval.py` runs the Slot Abstractor with the hybrid bundle's own frozen-relations code at 80x80, for 3 slot-initialisation seeds.
- **Analysis**: `iraven_arch/jobs/analyze.sbatch` runs `scripts/analyze.py`, which writes `report.md` and `summary.json` (Wilson intervals, exact McNemar tests).
- **Benchmarks**: `vlm_bench/jobs/bench.sbatch` (array 0-5, one task each) runs `scripts/bench_eval.py` for base, LoRA and hybrid. Logits are read in fp32: multiple choice takes the argmax over the valid option letters; POPE compares logsumexp(Yes, yes) with logsumexp(No, no). MMBench uses CircularEval over VLMEvalKit's circular copies. The hybrid runs as its LoRA adapter alone, since these tasks have no PGM grid to feed the Slot Abstractor. `bench_analyze.sbatch` writes the report. Dataset revisions and checksums are in `vlm_bench/data/SOURCES.txt` and `SHA256SUMS`; the data itself is not committed.
- **Environment**: Slurm on PACE ICE (H100/H200 for every reported run), container `pytorch-2.1.0.sif` for analysis, the `pgm-lora-v1` bundle's env (torch 2.6, transformers 5.17, peft 0.21.2) for the models. Job scripts use absolute paths under `~/scratch`.

## Files

- `iraven_arch/scripts`, `iraven_arch/jobs`: I-RAVEN evaluation code and Slurm jobs.
- `iraven_arch/results/report.md`, `summary.json`: final tables. `predictions/<model>/<pack>.json.gz`: per-puzzle predictions and scores. `run_logs/`: Slurm logs (gzipped).
- `vlm_bench/scripts`, `vlm_bench/jobs`, `vlm_bench/data`: benchmark code, jobs, dataset sources.
- `vlm_bench/results/report.md`, `summary.json`, `<task>/<model>.json.gz`: per-question records. `run_logs/`.
- `page_data/`: the CSVs behind the results dashboard and `export_csv.py`, which rebuilds them on ICE from the result files.

Not committed: puzzle packs, benchmark data, model weights, and the small smoke/CPU sanity runs.
