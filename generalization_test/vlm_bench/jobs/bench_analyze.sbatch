#!/bin/bash
#SBATCH -J vlm-bench-analyze
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=2 --mem=8G -t 0:30:00
#SBATCH -p ice-cpu
#SBATCH -o /home/hice1/khsieh37/scratch/vlm-bench/logs/analyze-%j.log
# Builds results/full/report.md once the benchmark array has finished (queued with --dependency=afterany).
set -euo pipefail
W=$HOME/scratch/vlm-bench
B=$HOME/scratch/pgm-lora-v1
apptainer exec --env PYTHONPATH="$B/env" --env PYTHONNOUSERSITE=1 /usr/local/pace-apps/manual/packages/ngc-images/pytorch-2.1.0.sif \
  python $W/scripts/bench_analyze.py --work $W --tag full
