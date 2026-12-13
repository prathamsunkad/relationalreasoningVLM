#!/bin/bash
#SBATCH -J iraven-arch-analyze
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=2 --mem=8G -t 0:30:00
#SBATCH -p ice-cpu
#SBATCH -o /home/hice1/khsieh37/scratch/iraven-arch-eval/logs/analyze-%j.log
# Builds results/full/report.md and summary.json once the eval array has finished (queued with --dependency=afterany).
set -euo pipefail
W=$HOME/scratch/iraven-arch-eval
B=$HOME/scratch/pgm-lora-v1
CONTAINER=/usr/local/pace-apps/manual/packages/ngc-images/pytorch-2.1.0.sif
sacct -j "${EVAL_JOB:-}" -X -n -o jobid%16,state,elapsed,nodelist%22 || true
apptainer exec --env PYTHONPATH="$B/env" --env PYTHONNOUSERSITE=1 "$CONTAINER" python "$W/scripts/analyze.py" --work "$W" --tag full
