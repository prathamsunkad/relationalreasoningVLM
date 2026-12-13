#!/bin/bash
#SBATCH -J vlm-bench-check
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=8 --mem=32G -t 1:30:00
#SBATCH -p ice-cpu
#SBATCH -o /home/hice1/khsieh37/scratch/vlm-bench/logs/cpucheck-%j.log
# Pipeline check on CPU: 4 questions of every task for all three models (data, prompts, adapters, readout), then the report.
set -euo pipefail
W=$HOME/scratch/vlm-bench
B=$HOME/scratch/pgm-lora-v1
H=$HOME/scratch/ivl_h15_ep6_hybrid
CONTAINER=/usr/local/pace-apps/manual/packages/ngc-images/pytorch-2.1.0.sif
common=(--env PYTHONNOUSERSITE=1 --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 --env HF_HOME=$B/hf_cache
        --env PYTHONDONTWRITEBYTECODE=1 --env PYTHONPATH="$B/env:$B/code")
for T in ${CHECK_TASKS:-pope_adversarial pope_popular pope_random mmbench11 mmstar ai2d}; do
  for M in base lora hybrid; do
    echo "=== $M $T ($(date))"
    apptainer exec "${common[@]}" "$CONTAINER" python $W/scripts/bench_eval.py --task $T --model $M --device cpu \
        --base $B/models/InternVL3_5-1B-HF --lora_adapter $B/adapters/internvl35_1b_pgm_ep6 --hybrid_adapter $H/checkpoint \
        --data $W/data --limit 4 --out $W/results/cpucheck/$T/$M.json
  done
done
apptainer exec "${common[@]}" "$CONTAINER" python $W/scripts/bench_analyze.py --work $W --tag cpucheck
