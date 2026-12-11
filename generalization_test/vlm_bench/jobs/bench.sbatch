#!/bin/bash
#SBATCH -J vlm-bench
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH -p ice-gpu
#SBATCH -C "gpu-h200|gpu-h100|gpu-a100|gpu-l40s|gpu-a40"
#SBATCH --exclude=atl1-1-03-018-2-0,atl1-1-03-017-30-0,atl1-1-03-013-3-0,atl1-1-03-017-16-0
#SBATCH --mem=48G
#SBATCH -t 4:00:00
#SBATCH --array=0-5
#SBATCH -o /home/hice1/khsieh37/scratch/vlm-bench/logs/bench-%A_%a.log
# Zero-shot standard VLM benchmarks: base InternVL3.5-1B, + PGM LoRA ep6, + hybrid H15 LoRA. Task k = TASKS[k];
# the three models run one after another on the same GPU. A finished task/model is skipped, so resubmitting redoes
# only what is missing.   sbatch jobs/bench.sbatch    or   sbatch --array=3 --export=ALL,LIMIT=30,TAG=smoke jobs/bench.sbatch
set -euo pipefail
W=$HOME/scratch/vlm-bench
B=$HOME/scratch/pgm-lora-v1
H=$HOME/scratch/ivl_h15_ep6_hybrid
MODELS=${MODELS:-base lora hybrid}
LIMIT=${LIMIT:-0}
TAG=${TAG:-full}
TASKS=(pope_adversarial pope_popular pope_random mmbench11 mmstar ai2d)
T=${TASKS[$SLURM_ARRAY_TASK_ID]}
CONTAINER=/usr/local/pace-apps/manual/packages/ngc-images/pytorch-2.1.0.sif
common=(--nv --env PYTHONNOUSERSITE=1 --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 --env HF_HOME=$B/hf_cache
        --env CUBLAS_WORKSPACE_CONFIG=:4096:8 --env PYTHONDONTWRITEBYTECODE=1 --env PYTHONPATH="$B/env:$B/code")
nvidia-smi --query-gpu=name --format=csv,noheader
for M in $MODELS; do
  O=$W/results/$TAG/$T/$M.json
  echo "=== $M $T ($(date))"
  [ -f $O ] && { echo skip; continue; }
  apptainer exec "${common[@]}" "$CONTAINER" python $W/scripts/bench_eval.py --task $T --model $M \
      --base $B/models/InternVL3_5-1B-HF --lora_adapter $B/adapters/internvl35_1b_pgm_ep6 --hybrid_adapter $H/checkpoint \
      --data $W/data --limit $LIMIT --out $O.tmp
  mv $O.tmp $O
done
echo "=== done ($(date))"
