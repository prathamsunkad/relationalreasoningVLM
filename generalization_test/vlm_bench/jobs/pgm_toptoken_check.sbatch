#!/bin/bash
#SBATCH -J pgm-toptoken
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=8 --mem=32G -t 1:00:00
#SBATCH -p ice-cpu
#SBATCH -o /home/hice1/khsieh37/scratch/vlm-bench/logs/toptoken-%j.log
set -euo pipefail
W=$HOME/scratch/vlm-bench; B=$HOME/scratch/pgm-lora-v1; H=$HOME/scratch/ivl_h15_ep6_hybrid
apptainer exec --env PYTHONNOUSERSITE=1 --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 --env HF_HOME=$B/hf_cache \
  --env PYTHONPATH="$B/env:$B/code" /usr/local/pace-apps/manual/packages/ngc-images/pytorch-2.1.0.sif \
  python $W/scripts/pgm_toptoken_check.py $B/models/InternVL3_5-1B-HF $B/adapters/internvl35_1b_pgm_ep6 $H/checkpoint $B/sample_problems
