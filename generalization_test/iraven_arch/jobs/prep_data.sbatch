#!/bin/bash
#SBATCH -J iraven-arch-prep
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=4 --mem=48G -t 2:00:00
#SBATCH -p ice-cpu
#SBATCH -o /home/hice1/khsieh37/scratch/iraven-arch-eval/logs/prep-%j.log
# Packs the 14,000 I-RAVEN test puzzles (7 packs) and the hybrid's 5,000-puzzle PGM check subset (5 packs).
set -euo pipefail
W=$HOME/scratch/iraven-arch-eval
B=$HOME/scratch/pgm-lora-v1
CONTAINER=/usr/local/pace-apps/manual/packages/ngc-images/pytorch-2.1.0.sif
apptainer exec --env PYTHONPATH="$B/env" --env PYTHONNOUSERSITE=1 "$CONTAINER" python "$W/scripts/pack_data.py" \
  --iraven_raw $HOME/iraven_eval/data/raw --pgm_packs $HOME/scratch/pgm-zeroshot-eval/packs \
  --pgm_list $HOME/scratch/ivl_h15_ep6_hybrid/plan/test5000.tsv --out "$W/packs"
ls -la "$W/packs"; cat "$W/packs/packs.json"
