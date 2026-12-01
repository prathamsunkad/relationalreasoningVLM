#!/bin/bash
#SBATCH -N1 --ntasks=1 --cpus-per-task=4 --mem=32G --gres=gpu:1 -t 00:40:00
#SBATCH -o /home/hice1/psunkad3/scratch/relvlm_runs/ivl_h16/logs/%x_%j.log
set -euo pipefail
H=/home/hice1/psunkad3/scratch/relvlm_runs/ivl_h16
apptainer exec --nv --env PYTHONPATH=/home/hice1/psunkad3/scratch/relvlm_runs/ivl_h15/wheels_env:$H/source --env PYTHONDONTWRITEBYTECODE=1 \
  /usr/local/pace-apps/manual/packages/ngc-images/pytorch-2.1.0.sif python -u $H/check_teacher_val_e45.py
