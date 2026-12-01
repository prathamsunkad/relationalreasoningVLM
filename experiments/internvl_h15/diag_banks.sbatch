#!/bin/bash
#SBATCH -N1 --ntasks=1 --cpus-per-task=8 --mem=32G -t 00:45:00 -p coc-cpu,ice-cpu
#SBATCH -o /home/hice1/psunkad3/scratch/relvlm_runs/ivl_h15/logs/diag_banks_%j.log
D=/home/hice1/psunkad3/scratch/relvlm_runs/ivl_h15
apptainer exec --env PYTHONPATH=$D/wheels_env:$D/source --env PYTHONDONTWRITEBYTECODE=1 /usr/local/pace-apps/manual/packages/ngc-images/pytorch-2.1.0.sif \
  python $D/diag_banks.py $D/source $D/ep6-plan.json /home/hice1/psunkad3/scratch/external_models/slotabstractor-pgm20-2026-11-18-v1
