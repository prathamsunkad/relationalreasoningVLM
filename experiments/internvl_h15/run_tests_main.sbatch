#!/bin/bash
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=4 --mem=16G -t 00:30:00 -p coc-cpu,ice-cpu
#SBATCH -o /home/hice1/psunkad3/scratch/relvlm_runs/ivl_h15/logs/tests_%j.log
cd /storage/ice1/4/7/psunkad3/rr_merge_nov25
apptainer exec --env PYTHONPATH=/home/hice1/psunkad3/scratch/relvlm_runs/ivl_h15/wheels_env:$PWD:$PWD/tests /usr/local/pace-apps/manual/packages/ngc-images/pytorch-2.1.0.sif \
  python -m pytest -q tests/test_internvl_average.py tests/test_cached_interleave.py tests/test_cached_training_resume.py tests/test_distributed_interleave_resume.py tests/test_distributed_training.py tests/test_interleave_dispatch.py tests/test_plateau_stop.py tests/test_distributed_cli.py tests/test_distributed_relations.py 2>&1 | tail -15
