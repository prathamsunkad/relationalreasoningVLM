#!/bin/bash
# Nov 25 (user: missing H15-on-InternVL comparisons; Yiran granted read access): runs tools/eval_interleave_checkpoint.py
# from the source snapshot ivl_h15/source (commit in source/COMMIT) in the PACE container, with Yiran's pinned
# einops/colorlog wheels first on PYTHONPATH and the same torch/transformers/peft versions as their runs (~/.local).
#   sbatch -J ivlh15_<tag> eval.sbatch <args to eval_interleave_checkpoint.py>
#SBATCH -N1 --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=64GB
#SBATCH -t 04:00:00
#SBATCH -o /home/hice1/psunkad3/scratch/relvlm_runs/ivl_h15/logs/%x_%j.log
D=/home/hice1/psunkad3/scratch/relvlm_runs/ivl_h15
cd $D/source
echo "== $* on $(hostname) $(date); source $(cat COMMIT)"; nvidia-smi --query-gpu=name --format=csv,noheader
apptainer exec --nv --env HF_HOME=/home/hice1/psunkad3/.cache/huggingface --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
  --env PYTHONPATH=$D/wheels_env:$D/source --env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  /usr/local/pace-apps/manual/packages/ngc-images/pytorch-2.1.0.sif python tools/eval_interleave_checkpoint.py "$@"
echo "== done rc=$? $(date)"
