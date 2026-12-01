#!/bin/bash
# Nov 30 21:3x (user: "start the test scoring on epoch 1 LoRA and finish the epoch 2 LoRA and start the test scoring asap").
# Test-set scoring of H16 checkpoints, same script as InternVL H15 scoring (tools/eval_interleave_checkpoint.py,
# identical to ivl_h15/source). 5,000 test puzzles = relationalreasoningVLM/results/splits/test5000.tsv.
#   sbatch -J h16s_<name> eval.sbatch <name> <run plan dir> <checkpoint dir> <none|zero>
#SBATCH -N1 --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=64GB
#SBATCH -t 02:30:00
#SBATCH -o /home/hice1/psunkad3/scratch/relvlm_runs/ivl_h16/logs/%x_%j.log
set -euo pipefail
H=/home/hice1/psunkad3/scratch/relvlm_runs/ivl_h16; NAME=$1; PLAN=$2/plan.json; CK=$3; ABL=$4
if [ -n "${REQUIRE_DONE:-}" ]; then grep -q '"complete": true' $REQUIRE_DONE/summary.json || { echo "run not complete: $REQUIRE_DONE"; exit 3; }; fi
CK=$(readlink -f $CK); cd $H/source
echo "== $NAME $ABL ckpt $CK on $(hostname) $(date)"; nvidia-smi --query-gpu=name --format=csv,noheader
apptainer exec --nv --env HF_HOME=/home/hice1/psunkad3/.cache/huggingface --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
  --env PYTHONPATH=/home/hice1/psunkad3/scratch/relvlm_runs/ivl_h15/wheels_env:$H/source --env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  --env PYTHONDONTWRITEBYTECODE=1 /usr/local/pace-apps/manual/packages/ngc-images/pytorch-2.1.0.sif python tools/eval_interleave_checkpoint.py \
  --plan $PLAN --checkpoint $CK --teacher_package $(python3 -c "import json;print(json.load(open('$PLAN'))['teacher_package'])") \
  --split test --npz_root /storage/ice1/4/7/psunkad3/pgm_data/test_full/neutral \
  --list /storage/ice1/4/7/psunkad3/relationalreasoningVLM/results/splits/test5000.tsv --ablate $ABL --out $H/scores/test_${NAME}.json
echo "== done rc=$? $(date)"
