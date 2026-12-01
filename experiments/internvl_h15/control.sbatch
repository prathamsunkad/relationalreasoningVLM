#!/bin/bash
# Nov 25 (user: missing H15-on-InternVL comparisons): equal-steps CONTROL for Yiran's epoch-6 interleave run, with
# their own trainer (tools/train_distributed_interleave.py, two ranks) from the snapshot control/source (branch
# internvl-h15-comparisons; plan['control']='branch_off'). Same data order, schedule, validation, selection and
# early-stopping rule as theirs. Host-side quota bridge as in their train.sbatch.
#   sbatch control.sbatch pilot      (16 updates; must pass before train)
#   sbatch control.sbatch train      (resumes from control/epoch6/.checkpoints when present)
#SBATCH -N1 --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:2
#SBATCH -t 04:00:00
#SBATCH -o /home/hice1/psunkad3/scratch/relvlm_runs/ivl_h15/logs/control_%x_%j.log
set -euo pipefail
D=/home/hice1/psunkad3/scratch/relvlm_runs/ivl_h15/control; MODE=$1; SRC=$D/source
PLAN=$D/ep6-control-plan.json
case $MODE in pilot) OUT=$D/pilot-epoch6; SECS=1500; EXTRA="";; train) OUT=$D/epoch6; SECS=13500; EXTRA=""; [ -f $OUT/.checkpoints/last.json ] && EXTRA="--resume";; esac
mkdir -p $OUT $D/cache
stage=$(mktemp -d "${TMPDIR:-/tmp}/ivlctrl.XXXXXX"); trap 'kill $qp 2>/dev/null || true; rm -rf $stage' EXIT
python3 $SRC/tools/storage_quota_bridge.py --root $D --socket $stage/quota.sock --ready $stage/quota-ready.json > $D/quota-bridge.log 2>&1 &
qp=$!
for i in $(seq 300); do [ -f $stage/quota-ready.json ] && break; kill -0 $qp 2>/dev/null || { cat $D/quota-bridge.log; exit 1; }; sleep 0.2; done
echo "== control $MODE on $(hostname) $(date); source $(cat $SRC/COMMIT); $EXTRA"; nvidia-smi --query-gpu=name --format=csv,noheader
apptainer exec --nv --bind $stage:$stage --env PYTHONPATH=/home/hice1/psunkad3/scratch/relvlm_runs/ivl_h15/wheels_env:$SRC:$SRC/tests \
  --env PGMVLM_STORAGE_SOCKET=$stage/quota.sock --env PYTHONDONTWRITEBYTECODE=1 --env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  --env HF_HOME=/home/hice1/psunkad3/.cache/huggingface --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 --env OMP_NUM_THREADS=2 \
  /usr/local/pace-apps/manual/packages/ngc-images/pytorch-2.1.0.sif \
  python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 $SRC/tools/train_distributed_interleave.py \
  --plan $PLAN --output $OUT --mode $MODE --seconds $SECS $EXTRA
echo "== done $(date)"; cat $OUT/summary.json 2>/dev/null | head -20
