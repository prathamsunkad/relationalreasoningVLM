#!/bin/bash
# Nov 30 15:30 (user: 'I need these numbers today ... completed by tonight'): same as h16.sbatch, but the train budget is
# the 3rd argument (seconds) so one allocation can finish a run, and MODE=both runs the pilot then train in one allocation.
# Original header:
# Nov 30 (user: 'Yes, set it up'): H16 on InternVL3.5-1B with the 5% Slot Abstractor (sa5 best as of Nov 30, frozen copy in
# teacher_sa5ep24/). Four runs: h16_e{1,2}_{hybrid,control}; plans in runs/<name>/plan.json. Trainer = Yiran's two-rank
# interleave trainer (snapshot of ivl_h15/control/source, incl. the Nov 29 control fix) + the Nov 30 'h16' switch
# (3,750 updates over our exact 5% list; fresh feature cache, never Yiran's 20%-teacher cache).
#   sbatch -J h16_e1_hybrid_pilot h16.sbatch h16_e1_hybrid pilot
#   sbatch -J h16_e1_hybrid       h16.sbatch h16_e1_hybrid train      (resumes from runs/<name>/train/.checkpoints)
#SBATCH -N1 --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:2
#SBATCH -t 06:00:00
#SBATCH -o /home/hice1/psunkad3/scratch/relvlm_runs/ivl_h16/logs/%x_%j.log
set -euo pipefail
H=/home/hice1/psunkad3/scratch/relvlm_runs/ivl_h16; RUN=$1; MODE=$2; BUDGET=${3:-13500}; SRC=$H/source; D=$H/runs/$RUN; PLAN=$D/plan.json
if [ "$MODE" = both ]; then bash $0 $RUN pilot && exec bash $0 $RUN train $BUDGET; fi
case $MODE in pilot) OUT=$D/pilot; SECS=1500; EXTRA="";; train) OUT=$D/train; SECS=$BUDGET; EXTRA=""; [ -f $OUT/.checkpoints/last.json ] && EXTRA="--resume";; *) echo "bad mode"; exit 2;; esac
mkdir -p $OUT $D/cache
stage=$(mktemp -d "${TMPDIR:-/tmp}/ivlh16.XXXXXX"); trap 'kill $qp 2>/dev/null || true; rm -rf $stage' EXIT
python3 $SRC/tools/storage_quota_bridge.py --root $D --socket $stage/quota.sock --ready $stage/quota-ready.json > $D/quota-bridge.log 2>&1 &
qp=$!
for i in $(seq 300); do [ -f $stage/quota-ready.json ] && break; kill -0 $qp 2>/dev/null || { cat $D/quota-bridge.log; exit 1; }; sleep 0.2; done
echo "== $RUN $MODE on $(hostname) $(date); source $(cat $SRC/COMMIT)+h16; $EXTRA"; nvidia-smi --query-gpu=name --format=csv,noheader
apptainer exec --nv --bind $stage:$stage --env PYTHONPATH=/home/hice1/psunkad3/scratch/relvlm_runs/ivl_h15/wheels_env:$SRC:$SRC/tests \
  --env PGMVLM_STORAGE_SOCKET=$stage/quota.sock --env PYTHONDONTWRITEBYTECODE=1 --env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  --env HF_HOME=/home/hice1/psunkad3/.cache/huggingface --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 --env OMP_NUM_THREADS=2 \
  /usr/local/pace-apps/manual/packages/ngc-images/pytorch-2.1.0.sif \
  python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 $SRC/tools/train_distributed_interleave.py \
  --plan $PLAN --output $OUT --mode $MODE --seconds $SECS $EXTRA
echo "== done $(date)"; cat $OUT/summary.json 2>/dev/null | head -30
