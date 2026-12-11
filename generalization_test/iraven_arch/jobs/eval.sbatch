#!/bin/bash
#SBATCH -J iraven-arch-eval
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH -p ice-gpu
#SBATCH -C "gpu-h200|gpu-h100|gpu-a100|gpu-l40s|gpu-a40"
#SBATCH --exclude=atl1-1-03-018-2-0,atl1-1-03-017-30-0,atl1-1-03-013-3-0,atl1-1-03-017-16-0
#SBATCH --mem=48G
#SBATCH -t 4:00:00
#SBATCH --array=0-11
#SBATCH -o /home/hice1/khsieh37/scratch/iraven-arch-eval/logs/eval-%A_%a.log
# Zero-shot I-RAVEN (and the PGM check subset) for the three PGM-20%-trained models, all on the same puzzles:
#   lora         InternVL3.5-1B + LoRA epoch 6 (pgm-lora-v1 bundle, its own eval_vlm.py, per-candidate Yes/No score)
#   sa           the 20% Slot Abstractor alone (scripts/sa_eval.py; the hybrid bundle's own FrozenRelations)
#   hybrid       InternVL3.5-1B LoRA-first hybrid H15 (ep6 LoRA + frozen Slot Abstractor + connector), its own tool
#   hybrid_zero  the same hybrid with its relation token zeroed (branch off): shows what the Slot Abstractor adds
# Task k scores pack k: 0-6 = the 7 I-RAVEN configurations, 7-11 = the 5 PGM check packs. A finished
# model/pack is skipped, so resubmitting the array only redoes what is missing.
#   sbatch jobs/eval.sbatch    or e.g.   sbatch --array=0 --export=ALL,LIMIT=40,TAG=smoke jobs/eval.sbatch
set -euo pipefail
W=$HOME/scratch/iraven-arch-eval
B=$HOME/scratch/pgm-lora-v1
H=$HOME/scratch/ivl_h15_ep6_hybrid
MODELS=${MODELS:-lora sa hybrid hybrid_zero}
LIMIT=${LIMIT:-0}
TAG=${TAG:-full}
PACKS=(iraven_center_single iraven_distribute_four iraven_distribute_nine iraven_in_center_single_out_center_single
       iraven_in_distribute_four_out_center_single iraven_left_center_single_right_center_single
       iraven_up_center_single_down_center_single pgm5000_0 pgm5000_1 pgm5000_2 pgm5000_3 pgm5000_4)
P=${PACKS[$SLURM_ARRAY_TASK_ID]}
OUT=$W/results/$TAG
CONTAINER=/usr/local/pace-apps/manual/packages/ngc-images/pytorch-2.1.0.sif
BASE=$B/models/InternVL3_5-1B-HF
common=(--nv --env PYTHONNOUSERSITE=1 --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 --env HF_HOME=$B/hf_cache
        --env CUBLAS_WORKSPACE_CONFIG=:4096:8 --env PYTHONDONTWRITEBYTECODE=1)
pyb () { apptainer exec "${common[@]}" --env PYTHONPATH="$B/env:$B/code" "$CONTAINER" python "$@"; }        # LoRA bundle
pyh () { apptainer exec "${common[@]}" --env PYTHONPATH="$H/code/wheels_env:$H/code/source:$B/env" "$CONTAINER" python "$@"; }  # hybrid bundle
D=${TMPDIR:-/tmp}/iraven_arch_${SLURM_JOB_ID}; mkdir -p $D/npz; trap 'rm -rf $D' EXIT
pyb - <<PY
import numpy as np
z = np.load('$W/packs/$P.npz')
names = [str(n) for n in z['name']]
lim = $LIMIT or len(names)
for img, t, f in list(zip(z['image'], z['target'], names))[:lim]:
    np.savez('$D/npz/' + f, image=img, target=np.int64(t))
open('$D/list.txt', 'w').write('\n'.join(names[:lim]) + '\n')
print('unpacked', lim, 'of', len(names), 'puzzles from $P', flush=True)
PY
nvidia-smi --query-gpu=name --format=csv,noheader
mkdir -p $OUT/{lora,sa,hybrid,hybrid_zero}
for M in $MODELS; do
  echo "=== $M $P ($(date))"
  case $M in
    lora)
      [ -f $OUT/lora/$P.json ] && { echo skip; continue; }
      pyb $B/code/lora/eval_vlm.py --model_id $BASE --adapter $B/adapters/internvl35_1b_pgm_ep6 --npz_dir $D/npz \
          --out_dir $D/lora --shard_idx 0 --num_shards 1 --batch_size 4 --num_workers 4
      cp $D/lora/results_shard0.json $OUT/lora/$P.json; cp $D/lora/eval_config.json $OUT/lora/eval_config.json ;;
    sa)
      [ -f $OUT/sa/$P.json ] && { echo skip; continue; }
      pyh $W/scripts/sa_eval.py --hybrid $H --npz_root $D/npz --list $D/list.txt --seeds 20261123 0 1 --out $D/sa.json
      cp $D/sa.json $OUT/sa/$P.json ;;
    hybrid|hybrid_zero)
      ABL=none; [ $M = hybrid_zero ] && ABL=zero
      [ -f $OUT/$M/$P.json ] && { echo skip; continue; }
      (cd $H/code/source && pyh tools/eval_interleave_checkpoint.py --plan $H/plan/ep6-plan.json --checkpoint $H/checkpoint \
          --teacher_package $H/slot_abstractor_pgm20 --model $BASE --split test --npz_root $D/npz --list $D/list.txt \
          --ablate $ABL --out $D/$M.json)
      cp $D/$M.json $OUT/$M/$P.json ;;
    *) echo "unknown model $M"; exit 2 ;;
  esac
done
echo "=== done ($(date))"
