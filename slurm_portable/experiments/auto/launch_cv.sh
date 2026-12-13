#!/bin/bash
# Dec 5 (user: "train the LoRA first experiments H15 and H16, at each epoch of LoRA (1 to 4) for Qwen till convergence.
# train the abstractor as well and train the connector and LLM. choose the appropriate learning rates. start with each
# epoch LoRA as a different experiment"). LoRA-first as H15 (20%: 240k branch step 636k + 20% LoRA after epoch N, all
# 240k puzzles) and H16 (5%: 60k-only branch + 5% LoRA rerun after epoch N, the same 60k puzzles), interleave, but:
#   - Abstractor trains (no --freeze_abstractor) at 1e-4 (1/3 of the branch's own 3e-4; H17's 3e-5 barely moved it);
#     connector 1e-4 (as H15/H16); LoRA 5e-5 (H15/H16 used 2e-5 for 3,000 steps; the adapters were trained at 1e-4);
#     slots frozen. LoRA rate 0 for the first 500 steps (connector + Abstractor adapt to the adapter first); warmup
#     1,000 steps, so LoRA enters at half rate.
#   - long fixed budget (user: "when I say convergence, please train them for a long time coz I want to see the final
#     effect"): every run gets the same steps, no early stop. Rates constant, then cosine to 10% over the last ANN steps
#     (train_stage1.py --plateau_steps CAP: the plateau check can never fire, the step cap starts the anneal).
#     20%: 45,000 steps = 3 passes of 240k, anneal 5,000; 5%: 22,500 steps = 6 passes of 60k, anneal 2,500.
#     best.pt = highest val accuracy (val every 1,000; user 'help them finish faster'), final.pt = end of the anneal.
#   - GPUs: A100/H100/H200/L40S and A40 (48 GB; peak use 24 GB) in coc-gpu and ice-gpu.
#   - control = the same with --branch_dropout 1.0 (relation token always zero, validated off), same budget.
# usage: launch_cv.sh <20|5> <epoch 1-4> <hyb|ctrl>
# portable copy (tools/make_portable.py): every path comes from env.sh; logs go to $REPO_ROOT/logs/
source "${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/env.sh" || { echo "cannot find env.sh: run from the repo root or export REPO_ROOT"; exit 1; }
mkdir -p "$REPO_ROOT/logs"
mkdir -p "$RELVLM_RUNS/logs" "$RELVLM_RUNS/auto/snap"; touch "$RELVLM_RUNS/night_queue_2026-11-08.txt"
[ -f "$RELVLM_RUNS/priority.json" ] || echo '{"_about": ""}' > "$RELVLM_RUNS/priority.json"

set -euo pipefail
DATA=$1; EP=$2; KIND=$3
RUNS=$RELVLM_RUNS
LORA=$LORA_RUNS
REPO=$RELVLM_REPO
PRIO=${PRIO:-0}
if [ "$DATA" = 20 ]; then
    SRC=$RUNS/lora_lf20e1_q_int_ft636k/init_align_q_int_L6ft636k_lr3e-4_step2000.pt
    ADAPTER=$LORA/qwen_pc_recipe_e1/final_e$EP; SLOT=$RUNS/s0_qwen_pgm/best.pt
    TS=0; CAP=45000; ANN=5000; BR=ft636k; H=H15
elif [ "$DATA" = 5 ]; then
    SRC=$RUNS/lora_lf5e1_q_int_c60/init_align_q_int_L6ft60k_lr3e-4_step2000.pt
    case $EP in 1) S=step_3750;; 2) S=step_7500;; 3) S=step_11250;; 4) S=final;; *) echo "bad epoch"; exit 1;; esac
    ADAPTER=$LORA/qwen_pc_neutral5pct_ep/$S; SLOT=$RUNS/s0_qwen_pgm60k/best.pt
    TS=60000; CAP=22500; ANN=2500; BR=c60; H=H16
else
    echo "data must be 20 or 5"; exit 1
fi
if [ "$KIND" = hyb ]; then TAG=lora_cv${DATA}e${EP}_q_int_$BR; DROP=""
elif [ "$KIND" = ctrl ]; then TAG=lora_cv${DATA}e${EP}_q_int_ctrl; DROP="--branch_dropout 1.0"
else echo "kind must be hyb or ctrl"; exit 1; fi
# REUSE=1: resubmit a run that never started (folder holds only the init copy), e.g. to change its job settings
if [ -e "$RUNS/$TAG" ]; then
    [ "${REUSE:-0}" = 1 ] || { echo "$RUNS/$TAG exists, refusing"; exit 1; }
    [ -e "$RUNS/$TAG/state.pt" ] || [ -e "$RUNS/$TAG/metrics.jsonl" ] && { echo "$RUNS/$TAG has started, refusing"; exit 1; }
fi
[ -f "$SRC" ] || { echo "no $SRC"; exit 1; }
[ -f "$ADAPTER/adapter_config.json" ] || { echo "no adapter $ADAPTER"; exit 1; }
mkdir -p "$RUNS/$TAG"
INIT=$RUNS/$TAG/$(basename $SRC); cp "$SRC" "$INIT"; cmp "$SRC" "$INIT"
EXTRA="--inject interleave --objective llm --rel_mode pool --layers 6 --head_dim 32 --init_from $INIT \
--lora_r 16 --lora_alpha 32 --lora_dropout 0.05 --lora_from $ADAPTER --freeze_lora_steps 500 --lora_lr 5e-5 \
--lr 1e-4 --proj_lr 1e-4 --train_samples $TS --max_steps $CAP --warmup_steps 1000 \
--plateau_steps $CAP --anneal_steps $ANN \
--val_every 1000 --save_every 500 $DROP"
SB_OPTS="-J $TAG -t 02:00:00 -C gpu-a100|gpu-h100|gpu-h200|gpu-l40s|gpu-a40 -p coc-gpu,ice-gpu --exclude=atl1-1-03-004-21-0,atl1-1-03-013-8-0"
JID=$(REPO=$REPO SLOT=$SLOT TAG=$TAG EPOCHS=4 EXTRA="$EXTRA" SB_OPTS="$SB_OPTS" \
      AUTO_RESUBMIT=1 ATTEMPT=1 MAX_ATTEMPTS=120 TIME_LIMIT_MIN=110 MODEL_ID=Qwen/Qwen3-VL-2B-Instruct \
      sbatch --parsable --export=ALL $SB_OPTS $REPO_ROOT/slurm_portable/relational/slurm/stage1.sbatch)
cp $RUNS/night_queue_2026-11-08.txt $RUNS/.night_queue_backup_$(date +%m%d_%H%M%S).txt
echo "$JID $TAG dep= epochs=4 REPO=relvlm_ft GPUs=a100/h100/h200/l40s/a40 slots=$(basename $(dirname $SLOT)) (fine-tuned copy from init_from) $EXTRA (submitted $(date '+%H:%M %b %-d'): $H long fixed budget, LoRA after epoch $EP, $KIND; user Dec 5)" >> $RUNS/night_queue_2026-11-08.txt
python3 - "$TAG" "$PRIO" <<'PY'
import json, os, sys, shutil, time
p = os.environ["RELVLM_RUNS"] + "/priority.json"
shutil.copy(p, p.replace("priority.json", time.strftime(".priority_backup_%m%d_%H%M%S.json")))
d = json.load(open(p)); d[sys.argv[1]] = int(sys.argv[2])
if "lora_cv" not in d["_about"]:
    d["_about"] += (" 2026-12-05 (user: 'train the LoRA first experiments H15 and H16, at each epoch of LoRA (1 to 4) "
                    "for Qwen till convergence'): lora_cv{20,5}e{1-4}_q_int_* (+ _ctrl) at 1.")
json.dump(d, open(p, "w"), indent=2)
PY
scontrol update JobId=$JID Nice=$PRIO || true
echo "submitted $JID $TAG (adapter $ADAPTER)"
