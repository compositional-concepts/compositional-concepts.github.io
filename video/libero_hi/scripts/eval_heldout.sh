#!/bin/bash
# Evaluate a few-shot checkpoint on the 10 held-out tasks, conditioning the
# encoder only on the run's own k demonstrations (built from its draw file).
#   CKPT = checkpoint path;  K, DRAW = the draw the run was fine-tuned on
set -euo pipefail
source "$(dirname "$0")/common.sh"
: "${CKPT:?set CKPT}"; K=${K:-1}; DRAW=${DRAW:-draw0}; TASKS=${TASKS:-80-89}
POOL="$OUT/pools/heldout_${K}demo_${DRAW}"
[ -d "$POOL" ] || python tools/build_kdemo_pool.py "$DATA/libero_90_heldout" \
  "draws/heldout_${K}demo_${DRAW}.json" "$POOL"
python run_eval.py --checkpoint "$CKPT" --eval_benchmark libero_90 --task_indices "$TASKS" \
  --eval_n_rollouts ${ROLLOUTS:-20} --scheduler ddim --num_inference_steps 10 \
  --compositional_demo_dir "$POOL" \
  --csv_path "${CSV:-$(dirname "$CKPT")/eval_heldout_ddim10.csv}" --device "${DEVICE:-cuda:0}"
