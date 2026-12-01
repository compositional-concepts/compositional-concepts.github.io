#!/bin/bash
# Evaluate a checkpoint on LIBERO-90: 20 rollouts per task, DDIM with 10 steps.
#   CKPT = checkpoint path;  TASKS = task indices (default all, e.g. "0-89" or "3,7")
set -euo pipefail
source "$(dirname "$0")/common.sh"
: "${CKPT:?set CKPT}"; TASKS=${TASKS:-0-89}
python run_eval.py --checkpoint "$CKPT" --eval_benchmark libero_90 --task_indices "$TASKS" \
  --eval_n_rollouts ${ROLLOUTS:-20} --scheduler ddim --num_inference_steps 10 \
  --compositional_demo_dir "$DATA/libero_90" \
  --csv_path "${CSV:-$(dirname "$CKPT")/eval_libero90_ddim10.csv}" --device "${DEVICE:-cuda:0}"
