#!/bin/bash
# Few-shot fine-tuning on the 10 held-out tasks (Table 5).
#   K    = demonstrations per task (1, 5, 10, 25)
#   DRAW = which recorded draw to use (1 demo: draw0/draw1/draw2; otherwise drawA/drawB)
#   BASE = the LIBERO-80 base checkpoint (epoch 19 of pretrain_libero80.sh)
# The paper evaluates epochs 49 and 99 and reports their mean.
set -euo pipefail
source "$(dirname "$0")/common.sh"
K=${K:-1}; DRAW=${DRAW:-draw0}
BASE=${BASE:-$OUT/coin_libero80_rn18/checkpoint_epoch_0019.pt}
python train.py $COIN_FLAGS \
  --finetune_from "$BASE" \
  --dataset_dir "$DATA/libero_90_heldout" --normalizer_dataset_dir "$DATA/libero_90" \
  --demo_indices_file "draws/heldout_${K}demo_${DRAW}.json" \
  --vision_backbone resnet18 --latent_dim 128 --obs_image_dropout 0.0 \
  --num_epochs ${EPOCHS:-1000} --lr_warmup_steps 100 --seed 42 \
  --output_dir "$OUT/coin_heldout_${K}demo_${DRAW}"
