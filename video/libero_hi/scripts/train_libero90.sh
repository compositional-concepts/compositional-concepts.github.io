#!/bin/bash
# Full-data LIBERO-90 model (Table 3): ResNet-50, one task latent of size 256.
# The paper evaluates epoch 19 of a 60-epoch cosine schedule; seeds 42 and 1042.
set -euo pipefail
source "$(dirname "$0")/common.sh"
SEED=${SEED:-42}
python train.py $COIN_FLAGS \
  --dataset_dir "$DATA/libero_90" \
  --vision_backbone resnet50 --latent_dim 256 --obs_image_dropout 0.01 \
  --num_epochs 60 --lr_warmup_steps 100 --seed "$SEED" \
  --output_dir "$OUT/coin_libero90_rn50_seed$SEED"
