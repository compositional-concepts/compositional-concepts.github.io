#!/bin/bash
# Base model for the few-shot experiments: ResNet-18, task latent of size 128,
# trained on LIBERO-80 (tasks 0-79). The paper uses its epoch-19 checkpoint.
set -euo pipefail
source "$(dirname "$0")/common.sh"
python train.py $COIN_FLAGS \
  --dataset_dir "$DATA/libero_80" \
  --vision_backbone resnet18 --latent_dim 128 --obs_image_dropout 0.0 \
  --num_epochs 200 --lr_warmup_steps 1000 --seed 42 \
  --output_dir "$OUT/coin_libero80_rn18"
