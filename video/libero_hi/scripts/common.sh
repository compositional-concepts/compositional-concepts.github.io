# Shared settings. Set DATA to the directory holding libero_90/ (and the splits
# made by tools/make_splits.py) and OUT to where runs should be written.
: "${DATA:?set DATA to the LIBERO dataset root}"
: "${OUT:=./outputs}"
export PYTHONHASHSEED=0
export MUJOCO_GL=${MUJOCO_GL:-egl}

# Model and diffusion settings shared by every LIBERO run in the paper.
COIN_FLAGS="--arch transformer --batch_size 64 --gradient_accumulate_every 8 \
  --beta_schedule squaredcos_cap_v2 --betas 0.9 0.999 --causal_attn --cond_predict_scale \
  --crop_shape 116 116 --img_size 128 --img_encoder_out_dim 128 --use_group_norm \
  --compose_n_demos 2 --compose_norm legacy --demo_cache_refresh_steps 256 \
  --encoder_type mlp --encoder_hidden_dim 1024 --encoder_stride 10 --latent_pooling flat \
  --n_primitives 1 --latent_decorr_weight 0.0 --slot_dropout 0.0 \
  --diffusion_step_embed_dim 128 --down_dims 256 512 1024 --kernel_size 5 --n_groups 8 \
  --n_layer 24 --n_head 16 --n_emb 1024 --n_cond_layers 0 \
  --p_drop_attn 0.3 --p_drop_emb 0.0 --p_drop_residual 0.1 \
  --horizon 16 --n_obs_steps 2 --n_action_steps 8 \
  --num_diffusion_steps 100 --num_inference_steps 100 --prediction_type epsilon \
  --scheduler_type ddpm --timestep_sampling uniform --timestep_bias_power 1.0 \
  --use_ema --ema_power 0.75 --lr 0.0001 --weight_decay 0.05 --transformer_weight_decay 0.05 \
  --task_embedding_format none --eval_every 0 --eval_benchmark libero_90 \
  --eval_max_steps 520 --eval_n_rollouts 20 --checkpoint_every 5 --num_workers 8"
