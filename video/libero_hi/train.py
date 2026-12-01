#!/usr/bin/env python3
"""
Diffusion Policy training for LIBERO benchmark.

Supports two backbone architectures:
  - CNN-based 1D U-Net (--arch unet)
  - Transformer encoder-decoder (--arch transformer)

Usage:
  python train.py --arch unet --dataset_dir /path/to/libero90_hdf5/
  python train.py --arch transformer --dataset_dir /path/to/libero90_hdf5/
  python train.py --arch unet --dataset_dir /path/to/data --scheduler_type ddim --num_inference_steps 8
"""

import argparse
import json
import os
import copy
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.diffusion_policy import DiffusionPolicy
from models.vision_encoder import MultiImageObsEncoder
from models.ema import EMAModel
from data.libero_dataset import LiberoDataset, LiberoFullEpisodeDataset
from utils.lr_schedule import get_cosine_schedule_with_warmup
from utils.helpers import dict_apply, optimizer_to


def save_training_config(args):
    """Save training config/args to a text file in the output directory."""
    args_dict = vars(args)
    config_path = os.path.join(args.output_dir, 'training_config.txt')

    lines = []
    lines.append(f"Training Configuration: {os.path.basename(args.output_dir)}")
    lines.append("=" * 60)
    lines.append("")
    lines.append(f"Architecture:        {args.arch}")
    lines.append(f"Timestep sampling:   {args_dict.get('timestep_sampling', 'uniform')}")
    lines.append(f"Task embedding:      {args_dict.get('task_embedding_format', 'none')}")
    lines.append("")

    # Reproduce command
    skip_keys = {'device', 'output_dir', 'resume', 'finetune_from',
                 'finetune_refit_normalizer', 'normalizer_dataset_dir',
                 'use_wandb', 'wandb_project', 'wandb_name'}
    cmd_parts = ["python train.py"]
    for k, v in sorted(args_dict.items()):
        if k in skip_keys:
            continue
        if isinstance(v, list):
            cmd_parts.append(f"  --{k} {' '.join(str(x) for x in v)}")
        elif isinstance(v, bool):
            if v:
                cmd_parts.append(f"  --{k}")
        elif v is None:
            continue
        else:
            cmd_parts.append(f"  --{k} {v}")
    cmd_parts.append(f"  --output_dir {args.output_dir}")
    if args.use_wandb:
        cmd_parts.append("  --use_wandb")
        if args.wandb_name:
            cmd_parts.append(f"  --wandb_name {args.wandb_name}")

    lines.append("Reproduce command:")
    lines.append(" \\\n".join(cmd_parts))
    lines.append("")

    # Full args
    lines.append("All training arguments:")
    lines.append("-" * 40)
    for k, v in sorted(args_dict.items()):
        lines.append(f"  {k}: {v}")
    lines.append("")

    with open(config_path, 'w') as f:
        f.write('\n'.join(lines))

    # Also save as machine-readable JSON
    json_path = os.path.join(args.output_dir, 'training_config.json')
    with open(json_path, 'w') as f:
        json.dump(args_dict, f, indent=2, default=str)

    print(f"Saved training config to {config_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description='Diffusion Policy Training for LIBERO')

    # Architecture
    parser.add_argument('--arch', type=str, default='unet',
                        choices=['unet', 'transformer'],
                        help='Backbone architecture')

    # Data
    parser.add_argument('--dataset_dir', type=str, required=True,
                        help='Path to directory containing LIBERO HDF5 files')
    parser.add_argument('--img_size', type=int, default=128,
                        help='Image resize dimension')
    parser.add_argument('--in_memory', action='store_true', default=False,
                        help='Preload all images to RAM (requires ~90GB for LIBERO-90)')

    # Task horizon
    parser.add_argument('--horizon', type=int, default=16,
                        help='Prediction horizon length')
    parser.add_argument('--n_obs_steps', type=int, default=2,
                        help='Number of observation conditioning steps')
    parser.add_argument('--n_action_steps', type=int, default=8,
                        help='Number of action steps to execute')

    # Diffusion
    parser.add_argument('--num_diffusion_steps', type=int, default=100,
                        help='Number of diffusion training timesteps')
    parser.add_argument('--num_inference_steps', type=int, default=None,
                        help='Number of diffusion inference steps '
                             '(default: same as training)')
    parser.add_argument('--beta_schedule', type=str,
                        default='squaredcos_cap_v2',
                        help='Beta schedule type')
    parser.add_argument('--prediction_type', type=str, default='epsilon',
                        choices=['epsilon', 'sample'],
                        help='Prediction type')
    parser.add_argument('--scheduler_type', type=str, default='ddpm',
                        choices=['ddpm', 'ddim', 'edm'],
                        help='Noise scheduler type (edm = Karras et al. 2022)')

    # EDM noise schedule parameters (only used with --scheduler_type edm)
    parser.add_argument('--edm_sigma_min', type=float, default=0.002,
                        help='EDM minimum sigma (default: 0.002)')
    parser.add_argument('--edm_sigma_max', type=float, default=80.0,
                        help='EDM maximum sigma (default: 80.0)')
    parser.add_argument('--edm_sigma_data', type=float, default=0.5,
                        help='EDM data sigma (default: 0.5)')
    parser.add_argument('--edm_p_mean', type=float, default=-1.2,
                        help='EDM log-normal mean for training sigma sampling')
    parser.add_argument('--edm_p_std', type=float, default=1.2,
                        help='EDM log-normal std for training sigma sampling')
    parser.add_argument('--edm_rho', type=float, default=7.0,
                        help='EDM Karras schedule rho parameter')
    parser.add_argument('--edm_use_heun', action='store_true', default=True,
                        help='Use Heun (2nd order) sampler for EDM inference')
    parser.add_argument('--edm_no_heun', dest='edm_use_heun',
                        action='store_false',
                        help='Use Euler (1st order) sampler for EDM inference')

    # Timestep sampling
    parser.add_argument('--timestep_sampling', type=str, default='uniform',
                        choices=['uniform', 'power'],
                        help='Timestep sampling distribution (default: uniform)')
    parser.add_argument('--timestep_bias_power', type=float, default=1.0,
                        help='Power-law exponent alpha for timestep sampling. '
                             'Higher = more bias toward noisier timesteps. '
                             'Only used when --timestep_sampling=power. '
                             '(default: 1.0)')

    # UNet-specific
    parser.add_argument('--diffusion_step_embed_dim', type=int, default=128,
                        help='Timestep embedding dimension')
    parser.add_argument('--down_dims', type=int, nargs='+',
                        default=[256, 512, 1024],
                        help='UNet channel dimensions')
    parser.add_argument('--kernel_size', type=int, default=5,
                        help='UNet conv kernel size')
    parser.add_argument('--n_groups', type=int, default=8,
                        help='GroupNorm groups')
    parser.add_argument('--cond_predict_scale', action='store_true',
                        default=True,
                        help='FiLM scale+bias (vs bias only)')
    parser.add_argument('--no_cond_predict_scale', dest='cond_predict_scale',
                        action='store_false')

    # Transformer-specific
    parser.add_argument('--n_layer', type=int, default=8,
                        help='Transformer decoder layers')
    parser.add_argument('--n_cond_layers', type=int, default=0,
                        help='Transformer encoder layers (0=MLP)')
    parser.add_argument('--n_head', type=int, default=4,
                        help='Transformer attention heads')
    parser.add_argument('--n_emb', type=int, default=256,
                        help='Transformer embedding dimension')
    parser.add_argument('--p_drop_emb', type=float, default=0.0,
                        help='Embedding dropout')
    parser.add_argument('--p_drop_attn', type=float, default=0.3,
                        help='Attention dropout')
    parser.add_argument('--causal_attn', action='store_true', default=True,
                        help='Use causal attention mask')
    parser.add_argument('--no_causal_attn', dest='causal_attn',
                        action='store_false')

    # Vision encoder
    parser.add_argument('--vision_backbone', type=str, default='resnet18',
                        choices=[
                            'resnet18', 'resnet34', 'resnet50',
                            'dinov2_vit_small', 'dinov2_vit_base',
                            'dinov2_vit_small_reg', 'dinov2_vit_base_reg',
                            'siglip_vit_base_patch16',
                            'siglip_vit_so400m_patch14',
                            'siglip_vit_large_patch16',
                            'siglip2_vit_base_patch16',
                            'siglip2_vit_so400m_patch16',
                        ],
                        help='Vision backbone architecture')
    parser.add_argument('--img_encoder_out_dim', type=int, default=64,
                        help='Output dim per image encoder')
    parser.add_argument('--crop_shape', type=int, nargs=2, default=[116, 116],
                        help='Random crop size for images')
    parser.add_argument('--use_group_norm', action='store_true', default=True,
                        help='Use GroupNorm in ResNet (required for EMA)')
    parser.add_argument('--no_group_norm', dest='use_group_norm',
                        action='store_false')
    parser.add_argument('--freeze_vision_backbone', action='store_true',
                        default=True,
                        help='Freeze ViT backbone (train only projection)')
    parser.add_argument('--unfreeze_vision_backbone',
                        dest='freeze_vision_backbone',
                        action='store_false',
                        help='Fine-tune entire ViT backbone')
    parser.add_argument('--freeze_demo_encoder', action='store_true',
                        default=False,
                        help='Freeze primitive_encoder (demo encoder) — '
                        'used to test whether the denoiser alone can '
                        'adapt to heldout from few demos.')
    parser.add_argument('--freeze_denoiser', action='store_true',
                        default=False,
                        help='Freeze model.* (denoiser including z_proj) — '
                        'used to test whether the encoder alone can adapt '
                        'to heldout from few demos.')
    parser.add_argument('--unfreeze_crossattn', action='store_true',
                        default=False,
                        help='When combined with --freeze_denoiser, leave the '
                        'cross-attention (multihead_attn) parameters trainable. '
                        'Tests whether cross-attn alone carries the denoiser-side '
                        'adaptation.')

    # Training
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Training batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-6,
                        help='Weight decay')
    parser.add_argument('--transformer_weight_decay', type=float, default=1e-3,
                        help='Weight decay for transformer weights')
    parser.add_argument('--betas', type=float, nargs=2, default=None,
                        help='Adam betas (default: auto per arch)')
    parser.add_argument('--num_epochs', type=int, default=3000,
                        help='Total training epochs')
    parser.add_argument('--lr_warmup_steps', type=int, default=None,
                        help='LR warmup steps (default: auto per arch)')
    parser.add_argument('--gradient_accumulate_every', type=int, default=1,
                        help='Gradient accumulation steps')
    parser.add_argument('--num_workers', type=int, default=8,
                        help='Dataloader workers')
    parser.add_argument('--max_demos_per_task', type=int, default=None,
                        help='Max demos to load per task (None=all)')
    parser.add_argument('--demo_selection_seed', type=int, default=0,
                        help='Seed for randomly selecting which demos to use '
                             'when --max_demos_per_task is set')

    # EMA
    parser.add_argument('--use_ema', action='store_true', default=True,
                        help='Use EMA model for evaluation')
    parser.add_argument('--no_ema', dest='use_ema', action='store_false')
    parser.add_argument('--ema_power', type=float, default=0.75,
                        help='EMA warmup power')

    # Evaluation
    parser.add_argument('--eval_every', type=int, default=50,
                        help='Evaluate every N epochs (0 to disable)')
    parser.add_argument('--eval_benchmark', type=str, default='libero_10',
                        help='Evaluation benchmark name')
    parser.add_argument('--eval_n_rollouts', type=int, default=20,
                        help='Rollouts per eval task')
    parser.add_argument('--eval_max_steps', type=int, default=520,
                        help='Max steps per eval episode')

    # Eval-time finetuning
    parser.add_argument('--eval_finetune', action='store_true', default=False,
                        help='Finetune on eval benchmark demos before evaluation')
    parser.add_argument('--eval_finetune_dataset_dir', type=str, default=None,
                        help='Path to eval benchmark demo HDF5s (e.g., LIBERO-10 demos)')
    parser.add_argument('--eval_finetune_epochs', type=int, default=10,
                        help='Number of finetuning epochs')
    parser.add_argument('--eval_finetune_lr', type=float, default=1e-5,
                        help='Finetuning learning rate')
    parser.add_argument('--eval_finetune_batch_size', type=int, default=32,
                        help='Finetuning batch size')

    # Checkpointing
    parser.add_argument('--checkpoint_every', type=int, default=50,
                        help='Checkpoint every N epochs')
    parser.add_argument('--output_dir', type=str, default='./outputs',
                        help='Output directory')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--finetune_from', type=str, default=None,
                        help='Path to pretrained checkpoint for fine-tuning. '
                             'Loads model/EMA weights only; fresh optimizer, '
                             'LR schedule, epoch counter.')
    parser.add_argument('--finetune_refit_normalizer', action='store_true',
                        default=False,
                        help='Refit normalizer to new dataset instead of keeping '
                             'the checkpoint normalizer (default: keep checkpoint)')
    parser.add_argument('--normalizer_dataset_dir', type=str, default=None,
                        help='Path to dataset for normalizer fitting (e.g. full '
                             'libero_90 when fine-tuning on a subset). If not set, '
                             'normalizer comes from --dataset_dir or checkpoint.')

    # Logging
    parser.add_argument('--use_wandb', action='store_true', default=False,
                        help='Enable WandB logging')
    parser.add_argument('--wandb_project', type=str,
                        default='diffusion_policy_libero',
                        help='WandB project name')
    parser.add_argument('--wandb_name', type=str, default=None,
                        help='WandB run name')

    # Task embedding
    parser.add_argument('--task_embedding_format', type=str, default='none',
                        choices=['none', 'clip', 'bert', 't5', 'siglip', 'siglip2', 'gemma',
                                 'task_id'],
                        help='Task embedding format (default: none = no task conditioning). '
                             '"task_id" = one-hot N-way discrete task ID baseline.')
    parser.add_argument('--task_embedding_proj_dim', type=int, default=128,
                        help='Projection dimension for task embeddings')

    # Compositional model
    parser.add_argument('--n_primitives', type=int, default=0,
                        help='Number of primitive latent slots K (0=disabled)')
    parser.add_argument('--latent_dim', type=int, default=8,
                        help='Dimension L of each primitive latent')
    parser.add_argument('--latent_pooling', type=str, default='flat',
                        choices=['flat', 'mean', 'last', 'conv'],
                        help='Temporal pooling for PrimitiveEncoder')
    parser.add_argument('--encoder_stride', type=int, default=10,
                        help='Temporal subsampling stride for demo encoder')
    parser.add_argument('--compose_n_demos', type=int, default=0,
                        help='Number of demos to encode per sample (0=disabled)')
    parser.add_argument('--average_latents', action='store_true', default=False,
                        help='Average latents across demos (default: concatenate)')
    parser.add_argument('--encoder_hidden_dim', type=int, default=512,
                        help='Hidden dim for PrimitiveEncoder MLP')
    parser.add_argument('--segment_demos', action='store_true', default=False,
                        help='Segment demos temporally: each of the K primitive '
                             'encoders sees only its 1/K slice of the demo')
    parser.add_argument('--segment_length', type=int, default=None,
                        help='Number of (strided) frames per segment for the first '
                             'K-1 primitives. Last primitive gets all remaining '
                             'frames. Default: demo_obs_horizon // K')
    parser.add_argument('--separate_encoders', action='store_true', default=False,
                        help='Use K separate encoder MLPs (each sees the full '
                             'demo but with independently initialized weights)')
    parser.add_argument('--per_primitive_z_proj', action='store_true', default=False,
                        help='Use a separate z_proj linear layer per primitive '
                             'slot (gives denoiser slot identity)')
    parser.add_argument('--latent_decorr_weight', type=float, default=0.0,
                        help='Weight for latent decorrelation loss (cosine '
                             'similarity penalty between primitive slots)')
    parser.add_argument('--compose_norm', type=str, default='legacy',
                        choices=['legacy', 'mean', 'invsqrt'],
                        help='Normalization of the composed noise prediction: '
                             'legacy (raw sum, historical K/S rescale), mean '
                             '(divide by #latents), invsqrt (divide by sqrt)')
    parser.add_argument('--slot_dropout', type=float, default=0.0,
                        help='Training-time probability of dropping each '
                             'latent slot per sample (>=1 always kept); '
                             'requires --compose_norm mean or invsqrt')
    parser.add_argument('--slot_mode', type=str, default='additive',
                        choices=['additive', 'concat'],
                        help='additive (default): one denoiser call per '
                             'latent, noise predictions summed. concat: the '
                             'K slots of each demo are concatenated into one '
                             'K*L conditioning vector (one token per demo) '
                             'consumed by a SINGLE denoiser call — the '
                             'non-additive-slot baseline (reviewer ask).')
    parser.add_argument('--tecnet_margin', type=float, default=0.1,
                        help='Hinge margin for the TecNets embedding loss '
                             '(used with --encoder_type tecnet)')
    parser.add_argument('--tecnet_loss_weight', type=float, default=1.0,
                        help='Weight of the TecNets embedding loss relative '
                             'to the denoising loss')
    parser.add_argument('--vae_kl_weight', type=float, default=1e-4,
                        help='beta for the KL term of --encoder_type vae '
                             '(KL summed over latent dims, batch-mean)')
    parser.add_argument('--demo_cache_refresh_steps', type=int, default=256,
                        help='Refresh demo feature cache every N steps '
                             '(0=disable caching, encode demos every step)')
    parser.add_argument('--fixed_demo_indices', action='store_true', default=False,
                        help='Always condition on the first compose_n_demos '
                             'episodes per task (instead of random sampling). '
                             'Tests whether per-step demo variance is what '
                             'regularizes training. NOTE: the target trajectory '
                             'is still drawn independently, so this is NOT the '
                             'strict context=target autoencoding limit — see '
                             '--autoencode_context for that.')
    parser.add_argument('--demo_indices_file', type=str, default=None,
                        help='JSON file mapping task name -> list of demo indices '
                             'to train on (overrides --max_demos_per_task); see '
                             'draws/ for the demonstrations used in the paper.')
    parser.add_argument('--autoencode_context', action='store_true', default=False,
                        help='Condition on the target sample\'s own episode '
                             '(context = target), the autoencoding setting. '
                             'Mutually exclusive with --fixed_demo_indices.')
    parser.add_argument('--encoder_type', type=str, default='mlp',
                        choices=['mlp', 'perceiver', 'task_id', 't5', 'frames',
                                 'tecnet', 'vae'],
                        help='Primitive encoder type: mlp (default) or '
                             'perceiver (cross-attention queries) or '
                             'task_id (per-task learnable embedding lookup) or '
                             't5 (trainable T5 text encoder + linear projection) or '
                             'frames (in-context control: strided demo frames '
                             'as conditioning tokens, no latent bottleneck; '
                             'requires n_primitives=1) or '
                             'tecnet (TecNets baseline: first+last-frame '
                             'embedding MLP, L2-normalized, hinge margin loss; '
                             'use with --average_latents, requires '
                             'n_primitives=1) or '
                             'vae (variational demo encoder: mu/logvar head, '
                             'reparameterized z + beta*KL)')
    parser.add_argument('--t5_model_name', type=str, default='google-t5/t5-base',
                        help='Hugging Face name for the T5 encoder when '
                             '--encoder_type=t5 (e.g. t5-small, t5-base)')
    parser.add_argument('--expand_task_id_table', action='store_true', default=False,
                        help='Used at finetune time with --encoder_type=task_id: '
                             'grow the embedding table to num_pretrain + num_FT '
                             'tasks; new rows are randomly initialised, old rows '
                             'are copied from the checkpoint, and a task_id_offset '
                             'of num_pretrain is set so the FT dataset\'s task_ids '
                             '0..K-1 land on the new rows.')
    parser.add_argument('--n_latent_tokens', type=int, default=4,
                        help='Number of latent tokens per primitive '
                             '(used with encoder_type=perceiver)')
    parser.add_argument('--perceiver_d_model', type=int, default=256,
                        help='Internal dimension for Perceiver encoder')
    parser.add_argument('--perceiver_n_heads', type=int, default=4,
                        help='Number of attention heads in Perceiver encoder')
    parser.add_argument('--perceiver_n_layers', type=int, default=2,
                        help='Number of cross-attention layers in '
                             'Perceiver encoder')

    # Full-episode training (encoder pretraining)
    parser.add_argument('--full_episode', action='store_true', default=False,
                        help='Train on full episodes instead of fixed-length chunks. '
                             'Forces the model to predict entire trajectories from '
                             'initial observations, encouraging latents to encode '
                             'task-level information.')
    parser.add_argument('--full_episode_batch_size', type=int, default=None,
                        help='Batch size for full-episode training '
                             '(default: batch_size // 4)')

    # Observation image dropout
    parser.add_argument('--obs_image_dropout', type=float, default=0.0,
                        help='Probability of zeroing out image features during '
                             'training (keeps low-dim proprioception). Forces '
                             'the denoiser to use latents for task identification.')

    # FiLM vision conditioning
    parser.add_argument('--film_conditioning', action='store_true', default=False,
                        help='Apply FiLM conditioning to the vision encoder '
                             'using the task language embedding. Requires '
                             '--task_embedding_format to be set.')

    # Separate residual/MLP dropout for transformer
    parser.add_argument('--p_drop_residual', type=float, default=None,
                        help='Residual and MLP dropout rate for transformer '
                             '(default: same as --p_drop_attn). Attention '
                             'weight dropout stays at --p_drop_attn.')

    # Misc
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='Device')

    return parser.parse_args()


def main():
    args = parse_args()

    # Set arch-dependent defaults
    # Transformer uses standard Adam betas [0.9, 0.999]; the original DP code
    # used [0.9, 0.95] but beta2=0.95 makes the second-moment estimate too
    # noisy for stable transformer training (MoDE/literature use 0.999).
    if args.betas is None:
        args.betas = [0.95, 0.999] if args.arch == 'unet' else [0.9, 0.999]
    if args.lr_warmup_steps is None:
        args.lr_warmup_steps = 500 if args.arch == 'unet' else 1000
    if args.num_inference_steps is None:
        args.num_inference_steps = args.num_diffusion_steps

    # Eval-finetune validation and warnings
    if args.eval_finetune:
        if not args.eval_finetune_dataset_dir:
            raise SystemExit(
                "Error: --eval_finetune requires --eval_finetune_dataset_dir")
        if 'libero_90' in args.eval_benchmark.lower():
            import warnings
            warnings.warn(
                "WARNING: --eval_finetune with --eval_benchmark=libero_90 is likely "
                "redundant if you already trained on LIBERO-90 data. The model will "
                "be finetuned on the same distribution it was trained on.",
                stacklevel=1)
        if os.path.realpath(args.eval_finetune_dataset_dir) == os.path.realpath(args.dataset_dir):
            import warnings
            warnings.warn(
                "WARNING: --eval_finetune_dataset_dir is the same as --dataset_dir. "
                "Finetuning on training data before evaluation is redundant.")

    # Finetune validation
    if args.finetune_from and args.resume:
        raise SystemExit(
            "Error: --finetune_from and --resume are mutually exclusive.")
    if args.finetune_refit_normalizer and not args.finetune_from:
        raise SystemExit(
            "Error: --finetune_refit_normalizer requires --finetune_from")
    if args.finetune_from and not os.path.exists(args.finetune_from):
        raise SystemExit(
            f"Error: --finetune_from checkpoint not found: {args.finetune_from}")
    if args.normalizer_dataset_dir and not os.path.isdir(args.normalizer_dataset_dir):
        raise SystemExit(
            f"Error: --normalizer_dataset_dir not found: {args.normalizer_dataset_dir}")
    if args.normalizer_dataset_dir and args.finetune_refit_normalizer:
        raise SystemExit(
            "Error: --normalizer_dataset_dir and --finetune_refit_normalizer "
            "are mutually exclusive (both control normalizer source)")

    # FiLM conditioning validation
    if args.film_conditioning and args.task_embedding_format == 'none':
        raise SystemExit(
            "Error: --film_conditioning requires --task_embedding_format "
            "to be set (e.g., clip, t5, bert)")

    # Append timestamp to output_dir and wandb_name
    from datetime import datetime
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    args.output_dir = f"{args.output_dir}_{timestamp}"
    if args.wandb_name:
        args.wandb_name = f"{args.wandb_name}_{timestamp}"

    # Seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    # Print config
    print("=" * 60)
    print("Diffusion Policy Training")
    print("=" * 60)
    for k, v in sorted(vars(args).items()):
        print(f"  {k}: {v}")
    print("=" * 60)

    # Save training config to output directory
    save_training_config(args)

    # Build dataset first to auto-detect HDF5 key format
    print("\nLoading dataset...")
    # Use a temporary shape_meta; we'll rebuild after detecting ori_dim
    _tmp_shape_meta = {
        'obs': {
            'agentview_image': {
                'shape': (3, args.img_size, args.img_size), 'type': 'rgb'},
            'robot0_eye_in_hand_image': {
                'shape': (3, args.img_size, args.img_size), 'type': 'rgb'},
            'robot0_eef_pos': {
                'shape': (3,), 'type': 'low_dim'},
            'robot0_eef_ori': {
                'shape': (3,), 'type': 'low_dim'},  # placeholder
            'robot0_gripper_qpos': {
                'shape': (2,), 'type': 'low_dim'},
        },
        'action': {'shape': (7,)}
    }
    # Demo feature cache only makes sense for demo encoders (not task_id / t5).
    use_demo_cache = (args.n_primitives > 0
                      and args.demo_cache_refresh_steps > 0
                      and args.encoder_type not in ('task_id', 't5'))
    demo_indices_map = None
    if args.demo_indices_file:
        with open(args.demo_indices_file) as _f:
            demo_indices_map = json.load(_f)
    dataset = LiberoDataset(
        dataset_dir=args.dataset_dir,
        shape_meta=_tmp_shape_meta,
        horizon=args.horizon,
        pad_before=args.n_obs_steps - 1,
        pad_after=args.n_action_steps - 1,
        n_obs_steps=args.n_obs_steps,
        img_size=args.img_size,
        max_demos_per_task=args.max_demos_per_task,
        seed=args.demo_selection_seed,
        in_memory=args.in_memory,
        compose_n_demos=args.compose_n_demos,
        encoder_stride=args.encoder_stride,
        use_demo_cache=use_demo_cache,
        fixed_demo_indices=args.fixed_demo_indices,
        demo_indices=demo_indices_map,
        autoencode_context=args.autoencode_context,
    )
    assert not (args.fixed_demo_indices and args.autoencode_context), \
        "--fixed_demo_indices and --autoencode_context are mutually exclusive"

    if args.autoencode_context:
        # Check at run time that the context episode equals the target
        # episode for every probed sample, and log the result.
        import numpy as _np
        _rng = _np.random.RandomState(0)
        _probe = _rng.choice(len(dataset), size=min(256, len(dataset)),
                             replace=False)
        _bad = 0
        for _i in _probe:
            _bs = dataset.indices[int(_i)][0]
            _own = int(_np.searchsorted(dataset._episode_ends, _bs,
                                        side='right'))
            _got = dataset[int(_i)]['demo_ep_indices'].numpy().tolist()
            if set(_got) != {_own}:
                _bad += 1
        assert _bad == 0, (
            f"--autoencode_context AUDIT FAILED: {_bad}/{len(_probe)} probed "
            f"samples had context episode != target episode")
        print(f"[autoencode_context AUDIT] {len(_probe)}/{len(_probe)} probed "
              f"samples: context episode index == target episode index "
              f"(strict context=target confirmed)", flush=True)

    # Now build real shape_meta with correct ori_dim from dataset
    ori_dim = dataset.ori_dim
    shape_meta = {
        'obs': {
            'agentview_image': {
                'shape': (3, args.img_size, args.img_size), 'type': 'rgb'},
            'robot0_eye_in_hand_image': {
                'shape': (3, args.img_size, args.img_size), 'type': 'rgb'},
            'robot0_eef_pos': {
                'shape': (3,), 'type': 'low_dim'},
            'robot0_eef_ori': {
                'shape': (ori_dim,), 'type': 'low_dim'},
            'robot0_gripper_qpos': {
                'shape': (2,), 'type': 'low_dim'},
        },
        'action': {'shape': (7,)}
    }
    dataset.shape_meta = shape_meta

    # Normalizer: optionally fit from a broader dataset (e.g. full libero_90
    # when fine-tuning on a subset) to avoid OOD observation normalization.
    if args.normalizer_dataset_dir:
        print(f"  Fitting normalizer from {args.normalizer_dataset_dir}...")
        norm_dataset = LiberoDataset(
            dataset_dir=args.normalizer_dataset_dir,
            shape_meta=shape_meta,
            horizon=args.horizon,
            pad_before=args.n_obs_steps - 1,
            pad_after=args.n_action_steps - 1,
            n_obs_steps=args.n_obs_steps,
            img_size=args.img_size,
        )
        normalizer = norm_dataset.get_normalizer()
        del norm_dataset
    else:
        normalizer = dataset.get_normalizer()

    # Full-episode training: wrap dataset, override horizon
    if args.full_episode:
        full_ep_dataset = LiberoFullEpisodeDataset(base_dataset=dataset)
        args.horizon = full_ep_dataset.padded_len
        if args.full_episode_batch_size is not None:
            train_batch_size = args.full_episode_batch_size
        else:
            train_batch_size = max(1, args.batch_size // 4)
        print(f"Full-episode mode: horizon={args.horizon}, "
              f"batch_size={train_batch_size}")
        dataloader = DataLoader(
            full_ep_dataset,
            batch_size=train_batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0
        )
    else:
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0
        )

    # Task embeddings
    task_embedding_dim = 0
    task_embeddings_tensor = None
    if args.task_embedding_format != 'none':
        from models.task_embedder import compute_task_embeddings, EMBEDDING_DIMS
        from libero.libero.benchmark import grab_language_from_filename
        task_hdf5_paths = dataset.get_task_hdf5_paths()
        descriptions = [
            grab_language_from_filename(
                os.path.basename(p).replace('_demo.hdf5', '.bddl'))
            for p in task_hdf5_paths
        ]
        print(f"\nComputing {args.task_embedding_format} embeddings "
              f"for {len(descriptions)} tasks...")
        task_embeddings_tensor = compute_task_embeddings(
            descriptions, args.task_embedding_format, device=device)
        if args.task_embedding_format == 'task_id':
            # One-hot dim = number of tasks; resolved at runtime, not in EMBEDDING_DIMS
            task_embedding_dim = task_embeddings_tensor.shape[1]
        else:
            task_embedding_dim = EMBEDDING_DIMS[args.task_embedding_format]
        print(f"  Embedding shape: {task_embeddings_tensor.shape}")

    # Vision encoder
    film_dim = task_embedding_dim if args.film_conditioning else 0
    obs_encoder = MultiImageObsEncoder(
        shape_meta=shape_meta,
        img_crop_shape=tuple(args.crop_shape),
        img_encoder_out_dim=args.img_encoder_out_dim,
        use_group_norm=args.use_group_norm,
        vision_backbone=args.vision_backbone,
        film_dim=film_dim,
        freeze_backbone=args.freeze_vision_backbone,
    )

    # Noise scheduler
    if args.scheduler_type == 'edm':
        # EDM uses its own noise schedule (no diffusers scheduler needed)
        noise_scheduler = None
    elif args.scheduler_type == 'ddpm':
        from diffusers import DDPMScheduler
        noise_scheduler = DDPMScheduler(
            num_train_timesteps=args.num_diffusion_steps,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule=args.beta_schedule,
            variance_type='fixed_small',
            clip_sample=True,
            prediction_type=args.prediction_type
        )
    else:
        from diffusers import DDIMScheduler
        noise_scheduler = DDIMScheduler(
            num_train_timesteps=args.num_diffusion_steps,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule=args.beta_schedule,
            clip_sample=True,
            set_alpha_to_one=True,
            steps_offset=0,
            prediction_type=args.prediction_type
        )

    # Compositional model: get demo_obs_horizon from dataset
    # When fine-tuning, use checkpoint's demo_obs_horizon so PrimitiveEncoder
    # architecture matches (flat pooling input dim depends on demo_horizon).
    # Runtime pad/truncate in _encode_demos() handles length differences.
    demo_obs_horizon = dataset.max_demo_len if args.n_primitives > 0 else None
    if args.finetune_from is not None and args.n_primitives > 0:
        ft_ckpt_args = torch.load(
            args.finetune_from, map_location='cpu')['args']
        if isinstance(ft_ckpt_args, dict):
            ckpt_demo_horizon = ft_ckpt_args.get('demo_obs_horizon')
        else:
            ckpt_demo_horizon = getattr(ft_ckpt_args, 'demo_obs_horizon', None)
        if ckpt_demo_horizon is not None and ckpt_demo_horizon != demo_obs_horizon:
            print(f"  NOTE: Overriding demo_obs_horizon from dataset "
                  f"({demo_obs_horizon}) with checkpoint value "
                  f"({ckpt_demo_horizon}) for architecture compatibility")
            demo_obs_horizon = ckpt_demo_horizon
    if demo_obs_horizon is not None:
        args.demo_obs_horizon = demo_obs_horizon

    # Number of unique tasks (used by task_id encoder)
    num_tasks_for_encoder = None
    task_id_offset_for_encoder = 0
    if args.encoder_type == 'task_id':
        ft_dataset_n_tasks = int(
            len(set(int(t) for t in dataset._episode_task_ids)))
        if args.expand_task_id_table:
            assert args.finetune_from is not None, \
                "--expand_task_id_table only meaningful with --finetune_from"
            ft_ckpt = torch.load(args.finetune_from, map_location='cpu')
            ckpt_args_obj = ft_ckpt['args']
            if isinstance(ckpt_args_obj, dict):
                ckpt_n_tasks = ckpt_args_obj.get('num_tasks')
            else:
                ckpt_n_tasks = getattr(ckpt_args_obj, 'num_tasks', None)
            assert ckpt_n_tasks is not None, \
                "Checkpoint args missing num_tasks; cannot expand"
            num_tasks_for_encoder = int(ckpt_n_tasks) + ft_dataset_n_tasks
            task_id_offset_for_encoder = int(ckpt_n_tasks)
            print(f"  task_id encoder: expanding {ckpt_n_tasks} -> "
                  f"{num_tasks_for_encoder} (offset={task_id_offset_for_encoder})")
        else:
            num_tasks_for_encoder = ft_dataset_n_tasks
            print(f"  task_id encoder: num_tasks = {num_tasks_for_encoder}")
        args.num_tasks = num_tasks_for_encoder
        args.task_id_offset = task_id_offset_for_encoder

    # Task descriptions (used by t5 encoder)
    task_descriptions_for_encoder = None
    if args.encoder_type == 't5':
        from libero.libero.benchmark import grab_language_from_filename
        task_hdf5_paths = dataset.get_task_hdf5_paths()
        task_descriptions_for_encoder = [
            grab_language_from_filename(
                os.path.basename(p).replace('_demo.hdf5', '.bddl'))
            for p in task_hdf5_paths
        ]
        print(f"  t5 encoder: {len(task_descriptions_for_encoder)} descriptions, "
              f"e.g.: '{task_descriptions_for_encoder[0]}'")

    # Policy
    policy = DiffusionPolicy(
        shape_meta=shape_meta,
        obs_encoder=obs_encoder,
        noise_scheduler=noise_scheduler,
        horizon=args.horizon,
        n_obs_steps=args.n_obs_steps,
        n_action_steps=args.n_action_steps,
        num_inference_steps=args.num_inference_steps,
        arch=args.arch,
        # UNet params
        diffusion_step_embed_dim=args.diffusion_step_embed_dim,
        down_dims=tuple(args.down_dims),
        kernel_size=args.kernel_size,
        n_groups=args.n_groups,
        cond_predict_scale=args.cond_predict_scale,
        # Transformer params
        n_layer=args.n_layer,
        n_cond_layers=args.n_cond_layers,
        n_head=args.n_head,
        n_emb=args.n_emb,
        p_drop_emb=args.p_drop_emb,
        p_drop_attn=args.p_drop_attn,
        causal_attn=args.causal_attn,
        # Timestep sampling
        timestep_sampling=args.timestep_sampling,
        timestep_bias_power=args.timestep_bias_power,
        # Task embedding
        task_embedding_dim=task_embedding_dim,
        task_embedding_proj_dim=args.task_embedding_proj_dim,
        # Compositional model
        n_primitives=args.n_primitives,
        latent_dim=args.latent_dim,
        latent_pooling=args.latent_pooling,
        compose_n_demos=args.compose_n_demos,
        average_latents=args.average_latents,
        compose_norm=args.compose_norm,
        slot_dropout=args.slot_dropout,
        slot_mode=args.slot_mode,
        tecnet_margin=args.tecnet_margin,
        tecnet_loss_weight=args.tecnet_loss_weight,
        vae_kl_weight=args.vae_kl_weight,
        demo_obs_horizon=demo_obs_horizon,
        encoder_hidden_dim=args.encoder_hidden_dim,
        segment_demos=args.segment_demos,
        segment_length=args.segment_length,
        separate_encoders=args.separate_encoders,
        per_primitive_z_proj=args.per_primitive_z_proj,
        encoder_type=args.encoder_type,
        num_tasks=num_tasks_for_encoder,
        task_id_offset=task_id_offset_for_encoder if args.encoder_type == 'task_id' else 0,
        task_descriptions=task_descriptions_for_encoder,
        t5_model_name=getattr(args, 't5_model_name', 'google-t5/t5-base'),
        n_latent_tokens=args.n_latent_tokens,
        perceiver_d_model=args.perceiver_d_model,
        perceiver_n_heads=args.perceiver_n_heads,
        perceiver_n_layers=args.perceiver_n_layers,
        latent_decorr_weight=args.latent_decorr_weight,
        obs_image_dropout=args.obs_image_dropout,
        film_conditioning=args.film_conditioning,
        p_drop_residual=args.p_drop_residual,
        # EDM
        noise_schedule_type=args.scheduler_type,
        edm_sigma_min=args.edm_sigma_min,
        edm_sigma_max=args.edm_sigma_max,
        edm_sigma_data=args.edm_sigma_data,
        edm_p_mean=args.edm_p_mean,
        edm_p_std=args.edm_p_std,
        edm_rho=args.edm_rho,
        edm_use_heun=args.edm_use_heun,
    )

    policy.set_normalizer(normalizer)
    if task_embeddings_tensor is not None:
        policy.set_task_embeddings(task_embeddings_tensor)

    # Print model info
    # Apply freezing flags BEFORE optimizer construction so frozen params
    # are excluded from the parameter groups via the requires_grad filter
    # added below.
    if args.freeze_demo_encoder and args.n_primitives > 0:
        for p in policy.primitive_encoder.parameters():
            p.requires_grad = False
        print("\n[freeze] primitive_encoder (demo encoder) frozen")
    if args.freeze_denoiser:
        n_unfrozen = 0
        for n, p in policy.model.named_parameters():
            if args.unfreeze_crossattn and (
                    "multihead_attn" in n or "cross_attn" in n):
                # leave trainable
                n_unfrozen += 1
                continue
            p.requires_grad = False
        if args.unfreeze_crossattn:
            print(f"\n[freeze] model.* frozen EXCEPT cross-attn "
                  f"({n_unfrozen} cross-attn tensors trainable)")
        else:
            print("\n[freeze] model.* (denoiser, including z_proj) frozen")

    total_params = sum(p.numel() for p in policy.parameters())
    trainable_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    model_params = sum(p.numel() for p in policy.model.parameters())
    encoder_params = sum(p.numel() for p in policy.obs_encoder.parameters())
    print(f"\nModel parameters:")
    print(f"  Trainable / total: {trainable_params:,} / {total_params:,}")
    print(f"  Diffusion backbone: {model_params:,}")
    print(f"  Vision encoder:     {encoder_params:,}")
    if args.n_primitives > 0:
        prim_params = sum(p.numel() for p in policy.primitive_encoder.parameters())
        print(f"  Primitive encoder:  {prim_params:,}")
    print(f"  Total:              {total_params:,}")

    # EMA
    ema_model = None
    ema = None
    if args.use_ema:
        ema_model = copy.deepcopy(policy)
        ema_model.set_normalizer(normalizer)
        ema = EMAModel(model=ema_model, power=args.ema_power)

    # Optimizer
    optimizer = policy.get_optimizer(
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        betas=tuple(args.betas),
        transformer_weight_decay=args.transformer_weight_decay
    )

    # LR Scheduler
    num_training_steps = (
        len(dataloader) * args.num_epochs
        // args.gradient_accumulate_every
    )
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps,
        num_training_steps=num_training_steps
    )

    # Resume
    start_epoch = 0
    global_step = 0
    if args.resume is not None and os.path.exists(args.resume):
        print(f"\nResuming from {args.resume}")
        checkpoint = torch.load(args.resume, map_location='cpu')
        policy.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
        start_epoch = checkpoint['epoch'] + 1
        global_step = checkpoint['global_step']
        if args.use_ema and 'ema_model' in checkpoint:
            ema_model.load_state_dict(checkpoint['ema_model'])
            ema.optimization_step = checkpoint.get('ema_step', 0)
        print(f"  Resumed at epoch {start_epoch}, step {global_step}")

    elif args.finetune_from is not None:
        print(f"\nFine-tuning from {args.finetune_from}")
        checkpoint = torch.load(args.finetune_from, map_location='cpu')

        # Save fresh normalizer before checkpoint overwrites it
        fresh_normalizer_state = None
        if args.finetune_refit_normalizer or args.normalizer_dataset_dir:
            fresh_normalizer_state = {
                k: v.clone() for k, v in policy.normalizer.state_dict().items()
            }

        # Load model weights (filter task_embeddings — recomputed for new tasks).
        # Buffers and parameters that need special FT handling are filtered out
        # of the checkpoint state-dict and applied separately below:
        #   - task_embeddings (legacy frozen buffer)
        #   - primitive_encoder.input_ids / attention_mask  (T5 encoder; tokens
        #     differ per dataset and are reconstructed at __init__)
        #   - primitive_encoder.embeddings.weight when --expand_task_id_table:
        #     pretrained 80 rows are pasted into the first 80 rows of the
        #     larger 80+10=90 embedding; the new rows keep their fresh init.
        #   - primitive_encoder.task_id_offset (set from CLI; checkpoint may
        #     lack this buffer if pretrained before it was added).
        skip_keys = {'task_embeddings'}
        if args.encoder_type == 't5':
            skip_keys |= {'primitive_encoder.input_ids',
                          'primitive_encoder.attention_mask'}
        if args.encoder_type == 'task_id':
            skip_keys |= {'primitive_encoder.task_id_offset'}
        if args.encoder_type == 'task_id' and args.expand_task_id_table:
            skip_keys |= {'primitive_encoder.embeddings.weight'}

        ckpt_state = {k: v for k, v in checkpoint['model'].items()
                      if k not in skip_keys}
        missing, unexpected = policy.load_state_dict(ckpt_state, strict=False)

        # Manually paste pretrained task_id rows into the larger table
        if args.encoder_type == 'task_id' and args.expand_task_id_table:
            pre_w = checkpoint['model'].get('primitive_encoder.embeddings.weight')
            if pre_w is not None:
                with torch.no_grad():
                    n_pre = pre_w.shape[0]
                    policy.primitive_encoder.embeddings.weight[:n_pre].copy_(pre_w.to(
                        policy.primitive_encoder.embeddings.weight.device))
                print(f"  task_id: copied pretrained {n_pre} rows into expanded "
                      f"table; rows {n_pre}.. left at fresh init")

        # Filter buffer keys out of the missing/unexpected report
        ignored_missing = skip_keys
        real_missing = [k for k in missing if k not in ignored_missing]
        real_unexpected = [k for k in unexpected if k not in ignored_missing]
        if real_missing or real_unexpected:
            raise RuntimeError(
                f"Architecture mismatch with --finetune_from checkpoint.\n"
                f"  Missing keys:    {real_missing}\n"
                f"  Unexpected keys: {real_unexpected}\n"
                f"Ensure architecture flags match the source training run.")

        # Restore fresh normalizer if not using checkpoint's
        if fresh_normalizer_state is not None:
            policy.normalizer.load_state_dict(fresh_normalizer_state)
            if args.normalizer_dataset_dir:
                print(f"  Normalizer: from {args.normalizer_dataset_dir}")
            else:
                print("  Normalizer: refit to new dataset")
        else:
            print("  Normalizer: kept from checkpoint")

        # Load EMA weights — same skip_keys filtering as the main model load
        # (size mismatches in encoder buffers/weights would otherwise raise).
        if args.use_ema and 'ema_model' in checkpoint:
            ema_state = {k: v for k, v in checkpoint['ema_model'].items()
                         if k not in skip_keys}
            ema_model.load_state_dict(ema_state, strict=False)
            # Manually paste pretrained task_id rows into the larger EMA table
            if args.encoder_type == 'task_id' and args.expand_task_id_table:
                pre_w = checkpoint['ema_model'].get(
                    'primitive_encoder.embeddings.weight')
                if pre_w is not None:
                    with torch.no_grad():
                        n_pre = pre_w.shape[0]
                        ema_model.primitive_encoder.embeddings.weight[:n_pre].copy_(
                            pre_w.to(ema_model.primitive_encoder.embeddings.weight.device))
            if fresh_normalizer_state is not None:
                ema_model.normalizer.load_state_dict(fresh_normalizer_state)
            ema.optimization_step = 0
            print("  EMA: loaded from checkpoint, step counter reset to 0")
        elif args.use_ema:
            ema_model.load_state_dict(policy.state_dict())
            ema.optimization_step = 0
            print("  EMA: initialized from model weights (no EMA in checkpoint)")

        src_args = checkpoint.get('args', {})
        print(f"  Source checkpoint: epoch {checkpoint.get('epoch', '?')}, "
              f"dataset={src_args.get('dataset_dir', '?')}")
        print(f"  Optimizer: fresh (lr={args.lr})")
        print(f"  Starting from epoch 0, global_step 0")

    # Move to device
    policy.to(device)
    if ema_model is not None:
        ema_model.to(device)
    optimizer_to(optimizer, device)

    # WandB
    if args.use_wandb:
        import wandb
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_name or f"{args.arch}_libero",
            config=vars(args)
        )

    # Evaluator (lazy import to avoid libero dependency if not evaluating)
    evaluator = None
    if args.eval_every > 0:
        try:
            from eval.libero_evaluator import LiberoEvaluator
            evaluator = LiberoEvaluator(
                benchmark_name=args.eval_benchmark,
                img_size=args.img_size,
                n_obs_steps=args.n_obs_steps,
                n_action_steps=args.n_action_steps,
                max_steps=args.eval_max_steps,
                n_rollouts_per_task=args.eval_n_rollouts,
                ori_dim=ori_dim,
                task_embedding_format=args.task_embedding_format,
                compositional_demo_dataset=dataset if args.n_primitives > 0 else None,
                compose_n_demos=args.compose_n_demos,
                encoder_stride=args.encoder_stride,
            )
        except ImportError:
            print("\nWARNING: libero not installed. "
                  "Evaluation disabled.")
            evaluator = None

    # Build initial demo feature cache
    if use_demo_cache:
        print(f"\nBuilding initial demo feature cache "
              f"(refresh every {args.demo_cache_refresh_steps} steps)...")
        policy.build_demo_feature_cache(dataset)

    # Training loop
    print(f"\nStarting training for {args.num_epochs} epochs...")
    best_success_rate = -1.0

    for epoch in range(start_epoch, args.num_epochs):
        policy.train()
        train_losses = []

        pbar = tqdm(dataloader, desc=f'Epoch {epoch}/{args.num_epochs}',
                    leave=False)
        for batch_idx, batch in enumerate(pbar):
            # Refresh demo feature cache periodically
            if (use_demo_cache
                    and global_step > 0
                    and global_step % args.demo_cache_refresh_steps == 0):
                policy.build_demo_feature_cache(dataset)

            # Move to device
            batch = dict_apply(
                batch, lambda x: x.to(device, non_blocking=True))

            # Forward
            loss = policy.compute_loss(batch)
            loss = loss / args.gradient_accumulate_every
            loss.backward()

            # Step optimizer
            if (global_step + 1) % args.gradient_accumulate_every == 0:
                optimizer.step()
                optimizer.zero_grad()
                lr_scheduler.step()

            # EMA update
            if args.use_ema:
                ema.step(policy)

            train_losses.append(
                loss.item() * args.gradient_accumulate_every)
            pbar.set_postfix(
                loss=f"{train_losses[-1]:.4f}",
                lr=f"{lr_scheduler.get_last_lr()[0]:.2e}")

            if args.use_wandb:
                import wandb
                wandb.log({
                    'train/loss': train_losses[-1],
                    'train/lr': lr_scheduler.get_last_lr()[0],
                    'train/epoch': epoch,
                }, step=global_step)

            global_step += 1

        avg_loss = np.mean(train_losses)
        aux = ''
        if getattr(policy, '_last_kl', None) is not None:
            aux += f', kl={policy._last_kl:.4f}'
        if getattr(policy, '_last_tecnet_loss', None) is not None:
            aux += f', emb={policy._last_tecnet_loss:.4f}'
        print(f'Epoch {epoch}: avg_loss={avg_loss:.6f}, '
              f'lr={lr_scheduler.get_last_lr()[0]:.2e}{aux}')

        # Evaluation
        if (evaluator is not None
                and args.eval_every > 0
                and (epoch + 1) % args.eval_every == 0):
            eval_policy = ema_model if args.use_ema else policy

            if args.eval_finetune:
                print(f"\nFinetuning for {args.eval_finetune_epochs} epochs "
                      f"on {args.eval_finetune_dataset_dir}...")
                eval_policy = _finetune_policy(
                    eval_policy, args.eval_finetune_dataset_dir,
                    shape_meta, args, device)

            eval_policy.eval()
            print(f"\nRunning evaluation at epoch {epoch}...")
            eval_results = evaluator.evaluate(
                eval_policy, device=str(device))

            avg_sr = eval_results.get('eval/average_success_rate', 0.0)
            print(f"  Average success rate: {avg_sr:.3f}")
            for k, v in sorted(eval_results.items()):
                if k != 'eval/average_success_rate':
                    print(f"  {k}: {v:.3f}")

            if args.use_wandb:
                import wandb
                wandb.log(eval_results, step=global_step)

            if avg_sr > best_success_rate:
                best_success_rate = avg_sr
                best_path = os.path.join(args.output_dir, 'best.pt')
                ckpt = _build_checkpoint(
                    policy, optimizer, lr_scheduler, epoch,
                    global_step, args, ema_model, ema)
                torch.save(ckpt, best_path)
                print(f"  New best! Saved to {best_path}")

        # Checkpointing
        if args.checkpoint_every > 0 and (epoch + 1) % args.checkpoint_every == 0:
            ckpt = _build_checkpoint(
                policy, optimizer, lr_scheduler, epoch,
                global_step, args, ema_model, ema)
            path = os.path.join(
                args.output_dir, f'checkpoint_epoch_{epoch:04d}.pt')
            torch.save(ckpt, path)
            latest_path = os.path.join(args.output_dir, 'latest.pt')
            torch.save(ckpt, latest_path)
            print(f'  Saved checkpoint: {path}')

    print('\nTraining complete!')
    if best_success_rate >= 0:
        print(f'Best success rate: {best_success_rate:.3f}')


def _finetune_policy(source_policy, finetune_dataset_dir, shape_meta, args, device):
    """
    Deep-copy source_policy, finetune on eval demos, return finetuned copy.
    The original policy is NOT modified.
    """
    ft_policy = copy.deepcopy(source_policy)
    ft_policy.train()

    ft_dataset = LiberoDataset(
        dataset_dir=finetune_dataset_dir,
        shape_meta=shape_meta,
        horizon=args.horizon,
        pad_before=args.n_obs_steps - 1,
        pad_after=args.n_action_steps - 1,
        n_obs_steps=args.n_obs_steps,
        img_size=args.img_size,
        in_memory=args.in_memory,
        compose_n_demos=getattr(args, 'compose_n_demos', 0),
        encoder_stride=getattr(args, 'encoder_stride', 1),
    )
    ft_dataloader = DataLoader(
        ft_dataset,
        batch_size=args.eval_finetune_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    ft_optimizer = torch.optim.AdamW(
        ft_policy.parameters(),
        lr=args.eval_finetune_lr,
        weight_decay=args.weight_decay,
    )

    for ep in range(args.eval_finetune_epochs):
        losses = []
        for batch in ft_dataloader:
            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
            loss = ft_policy.compute_loss(batch)
            loss.backward()
            ft_optimizer.step()
            ft_optimizer.zero_grad()
            losses.append(loss.item())
        avg = sum(losses) / len(losses)
        print(f"  Finetune epoch {ep}: loss={avg:.6f}")

    ft_policy.eval()
    return ft_policy


def _build_checkpoint(policy, optimizer, lr_scheduler, epoch,
                      global_step, args, ema_model=None, ema=None):
    ckpt = {
        'model': policy.state_dict(),
        'optimizer': optimizer.state_dict(),
        'lr_scheduler': lr_scheduler.state_dict(),
        'epoch': epoch,
        'global_step': global_step,
        'args': vars(args),
    }
    if ema_model is not None and ema is not None:
        ckpt['ema_model'] = ema_model.state_dict()
        ckpt['ema_step'] = ema.optimization_step
    return ckpt


if __name__ == '__main__':
    main()
