#!/usr/bin/env python3
"""Run evaluation on a saved checkpoint, with optional finetune-then-eval."""

import argparse
import copy
import torch
import numpy as np

from models.diffusion_policy import DiffusionPolicy
from models.vision_encoder import MultiImageObsEncoder
from eval.libero_evaluator import LiberoEvaluator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--eval_n_rollouts', type=int, default=None,
                        help='Override rollouts per task (default: use saved args)')
    parser.add_argument('--eval_rollout_start', type=int, default=0,
                        help='First rollout (== LIBERO init-state) index to '
                             'evaluate. Default 0 = unchanged behaviour. Set >0 '
                             'to evaluate a window disjoint from [0, start). '
                             'Asserts no initial-state wraparound and also '
                             'writes a <csv>_perroll.csv per-rollout file.')
    parser.add_argument('--scheduler', type=str, default=None,
                        choices=['ddpm', 'ddim', 'edm'],
                        help='Override scheduler (default: use saved args)')
    parser.add_argument('--num_inference_steps', type=int, default=None,
                        help='Override denoising steps (default: use saved args)')
    parser.add_argument('--eval_benchmark', type=str, default=None,
                        help='Override eval benchmark (default: use saved args)')
    parser.add_argument('--save_video_dir', type=str, default=None,
                        help='Directory to save rollout videos (1 per task)')
    parser.add_argument('--csv_path', type=str, default=None,
                        help='Path to save per-task results CSV')
    parser.add_argument('--task_indices', type=str, default=None,
                        help='Comma-separated task indices to evaluate '
                             '(e.g. "80,81,82" or "80-89"). Default: all tasks')
    parser.add_argument('--fp16', action='store_true', default=False,
                        help='Use fp16 inference')
    parser.add_argument('--compositional_demo_dir', type=str, default=None,
                        help='Path to HDF5 demo files for compositional conditioning '
                             '(required for compositional model eval)')
    parser.add_argument('--eval_condition_all_pool', action='store_true', default=False,
                        help='Compose conditioning across ALL demos present in the '
                             'demo pool dir for each task (the method\'s own '
                             'multi-demo composition rule), instead of sampling '
                             'compose_n_demos random demos per task. Additive flag: '
                             'default keeps current behavior.')
    parser.add_argument('--compose_batch_size', type=int, default=None,
                        help='Batch this many primitive latents per denoiser forward '
                             'during compositional sampling (numerically equivalent '
                             'to the default sequential per-latent loop; useful when '
                             'composing many latents, e.g. with '
                             '--eval_condition_all_pool). Default: sequential loop.')
    # Finetune-then-eval options
    parser.add_argument('--finetune', action='store_true', default=False,
                        help='Finetune a copy of the policy on eval demos before evaluating')
    parser.add_argument('--finetune_dataset_dir', type=str, default=None,
                        help='Path to HDF5 demo files for finetuning '
                             '(required when --finetune is set)')
    parser.add_argument('--finetune_epochs', type=int, default=10,
                        help='Number of finetuning epochs (default: 10)')
    parser.add_argument('--finetune_lr', type=float, default=1e-5,
                        help='Finetuning learning rate (default: 1e-5)')
    parser.add_argument('--finetune_batch_size', type=int, default=32,
                        help='Finetuning batch size (default: 32)')
    cli_args = parser.parse_args()

    if cli_args.finetune and not cli_args.finetune_dataset_dir:
        parser.error("--finetune requires --finetune_dataset_dir")

    print(f"Loading checkpoint: {cli_args.checkpoint}")
    checkpoint = torch.load(cli_args.checkpoint, map_location='cpu', weights_only=False)
    args = checkpoint['args']
    if isinstance(args, dict):
        args = argparse.Namespace(**args)
    device = torch.device(cli_args.device)

    print(f"  Arch: {args.arch}, Epoch: {checkpoint['epoch']}, "
          f"Step: {checkpoint['global_step']}")

    # Detect ori_dim from checkpoint weights
    model_keys = list(checkpoint['ema_model'].keys()
                      if 'ema_model' in checkpoint and args.use_ema
                      else checkpoint['model'].keys())
    ori_dim = 3
    for k in model_keys:
        if 'robot0_eef_ori' in k and 'input_stats' in k and 'mean' in k:
            ori_dim = checkpoint[
                'ema_model' if 'ema_model' in checkpoint and args.use_ema
                else 'model'][k].shape[-1]
            break
    print(f"  Detected ori_dim: {ori_dim}")

    # Build shape_meta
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

    # Build noise scheduler (allow override for inference, but always use
    # training scheduler type for model construction so weights match)
    model_scheduler_type = args.scheduler_type  # always matches checkpoint architecture
    inference_scheduler_type = cli_args.scheduler or args.scheduler_type
    noise_scheduler = None
    if model_scheduler_type == 'edm':
        print(f"  Model scheduler: EDM (Karras)")
    else:
        from diffusers import DDPMScheduler, DDIMScheduler
        sched_type_for_build = inference_scheduler_type if inference_scheduler_type != 'edm' else model_scheduler_type
        if sched_type_for_build == 'ddpm':
            noise_scheduler = DDPMScheduler(
                num_train_timesteps=args.num_diffusion_steps,
                beta_start=0.0001, beta_end=0.02,
                beta_schedule=args.beta_schedule,
                variance_type='fixed_small', clip_sample=True,
                prediction_type=args.prediction_type)
        else:
            noise_scheduler = DDIMScheduler(
                num_train_timesteps=args.num_diffusion_steps,
                beta_start=0.0001, beta_end=0.02,
                beta_schedule=args.beta_schedule,
                clip_sample=True, set_alpha_to_one=True, steps_offset=0,
                prediction_type=args.prediction_type)

    num_inference_steps = cli_args.num_inference_steps or args.num_inference_steps
    if inference_scheduler_type != model_scheduler_type:
        print(f"  NOTE: Model trained with {model_scheduler_type}, "
              f"but inference will use {inference_scheduler_type}")
    print(f"  Inference scheduler: {inference_scheduler_type}, steps: {num_inference_steps}")

    # Task embedding config from checkpoint
    task_embedding_format = getattr(args, 'task_embedding_format', 'none')
    task_embedding_proj_dim = getattr(args, 'task_embedding_proj_dim', 128)
    task_embedding_dim = 0
    if task_embedding_format != 'none':
        from models.task_embedder import EMBEDDING_DIMS
        if task_embedding_format == 'task_id':
            # One-hot dim = num_tasks; resolved from the checkpoint's
            # stored task_embeddings buffer (shape (num_tasks, num_tasks)).
            ckpt_state = (checkpoint.get('ema_model') if args.use_ema
                          else checkpoint.get('model')) or checkpoint['model']
            assert 'task_embeddings' in ckpt_state, (
                "task_embedding_format=task_id requires a 'task_embeddings' "
                "buffer in the checkpoint state_dict")
            task_embedding_dim = int(ckpt_state['task_embeddings'].shape[1])
        else:
            task_embedding_dim = EMBEDDING_DIMS[task_embedding_format]
    print(f"  Task embedding: {task_embedding_format} (dim={task_embedding_dim})")

    # Compositional config from checkpoint (safe defaults for old checkpoints)
    n_primitives = getattr(args, 'n_primitives', 0)
    # task_id encoder needs num_tasks + offset; T5 needs descriptions.
    # Both are read directly from the trained checkpoint's args.
    num_tasks_eval = getattr(args, 'num_tasks', None)
    task_id_offset_eval = getattr(args, 'task_id_offset', 0)
    task_descriptions_eval = None
    if getattr(args, 'encoder_type', 'mlp') == 't5':
        # Re-derive descriptions from the same FT dataset used at training.
        try:
            from libero.libero.benchmark import grab_language_from_filename
            ft_dataset_dir = getattr(args, 'dataset_dir', None)
            if ft_dataset_dir is not None:
                from pathlib import Path
                # Sort on the suffix-stripped name to match LiberoDataset's
                # training-time task order ('X' must sort before 'X_and_Y';
                # the raw glob order swaps prefix-collision pairs).
                hdf5s = sorted(Path(ft_dataset_dir).glob("*.hdf5"),
                               key=lambda p: p.name.replace('_demo.hdf5', ''))
                task_descriptions_eval = [
                    grab_language_from_filename(p.name.replace('_demo.hdf5', '.bddl'))
                    for p in hdf5s
                ]
        except Exception as e:
            print(f"  WARN: could not derive task descriptions for T5: {e}")
    latent_dim = getattr(args, 'latent_dim', 8)
    latent_pooling = getattr(args, 'latent_pooling', 'flat')
    compose_n_demos = getattr(args, 'compose_n_demos', 0)
    average_latents = getattr(args, 'average_latents', False)
    demo_obs_horizon = getattr(args, 'demo_obs_horizon', None)
    encoder_hidden_dim = getattr(args, 'encoder_hidden_dim', 512)
    encoder_stride = getattr(args, 'encoder_stride', 10)
    segment_demos = getattr(args, 'segment_demos', False)
    segment_length = getattr(args, 'segment_length', None)
    separate_encoders = getattr(args, 'separate_encoders', False)
    per_primitive_z_proj = getattr(args, 'per_primitive_z_proj', False)
    latent_decorr_weight = getattr(args, 'latent_decorr_weight', 0.0)
    compose_norm = getattr(args, 'compose_norm', 'legacy')
    slot_dropout = getattr(args, 'slot_dropout', 0.0)
    slot_mode = getattr(args, 'slot_mode', 'additive')
    encoder_type = getattr(args, 'encoder_type', 'mlp')
    n_latent_tokens = getattr(args, 'n_latent_tokens', 4)
    perceiver_d_model = getattr(args, 'perceiver_d_model', 256)
    perceiver_n_heads = getattr(args, 'perceiver_n_heads', 4)
    perceiver_n_layers = getattr(args, 'perceiver_n_layers', 2)

    if n_primitives > 0:
        enc_info = f", encoder={encoder_type}" if encoder_type != 'mlp' else ""
        if encoder_type == 'perceiver':
            enc_info += f"(M={n_latent_tokens})"
        if slot_mode != 'additive':
            enc_info += f", slot_mode={slot_mode}"
        print(f"  Compositional: K={n_primitives}, L={latent_dim}, "
              f"N={compose_n_demos}, demo_horizon={demo_obs_horizon}"
              f"{enc_info}")

    vision_backbone = getattr(args, 'vision_backbone', 'resnet18')
    film_conditioning = getattr(args, 'film_conditioning', False)
    film_dim = task_embedding_dim if film_conditioning else 0
    if film_dim > 0:
        print(f"  FiLM conditioning: dim={film_dim}")

    freeze_backbone = getattr(args, 'freeze_vision_backbone', True)
    obs_encoder = MultiImageObsEncoder(
        shape_meta=shape_meta,
        img_crop_shape=tuple(args.crop_shape),
        img_encoder_out_dim=args.img_encoder_out_dim,
        use_group_norm=args.use_group_norm,
        vision_backbone=vision_backbone,
        film_dim=film_dim,
        freeze_backbone=freeze_backbone)

    policy = DiffusionPolicy(
        shape_meta=shape_meta,
        obs_encoder=obs_encoder,
        noise_scheduler=noise_scheduler,
        horizon=args.horizon,
        n_obs_steps=args.n_obs_steps,
        n_action_steps=args.n_action_steps,
        num_inference_steps=num_inference_steps,
        arch=args.arch,
        diffusion_step_embed_dim=args.diffusion_step_embed_dim,
        down_dims=tuple(args.down_dims),
        kernel_size=args.kernel_size,
        n_groups=args.n_groups,
        cond_predict_scale=args.cond_predict_scale,
        n_layer=args.n_layer,
        n_cond_layers=args.n_cond_layers,
        n_head=args.n_head,
        n_emb=args.n_emb,
        p_drop_emb=args.p_drop_emb,
        p_drop_attn=args.p_drop_attn,
        causal_attn=args.causal_attn,
        timestep_sampling=getattr(args, 'timestep_sampling', 'uniform'),
        timestep_bias_power=getattr(args, 'timestep_bias_power', 1.0),
        task_embedding_dim=task_embedding_dim,
        task_embedding_proj_dim=task_embedding_proj_dim,
        # Compositional
        n_primitives=n_primitives,
        latent_dim=latent_dim,
        latent_pooling=latent_pooling,
        compose_n_demos=compose_n_demos,
        average_latents=average_latents,
        demo_obs_horizon=demo_obs_horizon,
        encoder_hidden_dim=encoder_hidden_dim,
        segment_demos=segment_demos,
        segment_length=segment_length,
        separate_encoders=separate_encoders,
        per_primitive_z_proj=per_primitive_z_proj,
        compose_norm=compose_norm,
        slot_dropout=slot_dropout,
        slot_mode=slot_mode,
        encoder_type=encoder_type,
        num_tasks=num_tasks_eval,
        task_id_offset=task_id_offset_eval,
        task_descriptions=task_descriptions_eval,
        t5_model_name=getattr(args, 't5_model_name', 'google-t5/t5-base'),
        n_latent_tokens=n_latent_tokens,
        perceiver_d_model=perceiver_d_model,
        perceiver_n_heads=perceiver_n_heads,
        perceiver_n_layers=perceiver_n_layers,
        latent_decorr_weight=latent_decorr_weight,
        film_conditioning=film_conditioning,
        p_drop_residual=getattr(args, 'p_drop_residual', None),
        # EDM — always use training scheduler type for model construction
        noise_schedule_type=model_scheduler_type,
        edm_sigma_min=getattr(args, 'edm_sigma_min', 0.002),
        edm_sigma_max=getattr(args, 'edm_sigma_max', 80.0),
        edm_sigma_data=getattr(args, 'edm_sigma_data', 0.5),
        edm_p_mean=getattr(args, 'edm_p_mean', -1.2),
        edm_p_std=getattr(args, 'edm_p_std', 1.2),
        edm_rho=getattr(args, 'edm_rho', 7.0),
        edm_use_heun=getattr(args, 'edm_use_heun', True),
    )

    # Load weights
    state_key = 'ema_model' if ('ema_model' in checkpoint and args.use_ema) else 'model'
    print(f"  Loading {state_key} weights")
    state_dict = checkpoint[state_key]

    # Pre-register task_embeddings buffer if present in checkpoint
    # (it's dynamically added via set_task_embeddings during training)
    if 'task_embeddings' in state_dict and not hasattr(policy, 'task_embeddings'):
        policy.register_buffer('task_embeddings', state_dict['task_embeddings'])

    # Some buffers were added to encoders after older checkpoints were saved
    # (e.g. primitive_encoder.task_id_offset). They are constructed correctly
    # in the fresh model; tolerate them being absent in the checkpoint.
    missing, unexpected = policy.load_state_dict(state_dict, strict=False)
    tolerable_missing = {'primitive_encoder.task_id_offset'}
    real_missing = [k for k in missing if k not in tolerable_missing]
    if real_missing or unexpected:
        raise RuntimeError(
            f"Error(s) in loading state_dict for DiffusionPolicy:\n"
            f"  Missing keys:    {real_missing}\n"
            f"  Unexpected keys: {unexpected}")

    policy.to(device)
    policy.eval()

    # Apply inference step override
    if num_inference_steps != policy.num_inference_steps:
        policy.num_inference_steps = num_inference_steps

    if cli_args.fp16:
        policy.half()
        print("  Using fp16 inference")

    # Optional batched latent composition (eval-only, per-instance binding;
    # numerically equivalent to the sequential per-latent loop)
    if cli_args.compose_batch_size is not None:
        assert n_primitives > 0, \
            "--compose_batch_size requires a compositional checkpoint"
        assert cli_args.compose_batch_size >= 1
        policy.model.forward = _make_batched_compose_forward(
            policy.model, cli_args.compose_batch_size)
        print(f"  Batched latent composition: chunk={cli_args.compose_batch_size}")

    # Finetune-then-eval
    if cli_args.finetune:
        print(f"\nFinetuning for {cli_args.finetune_epochs} epochs "
              f"on {cli_args.finetune_dataset_dir}...")
        policy = _finetune_policy(
            policy, cli_args.finetune_dataset_dir, shape_meta, args,
            cli_args.finetune_epochs, cli_args.finetune_lr,
            cli_args.finetune_batch_size, device)
        policy.eval()

    # Run evaluation
    n_rollouts = cli_args.eval_n_rollouts or args.eval_n_rollouts
    eval_benchmark = cli_args.eval_benchmark or args.eval_benchmark

    # Load compositional demo dataset if needed
    comp_demo_dataset = None
    if n_primitives > 0:
        demo_dir = cli_args.compositional_demo_dir
        if demo_dir is None:
            demo_dir = getattr(args, 'dataset_dir', None)
        if demo_dir is not None:
            from data.libero_dataset import LiberoDataset
            print(f"  Loading compositional demo dataset from {demo_dir}...")
            comp_demo_dataset = LiberoDataset(
                dataset_dir=demo_dir,
                shape_meta=shape_meta,
                horizon=args.horizon,
                pad_before=args.n_obs_steps - 1,
                pad_after=args.n_action_steps - 1,
                n_obs_steps=args.n_obs_steps,
                img_size=args.img_size,
                compose_n_demos=compose_n_demos,
                encoder_stride=encoder_stride,
            )
        else:
            print("  WARNING: Compositional model but no demo dir provided. "
                  "Evaluation will run without compositional conditioning.")

    # Honest ALL-pool conditioning: compose across every demo present in the
    # pool dir for each task, instead of compose_n_demos random draws.
    # Implemented as a per-instance wrapper so shared code keeps its default
    # behavior for every other caller.
    if cli_args.eval_condition_all_pool:
        assert n_primitives > 0 and compose_n_demos > 0, \
            "--eval_condition_all_pool requires a demo-conditioned " \
            "compositional checkpoint (compose_n_demos > 0)"
        assert comp_demo_dataset is not None, \
            "--eval_condition_all_pool requires a demo pool " \
            "(--compositional_demo_dir or checkpoint dataset_dir)"
        _orig_get_demo_obs = comp_demo_dataset.get_demo_obs_for_task
        _ep_task_ids = comp_demo_dataset._episode_task_ids

        def _get_demo_obs_all_pool(task_id, n_demos=None, encoder_stride=None):
            n_all = int((_ep_task_ids == int(task_id)).sum())
            print(f"  [all-pool] task_id={task_id}: composing across "
                  f"ALL {n_all} pool demos")
            return _orig_get_demo_obs(
                task_id, n_demos=n_all, encoder_stride=encoder_stride)

        comp_demo_dataset.get_demo_obs_for_task = _get_demo_obs_all_pool
        print("  eval_condition_all_pool: ON — per-task conditioning composes "
              "across the entire demo pool")

    evaluator = LiberoEvaluator(
        benchmark_name=eval_benchmark,
        img_size=args.img_size,
        n_obs_steps=args.n_obs_steps,
        n_action_steps=args.n_action_steps,
        max_steps=args.eval_max_steps,
        n_rollouts_per_task=n_rollouts,
        ori_dim=ori_dim,
        task_embedding_format=task_embedding_format,
        compositional_demo_dataset=comp_demo_dataset,
        compose_n_demos=compose_n_demos,
        encoder_stride=encoder_stride,
        rollout_start=cli_args.eval_rollout_start)

    # Parse task indices
    task_indices = None
    if cli_args.task_indices is not None:
        task_indices = []
        for part in cli_args.task_indices.split(','):
            part = part.strip()
            if '-' in part:
                lo, hi = part.split('-', 1)
                task_indices.extend(range(int(lo), int(hi) + 1))
            else:
                task_indices.append(int(part))
        print(f"  Evaluating on {len(task_indices)} tasks: {task_indices}")

    print(f"\nRunning evaluation on {eval_benchmark} "
          f"({n_rollouts} rollouts/task)...")
    eval_results = evaluator.evaluate(
        policy, device=str(device),
        task_indices=task_indices,
        save_video_dir=cli_args.save_video_dir,
        csv_path=cli_args.csv_path)

    avg_sr = eval_results.get('eval/average_success_rate', 0.0)
    print(f"\n{'=' * 50}")
    print(f"Average success rate: {avg_sr:.3f}")
    print(f"{'=' * 50}")
    for k, v in sorted(eval_results.items()):
        if k != 'eval/average_success_rate':
            print(f"  {k}: {v:.3f}")


def _make_batched_compose_forward(comp_model, chunk_size):
    """Return a drop-in replacement for CompositionalDenoiser.forward that
    batches latents into the batch dimension instead of looping one denoiser
    call per latent. Numerically equivalent (same per-latent predictions,
    same composition normalization); eval-only (no slot-dropout masking).

    Bound per-instance in run_eval only — shared training code is untouched.
    """
    orig_forward = comp_model.forward

    def batched_forward(x, timestep, z, global_cond=None, cond=None, **kwargs):
        # Fall back to the original loop when it isn't safe/beneficial.
        # (concat slot_mode is a single denoiser call — nothing to batch.)
        if (comp_model.training or z.ndim != 3 or z.shape[1] <= 1
                or getattr(comp_model, 'slot_mode', 'additive') != 'additive'):
            return orig_forward(x, timestep, z,
                                global_cond=global_cond, cond=cond, **kwargs)
        B, S = z.shape[0], z.shape[1]
        eps_sum = None
        for s0 in range(0, S, chunk_size):
            zc = z[:, s0:s0 + chunk_size, :]  # (B, m, L)
            m = zc.shape[1]
            x_rep = x.unsqueeze(1).expand(
                B, m, *x.shape[1:]).reshape(B * m, *x.shape[1:])
            t_rep = timestep
            if torch.is_tensor(timestep) and timestep.ndim > 0:
                t_rep = timestep.repeat_interleave(m, dim=0)

            if comp_model.arch == 'unet':
                z_flat = zc.reshape(B, m, -1)
                if global_cond is not None:
                    combined = torch.cat(
                        [global_cond.unsqueeze(1).expand(B, m, global_cond.shape[-1]),
                         z_flat], dim=-1)
                else:
                    combined = z_flat
                combined = combined.reshape(B * m, -1)
                eps = comp_model.base_denoiser(
                    x_rep, t_rep, global_cond=combined, **kwargs)
            else:  # transformer
                z_proj = torch.stack(
                    [comp_model._project_z(zc[:, j, :], s0 + j)
                     for j in range(m)], dim=1)  # (B, m, cond_dim)
                z_tokens = z_proj.unsqueeze(2)  # (B, m, 1, cond_dim)
                if cond is not None:
                    cond_rep = cond.unsqueeze(1).expand(B, m, *cond.shape[1:])
                    combined = torch.cat([z_tokens, cond_rep], dim=2)
                else:
                    combined = z_tokens
                combined = combined.reshape(B * m, *combined.shape[2:])
                eps = comp_model.base_denoiser(
                    x_rep, t_rep, cond=combined, **kwargs)

            eps = eps.reshape(B, m, *eps.shape[1:]).sum(dim=1)
            eps_sum = eps if eps_sum is None else eps_sum + eps

        # Composition normalization — mirrors CompositionalDenoiser.forward
        # (eval path: no slot-dropout mask, n_eff == S).
        if comp_model.compose_norm == 'legacy':
            if S != comp_model.n_primitives:
                eps_sum = eps_sum * (comp_model.n_primitives / S)
        else:
            n_eff = eps_sum.new_tensor(float(S))
            eps_sum = eps_sum / (n_eff if comp_model.compose_norm == 'mean'
                                 else n_eff.sqrt())
        return eps_sum

    return batched_forward


def _finetune_policy(source_policy, finetune_dataset_dir, shape_meta, args,
                     finetune_epochs, finetune_lr, finetune_batch_size, device):
    """
    Deep-copy source_policy, finetune on demo data, return finetuned copy.
    The original policy is NOT modified.
    """
    from torch.utils.data import DataLoader
    from data.libero_dataset import LiberoDataset
    from utils.helpers import dict_apply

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
        compose_n_demos=getattr(args, 'compose_n_demos', 0),
        encoder_stride=getattr(args, 'encoder_stride', 1),
    )
    ft_dataloader = DataLoader(
        ft_dataset,
        batch_size=finetune_batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
    )

    ft_optimizer = torch.optim.AdamW(
        ft_policy.parameters(),
        lr=finetune_lr,
        weight_decay=getattr(args, 'weight_decay', 1e-6),
    )

    for ep in range(finetune_epochs):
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


if __name__ == '__main__':
    main()
