import torch
import torch.nn as nn
import torch.nn.functional as F

from models.unet1d import SinusoidalPosEmb


class PrimitiveEncoder(nn.Module):
    """Encodes a demonstration trajectory into K primitive latent vectors.

    Input:  (B, demo_horizon, obs_feat_dim)  -- encoded observation features
    Output: (B, K, L)                        -- K latent primitives
    """

    def __init__(self, input_dim, n_primitives, latent_dim,
                 demo_horizon, hidden_dim=512, latent_pooling='flat',
                 segment_demos=False, separate_encoders=False,
                 segment_length=None):
        super().__init__()
        if segment_demos and separate_encoders:
            raise ValueError(
                "Cannot use both segment_demos and separate_encoders")

        self.n_primitives = n_primitives
        self.latent_dim = latent_dim
        self.latent_pooling = latent_pooling
        self.demo_horizon = demo_horizon
        self.segment_demos = segment_demos
        self.separate_encoders = separate_encoders

        if segment_demos or separate_encoders:
            # K independent MLPs — each created sequentially so PyTorch's
            # default kaiming_uniform_ init produces unique weights per encoder
            # (the global RNG advances between nn.Linear constructions).
            if latent_pooling == 'conv':
                raise ValueError(
                    "segment_demos/separate_encoders not compatible "
                    "with conv latent_pooling")

            if segment_demos:
                if segment_length is not None:
                    base_len = segment_length
                else:
                    base_len = demo_horizon // n_primitives
                last_len = demo_horizon - (n_primitives - 1) * base_len
                self.segment_base_len = base_len
                # Per-encoder input dims: first K-1 get base_len, last gets remainder
                if latent_pooling == 'flat':
                    enc_input_dims = [input_dim * base_len] * (n_primitives - 1) + \
                                     [input_dim * last_len]
                else:  # mean or last
                    enc_input_dims = [input_dim] * n_primitives
            else:  # separate_encoders — full demo input per encoder
                if latent_pooling == 'flat':
                    enc_input_dims = [input_dim * demo_horizon] * n_primitives
                elif latent_pooling in ('mean', 'last'):
                    enc_input_dims = [input_dim] * n_primitives
                else:
                    raise ValueError(f"Unknown latent_pooling: {latent_pooling}")

            self.encoders = nn.ModuleList()
            for k in range(n_primitives):
                self.encoders.append(nn.Sequential(
                    nn.Linear(enc_input_dims[k], hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, latent_dim),
                ))
        else:
            if latent_pooling == 'flat':
                mlp_input_dim = input_dim * demo_horizon
            elif latent_pooling == 'mean':
                mlp_input_dim = input_dim
            elif latent_pooling == 'last':
                mlp_input_dim = input_dim
            elif latent_pooling == 'conv':
                self.temporal_conv = nn.Sequential(
                    nn.Conv1d(input_dim, hidden_dim, kernel_size=5,
                              stride=2, padding=2),
                    nn.GroupNorm(8, hidden_dim),
                    nn.GELU(),
                    nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5,
                              stride=2, padding=2),
                    nn.GroupNorm(8, hidden_dim),
                    nn.GELU(),
                )
                # compute reduced temporal length
                t_reduced = demo_horizon
                for _ in range(2):
                    t_reduced = (t_reduced + 2 * 2 - 5) // 2 + 1
                mlp_input_dim = hidden_dim * t_reduced
            else:
                raise ValueError(f"Unknown latent_pooling: {latent_pooling}")

            self.net = nn.Sequential(
                nn.Linear(mlp_input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, n_primitives * latent_dim),
            )

    def _pool(self, x):
        """Apply temporal pooling to (B, T, D) -> (B, F)."""
        if self.latent_pooling == 'flat':
            return x.reshape(x.shape[0], -1)
        elif self.latent_pooling == 'mean':
            return x.mean(dim=1)
        elif self.latent_pooling == 'last':
            return x[:, -1, :]
        elif self.latent_pooling == 'conv':
            x = x.transpose(1, 2)          # (B, D, T)
            x = self.temporal_conv(x)       # (B, hidden, T_reduced)
            return x.reshape(x.shape[0], -1)

    def forward(self, x):
        """
        x: (B, demo_horizon, obs_feat_dim)
        returns: (B, K, L)
        """
        if self.segment_demos:
            K = self.n_primitives
            base_len = self.segment_base_len

            zs = []
            for k in range(K):
                start = k * base_len
                end = (k + 1) * base_len if k < K - 1 else x.shape[1]
                zs.append(self.encoders[k](self._pool(x[:, start:end, :])))

            return torch.stack(zs, dim=1)  # (B, K, L)

        if self.separate_encoders:
            x_pooled = self._pool(x)
            return torch.stack(
                [self.encoders[k](x_pooled) for k in range(self.n_primitives)],
                dim=1)  # (B, K, L)

        z = self.net(self._pool(x))  # (B, K*L)
        return z.reshape(-1, self.n_primitives, self.latent_dim)


class T5LatentEncoder(nn.Module):
    """Trainable T5 text encoder + linear projection. Drop-in replacement for
    `PrimitiveEncoder` used as an ablation that holds the architecture
    constant and varies only the encoder.

    Input:  (B,) int64 task ids (used to index into pre-tokenised descriptions)
    Output: (B, K, L) — same shape as PrimitiveEncoder.

    The whole T5 stack is trainable. Tests whether the comp model's win is
    reducible to "having a gradient-flowed conditioning encoder, regardless
    of input modality" vs requiring the demo modality specifically.
    """

    def __init__(self, descriptions, n_primitives, latent_dim,
                 model_name='google-t5/t5-base', demo_horizon=None):
        super().__init__()
        from transformers import T5Tokenizer, T5EncoderModel

        self.num_tasks = len(descriptions)
        self.n_primitives = n_primitives
        self.latent_dim = latent_dim
        self.demo_horizon = demo_horizon  # API compat (unused)
        self.model_name = model_name

        self.t5 = T5EncoderModel.from_pretrained(model_name)
        tokenizer = T5Tokenizer.from_pretrained(model_name)
        tokens = tokenizer(descriptions, padding=True, truncation=True,
                           return_tensors='pt')
        # Buffers move with .to(device); not trained.
        self.register_buffer('input_ids', tokens['input_ids'])
        self.register_buffer('attention_mask', tokens['attention_mask'])

        t5_dim = self.t5.config.hidden_size
        self.proj = nn.Linear(t5_dim, n_primitives * latent_dim)
        # Init proj to small variance so initial latent norm is reasonable
        nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(self, task_ids):
        # task_ids: (B,) int64; encode only the unique ids in the batch
        if task_ids.dtype != torch.long:
            task_ids = task_ids.long()
        unique_ids, inverse = torch.unique(task_ids, return_inverse=True)
        ids = self.input_ids[unique_ids]
        mask = self.attention_mask[unique_ids]
        out = self.t5(input_ids=ids, attention_mask=mask).last_hidden_state
        # (n_unique, seq, hidden) — mean-pool over non-padding tokens
        m = mask.unsqueeze(-1).float()
        pooled = (out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        proj = self.proj(pooled)  # (n_unique, K*L)
        z = proj[inverse]         # (B, K*L)
        return z.view(-1, self.n_primitives, self.latent_dim)


class TaskIdEncoder(nn.Module):
    """Direct per-task embedding lookup. Drop-in replacement for
    `PrimitiveEncoder` used as an ablation that holds the architecture
    constant and varies only the encoder.

    Input:  (B,) int64 task ids
    Output: (B, K, L) — same shape as PrimitiveEncoder, plugs into the
            same z_proj / CompositionalDenoiser pathway.

    Pure trainable lookup table — no demos at training or test. Tests whether
    the comp model's win is reducible to "having a gradient-flowed per-task
    conditioning vector" (in which case this should match comp on training
    tasks) vs requiring the demo modality specifically (in which case the
    pretrained demo-encoder representations carry information this lookup
    cannot).
    """

    def __init__(self, num_tasks, n_primitives, latent_dim,
                 init_std=0.5, demo_horizon=None, task_id_offset=0):
        super().__init__()
        self.num_tasks = num_tasks
        self.n_primitives = n_primitives
        self.latent_dim = latent_dim
        # demo_horizon kept for API compatibility with PrimitiveEncoder; unused.
        self.demo_horizon = demo_horizon
        self.embeddings = nn.Embedding(num_tasks, n_primitives * latent_dim)
        nn.init.normal_(self.embeddings.weight, std=init_std)
        # task_id_offset: added to dataset task_id before lookup. Used at
        # finetune time when the FT dataset emits 0..K-1 but those tasks
        # correspond to embedding rows offset..offset+K-1 (i.e. the new rows
        # added on top of the pretrained N tasks).
        self.register_buffer(
            'task_id_offset',
            torch.tensor(int(task_id_offset), dtype=torch.long))

    def expand_for_finetune(self, new_num_tasks, init_strategy='random'):
        """Grow the embedding table for new tasks (e.g., heldout finetune).

        init_strategy: 'random' (gaussian, matches __init__) or 'mean'
        (initialize new rows from the mean of existing rows).
        """
        if new_num_tasks <= self.num_tasks:
            return
        old_w = self.embeddings.weight.data
        new_emb = nn.Embedding(new_num_tasks,
                               self.n_primitives * self.latent_dim).to(old_w.device)
        if init_strategy == 'random':
            nn.init.normal_(new_emb.weight,
                            std=old_w.std().item())
        elif init_strategy == 'mean':
            nn.init.normal_(new_emb.weight,
                            std=old_w.std().item())
            mean_row = old_w.mean(dim=0)
            with torch.no_grad():
                new_emb.weight[self.num_tasks:] = mean_row
        with torch.no_grad():
            new_emb.weight[:self.num_tasks] = old_w
        self.embeddings = new_emb
        self.num_tasks = new_num_tasks

    def forward(self, task_ids):
        # task_ids: (B,) int64 indices into the embedding table.
        # task_id_offset is added before lookup (used in finetune to map
        # heldout-dataset task_ids 0..K-1 onto embedding rows N..N+K-1).
        if task_ids.dtype != torch.long:
            task_ids = task_ids.long()
        z = self.embeddings(task_ids + self.task_id_offset)
        return z.view(-1, self.n_primitives, self.latent_dim)


class PerceiverPrimitiveEncoder(nn.Module):
    """Encodes a demonstration trajectory into K groups of M latent tokens
    using learnable cross-attention queries (Perceiver-style).

    Each group of M queries attends to the full demo feature sequence and
    learns to extract different aspects of the task (e.g., approach direction,
    target object, grasp type).

    Input:  (B, demo_horizon, obs_feat_dim)
    Output: (B, K, M, L)
    """

    def __init__(self, input_dim, n_primitives, latent_dim,
                 n_latent_tokens=4, d_model=256, n_heads=4, n_layers=2,
                 demo_horizon=None):
        super().__init__()
        self.n_primitives = n_primitives
        self.latent_dim = latent_dim
        self.n_latent_tokens = n_latent_tokens
        self.demo_horizon = demo_horizon

        total_queries = n_primitives * n_latent_tokens
        self.queries = nn.Parameter(
            torch.randn(1, total_queries, d_model) * 0.02)
        self.input_proj = nn.Linear(input_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.pos_emb = SinusoidalPosEmb(d_model)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=0.1,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer=decoder_layer,
            num_layers=n_layers,
        )

        self.output_norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, latent_dim)

    def forward(self, x):
        """
        x: (B, demo_horizon, obs_feat_dim)
        returns: (B, K, M, L)
        """
        B, T, _ = x.shape
        memory = self.input_norm(self.input_proj(x))  # (B, T, d_model)

        # Add sinusoidal positional encoding so the cross-attention can
        # reason about temporal order of the demo.
        positions = torch.arange(T, device=x.device, dtype=torch.float32)
        pe = self.pos_emb(positions).unsqueeze(0)     # (1, T, d_model)
        memory = memory + pe

        queries = self.queries.expand(B, -1, -1)       # (B, K*M, d_model)

        z = self.decoder(queries, memory)  # (B, K*M, d_model)
        z = self.output_norm(z)
        z = self.output_proj(z)            # (B, K*M, L)

        return z.reshape(B, self.n_primitives, self.n_latent_tokens,
                         self.latent_dim)


class FrameTokenEncoder(nn.Module):
    """In-context control: no latent bottleneck at all. Each (strided) demo
    frame feature is linearly projected to one conditioning token; the full
    token sequence conditions the denoiser in a SINGLE call (K=1 group of
    demo_horizon tokens through the CompositionalDenoiser multi-token path).

    Drop-in replacement for `PrimitiveEncoder` that isolates what the
    K-latent bottleneck contributes: same denoiser, same demo features, same
    cross-demo combination rule (per-demo calls averaged), but the task
    conditioning is raw per-frame content instead of pooled concept latents.

    Input:  (B, demo_horizon, obs_feat_dim)
    Output: (B, 1, demo_horizon, latent_dim)
    """

    def __init__(self, input_dim, latent_dim, demo_horizon,
                 n_primitives=1, hidden_dim=None):
        super().__init__()
        assert n_primitives == 1, \
            "FrameTokenEncoder is a K=1 control (one group of frame tokens)"
        self.n_primitives = 1
        self.latent_dim = latent_dim
        self.n_latent_tokens = demo_horizon
        self.demo_horizon = demo_horizon
        self.proj = nn.Linear(input_dim, latent_dim)
        self.norm = nn.LayerNorm(latent_dim)
        self.pos_emb = SinusoidalPosEmb(latent_dim)

    def forward(self, x):
        """
        x: (B, demo_horizon, obs_feat_dim)
        returns: (B, 1, demo_horizon, latent_dim)
        """
        B, T, _ = x.shape
        z = self.norm(self.proj(x))                             # (B, T, L)
        positions = torch.arange(T, device=x.device, dtype=torch.float32)
        z = z + self.pos_emb(positions).unsqueeze(0)            # (B, T, L)
        return z.unsqueeze(1)                                   # (B, 1, T, L)


class TecNetEncoder(nn.Module):
    """TecNets-style task-embedding baseline (James et al. 2018), matched to
    our architecture: an embedding MLP over the demo's FIRST and LAST frame
    features (same shared vision encoder as the reference runs) producing a
    single L2-normalized task embedding ("sentence"). Trained jointly with
    the denoising objective plus the TecNets hinge margin loss
    (`tecnet_margin_loss` below, applied in DiffusionPolicy.compute_loss).

    Drop-in replacement for `PrimitiveEncoder` with K=1: same (B, 1, L)
    output, same z_proj/CompositionalDenoiser pathway. Use with
    --average_latents so the cross-demo sentence is the mean embedding;
    `renormalize_composed` asks the policy to re-normalize after that mean
    (TecNets: s = normalize(mean of per-demo embeddings)).

    Input:  (B, demo_horizon, obs_feat_dim)
    Output: (B, 1, L), unit-norm rows
    """

    def __init__(self, input_dim, latent_dim, demo_horizon,
                 n_primitives=1, hidden_dim=1024):
        super().__init__()
        assert n_primitives == 1, \
            "TecNetEncoder is a monolithic task-embedding baseline (K=1)"
        self.n_primitives = 1
        self.latent_dim = latent_dim
        self.demo_horizon = demo_horizon
        self.renormalize_composed = True
        self.net = nn.Sequential(
            nn.Linear(2 * input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, x):
        # x: (B, T, D). Demo padding repeats the final real frame, so
        # x[:, -1] is the last real frame's features.
        z = self.net(torch.cat([x[:, 0, :], x[:, -1, :]], dim=-1))
        z = F.normalize(z, dim=-1)
        return z.unsqueeze(1)  # (B, 1, L)


def tecnet_margin_loss(per_demo_z, task_ids, margin=0.1):
    """TecNets hinge embedding loss over a batch.

    Each sample carries N>=2 embeddings of demos of the SAME task. Uses
    demo 0 as the support "sentence" s and the last demo as the query q.
    For every pair of samples (i, j) with different tasks:
        max(0, margin - s_i.q_i + s_j.q_i)
    averaged over all different-task pairs.

    Args:
        per_demo_z: (B, N, K, L) or (B, N, L) per-demo latents (pre-average)
        task_ids: (B,) int64
    Returns: scalar loss
    """
    B, N = per_demo_z.shape[:2]
    assert N >= 2, "tecnet_margin_loss requires >=2 context demos per sample"
    z = F.normalize(per_demo_z.reshape(B, N, -1), dim=-1)
    s = z[:, 0]    # (B, D) sentences
    q = z[:, -1]   # (B, D) queries
    pos = (s * q).sum(dim=-1)              # (B,)
    sim = q @ s.t()                        # (B_query, B_sentence)
    diff_task = (task_ids.view(-1, 1) != task_ids.view(1, -1)).float()
    hinge = (margin - pos.view(-1, 1) + sim).clamp(min=0.0) * diff_task
    return hinge.sum() / diff_task.sum().clamp(min=1.0)


class VAEPrimitiveEncoder(nn.Module):
    """Variational demo-encoder baseline: same MLP trunk as the reference
    `PrimitiveEncoder` (flat pooling) but the head emits (mu, logvar) per
    latent dim. Training samples z by reparameterization and stashes the
    KL(q(z|demo) || N(0, I)) term in `self._kl_terms` (drained and weighted
    in DiffusionPolicy.compute_loss); eval uses z = mu deterministically.

    The denoising objective is the reconstruction term, so this is the
    demonstration-VAE task-embedding baseline at matched capacity.

    Input:  (B, demo_horizon, obs_feat_dim)
    Output: (B, K, L)
    """

    def __init__(self, input_dim, n_primitives, latent_dim,
                 demo_horizon, hidden_dim=1024):
        super().__init__()
        self.n_primitives = n_primitives
        self.latent_dim = latent_dim
        self.demo_horizon = demo_horizon
        self._kl_terms = []
        self.net = nn.Sequential(
            nn.Linear(input_dim * demo_horizon, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * n_primitives * latent_dim),
        )

    def forward(self, x):
        # x: (B, T, D) -> flat pooling like the reference encoder
        out = self.net(x.reshape(x.shape[0], -1))  # (B, 2*K*L)
        mu, logvar = out.chunk(2, dim=-1)
        logvar = logvar.clamp(min=-10.0, max=10.0)
        if self.training:
            std = (0.5 * logvar).exp()
            z = mu + std * torch.randn_like(std)
            # KL per sample summed over K*L dims, then batch-mean
            kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
                  ).sum(dim=-1).mean()
            self._kl_terms.append(kl)
        else:
            z = mu
        return z.reshape(-1, self.n_primitives, self.latent_dim)


def latent_decorrelation_loss(z):
    """Penalize covariance between primitive slots across the batch.

    Flattens K*L latent dimensions per sample, then penalizes off-diagonal
    entries of the cross-correlation matrix computed across the batch
    (VICReg-style). The off-diagonal blocks between different primitive
    slots capture cross-primitive redundancy.

    Args:
        z: (B, K, L) primitive latents
    Returns:
        scalar loss (0 when all K*L dimensions are uncorrelated across batch)
    """
    B = z.shape[0]
    # Flatten to (B, K*L) or (B, K*M*L) for multi-token latents
    z_flat = z.reshape(B, -1)
    D = z_flat.shape[1]
    # Center across batch
    z_centered = z_flat - z_flat.mean(dim=0, keepdim=True)
    # Cross-correlation matrix: (D, D)
    corr = (z_centered.T @ z_centered) / (B - 1)
    # Normalize to correlation (not just covariance)
    std = z_centered.std(dim=0, correction=1).clamp(min=1e-4)
    corr = corr / (std.unsqueeze(0) * std.unsqueeze(1))
    # Penalize off-diagonal entries
    mask = ~torch.eye(D, dtype=torch.bool, device=z.device)
    loss = corr[mask].pow(2).mean()
    return loss


class CompositionalDenoiser(nn.Module):
    """Architecture-agnostic wrapper that runs a base denoiser K times
    (once per primitive latent) and sums the outputs.

    For UNet:        concatenates z_k with global_cond before each call.
    For Transformer: projects z_k and prepends as a conditioning token.
    """

    def __init__(self, base_denoiser, n_primitives, latent_dim,
                 arch='unet', cond_dim=None, per_primitive_z_proj=False,
                 compose_norm='legacy', slot_dropout=0.0,
                 slot_mode='additive'):
        super().__init__()
        self.base_denoiser = base_denoiser
        self.n_primitives = n_primitives
        self.latent_dim = latent_dim
        self.arch = arch
        # slot_mode: 'additive' (default, historical) = one denoiser call per
        # latent, noise predictions summed. 'concat' = the K slots of each
        # demo are CONCATENATED into a single (K*L)-dim conditioning vector
        # (one token per demo) and ALL tokens are consumed by ONE denoiser
        # call — no additive per-concept denoising anywhere (the
        # reviewer-requested non-additive-slot baseline).
        assert slot_mode in ('additive', 'concat'), slot_mode
        if slot_mode == 'concat':
            assert arch == 'transformer', \
                "slot_mode='concat' is implemented for the transformer arch"
            assert not per_primitive_z_proj, \
                "slot_mode='concat' uses a single z_proj over K*L dims"
            assert slot_dropout == 0.0, \
                "slot_dropout is an additive-composition mechanism"
        self.slot_mode = slot_mode
        # compose_norm: 'legacy' = raw sum, rescaled by K/S only when the
        # latent count S differs from n_primitives (historical behavior);
        # 'mean' = divide by the number of composed predictions; 'invsqrt' =
        # divide by its square root. slot_dropout > 0 drops each latent
        # independently per sample during training (always keeping >= 1), so
        # every latent subset must denoise on its own — this prevents the
        # slots from collapsing into duplicates.
        assert compose_norm in ('legacy', 'mean', 'invsqrt'), compose_norm
        assert slot_dropout == 0.0 or compose_norm != 'legacy', \
            "slot_dropout requires compose_norm='mean' or 'invsqrt' (the " \
            "legacy scaling is undefined under per-sample latent counts)"
        self.compose_norm = compose_norm
        self.slot_dropout = slot_dropout

        # Transformer needs a projection from latent_dim → cond_dim
        self.z_proj = None
        self.z_projs = None
        if arch == 'transformer' and cond_dim is not None:
            if per_primitive_z_proj:
                self.z_projs = nn.ModuleList([
                    nn.Linear(latent_dim, cond_dim)
                    for _ in range(n_primitives)
                ])
            elif slot_mode == 'concat':
                # One projection over the concatenated K slots (K*L dims)
                self.z_proj = nn.Linear(n_primitives * latent_dim, cond_dim)
            else:
                self.z_proj = nn.Linear(latent_dim, cond_dim)

    def _project_z(self, z_k, idx):
        """Project latent z_k to conditioning dim using shared or per-primitive proj."""
        if self.z_projs is not None:
            proj_idx = idx % len(self.z_projs)
            return self.z_projs[proj_idx](z_k)
        return self.z_proj(z_k)

    def forward(self, x, timestep, z, global_cond=None, cond=None, **kwargs):
        """
        Args:
            x: (B, horizon, transition_dim) noisy trajectory
            z: (B, K, L) primitive latents
            timestep: (B,) diffusion timesteps
            global_cond: (B, cond_dim) for UNet
            cond: (B, T_cond, cond_dim) for Transformer
        Returns:
            eps_sum: same shape as x (sum of K primitive predictions)
        """
        if self.slot_mode == 'concat':
            # NON-ADDITIVE path: concatenate the K slots of each demo into
            # one (K*L)-dim vector -> one conditioning token per demo -> a
            # SINGLE denoiser call consuming all tokens. No eps summation.
            assert z.ndim == 3, \
                "slot_mode='concat' expects (B, S, L) latents"
            B, S, L = z.shape
            K = self.n_primitives
            assert S % K == 0, \
                f"latent count {S} not a multiple of n_primitives {K}"
            z_groups = z.reshape(B, S // K, K * L)     # (B, N_demos, K*L)
            z_tokens = self.z_proj(z_groups)           # (B, N_demos, cond)
            if cond is not None:
                combined = torch.cat([z_tokens, cond], dim=1)
            else:
                combined = z_tokens
            return self.base_denoiser(x, timestep, cond=combined, **kwargs)

        S = z.shape[1]
        # Per-sample latent mask for stochastic-subset composition
        # (training only; eval always composes every latent).
        mask = None
        if self.training and self.slot_dropout > 0.0 and S > 1:
            keep = (torch.rand(z.shape[0], S, device=z.device)
                    >= self.slot_dropout).float()
            dead = keep.sum(dim=1) == 0
            if dead.any():
                revive = torch.randint(0, S, (int(dead.sum()),), device=z.device)
                keep[dead, revive] = 1.0
            mask = keep

        eps_sum = None
        for idx in range(S):  # iterate over actual K in tensor
            z_k = z[:, idx, :]  # (B, L)

            if self.arch == 'unet':
                z_flat = z_k.reshape(z_k.shape[0], -1)  # (B, L) or (B, M*L)
                if global_cond is not None:
                    combined = torch.cat([global_cond, z_flat], dim=-1)
                else:
                    combined = z_flat
                eps_k = self.base_denoiser(
                    x, timestep, global_cond=combined, **kwargs)
            else:  # transformer
                z_projected = self._project_z(z_k, idx)
                if z_projected.ndim == 2:
                    z_tokens = z_projected.unsqueeze(1)  # (B, 1, cond_dim)
                else:
                    z_tokens = z_projected  # (B, M, cond_dim)
                if cond is not None:
                    combined = torch.cat([z_tokens, cond], dim=1)
                else:
                    combined = z_tokens
                eps_k = self.base_denoiser(
                    x, timestep, cond=combined, **kwargs)

            if mask is not None:
                eps_k = eps_k * mask[:, idx].view(-1, *([1] * (eps_k.ndim - 1)))
            eps_sum = eps_k if eps_sum is None else eps_sum + eps_k

        if self.compose_norm == 'legacy':
            # Scale if actual K differs from n_primitives
            # (handles average_latents=False where z has N*K primitives)
            if S != self.n_primitives:
                eps_sum = eps_sum * (self.n_primitives / S)
        else:
            if mask is not None:
                n_eff = mask.sum(dim=1).clamp(min=1.0).view(
                    -1, *([1] * (eps_sum.ndim - 1)))
            else:
                n_eff = eps_sum.new_tensor(float(S))
            eps_sum = eps_sum / (n_eff if self.compose_norm == 'mean'
                                 else n_eff.sqrt())

        return eps_sum
