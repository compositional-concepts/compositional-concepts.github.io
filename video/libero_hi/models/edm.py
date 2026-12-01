"""
EDM (Elucidating the Design Space of Diffusion-Based Generative Models)
noise schedule and preconditioning following Karras et al. 2022.

This implements continuous-time diffusion with:
- Log-normal noise level sampling during training
- Preconditioning (input/output scaling) for the denoiser network
- Deterministic ODE sampling (Euler or Heun) for inference
"""

import torch
import torch.nn as nn
import math


class EDMPrecond(nn.Module):
    """Wraps a raw denoiser network with EDM preconditioning.

    The raw network F receives scaled inputs and a transformed sigma,
    and the output is combined with skip connection:

        D(x; sigma) = c_skip * x + c_out * F(c_in * x; c_noise(sigma), cond)

    This makes the network's job easier and stabilizes training.
    """

    def __init__(self, model, sigma_data=0.5):
        super().__init__()
        self.model = model
        self.sigma_data = sigma_data

    def forward(self, sample, sigma, **kwargs):
        """
        sample: (B, T, D) noisy input
        sigma: (B,) or (B, 1) or (B, 1, 1) noise levels
        **kwargs: passed to underlying model (cond, global_cond, z, etc.)
        """
        sigma = sigma.reshape(-1)
        sd = self.sigma_data

        # Preconditioning coefficients
        c_skip = sd ** 2 / (sigma ** 2 + sd ** 2)
        c_out = sigma * sd / (sigma ** 2 + sd ** 2).sqrt()
        c_in = 1 / (sigma ** 2 + sd ** 2).sqrt()
        c_noise = sigma.log() / 4

        # Scale input
        scaled_sample = sample * c_in.view(-1, 1, 1)

        # The underlying model expects a timestep-like input.
        # We pass c_noise as the "timestep" — the model's SinusoidalPosEmb
        # handles continuous values fine.
        raw_output = self.model(scaled_sample, c_noise, **kwargs)

        # Preconditioned output
        output = c_skip.view(-1, 1, 1) * sample + c_out.view(-1, 1, 1) * raw_output
        return output


class EDMNoiseSchedule:
    """EDM noise schedule for training and inference.

    Training: sample sigma ~ log-normal(P_mean, P_std)
    Inference: Karras noise schedule from sigma_max to sigma_min
    """

    def __init__(self,
                 sigma_min=0.002,
                 sigma_max=80.0,
                 sigma_data=0.5,
                 p_mean=-1.2,
                 p_std=1.2,
                 rho=7.0):
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data
        self.p_mean = p_mean
        self.p_std = p_std
        self.rho = rho

    def sample_sigmas(self, batch_size, device):
        """Sample training noise levels from log-normal distribution."""
        log_sigma = torch.randn(batch_size, device=device) * self.p_std + self.p_mean
        sigma = log_sigma.exp()
        return sigma

    def loss_weight(self, sigma):
        """EDM loss weighting: lambda(sigma)."""
        return (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2

    def get_schedule(self, num_steps, device):
        """Karras noise schedule for inference (descending sigma values).

        Returns num_steps+1 sigma values including sigma=0 at the end.
        """
        rho = self.rho
        s_min = self.sigma_min
        s_max = self.sigma_max

        # Karras Eq. 5: sigma_i = (s_max^(1/rho) + i/(N-1) * (s_min^(1/rho) - s_max^(1/rho)))^rho
        steps = torch.arange(num_steps, device=device)
        sigmas = (s_max ** (1 / rho) + steps / (num_steps - 1) *
                  (s_min ** (1 / rho) - s_max ** (1 / rho))) ** rho
        sigmas = torch.cat([sigmas, torch.zeros(1, device=device)])  # append 0
        return sigmas

    def add_noise(self, x, noise, sigma):
        """Add noise at level sigma: x_noisy = x + sigma * noise."""
        return x + sigma.view(-1, 1, 1) * noise


@torch.no_grad()
def edm_sample(model, shape, noise_schedule, num_steps, device, dtype,
               cond=None, global_cond=None, z=None, arch='transformer',
               compositional=False, use_heun=True):
    """EDM deterministic ODE sampler (Euler or Heun).

    Args:
        model: EDMPrecond-wrapped denoiser (or CompositionalDenoiser with EDM precond base)
        shape: (B, T, D) output shape
        noise_schedule: EDMNoiseSchedule instance
        num_steps: number of denoising steps
        device, dtype: tensor device/dtype
        cond, global_cond, z: conditioning inputs
        arch: 'unet' or 'transformer'
        compositional: whether model is CompositionalDenoiser
        use_heun: if True, use 2nd-order Heun sampler; else Euler

    Returns:
        x: (B, T, D) denoised sample
    """
    sigmas = noise_schedule.get_schedule(num_steps, device).to(dtype)

    # Initial sample: x = sigma_max * noise
    x = torch.randn(shape, device=device, dtype=dtype) * sigmas[0]

    def call_model(x_in, sigma_in):
        kwargs = {}
        if compositional:
            kwargs['z'] = z
            if arch == 'unet':
                kwargs['global_cond'] = global_cond
            else:
                kwargs['cond'] = cond
        else:
            if arch == 'unet':
                kwargs['global_cond'] = global_cond
            else:
                kwargs['cond'] = cond
        return model(x_in, sigma_in, **kwargs)

    for i in range(num_steps):
        sigma = sigmas[i]
        sigma_next = sigmas[i + 1]

        # Evaluate denoiser
        sigma_batch = sigma.expand(shape[0])
        denoised = call_model(x, sigma_batch)

        # d = (x - D(x; sigma)) / sigma  (the ODE tangent)
        d = (x - denoised) / sigma

        if use_heun and sigma_next > 0:
            # Heun's method: evaluate at next point too
            x_next = x + (sigma_next - sigma) * d
            sigma_next_batch = sigma_next.expand(shape[0])
            denoised_next = call_model(x_next, sigma_next_batch)
            d_next = (x_next - denoised_next) / sigma_next
            # Average the two derivatives
            d_avg = (d + d_next) / 2
            x = x + (sigma_next - sigma) * d_avg
        else:
            # Euler step
            x = x + (sigma_next - sigma) * d

    return x
