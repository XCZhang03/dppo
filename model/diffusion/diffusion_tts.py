"""
Implicit diffusion Q-learning (IDQL) for diffusion policy.

"""

import logging
import torch
from torch.autograd import grad
import einops
import copy
from dataclasses import dataclass
from model.diffusion.sampling import (
    extract,
    cosine_beta_schedule,
    make_timesteps,
)

import torch.nn.functional as F

log = logging.getLogger(__name__)

from model.diffusion.diffusion_idql import IDQLDiffusion


@dataclass(frozen=True)
class TFGParams:
    rho: float = 0.00
    mu: float = 0.00
    n_iter: int = 1
    n_recur: int = 1
    rho_schedule: str = 'increase'  # decrease, increase, constant
    mu_schedule: str = 'increase'   # decrease, increase, constant

def rescale_grad(
    grad: torch.Tensor, clip_scale, **kwargs
):  # [B, N, 3+5]
    node_mask = kwargs.get('node_mask', None)

    scale = (grad ** 2).mean(dim=-1)
    if node_mask is not None:  # [B, N, 1]
        scale: torch.Tensor = scale.sum(dim=-1) / node_mask.float().squeeze(-1).sum(dim=-1)  # [B]
        clipped_scale = torch.clamp(scale, max=clip_scale)
        co_ef = clipped_scale / scale  # [B]
        grad = grad * co_ef.view(-1, 1, 1)

    return grad


class TTSDiffusion(IDQLDiffusion):

    def __init__(
        self,
        n_grad_steps=None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if n_grad_steps is None:
            n_grad_steps = self.denoising_steps
        self.n_grad_steps = n_grad_steps
        self.setup_params()

    def setup_params(self):
        self.params_list = []
        self.sorted_params = []
        self.params_score = {}
        self.zero_param = TFGParams(rho=0.0, mu=0.0, n_iter=1, n_recur=1)
        for n_iter in [1, 2]:
            for n_recur in [1]:
                for rho in [0.0, 0.01, 0.05, 0.1, 0.2, 0.4]:
                    for mu in [0.0, 0.01, 0.05, 0.1, 0.2, 0.4]:
                        params = TFGParams(rho=rho, mu=mu, n_iter=n_iter, n_recur=n_recur)
                        self.params_score[params] = []
                        self.params_list.append(params)
                        self.sorted_params.append(params)
        self.set_params(self.zero_param)
    
    def sort_params(self):
        avg_scores = {k: sum(v)/len(v) if len(v) > 0 else -1 for k, v in self.params_score.items()}
        self.sorted_params = sorted(self.params_list, key=lambda x: avg_scores[x], reverse=True)
        log.info(f"Top 40 params: {self.sorted_params[:40]}, scores: {[avg_scores[p] for p in self.sorted_params[:40]]}")

    def set_params(self, params: TFGParams = None):
        if params is None:
            params = self.zero_param
        self.rho = params.rho
        self.mu = params.mu
        self.n_iter = params.n_iter
        self.n_recur = params.n_recur
        self.rho_schedule = params.rho_schedule
        self.mu_schedule = params.mu_schedule
    
    # ---------- Sampling ----------#``

    @torch.enable_grad()
    def get_q(self, x0, cond):
        current_q1, current_q2 = self.target_q({"state": cond}, x0)
        q = torch.min(current_q1, current_q2)
        return q

    @torch.enable_grad()
    def get_guidance(self, x0, cond, return_logp=True, **kwargs):
        assert x0.requires_grad
        q = self.get_q(x0, cond)
        if return_logp:
            return q
        else:
            return grad(q.sum(), x0)[0]
    
    def get_rho(self, t, index=None, override: torch.Tensor=None):
        if self.use_ddim:
            if self.rho_schedule == 'decrease':    # beta_t
                scheduler = 1 - self.ddim_alphas / self.ddim_alphas_prev
            elif self.rho_schedule == 'increase':  # alpha_t
                scheduler = self.ddim_alphas / self.ddim_alphas_prev
            elif self.rho_schedule == 'constant':  # 1
                scheduler = torch.ones_like(self.ddim_alphas)
        else:
            if self.rho_schedule == 'decrease':    # beta_t
                scheduler = 1 - self.alphas_cumprod / self.alphas_cumprod_prev
            elif self.rho_schedule == 'increase':  # alpha_t
                scheduler = self.alphas_cumprod / self.alphas_cumprod_prev
            elif self.rho_schedule == 'constant':  # 1
                scheduler = torch.ones_like(self.alphas_cumprod)
        cur_schedule = extract(scheduler, index, t.shape) if self.use_ddim else extract(scheduler, t, t.shape)
        # allow per-sample override (shape [B])
        if override is None:
            factor = self.rho
        else:
            factor = override
        return factor * cur_schedule * len(scheduler) / scheduler.sum()

    def get_mu(self, t, index=None, override: torch.Tensor=None):
        if self.use_ddim:
            if self.rho_schedule == 'decrease':    # beta_t
                scheduler = 1 - self.ddim_alphas / self.ddim_alphas_prev
            elif self.rho_schedule == 'increase':  # alpha_t
                scheduler = self.ddim_alphas / self.ddim_alphas_prev
            elif self.rho_schedule == 'constant':  # 1
                scheduler = torch.ones_like(self.ddim_alphas)
        else:
            if self.rho_schedule == 'decrease':    # beta_t
                scheduler = 1 - self.alphas_cumprod / self.alphas_cumprod_prev
            elif self.rho_schedule == 'increase':  # alpha_t
                scheduler = self.alphas_cumprod / self.alphas_cumprod_prev
            elif self.rho_schedule == 'constant':  # 1
                scheduler = torch.ones_like(self.alphas_cumprod)
        cur_schedule = extract(scheduler, index, t.shape) if self.use_ddim else extract(scheduler, t, t.shape)
        # allow per-sample override (shape [B])
        if override is None:
            factor = self.mu
        else:
            factor = override
        return factor * cur_schedule * len(scheduler) / scheduler.sum()
    
    def pred_x0(self, x, t, cond, index=None, **kwargs):
        network_override = kwargs.pop('network_override', None)
        if network_override is not None:
            noise = network_override(x, t, cond=cond)
        else:
            noise = self.network(x, t, cond=cond)

        # Predict x_0
        if self.predict_epsilon:
            if self.use_ddim:
                """
                x₀ = (xₜ - √ (1-αₜ) ε )/ √ αₜ
                """
                alpha = extract(self.ddim_alphas, index, x.shape)
                alpha_prev = extract(self.ddim_alphas_prev, index, x.shape)
                sqrt_one_minus_alpha = extract(
                    self.ddim_sqrt_one_minus_alphas, index, x.shape
                )
                x_recon = (x - sqrt_one_minus_alpha * noise) / (alpha**0.5)
            else:
                """
                x₀ = √ 1\α̅ₜ xₜ - √ 1\α̅ₜ-1 ε
                """
                x_recon = (
                    extract(self.sqrt_recip_alphas_cumprod, t, x.shape) * x
                    - extract(self.sqrt_recipm1_alphas_cumprod, t, x.shape) * noise
                )
        else:  # directly predicting x₀
            x_recon = noise
        if self.denoised_clip_value is not None:
            x_recon.clamp_(-self.denoised_clip_value, self.denoised_clip_value)
            # if self.use_ddim:
            #     # re-calculate noise based on clamped x_recon - default to false in HF, but let's use it here
            #     noise = (x - alpha ** (0.5) * x_recon) / sqrt_one_minus_alpha

        # # Clip epsilon for numerical stability in policy gradient - not sure if this is helpful yet, but the value can be huge sometimes. This has no effect if DDPM is used
        # if self.use_ddim and self.eps_clip_value is not None:
        #     noise.clamp_(-self.eps_clip_value, self.eps_clip_value)
        
        return x_recon
    
    def solver_update(self, x, t, x_recon, index=None):
        # Get mu
        if self.use_ddim:
            """
            μ = √ αₜ₋₁ x₀ + √(1-αₜ₋₁ - σₜ²) ε

            eta=0
            """
            alpha = extract(self.ddim_alphas, index, x.shape)
            alpha_prev = extract(self.ddim_alphas_prev, index, x.shape)
            sqrt_one_minus_alpha = extract(
                self.ddim_sqrt_one_minus_alphas, index, x.shape
            )
            sigma = extract(self.ddim_sigmas, index, x.shape)
            noise = (x - alpha ** (0.5) * x_recon) / sqrt_one_minus_alpha
            if self.eps_clip_value is not None:
                noise.clamp_(-self.eps_clip_value, self.eps_clip_value)
            dir_xt = (1.0 - alpha_prev - sigma**2).sqrt() * noise
            mu = (alpha_prev**0.5) * x_recon + dir_xt
            var = sigma**2
            logvar = torch.log(var)
        else:
            """
            μₜ = β̃ₜ √ α̅ₜ₋₁/(1-α̅ₜ)x₀ + √ αₜ (1-α̅ₜ₋₁)/(1-α̅ₜ)xₜ
            """
            mu = (
                extract(self.ddpm_mu_coef1, t, x.shape) * x_recon
                + extract(self.ddpm_mu_coef2, t, x.shape) * x
            )
            logvar = extract(self.ddpm_logvar_clipped, t, x.shape)
        return mu, logvar

    

    def p_mean_var(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: dict,
        index: torch.Tensor=None,
        **kwargs,
    ) -> torch.Tensor:
        
        if (self.use_ddim and index[0].item() < self.denoising_steps - self.n_grad_steps) \
            or (not self.use_ddim and t[0].item() > self.n_grad_steps):
            return super().p_mean_var(x, t, cond, index=index, **kwargs)

        # support per-sample rho/mu override via cond["rho"], cond["mu"]
        override_rho = cond.get("rho", None)
        override_mu = cond.get("mu", None)
        rho = self.get_rho(t, index, override=override_rho).view(-1, *(1,) * (len(x.shape) - 1))
        mu = self.get_mu(t, index, override=override_mu).view(-1, *(1,) * (len(x.shape) - 1))
        
        if self.use_ddim:
            alpha_cumprod = extract(self.ddim_alphas, index, x.shape) 
            alpha_cumprod_prev = extract(self.ddim_alphas_prev, index, x.shape)
        else:
            alpha_cumprod = extract(self.alphas_cumprod, t, x.shape)
            alpha_cumprod_prev = extract(self.alphas_cumprod_prev, t, x.shape)

        for recur_step in range(self.n_recur):
            # Compute guidance on x_t, and obtain Delta_t
            with torch.enable_grad():
                x_g = x.clone().detach().requires_grad_()
                x0 = self.pred_x0(x_g, t, cond)
                logprobs = self.get_guidance(
                    x0, cond['state'], return_logp=True, **kwargs)
                Delta_t = grad(logprobs.sum(), x_g)[0]
                Delta_t = rescale_grad(Delta_t, clip_scale=100, **kwargs)
                Delta_t = Delta_t * rho
                    
            # Compute guidance on x_{0|t}
            new_x0 = x0.clone().detach()
            
            for _ in range(self.n_iter):
                new_x0 += mu * self.get_guidance(
                    new_x0.detach().requires_grad_(), cond['state'], return_logp=False, **kwargs)
            Delta_0 = new_x0 - x0
            
            x_prev, logvar = self.solver_update(x, t, x0, index=index)

            alpha = alpha_cumprod / alpha_cumprod_prev
            # predict x_{t-1} using S(zt, hat_epsilon, t), this is also DDIM sampling
            if t[0].item() > 0 or recur_step < self.n_recur - 1:
                x_prev += Delta_t / (alpha ** 0.5) + Delta_0 * (alpha_cumprod_prev ** 0.5)
            x = (alpha ** 0.5) * x_prev + ((1 - alpha) ** 0.5) * torch.randn_like(x_prev)
            x = x.detach().requires_grad_(False)
        
        return x_prev, logvar

    