"""Bayesian GPLVM over windows with a Student-t likelihood (Stage A: fit on training windows).

Generative model for window n and position d (Titsias & Lawrence, 2010; Lalchand et al., 2022):

    x_n ~ N(0, I_Q),   f_d ~ GP(c_d, k),   y_nd | x_n ~ N(f_d(x_n), sigma^2 / tau_nd),
    tau_nd ~ Gamma(nu/2, nu/2)   (so y_nd | x_n is Student-t).

k is one ARD RBF kernel shared by the W positions; each position has its own constant mean c_d and
its own inducing values q(u_d). Each window has q(x_n) = N(mu_n, diag s_n^2). The window ELBO is

    L_n = sum_d m_nd ( E[log N(y_nd | f_d(x_n), sigma^2/tau_nd)] - KL(q(tau_nd) || p(tau_nd)) )
          - KL(q(x_n) || N(0, I)),

with the mask m_nd removing invisible cells; E over x_n by reparametrized sampling, over f_d and
tau_nd in closed form.
"""

import math
import time
from collections.abc import Callable

import gpytorch
import numpy as np
import torch
from torch.distributions import Gamma, Normal, kl_divergence

from .config import FitConfig


class Decoder(gpytorch.models.ApproximateGP):
    """W sparse GPs f_d: R^Q -> R (one per window position) with a shared ARD RBF kernel."""

    def __init__(self, inducing: torch.Tensor, width: int) -> None:
        q_u = gpytorch.variational.CholeskyVariationalDistribution(
            inducing.size(0), batch_shape=torch.Size([width]))
        strategy = gpytorch.variational.VariationalStrategy(
            self, inducing.expand(width, *inducing.shape).clone(), q_u, learn_inducing_locations=True)
        super().__init__(strategy)
        self.mean_module = gpytorch.means.ConstantMean(batch_shape=torch.Size([width]))
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(ard_num_dims=inducing.size(-1)))

    def forward(self, x: torch.Tensor) -> gpytorch.distributions.MultivariateNormal:
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


def student_t_terms(y: torch.Tensor, mean: torch.Tensor, variance: torch.Tensor,
                    log_noise: torch.Tensor, nu: float) -> torch.Tensor:
    """Per cell: E_q[log N(y | f, sigma^2/tau)] - KL(q(tau) || Gamma(nu/2, nu/2)), with the optimal
    q(tau) = Gamma((nu+1)/2, nu/2 + E[(y-f)^2]/(2 sigma^2)) for the current q(f)."""
    noise = log_noise.exp()
    residual = ((y - mean).square() + variance) / noise
    shape = torch.full_like(y, (nu + 1.0) / 2.0)
    rate = (nu / 2.0 + residual / 2.0).detach()
    expected_log_lik = (-0.5 * torch.log(2.0 * math.pi * noise)
                        + 0.5 * (torch.digamma(shape) - rate.log())
                        - 0.5 * (shape / rate) * residual)
    prior = Gamma(torch.full_like(shape, nu / 2.0), torch.full_like(shape, nu / 2.0))
    return expected_log_lik - kl_divergence(Gamma(shape, rate), prior)


class GPLVM(torch.nn.Module):
    """Decoder, noise, and q(x_n) of the training windows (kept for nearest-code initialization)."""

    def __init__(self, inducing: torch.Tensor, train_codes: torch.Tensor, train_y: torch.Tensor,
                 train_mask: torch.Tensor, nu: float, initial_noise_variance: float = 0.1) -> None:
        super().__init__()
        self.decoder = Decoder(inducing, train_y.shape[1])
        self.code_mean = torch.nn.Parameter(train_codes.clone())
        self.code_raw_scale = torch.nn.Parameter(torch.full_like(train_codes, -2.0))
        self.log_noise = torch.nn.Parameter(torch.tensor(math.log(initial_noise_variance)))
        self.nu = float(nu)
        self.register_buffer("train_y", train_y.clone())
        self.register_buffer("train_mask", train_mask.clone())

    @property
    def width(self) -> int:
        return self.train_y.shape[1]

    @property
    def latent_dim(self) -> int:
        return self.code_mean.shape[1]

    def train_codes(self, index: torch.Tensor | None = None) -> Normal:
        mean = self.code_mean if index is None else self.code_mean[index]
        raw = self.code_raw_scale if index is None else self.code_raw_scale[index]
        return Normal(mean, torch.nn.functional.softplus(raw) + 1e-5)

    def cell_terms(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """(B, W) Student-t ELBO terms of every cell given one draw x (B, Q)."""
        f = self.decoder(x)                                   # batch (W, B)
        return student_t_terms(y.T, f.mean, f.variance, self.log_noise, self.nu).T

    def window_elbo(self, q_x: Normal, y: torch.Tensor, mask: torch.Tensor, draws: int = 1) -> torch.Tensor:
        """(B,) ELBO of each window, averaging ``draws`` reparametrized samples of x."""
        data = sum((self.cell_terms(q_x.rsample(), y) * mask).sum(dim=1) for _ in range(draws)) / draws
        prior = Normal(torch.zeros_like(q_x.loc), torch.ones_like(q_x.scale))
        return data - kl_divergence(q_x, prior).sum(dim=1)

    def freeze(self) -> "GPLVM":
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        return self.eval()

    def lengthscales(self) -> np.ndarray:
        """ARD lengthscales: a large value means a latent dimension the decoder barely uses."""
        return self.decoder.covar_module.base_kernel.lengthscale.detach().cpu().numpy().ravel()


def pca_codes(y: torch.Tensor, mask: torch.Tensor, latent_dim: int) -> torch.Tensor:
    """Initial training codes: PCA of the windows, invisible cells filled with the position mean
    (only for this initialization; the mask still holds in the ELBO). Scaled to unit variance."""
    column_mean = (y * mask).sum(dim=0) / mask.sum(dim=0).clamp_min(1.0)
    filled = torch.where(mask > 0, y, column_mean.expand_as(y))
    centered = filled - filled.mean(dim=0)
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    codes = centered @ vh[:latent_dim].T
    return codes / codes.std(dim=0).clamp_min(1e-6)


def fit(y: np.ndarray, mask: np.ndarray, config: FitConfig,
        log: Callable[[str], None] = print, log_every: int = 250) -> tuple[GPLVM, list[float]]:
    """Maximize the minibatch ELBO, sum_n L_n * N/B - sum_d KL(q(u_d) || p(u_d)), divided by the
    number of visible cells. Returns the frozen model and the loss history."""
    if y.shape != mask.shape or y.ndim != 2 or y.shape[1] != config.window:
        raise ValueError("Y e mask precisam ter forma (N, janela).")
    if config.latent_dim > min(y.shape):
        raise ValueError("A dimensão latente não cabe nas janelas de treino.")
    torch.manual_seed(config.seed)
    y_t = torch.as_tensor(y, dtype=torch.float32)
    mask_t = torch.as_tensor(mask, dtype=torch.float32)
    n_windows = len(y_t)
    codes = pca_codes(y_t, mask_t, config.latent_dim)
    n_inducing = min(config.inducing_points, n_windows)
    inducing = codes[torch.randperm(n_windows)[:n_inducing]]
    model = GPLVM(inducing, codes, y_t, mask_t, config.nu, config.initial_noise_variance)

    code_params = [model.code_mean, model.code_raw_scale]
    other_params = [p for p in model.parameters() if all(p is not c for c in code_params)]
    optimizer = torch.optim.Adam([
        {"params": other_params, "lr": config.learning_rate},
        {"params": code_params, "lr": config.code_learning_rate},
    ])
    n_cells = mask_t.sum()
    batch = min(config.batch_size, n_windows)
    history: list[float] = []
    model.train()
    start = time.time()
    for iteration in range(1, config.iterations + 1):
        index = torch.randint(n_windows, (batch,))
        local = model.window_elbo(model.train_codes(index), y_t[index], mask_t[index]).sum()
        global_kl = model.decoder.variational_strategy.kl_divergence().sum()
        loss = -((n_windows / batch) * local - global_kl) / n_cells
        if not torch.isfinite(loss):
            raise FloatingPointError(f"ELBO não finito na iteração {iteration}.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=100.0)
        optimizer.step()
        history.append(float(loss.detach()))
        if iteration % log_every == 0 or iteration == config.iterations:
            recent = np.mean(history[-log_every:])
            log(f"  ajuste {iteration}/{config.iterations} | -ELBO/célula {recent:.4f} | "
                f"{time.time() - start:.0f}s")
    return model.freeze(), history


def save_model(model: GPLVM, path, extra: dict | None = None) -> None:
    torch.save({"state_dict": model.state_dict(), "nu": model.nu,
                "inducing_shape": tuple(model.decoder.variational_strategy.inducing_points.shape[1:]),
                "codes_shape": tuple(model.code_mean.shape), "width": model.width,
                **(extra or {})}, path)


def load_model(path) -> tuple[GPLVM, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    n_codes, latent_dim = payload["codes_shape"]
    width = payload["width"]
    model = GPLVM(torch.zeros(payload["inducing_shape"]), torch.zeros(n_codes, latent_dim),
                  torch.zeros(n_codes, width), torch.zeros(n_codes, width), payload["nu"])
    model.load_state_dict(payload["state_dict"])
    return model.freeze(), payload
