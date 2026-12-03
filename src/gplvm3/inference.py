"""Stage B: codes of new windows with the decoder frozen, and predictive quantities.

New windows are independent given the frozen decoder, so q(x) of every window is optimized in
chunks of ``chunk_size`` windows, each from the code of the closest training window (Titsias &
Lawrence, 2010, Section 4). Predictions are drawn in chunks of ``predict_chunk`` windows, so memory
stays bounded whatever the number of windows.
"""

import math
import time
from collections.abc import Callable

import numpy as np
import torch
from torch.distributions import Normal, StudentT

from .config import InferenceConfig
from .model import GPLVM


def _nearest_codes(model: GPLVM, y: torch.Tensor, mask: torch.Tensor, pool: torch.Tensor) -> torch.Tensor:
    """Code of the closest pool window by mean squared difference on the cells visible in both.

    Uses sum m_i m_j (y_i - y_j)^2 = (m_i y_i^2) m_j' - 2 y_i y_j' + m_i (m_j y_j^2)', valid because
    y is 0 wherever its mask is 0; every term is a (n, pool) matrix product.
    """
    y_pool, m_pool = model.train_y[pool], model.train_mask[pool]
    shared = mask @ m_pool.T
    distance = (y.square() @ m_pool.T - 2.0 * y @ y_pool.T + mask @ y_pool.square().T)
    distance = (distance / shared.clamp_min(1.0)).masked_fill(shared == 0, math.inf)
    return model.code_mean[pool[distance.argmin(dim=1)]]


def infer_codes(model: GPLVM, y: np.ndarray, mask: np.ndarray, config: InferenceConfig,
                iterations: int | None = None, log: Callable[[str], None] | None = None,
                label: str = "") -> tuple[torch.Tensor, torch.Tensor]:
    """Optimize q(x) = N(mean, diag scale^2) of each window; returns (N, Q) means and scales.

    Windows without visible cells keep the prior N(0, I). The decoder runs in train mode here:
    GPyTorch caches parts of the posterior in eval mode, and a cached tensor reused across
    gradient steps breaks backward. Its parameters stay frozen either way.
    """
    model.decoder.train()
    try:
        return _infer_codes(model, y, mask, config, iterations, log, label)
    finally:
        model.decoder.eval()


def _infer_codes(model: GPLVM, y: np.ndarray, mask: np.ndarray, config: InferenceConfig,
                 iterations: int | None, log: Callable[[str], None] | None,
                 label: str) -> tuple[torch.Tensor, torch.Tensor]:
    iterations = config.iterations if iterations is None else iterations
    generator = torch.Generator().manual_seed(config.seed)
    n_train = len(model.code_mean)
    pool = torch.randperm(n_train, generator=generator)[: min(config.init_pool, n_train)]
    y_all = torch.as_tensor(y, dtype=torch.float32)
    mask_all = torch.as_tensor(mask, dtype=torch.float32)
    means = torch.zeros(len(y_all), model.latent_dim)
    scales = torch.ones_like(means)
    n_chunks = math.ceil(len(y_all) / config.chunk_size)
    start_time = time.time()
    torch.manual_seed(config.seed)
    for chunk_index, start in enumerate(range(0, len(y_all), config.chunk_size), start=1):
        stop = min(start + config.chunk_size, len(y_all))
        active = torch.arange(start, stop)[mask_all[start:stop].sum(dim=1) > 0]
        if len(active):
            y_c, mask_c = y_all[active], mask_all[active]
            mean = _nearest_codes(model, y_c, mask_c, pool).clone().requires_grad_(True)
            raw_scale = torch.full_like(mean, -2.0, requires_grad=True)
            optimizer = torch.optim.Adam([mean, raw_scale], lr=config.learning_rate)
            n_visible = mask_c.sum()
            for _ in range(iterations):
                q_x = Normal(mean, torch.nn.functional.softplus(raw_scale) + 1e-5)
                loss = -model.window_elbo(q_x, y_c, mask_c).sum() / n_visible
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            means[active] = mean.detach()
            scales[active] = torch.nn.functional.softplus(raw_scale.detach()) + 1e-5
        if log and (chunk_index == n_chunks or chunk_index % max(1, n_chunks // 5) == 0):
            elapsed = time.time() - start_time
            log(f"  {label}inferência {chunk_index}/{n_chunks} lotes | {elapsed:.0f}s | "
                f"restam ~{elapsed / chunk_index * (n_chunks - chunk_index):.0f}s")
    return means, scales


def quantiles(samples: torch.Tensor, levels: tuple[float, ...]) -> list[torch.Tensor]:
    """Linear-interpolation quantiles along dim 0 (torch.quantile has a size limit)."""
    ordered = samples.sort(dim=0).values
    out = []
    for level in levels:
        position = level * (len(ordered) - 1)
        low, high = math.floor(position), math.ceil(position)
        out.append(ordered[low] + (position - low) * (ordered[high] - ordered[low]))
    return out


@torch.no_grad()
def predict(model: GPLVM, means: torch.Tensor, scales: torch.Tensor, config: InferenceConfig,
            position: np.ndarray | None = None, y_eval: np.ndarray | None = None,
            y: np.ndarray | None = None, mask: np.ndarray | None = None,
            samples: int | None = None) -> dict[str, np.ndarray]:
    """Predictive summaries from q(x) of each window.

    - ``media``, ``q025``, ``q975``: of y = f(x) + sigma * t_nu, with x ~ q(x) and f ~ q(f | x);
      shape (N, W), or (N,) when ``position`` picks one cell per window.
    - ``logp`` (when ``y_eval`` is given, same shape; NaN entries skipped):
      log (1/J) sum_j St(y_eval | f_j, sigma^2, nu).
    - ``escore`` (when ``y`` and ``mask`` are given): -L_n / visible cells, the window score.
    """
    samples = config.samples if samples is None else samples
    sigma = model.log_noise.exp().sqrt()
    nu = torch.tensor(model.nu)
    torch.manual_seed(config.seed + 1)
    parts: dict[str, list[np.ndarray]] = {"media": [], "q025": [], "q975": []}
    if y_eval is not None:
        parts["logp"] = []
    if y is not None:
        parts["escore"] = []
    for start in range(0, len(means), config.predict_chunk):
        stop = min(start + config.predict_chunk, len(means))
        q_x = Normal(means[start:stop], scales[start:stop])
        rows = torch.arange(stop - start)
        pick = None if position is None else torch.as_tensor(position[start:stop], dtype=torch.long)
        draws, function_draws = [], []
        for _ in range(samples):
            f = model.decoder(q_x.sample())
            f_mean, f_std = f.mean.T, f.variance.T.clamp_min(1e-10).sqrt()        # (n, W)
            if pick is not None:
                f_mean, f_std = f_mean[rows, pick], f_std[rows, pick]
            f_draw = f_mean + f_std * torch.randn_like(f_mean)
            function_draws.append(f_draw)
            draws.append(f_draw + sigma * StudentT(nu).sample(f_draw.shape))
        draws = torch.stack(draws)
        low, high = quantiles(draws, (0.025, 0.975))
        parts["media"].append(draws.mean(dim=0).numpy())
        parts["q025"].append(low.numpy())
        parts["q975"].append(high.numpy())
        if y_eval is not None:
            target = torch.as_tensor(np.nan_to_num(y_eval[start:stop]), dtype=torch.float32)
            log_density = StudentT(nu, loc=torch.stack(function_draws), scale=sigma).log_prob(target)
            logp = (torch.logsumexp(log_density, dim=0) - math.log(samples)).numpy()
            parts["logp"].append(np.where(np.isfinite(y_eval[start:stop]), logp, np.nan))
        if y is not None:
            y_c = torch.as_tensor(y[start:stop], dtype=torch.float32)
            mask_c = torch.as_tensor(mask[start:stop], dtype=torch.float32)
            elbo = model.window_elbo(q_x, y_c, mask_c, draws=config.score_samples)
            visible = mask_c.sum(dim=1)
            score = (-elbo / visible.clamp_min(1.0)).numpy()
            parts["escore"].append(np.where(visible.numpy() > 0, score, np.nan))
    return {name: np.concatenate(values) for name, values in parts.items()}
