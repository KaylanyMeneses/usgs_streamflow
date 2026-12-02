"""Forecast at each origin, reading only visible days up to the origin.

Two routes, chosen by the horizon h and the window length W:

- h < W, anchored window: the window ends on the target day origem + h; its cells after the origin
  are masked, the code is inferred from the visible days up to the origin and decoded at the last
  position. The decoder acts as a conditional predictor; no dynamics is needed.
- h >= W, latent dynamics (option b): the code of the window ending at the origin is propagated
  k = ceil(h / W) windows ahead with x_{k+1} = A x_k + B s_{k+1} + c + eta, eta ~ N(0, Sigma),
  where s is [sin, cos] of the first day of the next window, and decoded at position (h-1) mod W.
  A, B, c and Sigma come from least squares on consecutive training windows, using their Stage A
  codes (a two-step, linear version of Damianou et al., 2011: it ignores the uncertainty of q(x)).
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
import torch
from torch.distributions import StudentT

from .config import InferenceConfig
from .data import Grid, Windows, anchored_windows, read
from .inference import infer_codes, quantiles
from .model import GPLVM
from .reconstruction import run_windows


def fit_dynamics(model: GPLVM, train: Windows, grid: Grid) -> dict:
    """Linear seasonal dynamics on pairs of consecutive training windows of the same station."""
    means = model.code_mean.detach().numpy().astype(float)
    width = train.width
    consecutive = ((train.station[1:] == train.station[:-1])
                   & (train.start[1:] == train.start[:-1] + width))
    current, following = means[:-1][consecutive], means[1:][consecutive]
    seasonal = grid.seasonal[train.start[1:][consecutive]]
    design = np.column_stack([current, seasonal, np.ones(len(current))])
    if len(design) <= design.shape[1]:
        raise ValueError("Poucos pares de janelas de treino consecutivas para a dinâmica.")
    coefficients, *_ = np.linalg.lstsq(design, following, rcond=None)
    residuals = following - design @ coefficients
    covariance = np.atleast_2d(np.cov(residuals.T)) + 1e-6 * np.eye(means.shape[1])
    r2 = 1 - residuals.var(axis=0) / following.var(axis=0)
    return {"coefficients": coefficients, "covariance": covariance, "pairs": int(len(design)),
            "r2": r2}


@torch.no_grad()
def _decode(model: GPLVM, codes: np.ndarray, position: np.ndarray, config: InferenceConfig,
            seed: int) -> dict[str, np.ndarray]:
    """Predictive summaries at one position per target from code draws of shape (J, n, Q)."""
    torch.manual_seed(seed)
    sigma = model.log_noise.exp().sqrt()
    noise = StudentT(torch.tensor(model.nu))
    draws_n, n, q = codes.shape
    out = {"media": [], "q025": [], "q975": []}
    step = max(1, 4 * config.predict_chunk // draws_n)     # ~4 x predict_chunk decoded points
    for start in range(0, n, step):
        stop = min(start + step, n)
        x = torch.as_tensor(codes[:, start:stop], dtype=torch.float32)
        f = model.decoder(x.reshape(-1, q))                                  # batch (W, J*c)
        pos = torch.as_tensor(position[start:stop], dtype=torch.long)
        columns = torch.arange(stop - start)
        mean = f.mean.reshape(model.width, draws_n, -1)[pos, :, columns].T   # (J, c)
        std = f.variance.reshape(model.width, draws_n, -1)[pos, :, columns].T.clamp_min(1e-10).sqrt()
        y = mean + std * torch.randn_like(mean) + sigma * noise.sample(mean.shape)
        low, high = quantiles(y, (0.025, 0.975))
        out["media"].append(y.mean(dim=0).numpy())
        out["q025"].append(low.numpy())
        out["q975"].append(high.numpy())
    return {name: np.concatenate(values) for name, values in out.items()}


def forecast(model: GPLVM, dynamics: dict, grid: Grid, targets: pd.DataFrame,
             config: InferenceConfig, samples: int, seed: int = 0,
             log: Callable[[str], None] | None = None) -> pd.DataFrame:
    """One row per (sensor_id, origem, h) of ``targets`` (from forecast_targets), in the y scale."""
    keys = targets[["sensor_id", "origem", "h"]].drop_duplicates().reset_index(drop=True)
    index = {sensor: i for i, sensor in enumerate(grid.sensors)}
    station = keys["sensor_id"].astype(str).map(index)
    if station.isna().any():
        raise ValueError("Há estações nos alvos que não estão na grade.")
    station = station.to_numpy(int)
    origin, h = keys["origem"].to_numpy(int), keys["h"].to_numpy(int)
    width = model.width
    media, q025, q975 = (np.full(len(keys), np.nan) for _ in range(3))

    near = h < width
    if near.any():
        windows, position = anchored_windows(grid, station[near], origin[near], h[near], width)
        values = run_windows(model, grid, windows, config, position=position,
                             cut_after=origin[near], log=log, label="forecast (janela ancorada): ")
        media[near], q025[near], q975[near] = values["media"], values["q025"], values["q975"]

    far = ~near
    if far.any():
        pairs = pd.DataFrame({"estacao": station[far], "origem": origin[far]})
        base = pairs.drop_duplicates().reset_index(drop=True)
        base_windows = Windows(base["estacao"].to_numpy(), base["origem"].to_numpy() - width + 1, width)
        y, mask = read(grid, base_windows, cut_after=base["origem"].to_numpy())
        means, scales = infer_codes(model, y, mask, config, log=log, label="forecast (dinâmica): ")
        which = pd.MultiIndex.from_frame(base).get_indexer(pd.MultiIndex.from_frame(pairs))

        rng = np.random.default_rng(seed)
        mean0, scale0 = means.numpy()[which], scales.numpy()[which]
        codes = mean0 + scale0 * rng.standard_normal((samples, *mean0.shape))      # (J, n, Q)
        steps = -(-h[far] // width)
        chol = np.linalg.cholesky(dynamics["covariance"])
        last_day = grid.shape[1] - 1
        current, at_target = codes, np.empty_like(codes)
        for step in range(1, steps.max() + 1):
            next_start = np.minimum(origin[far] + (step - 1) * width + 1, last_day)
            seasonal = np.broadcast_to(grid.seasonal[next_start], (samples, len(next_start), 2))
            design = np.concatenate([current, seasonal, np.ones((*current.shape[:2], 1))], axis=-1)
            current = design @ dynamics["coefficients"] + rng.standard_normal(current.shape) @ chol.T
            at_target[:, steps == step] = current[:, steps == step]
        values = _decode(model, at_target, (h[far] - 1) % width, config, seed)
        media[far], q025[far], q975[far] = values["media"], values["q025"], values["q975"]

    return keys.assign(sensor_id=keys["sensor_id"].astype(str), media=media, q025=q025, q975=q975)
