"""Sparse recurrent Gaussian process with Student-t emissions (Model 2, RGP-t)."""

import math

import gpytorch
import numpy as np
import pandas as pd
import torch
from torch.distributions import Gamma, StudentT, kl_divergence

from .forecast import rgp_forecast_inputs


DTYPE = torch.float64
OUTPUT_COLUMNS = ["sensor_id", "t", "media", "q025", "q975", "escore", "logp"]
FORECAST_COLUMNS = ["sensor_id", "origem", "h", "media", "q025", "q975"]


class LagMean(gpytorch.means.Mean):
    """Persistence mean: the first input coordinate is the previous state."""

    def forward(self, x):
        return x[..., 0]


class GPLayer(gpytorch.models.ApproximateGP):
    """Sparse scalar GP with a persistence mean and an ARD RBF kernel."""

    def __init__(self, inducing_points: torch.Tensor, moment_batch_size: int = 1024):
        if inducing_points.ndim != 2 or inducing_points.size(0) < 1:
            raise ValueError("inducing_points deve ter formato (M, D), com M >= 1.")
        if moment_batch_size < 1:
            raise ValueError("moment_batch_size deve ser >= 1.")
        distribution = gpytorch.variational.CholeskyVariationalDistribution(inducing_points.size(0))
        strategy = gpytorch.variational.VariationalStrategy(
            self, inducing_points, distribution, learn_inducing_locations=True
        )
        super().__init__(strategy)
        self.mean_module = LagMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(ard_num_dims=inducing_points.size(1))
        )
        self.covar_module.outputscale = 0.1
        self.moment_batch_size = moment_batch_size

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))

    def moments(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return marginal means and variances without building one large covariance matrix."""
        shape = x.shape[:-1]
        flat = x.reshape(-1, x.size(-1))
        means, variances = [], []
        for start in range(0, flat.size(0), self.moment_batch_size):
            distribution = self(flat[start:start + self.moment_batch_size])
            means.append(distribution.mean)
            variances.append(distribution.variance)
        if not means:
            empty = x.new_empty(shape)
            return empty, empty
        return torch.cat(means).reshape(shape), torch.cat(variances).reshape(shape)


class RGPt(torch.nn.Module):
    """One transition GP, one Student-t emission GP, and a causal GRU encoder."""

    def __init__(
        self,
        lags: int = 2,
        n_inducing: int = 64,
        hidden: int = 32,
        nu: float = 4.0,
        n_in: int = 4,
        moment_batch_size: int = 1024,
    ):
        super().__init__()
        if lags < 1 or n_inducing < 2 or hidden < 1 or n_in < 1:
            raise ValueError("lags, hidden e n_in devem ser >= 1; n_inducing deve ser >= 2.")
        if nu <= 0 or not math.isfinite(nu):
            raise ValueError("nu deve ser um número finito > 0.")

        self.L = int(lags)
        self.nu = float(nu)
        transition_dim = self.L + 2
        transition_scale = torch.tensor([1.0] * self.L + [0.7, 0.7], dtype=DTYPE)
        transition_inducing = torch.randn(n_inducing, transition_dim, dtype=DTYPE) * transition_scale
        emission_inducing = torch.linspace(-3, 3, max(n_inducing // 2, 1), dtype=DTYPE).reshape(-1, 1)
        self.transition = GPLayer(transition_inducing, moment_batch_size)
        self.emission = GPLayer(emission_inducing, moment_batch_size)
        self.gru = torch.nn.GRU(n_in, hidden, batch_first=True)
        self.head = torch.nn.Linear(hidden, 2)
        self.log_sx2 = torch.nn.Parameter(torch.tensor(math.log(0.05), dtype=DTYPE))
        self.log_sy2 = torch.nn.Parameter(torch.tensor(math.log(0.05), dtype=DTYPE))
        self.to(dtype=DTYPE)

    def encode(self, rnn_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return q(x_t) parameters; the unidirectional GRU only reads through day t."""
        if rnn_in.ndim != 3:
            raise ValueError("rnn_in deve ter formato (S, T, C).")
        hidden, _ = self.gru(rnn_in)
        output = self.head(hidden)
        variance = torch.nn.functional.softplus(output[..., 1]) + 1e-4
        return output[..., 0], variance

    def lagged(self, x: torch.Tensor, seasonal: torch.Tensor) -> torch.Tensor:
        """Build [x_(t-1), ..., x_(t-L), sin_t, cos_t] for t >= L."""
        if x.ndim != 2 or seasonal.shape != (x.size(1), 2):
            raise ValueError("x deve ser (S, T) e seasonal deve ser (T, 2).")
        if x.size(1) <= self.L:
            raise ValueError("A sequência deve conter mais dias que o número de defasagens.")
        length = x.size(1)
        lag_values = [x[:, self.L - k:length - k] for k in range(1, self.L + 1)]
        seasonal_values = seasonal[self.L:].expand(x.size(0), length - self.L, 2)
        return torch.cat([torch.stack(lag_values, dim=-1), seasonal_values], dim=-1)


def student_t_elbo_terms(
    y: torch.Tensor,
    mean: torch.Tensor,
    variance: torch.Tensor,
    log_sigma2: torch.Tensor,
    nu: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expected emission log likelihood, KL for q(tau), and E[tau] per observation."""
    sigma2 = log_sigma2.exp()
    residual = ((y - mean).square() + variance) / sigma2
    shape = torch.full_like(y, (nu + 1) / 2)
    rate = (nu / 2 + residual / 2).detach()
    expected_tau = shape / rate
    expected_log_tau = torch.digamma(shape) - rate.log()
    expected_log_likelihood = (
        -0.5 * torch.log(2 * math.pi * sigma2)
        + 0.5 * expected_log_tau
        - 0.5 * expected_tau * residual
    )
    prior = Gamma(torch.full_like(shape, nu / 2), torch.full_like(shape, nu / 2))
    tau_kl = kl_divergence(Gamma(shape, rate), prior)
    return expected_log_likelihood, tau_kl, expected_tau


def elbo(
    model: RGPt,
    rnn_in: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    seasonal: torch.Tensor,
    n_total: int,
) -> torch.Tensor:
    """One-sample Monte Carlo ELBO for a station minibatch from the training sequence."""
    if rnn_in.ndim != 3 or y.shape != rnn_in.shape[:2] or mask.shape != y.shape:
        raise ValueError("rnn_in, y e mask devem ter formatos (B,T,C), (B,T) e (B,T).")
    if n_total < rnn_in.size(0):
        raise ValueError("n_total não pode ser menor que o tamanho do minibatch.")
    if seasonal.shape != (y.size(1), 2):
        raise ValueError("seasonal deve ter formato (T, 2).")

    mean, variance = model.encode(rnn_in)
    states = mean + variance.sqrt() * torch.randn_like(mean)
    transition_mean, transition_variance = model.transition.moments(model.lagged(states, seasonal))
    sx2 = model.log_sx2.exp()
    next_states = states[:, model.L:]
    transition_terms = -0.5 * (
        math.log(2 * math.pi) + sx2.log()
        + ((next_states - transition_mean).square() + transition_variance) / sx2
    )
    initial_terms = -0.5 * (math.log(2 * math.pi) + states[:, :model.L].square())
    entropy = 0.5 * torch.log(2 * math.pi * math.e * variance)

    emission_mean, emission_variance = model.emission.moments(states.unsqueeze(-1))
    log_likelihood, tau_kl, _ = student_t_elbo_terms(
        y, emission_mean, emission_variance, model.log_sy2, model.nu
    )
    local_terms = (
        transition_terms.sum() + initial_terms.sum() + entropy.sum()
        + ((log_likelihood - tau_kl) * mask).sum()
    )
    inducing_kl = (
        model.transition.variational_strategy.kl_divergence()
        + model.emission.variational_strategy.kl_divergence()
    )
    return (n_total / rnn_in.size(0)) * local_terms - inducing_kl


def _as_tensor(values, device: torch.device) -> torch.Tensor:
    if isinstance(values, np.ndarray) and not values.flags.writeable:
        values = values.copy()
    return torch.as_tensor(values, dtype=DTYPE, device=device)


def _model_device(model: RGPt) -> torch.device:
    return next(model.parameters()).device


def fit_stage_a(
    rgp: dict,
    t_train_end: int,
    lags: int = 2,
    n_inducing: int = 64,
    hidden: int = 32,
    nu: float = 4.0,
    iters: int = 1000,
    lr: float = 0.01,
    batch: int = 16,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> tuple[RGPt, list[float]]:
    """Fit the model using only the training prefix and visible training values."""
    if iters < 1 or lr <= 0 or batch < 1:
        raise ValueError("iters e batch devem ser >= 1; lr deve ser > 0.")
    required = {"rnn_in", "y", "fit_mask", "sazonal", "split"}
    missing = required.difference(rgp)
    if missing:
        raise ValueError(f"Entrada RGP sem campos: {sorted(missing)}")
    n_stations, n_days = rgp["y"].shape
    if not 0 <= t_train_end < n_days or t_train_end + 1 <= lags:
        raise ValueError("t_train_end deve deixar mais dias de treino que lags.")
    if rgp["rnn_in"].shape[:2] != (n_stations, n_days):
        raise ValueError("rnn_in e y não compartilham as dimensões de estações e dias.")
    if np.asarray(rgp["sazonal"]).shape != (n_days, 2):
        raise ValueError("A entrada precisa de sazonalidade com formato (T, 2).")
    if not np.equal(rgp["split"][:t_train_end + 1], "treino").all():
        raise ValueError("O prefixo usado no ajuste contém dias fora do split treino.")

    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA foi solicitada, mas não está disponível.")
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    train_end = t_train_end + 1
    rnn_in = _as_tensor(rgp["rnn_in"][:, :train_end], device)
    y = _as_tensor(rgp["y"][:, :train_end], device)
    mask = _as_tensor(rgp["fit_mask"][:, :train_end], device)
    seasonal = _as_tensor(rgp["sazonal"][:train_end], device)
    n_stations = rnn_in.size(0)
    model = RGPt(
        lags, n_inducing, hidden, nu, n_in=rnn_in.size(-1)
    ).to(device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
    normalization = float(n_stations * train_end)
    history = []
    model.train()
    for iteration in range(iters):
        indices = torch.randperm(n_stations, device=device)[:min(batch, n_stations)]
        loss = -elbo(model, rnn_in[indices], y[indices], mask[indices], seasonal, n_stations)
        loss = loss / normalization
        if not torch.isfinite(loss):
            raise FloatingPointError(f"ELBO não finito na iteração {iteration}: {loss.item()}.")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach().cpu()))
    model.eval()
    return model, history


@torch.no_grad()
def step(
    model: RGPt, history: torch.Tensor, seasonal: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample one latent transition and its GP emission (before Student-t noise)."""
    mean, variance = model.transition.moments(torch.cat([history, seasonal], dim=-1))
    state = (
        mean + variance.sqrt() * torch.randn_like(mean)
        + model.log_sx2.exp().sqrt() * torch.randn_like(mean)
    )
    emission_mean, emission_variance = model.emission.moments(state.unsqueeze(-1))
    emission = emission_mean + emission_variance.sqrt() * torch.randn_like(emission_mean)
    return state, emission


def add_noise(model: RGPt, emission: torch.Tensor) -> torch.Tensor:
    """Sample the Student-t observation noise."""
    scale = model.log_sy2.exp().sqrt()
    degrees_of_freedom = torch.full((), model.nu, dtype=emission.dtype, device=emission.device)
    return emission + scale * StudentT(degrees_of_freedom).sample(emission.shape)


@torch.no_grad()
def propagate(
    model: RGPt,
    x_history: torch.Tensor,
    seasonal_future: torch.Tensor,
    n_steps: int,
) -> torch.Tensor:
    """Free-run latent states and emissions; return y samples as (J, S, n_steps)."""
    if x_history.ndim != 3 or x_history.size(-1) != model.L:
        raise ValueError("x_history deve ter formato (J, S, lags).")
    if seasonal_future.ndim != 2 or seasonal_future.size(1) != 2:
        raise ValueError("seasonal_future deve ter formato (n_steps, 2).")
    if n_steps < 1 or seasonal_future.size(0) < n_steps:
        raise ValueError("seasonal_future deve conter pelo menos n_steps dias.")
    history, samples = x_history, []
    for day in range(n_steps):
        seasonal = seasonal_future[day].expand(*history.shape[:-1], 2)
        state, emission = step(model, history, seasonal)
        samples.append(add_noise(model, emission))
        history = torch.cat([state.unsqueeze(-1), history[..., :-1]], dim=-1)
    return torch.stack(samples, dim=-1)


@torch.no_grad()
def history_samples(
    mean: torch.Tensor, variance: torch.Tensor, t_end: int, lags: int, n_samples: int
) -> torch.Tensor:
    """Draw (J, S, lags) samples in order [x_t, x_(t-1), ..., x_(t-lags+1)]."""
    if mean.shape != variance.shape or mean.ndim != 2:
        raise ValueError("mean e variance devem ter o mesmo formato (S, T).")
    if n_samples < 1 or lags < 1 or not lags - 1 <= t_end < mean.size(1):
        raise ValueError("t_end deve oferecer lags estados e n_samples/lags devem ser positivos.")
    indices = torch.arange(t_end, t_end - lags, -1, device=mean.device)
    selected_mean, selected_variance = mean[:, indices], variance[:, indices]
    return selected_mean + selected_variance.sqrt() * torch.randn(
        n_samples, *selected_mean.shape, dtype=mean.dtype, device=mean.device
    )


@torch.no_grad()
def run_block(
    model: RGPt, rgp: dict, block: str, n_samples: int = 200, chunk: int = 64
) -> pd.DataFrame:
    """Generate causal one-step predictions and anomaly scores for one split."""
    if n_samples < 1 or chunk < 1:
        raise ValueError("n_samples e chunk devem ser >= 1.")
    if block not in set(rgp["split"]):
        raise ValueError(f"Split desconhecido ou vazio: {block!r}.")
    device = _model_device(model)
    days = np.flatnonzero(np.asarray(rgp["split"]) == block)
    days = days[days >= model.L]
    if len(days) == 0:
        raise ValueError(f"O split {block!r} não tem dias após as defasagens do modelo.")
    end = int(days.max())
    mean, variance = model.encode(_as_tensor(rgp["rnn_in"][:, :end + 1], device))
    seasonal = _as_tensor(rgp["sazonal"], device)
    observation_scale = model.log_sy2.exp().sqrt()
    rows = []
    for start in range(0, len(days), chunk):
        day_indices = torch.as_tensor(days[start:start + chunk], device=device)
        lag_indices = day_indices[:, None] - torch.arange(1, model.L + 1, device=device)[None, :]
        state_mean, state_variance = mean[:, lag_indices], variance[:, lag_indices]
        history = state_mean + state_variance.sqrt() * torch.randn(
            n_samples, *state_mean.shape, dtype=mean.dtype, device=device
        )
        seasonal_batch = seasonal[day_indices].expand(n_samples, mean.size(0), -1, -1)
        _, emission = step(model, history, seasonal_batch)
        observations = add_noise(model, emission)

        y_observed = _as_tensor(rgp["y"][:, days[start:start + chunk]], device)
        visible = _as_tensor(rgp["mask"][:, days[start:start + chunk]], device).bool()
        hidden = _as_tensor(rgp["eval_masks"][block][:, days[start:start + chunk]], device).bool()
        residual = ((emission - y_observed.unsqueeze(0)).square()).mean(dim=0) / observation_scale.square()
        score = (model.nu + residual) / (model.nu + 1)

        y_true = _as_tensor(
            np.nan_to_num(rgp["y_true"][:, days[start:start + chunk]], nan=0.0), device
        )
        degrees_of_freedom = torch.full((), model.nu, dtype=emission.dtype, device=device)
        logp_samples = StudentT(
            degrees_of_freedom, loc=emission, scale=observation_scale
        ).log_prob(y_true.unsqueeze(0))
        logp = torch.logsumexp(logp_samples, dim=0) - math.log(n_samples)
        score = torch.where(visible, score, torch.full_like(score, float("nan")))
        logp = torch.where(hidden, logp, torch.full_like(logp, float("nan")))

        for station_index, sensor_id in enumerate(rgp["sensors"]):
            rows.append(pd.DataFrame({
                "sensor_id": sensor_id,
                "t": day_indices.cpu().numpy(),
                "media": observations[:, station_index].mean(dim=0).cpu().numpy(),
                "q025": observations[:, station_index].quantile(0.025, dim=0).cpu().numpy(),
                "q975": observations[:, station_index].quantile(0.975, dim=0).cpu().numpy(),
                "escore": score[station_index].cpu().numpy(),
                "logp": logp[station_index].cpu().numpy(),
            }))
    return pd.concat(rows, ignore_index=True)[OUTPUT_COLUMNS]


@torch.no_grad()
def run_forecast(
    model: RGPt, rgp: dict, targets: pd.DataFrame, n_samples: int = 200
) -> pd.DataFrame:
    """Forecast each origin from a sequence explicitly truncated at that origin."""
    if n_samples < 1:
        raise ValueError("n_samples deve ser >= 1.")
    columns = ["sensor_id", "origem", "h"]
    missing = set(columns).difference(targets.columns)
    if missing:
        raise ValueError(f"Alvos de forecast sem colunas: {sorted(missing)}")
    if targets.empty:
        return pd.DataFrame(columns=FORECAST_COLUMNS)
    if targets.duplicated(columns).any():
        raise ValueError("Há alvos duplicados por (sensor_id, origem, h).")

    device = _model_device(model)
    n_days = rgp["y"].shape[1]
    station_positions = {str(sensor_id): i for i, sensor_id in enumerate(rgp["sensors"])}
    unknown_stations = set(targets["sensor_id"].astype(str)) - set(station_positions)
    if unknown_stations:
        raise ValueError(f"Alvos para estações ausentes na entrada: {sorted(unknown_stations)[:5]}")

    rows = []
    for origin, group in targets.groupby("origem", sort=True):
        origin = int(origin)
        horizons = group["h"].to_numpy(dtype=int)
        if origin < model.L - 1 or origin + int(horizons.max()) >= n_days or (horizons < 1).any():
            raise ValueError(f"Origem/horizonte fora da sequência: origem={origin}, h={horizons}.")
        forecast_input = rgp_forecast_inputs(rgp, origin, horizons)
        encoded_mean, encoded_variance = model.encode(_as_tensor(forecast_input["rnn_in"], device))
        history = history_samples(
            encoded_mean, encoded_variance, origin, model.L, n_samples
        )
        max_horizon = int(horizons.max())
        seasonal_future = _as_tensor(
            rgp["sazonal"][origin + 1:origin + max_horizon + 1], device
        )
        draws = propagate(model, history, seasonal_future, max_horizon)
        station_index = torch.as_tensor(
            group["sensor_id"].astype(str).map(station_positions).to_numpy(copy=True),
            dtype=torch.long,
            device=device,
        )
        horizon_index = torch.as_tensor(horizons - 1, device=device)
        selected = draws[:, station_index, horizon_index]
        rows.append(pd.DataFrame({
            "sensor_id": group["sensor_id"].astype(str).to_numpy(),
            "origem": origin,
            "h": horizons,
            "media": selected.mean(dim=0).cpu().numpy(),
            "q025": selected.quantile(0.025, dim=0).cpu().numpy(),
            "q975": selected.quantile(0.975, dim=0).cpu().numpy(),
        }))
    return pd.concat(rows, ignore_index=True)[FORECAST_COLUMNS]


__all__ = [
    "FORECAST_COLUMNS",
    "OUTPUT_COLUMNS",
    "GPLayer",
    "LagMean",
    "RGPt",
    "add_noise",
    "elbo",
    "fit_stage_a",
    "history_samples",
    "propagate",
    "run_block",
    "run_forecast",
    "step",
    "student_t_elbo_terms",
]
