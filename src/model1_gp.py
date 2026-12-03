"""Model 1: local sparse GP (SVGP) with Student-t noise, one station at a time.

Stage A (``fit_stage_a``): kernel, noise and inducing points fitted on the visible training days.
Stage B (``refit_q``): with the kernel frozen, q(u) and q(tau) are recomputed in closed form on the
visible days of a context window; this is how every block and every forecast origin is predicted.
Anomaly score of a visible day: 1/E[tau] (large when the day is far from the fit).

Importing this module sets torch's default dtype to float64 (the kernels need it).
"""

import math

import gpytorch
import numpy as np
import pandas as pd
import torch
from torch.distributions import Gamma, StudentT, kl_divergence

torch.set_default_dtype(torch.float64)
DAYS = 365.25  # t (days) -> years: the seasonal period becomes 1


def years(t):
    return torch.as_tensor(np.asarray(t, float) / DAYS).reshape(-1, 1)


def make_kernel(short_term=False):
    K = gpytorch.kernels
    periodic = K.PeriodicKernel()
    periodic.period_length = 1.0                       # one year, fixed
    periodic.raw_period_length.requires_grad_(False)
    decay = K.RBFKernel(); decay.lengthscale = 3.0       # how fast the seasonal shape changes
    trend = K.RBFKernel(); trend.lengthscale = 5.0       # slow level changes
    kernel = K.ScaleKernel(periodic * decay) + K.ScaleKernel(trend)
    if short_term:                                       # optional: events of days/weeks
        matern = K.MaternKernel(nu=1.5); matern.lengthscale = 10 / DAYS
        kernel = kernel + K.ScaleKernel(matern)
    return kernel


class SVGP(gpytorch.models.ApproximateGP):

    def __init__(self, Z, kernel):
        q_u = gpytorch.variational.CholeskyVariationalDistribution(Z.size(0))
        strategy = gpytorch.variational.VariationalStrategy(self, Z, q_u, learn_inducing_locations=True)
        super().__init__(strategy)
        self.mean_module = gpytorch.means.ZeroMean()     # y is standardized on the training block
        self.covar_module = kernel

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


def student_t_elbo_terms(y, m, v, log_sigma2, nu):
    """sum_i E_q[log N(y_i | f_i, sigma2/tau_i)], sum_i KL(q(tau_i) || p(tau_i)) and E[tau_i],
    with q(tau_i) at its closed-form optimum Gamma((nu+1)/2, nu/2 + r_i/2)."""
    s2 = log_sigma2.exp()
    r = ((y - m) ** 2 + v) / s2
    a = torch.full_like(y, (nu + 1) / 2)
    b = (nu / 2 + r / 2).detach()
    E_tau, E_logtau = a / b, torch.digamma(a) - b.log()
    ell = -0.5 * torch.log(2 * math.pi * s2) + 0.5 * E_logtau - 0.5 * E_tau * r
    prior = Gamma(torch.full_like(a, nu / 2), torch.full_like(a, nu / 2))
    return ell.sum(), kl_divergence(Gamma(a, b), prior).sum(), E_tau


def fit_stage_a(t_train, y_train, nu, M=128, short_term=False, iters=300, lr=0.01, batch=None, seed=0):
    """Stage A on the visible training days. Returns theta (kernel, inducing points, noise, nu,
    inducing density per year and the loss history)."""
    torch.manual_seed(seed)
    x, y = years(t_train), torch.as_tensor(np.asarray(y_train, float))
    N = len(y)
    Z = torch.linspace(x.min(), x.max(), M).reshape(-1, 1)
    model = SVGP(Z, make_kernel(short_term))
    log_sigma2 = torch.nn.Parameter(torch.tensor(math.log(0.05)))
    opt = torch.optim.Adam([*model.parameters(), log_sigma2], lr=lr)
    model.train()

    history = []
    for _ in range(iters):
        idx = torch.randperm(N)[:batch] if batch else torch.arange(N)
        q_f = model(x[idx])  # q(f_i): mean and variance
        ell, kl_tau, _ = student_t_elbo_terms(y[idx], q_f.mean, q_f.variance, log_sigma2, nu)
        elbo = (N / len(idx)) * (ell - kl_tau) - model.variational_strategy.kl_divergence()
        loss = -elbo / N
        opt.zero_grad(); loss.backward(); opt.step()
        history.append(loss.item())
    span = float(x.max() - x.min())  # years covered by treino

    return {"kernel": model.covar_module, "Z": model.variational_strategy.inducing_points.detach(),
            "sigma2": log_sigma2.exp().item(), "nu": nu, "per_year": M / span, "history": history}


@torch.no_grad()
def refit_q(theta, Z, t, y, n_iter=50, tol=1e-6, jitter=1e-6):
    """Coordinate ascent: q(u) optimal for fixed E[tau] (Gaussian, closed form), then
    q(tau) optimal for fixed q(u) (Gamma, closed form). Only data given here are used."""
    k, s2, nu = theta["kernel"], theta["sigma2"], theta["nu"]
    x, y = years(t), torch.as_tensor(np.asarray(y, float))
    Kmm = k(Z).to_dense() + jitter * torch.eye(len(Z))
    Kmn = k(Z, x).to_dense()
    knn = k(x, diag=True)
    A = torch.cholesky_solve(Kmn, torch.linalg.cholesky(Kmm))      # Kmm^-1 Kmn
    w = torch.ones(len(y))                                         # E[tau_i], start Gaussian

    for _ in range(n_iter):
        lam = w / s2                                               # precision of each day
        B = Kmm + (Kmn * lam) @ Kmn.T
        LB = torch.linalg.cholesky(B + jitter * torch.eye(len(Z)))
        m = Kmm @ torch.cholesky_solve((Kmn * lam) @ y.reshape(-1, 1), LB).squeeze(-1)
        S = Kmm @ torch.cholesky_solve(Kmm, LB)
        mu = A.T @ m
        var = (knn - (Kmn * A).sum(0) + (A * (S @ A)).sum(0)).clamp_min(1e-12)
        r = ((y - mu) ** 2 + var) / s2
        w_new = (nu + 1) / (nu + r)
        done = (w_new - w).abs().max() < tol
        w = w_new
        if done:
            break

    return {"Z": Z, "m": m, "S": S, "Kmm": Kmm, "E_tau": w.numpy(), "t": np.asarray(t)}


@torch.no_grad()
def predict(theta, post, t_star, y_true=None, n_samples=1000, seed=0):
    """Predictive of y at t_star: f ~ q(f*), y = f + sigma * t_nu. Returns mean, 95% interval
    and, if y_true is given (evaluation only), log p(y_true). Both draws use ``seed``."""
    g = torch.Generator().manual_seed(seed)
    k, s2, nu = theta["kernel"], theta["sigma2"], theta["nu"]
    xs = years(t_star)
    Ksm = k(xs, post["Z"]).to_dense()
    A = torch.linalg.solve(post["Kmm"], Ksm.T)                      # Kmm^-1 Kms
    mu = A.T @ post["m"]
    var = (k(xs, diag=True) - (Ksm.T * A).sum(0) + (A * (post["S"] @ A)).sum(0)).clamp_min(1e-12)
    f = mu + var.sqrt() * torch.randn(n_samples, len(mu), generator=g)
    with torch.random.fork_rng():                                   # StudentT has no generator
        torch.manual_seed(seed + 1)
        noise = StudentT(nu).sample((n_samples, len(mu))) * math.sqrt(s2)
    ys = f + noise
    out = {"media": mu.numpy(), "q025": ys.quantile(0.025, 0).numpy(), "q975": ys.quantile(0.975, 0).numpy()}

    if y_true is not None:
        lp = StudentT(nu, loc=f, scale=math.sqrt(s2)).log_prob(torch.as_tensor(y_true))
        out["logp"] = (torch.logsumexp(lp, 0) - math.log(n_samples)).numpy()
    return out


def inducing_grid(t0, t1, per_year):
    """Inducing points spread over [t0, t1] (days) with the same density as in Stage A."""
    n = max(16, int(per_year * (t1 - t0) / DAYS))
    return torch.linspace(t0 / DAYS, t1 / DAYS, n).reshape(-1, 1)


def run_block(theta, s, block, ctx_years=3.0, dias=None):
    """Reconstruction + score for every day of ``block`` of one station (table ``s``).
    Context: visible days from ctx_years before the block up to the END of the block.
    ``dias`` (optional) only restricts which days are returned; the fit uses the whole context."""
    days = s[s["split"] == block]
    t0_block, t1 = days["t"].min(), days["t"].max()

    if block == "treino":
        ctx = days[days["visivel"] == 1]
        Z = theta["Z"]
    else:
        t0 = t0_block - ctx_years * DAYS
        ctx = s[(s["visivel"] == 1) & (s["t"] >= t0) & (s["t"] <= t1)]
        Z = inducing_grid(t0, t1, theta["per_year"])

    post = refit_q(theta, Z, ctx["t"].values, ctx["y"].values)
    if dias is not None:
        days = days[days["t"].isin(dias)]
    hidden = days["escondido_aval"].values == 1
    pred = predict(theta, post, days["t"].values)
    logp = np.full(len(days), np.nan)

    if hidden.any():  # evaluation only: true values of hidden days, never used in the fit
        logp[hidden] = predict(theta, post, days["t"].values[hidden], y_true=days["y"].values[hidden])["logp"]

    escore = pd.Series(1 / post["E_tau"], index=ctx["t"].values)    # 1/E[tau] of each visible day
    return pd.DataFrame({"sensor_id": days["sensor_id"].values, "t": days["t"].values, **pred,
                         "escore": days["t"].map(escore).values, "logp": logp})


def run_forecast(theta, s, alvos_s, ctx_years=3.0):
    """One prediction per (origem, h) in alvos_s (forecast_targets of this station)."""
    rows = []
    for origem, g in alvos_s.groupby("origem"):
        t0 = origem - ctx_years * DAYS
        ctx = s[(s["visivel"] == 1) & (s["t"] >= t0) & (s["t"] <= origem)]   # nothing after the origin
        Z = inducing_grid(t0, origem + g["h"].max(), theta["per_year"])
        post = refit_q(theta, Z, ctx["t"].values, ctx["y"].values)
        pred = predict(theta, post, g["t"].values)
        rows.append(pd.DataFrame({"sensor_id": g["sensor_id"].values, "origem": origem,
                                  "h": g["h"].values, **pred}))
    return pd.concat(rows, ignore_index=True)
