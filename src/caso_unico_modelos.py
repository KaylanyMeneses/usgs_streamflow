"""The three models in the common format of the case study (src/caso_unico.py).

Each model provides the same three functions:

    ajustar(serie_est, hiper, iters)                  -> dict with the fitted model and "history" (training loss)
    reconstruir(modelo, serie_est, bloco, dias=None)  -> out  (sensor_id, t, media, q025, q975, escore, logp)
    prever(modelo, serie_est, alvos)                  -> prev (sensor_id, origem, h, media, q025, q975)

``dias`` only restricts which days are returned; each model's inference keeps using what it
normally uses. The model code itself is untouched (src/model1_gp.py, src/model2_rgp.py,
src/gplvm3/); this file only adapts inputs and outputs. Imports are inside the functions because
Model 1 sets torch's default dtype to float64 and the GPLVM works in float32.
"""

import functools

import numpy as np
import pandas as pd
import torch

from .caso_unico import SEMENTE, treino_visivel

COLUNAS_OUT = ["sensor_id", "t", "media", "q025", "q975", "escore", "logp"]
COLUNAS_PREV = ["sensor_id", "origem", "h", "media", "q025", "q975"]


def _filtrar(out, dias):
    return out if dias is None else out[out["t"].isin(dias)].reset_index(drop=True)


def _com_dtype(dtype):
    """Run the function with torch's default dtype set to ``dtype`` (Models 1 and 2 use float64,
    the GPLVM float32), so the three can share one process."""
    def deco(f):
        @functools.wraps(f)
        def g(*args, **kwargs):
            antes = torch.get_default_dtype()
            torch.set_default_dtype(dtype)
            try:
                return f(*args, **kwargs)
            finally:
                torch.set_default_dtype(antes)
        return g
    return deco


_f64, _f32 = _com_dtype(torch.float64), _com_dtype(torch.float32)


# ---------------------------------------------------------------- Model 1: GP Student-t
@_f64
def m1_ajustar(serie_est, hiper, iters):
    """Stage A on the visible training days (minibatch of 512 days)."""
    from . import model1_gp as m1
    tr = treino_visivel(serie_est)
    return m1.fit_stage_a(tr["t"].to_numpy(copy=True), tr["y"].to_numpy(copy=True), nu=float(hiper["nu"]), M=int(hiper["M"]),
                          short_term=bool(hiper["curto"]), iters=iters, batch=512, seed=SEMENTE)


@_f64
def m1_reconstruir(theta, serie_est, bloco, dias=None):
    """Stage B on the visible days from 3 years before the block to its end; escore = 1/E[tau],
    with the day inside the fit."""
    from . import model1_gp as m1
    return m1.run_block(theta, serie_est, bloco, dias=dias)[COLUNAS_OUT]


@_f64
def m1_prever(theta, serie_est, alvos):
    """At each origin, Stage B on the visible days of the 3 years up to the origin."""
    from . import model1_gp as m1
    return m1.run_forecast(theta, serie_est, alvos)[COLUNAS_PREV]


# ---------------------------------------------------------------- Model 2: RGP-t
M2_HIDDEN = 32      # GRU size, fixed
M2_AMOSTRAS = 200   # Monte Carlo draws of the predictive


def m2_entrada(serie_est):
    """The RGP input built from the serie itself (same arrays as notebook 05 writes)."""
    from .model_inputs import add_seasonal_channels, rgp_inputs
    return add_seasonal_channels(rgp_inputs(serie_est), serie_est)


@_f64
def m2_ajustar(serie_est, hiper, iters):
    """Stage A on the training prefix (one station: every iteration uses the whole sequence)."""
    from . import model2_rgp as m2
    rgp = m2_entrada(serie_est)
    t_end = int(np.flatnonzero(rgp["split"] == "treino").max())
    modelo, history = m2.fit_stage_a(rgp, t_end, lags=int(hiper["lags"]), n_inducing=int(hiper["M"]),
                                     hidden=M2_HIDDEN, nu=float(hiper["nu"]), iters=iters, batch=1,
                                     seed=SEMENTE)
    return {"modelo": modelo, "history": history}


@_f64
def m2_reconstruir(m, serie_est, bloco, dias=None):
    """Causal one-step prediction of each day; escore = 1/E[tau] against that prediction (the day
    itself is not used to predict it)."""
    from . import model2_rgp as m2
    torch.manual_seed(SEMENTE)
    out = m2.run_block(m["modelo"], m2_entrada(serie_est), bloco, n_samples=M2_AMOSTRAS)
    return _filtrar(out, dias)[COLUNAS_OUT]


@_f64
@torch.no_grad()
def m2_prever(m, serie_est, alvos):
    """Same computation as model2_rgp.run_forecast, but the GRU encodes the whole series once
    instead of once per origin. The GRU is causal (checked in notebook 10: the state at the origin
    is the same with the series cut at the origin), so nothing after the origin is used."""
    from . import model2_rgp as m2
    modelo = m["modelo"]
    rgp = m2_entrada(serie_est)
    torch.manual_seed(SEMENTE)
    mean, var = modelo.encode(torch.as_tensor(rgp["rnn_in"], dtype=m2.DTYPE))
    sazonal = torch.as_tensor(rgp["sazonal"], dtype=m2.DTYPE)
    rows = []
    for origem, g in alvos.groupby("origem", sort=True):
        origem, h = int(origem), g["h"].to_numpy(int)
        hist = m2.history_samples(mean, var, origem, modelo.L, M2_AMOSTRAS)
        draws = m2.propagate(modelo, hist, sazonal[origem + 1: origem + h.max() + 1], int(h.max()))
        sel = draws[:, 0, torch.as_tensor(h - 1)]
        rows.append(pd.DataFrame({"sensor_id": g["sensor_id"].astype(str).to_numpy(), "origem": origem, "h": h,
                                  "media": sel.mean(dim=0).numpy(), "q025": sel.quantile(0.025, dim=0).numpy(),
                                  "q975": sel.quantile(0.975, dim=0).numpy()}))
    return pd.concat(rows, ignore_index=True)[COLUNAS_PREV]


# ---------------------------------------------------------------- Model 3: Bayesian GPLVM
def m3_inferencia():
    """Inference budget of the GPLVM (her defaults): 200 code iterations, 100 predictive draws;
    per-day score with 80 iterations and 32 draws."""
    from .gplvm3.config import InferenceConfig
    return InferenceConfig(), 80, 32


@_f32
def m3_ajustar(serie_est, hiper, iters):
    """Stage A on the training windows of width W (non-overlapping, at most 50% invisible)."""
    from .gplvm3.config import FitConfig
    from .gplvm3.data import build_grid, read, training_windows
    from .gplvm3.forecasting import fit_dynamics
    from .gplvm3.model import fit
    grid = build_grid(serie_est)
    cfg = FitConfig(latent_dim=int(hiper["Q"]), inducing_points=int(hiper["M"]), window=int(hiper["W"]),
                    nu=float(hiper["nu"]), iterations=iters, seed=SEMENTE)
    train = training_windows(grid, cfg.window, cfg.max_missing)
    torch.manual_seed(SEMENTE)
    modelo, history = fit(*read(grid, train), cfg, log=lambda *a: None)
    return {"modelo": modelo, "train": train, "dinamica": fit_dynamics(modelo, train, grid),
            "history": history, "config": cfg}


@_f32
def m3_escore_dia(modelo, grid, dias):
    """-log p(y_t | other visible days of its centered window), as gplvm3.reconstruction.day_scores,
    for the given days."""
    from .gplvm3.data import centered_windows
    from .gplvm3.reconstruction import run_windows
    infer, iters, amostras = m3_inferencia()
    dias = np.asarray(dias, int)
    if len(dias) == 0:
        return pd.DataFrame({"t": dias, "escore": np.array([], float)})
    janelas, pos = centered_windows(grid, np.zeros(len(dias), int), dias, modelo.width)
    v = run_windows(modelo, grid, janelas, infer, position=pos, drop=pos, evaluate="target",
                    iterations=iters, samples=amostras)
    return pd.DataFrame({"t": dias, "escore": -v["logp"]})


@_f32
def m3_reconstruir(m, serie_est, bloco, dias=None):
    """Block windows reconstruct the visible days; days without a visible value are imputed from a
    window centered on them (both sides of the gap); escore = per-day score, with the day removed
    from its centered window."""
    from .gplvm3.data import build_grid
    from .gplvm3.reconstruction import assemble, impute, score_block
    infer, _, _ = m3_inferencia()
    grid = build_grid(serie_est)
    torch.manual_seed(SEMENTE)
    blocos = score_block(m["modelo"], grid, bloco, infer, train=m["train"])
    imput = impute(m["modelo"], grid, infer, splits=(bloco,))
    todos = pd.DataFrame({"estacao": 0, "t": np.arange(grid.shape[1])})
    out = assemble(grid, todos.merge(blocos, on=["estacao", "t"], how="left"), imput)
    b0, b1 = grid.blocks[bloco]
    out = out[(out["t"] >= b0) & (out["t"] <= b1)].drop(columns="escore")
    vis = serie_est.loc[(serie_est["split"] == bloco) & (serie_est["visivel"] == 1), "t"].to_numpy()
    alvo = vis if dias is None else np.intersect1d(vis, dias)
    out = out.merge(m3_escore_dia(m["modelo"], grid, alvo), on="t", how="left")
    return _filtrar(out, dias)[COLUNAS_OUT]


@_f32
def m3_prever(m, serie_est, alvos):
    """h < W: window ending on the target day, cells after the origin masked; h >= W: linear
    dynamics of the codes from the window ending at the origin."""
    from .gplvm3.data import build_grid
    from .gplvm3.forecasting import forecast
    infer, _, _ = m3_inferencia()
    p = forecast(m["modelo"], m["dinamica"], build_grid(serie_est), alvos, infer, infer.samples, seed=SEMENTE)
    return p[COLUNAS_PREV]


MODELOS = {
    "modelo1_gp": (m1_ajustar, m1_reconstruir, m1_prever),
    "modelo2_rgp": (m2_ajustar, m2_reconstruir, m2_prever),
    "modelo3_gplvm": (m3_ajustar, m3_reconstruir, m3_prever),
}
