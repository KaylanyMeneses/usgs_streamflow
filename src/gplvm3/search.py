"""Optional multiobjective Bayesian search of (Q, M, window, nu) on the validation block.

Each trial fits Stage A on the training windows and measures, on ``validacao`` only:
- NLPD of the hidden days, imputed from centered windows (the reconstruction as deployed);
- mean interval score of the forecast over the horizons (``forecast_metrics``, y scale).
Candidates form a finite grid: Sobol points start the search, then BoTorch's qLogNEHVI on two GP
surrogates picks the next candidate. The winner follows the group rule (``choose``): lowest NLPD,
ties within 2% broken by the forecast interval score. Trials are appended to a CSV as they finish, so an
interrupted search resumes where it stopped.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..evaluation import forecast_metrics
from .config import FitConfig, SearchConfig
from .data import Grid, read, training_windows
from .forecasting import fit_dynamics, forecast
from .model import fit
from .reconstruction import impute

OBJECTIVES = ["nlpd_validacao", "interval_score_forecast_validacao"]

# BoTorch makes torch look for a C++ compiler; on Windows without one it logs a harmless traceback.
logging.getLogger("torch.utils.cpp_extension").setLevel(logging.ERROR)


def evaluate_candidate(grid: Grid, targets: pd.DataFrame, fit_config: FitConfig,
                       search: SearchConfig, log: Callable[[str], None]) -> dict:
    """Fit on training windows; score hidden validation days and validation forecast."""
    train = training_windows(grid, fit_config.window, fit_config.max_missing)
    model, history = fit(*read(grid, train), fit_config, log=log, log_every=500)
    imputed = impute(model, grid, search.inference, splits=("validacao",))
    hidden_logp = imputed["logp"].dropna()
    validation = targets[targets["split"] == "validacao"]
    prev = forecast(model, fit_dynamics(model, train, grid), grid, validation, search.inference,
                    search.forecast_samples, seed=fit_config.seed)
    metrics = forecast_metrics(targets, prev, split="validacao")
    return {
        "nlpd_validacao": float(-hidden_logp.mean()),
        "interval_score_forecast_validacao": float(metrics["interval_score"].mean()),
        "rmse_forecast_validacao": float(metrics["rmse"].mean()),
        **{f"rmse_h{h}": float(v) for h, v in metrics["rmse"].items()},
        "loss_final": float(np.mean(history[-100:])),
    }


def _candidates(search: SearchConfig) -> pd.DataFrame:
    grid = pd.DataFrame(product(sorted(search.latent_dims), sorted(search.inducing_points),
                                sorted(search.windows), sorted(search.nus)),
                        columns=["latent_dim", "inducing_points", "window", "nu"])
    for column in grid.columns:                     # unit cube coordinates for the surrogates
        low, high = grid[column].min(), grid[column].max()
        grid[f"u_{column}"] = 0.5 if low == high else (grid[column] - low) / (high - low)
    return grid


def _next_candidate(cube: np.ndarray, done: list[int], losses: np.ndarray, seed: int) -> int:
    """qLogNEHVI over the candidates not yet evaluated (objectives turned into utilities)."""
    from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import ModelListGP, SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.sampling.normal import SobolQMCNormalSampler
    from gpytorch.mlls import SumMarginalLogLikelihood

    span = np.ptp(losses, axis=0)
    utility = -(losses - losses.min(axis=0)) / np.where(span > 0, span, 1.0)
    x = torch.as_tensor(cube[done], dtype=torch.double)
    y = torch.as_tensor(utility, dtype=torch.double)
    surrogate = ModelListGP(*[SingleTaskGP(x, y[:, [i]], outcome_transform=Standardize(m=1))
                              for i in range(y.shape[1])])
    fit_gpytorch_mll(SumMarginalLogLikelihood(surrogate.likelihood, surrogate))
    acquisition = qLogNoisyExpectedHypervolumeImprovement(
        model=surrogate, ref_point=(y.min(dim=0).values - 0.1).tolist(), X_baseline=x,
        sampler=SobolQMCNormalSampler(sample_shape=torch.Size([64]), seed=seed), prune_baseline=True)
    pending = np.setdiff1d(np.arange(len(cube)), done)
    with torch.no_grad():
        values = acquisition(torch.as_tensor(cube[pending], dtype=torch.double).unsqueeze(1))
    return int(pending[int(values.argmax())])


def choose(history: pd.DataFrame, tolerance: float = 0.02) -> pd.DataFrame:
    """Group rule, the same for the three models: the lowest validation NLPD wins; trials whose NLPD
    is within ``tolerance`` (relative) of the best are tied, and the lowest forecast interval score
    breaks the tie. The Pareto flag is kept only for the trade-off figure; it does not choose."""
    losses = history[OBJECTIVES].to_numpy(float)
    dominated = [(np.all(losses <= row, axis=1) & np.any(losses < row, axis=1)).any() for row in losses]
    nlpd = history[OBJECTIVES[0]]
    tied = nlpd <= nlpd.min() + tolerance * abs(nlpd.min())
    winner = history[tied].sort_values([OBJECTIVES[1], OBJECTIVES[0]]).index[0]
    return history.assign(pareto=~np.asarray(dominated), empate_nlpd=tied,
                          escolhido=history.index == winner)


def bayesian_search(grid: Grid, targets: pd.DataFrame, base_fit: FitConfig, search: SearchConfig,
                    csv_path: Path, log: Callable[[str], None] = print) -> tuple[FitConfig, pd.DataFrame]:
    """Run (or resume) the search; returns the chosen FitConfig and the trial history."""
    candidates = _candidates(search)
    cube = candidates.filter(like="u_").to_numpy(float)
    names = ["latent_dim", "inducing_points", "window", "nu"]
    history = pd.read_csv(csv_path) if csv_path.is_file() else pd.DataFrame()
    done = ([] if history.empty else
            candidates.reset_index().merge(history[names], on=names)["index"].tolist())
    sobol = torch.quasirandom.SobolEngine(cube.shape[1], scramble=True, seed=search.seed)
    initial_points = sobol.draw(search.initial_trials).numpy()
    start = time.time()
    for trial in range(len(done), search.trials):
        if search.max_minutes and (time.time() - start) / 60 > search.max_minutes:
            log(f"Busca interrompida pelo orçamento de {search.max_minutes} min.")
            break
        if trial < search.initial_trials:          # nearest unused candidate to a Sobol point
            pending = np.setdiff1d(np.arange(len(cube)), done)
            distance = ((cube[pending] - initial_points[trial]) ** 2).sum(axis=1)
            index = int(pending[np.argmin(distance)])
        else:
            index = _next_candidate(cube, done, history[OBJECTIVES].to_numpy(float), search.seed + trial)
        params = {k: (float(v) if k == "nu" else int(v)) for k, v in candidates.loc[index, names].items()}
        log(f"Tentativa {trial + 1}/{search.trials}: {params}")
        trial_start = time.time()
        fit_config = replace(base_fit, iterations=search.fit_iterations, seed=search.seed + trial, **params)
        result = evaluate_candidate(grid, targets, fit_config, search, log)
        row = {"tentativa": trial + 1, **params, **result, "minutos": (time.time() - trial_start) / 60}
        log("  " + " | ".join(f"{k} {row[k]:.4f}" for k in OBJECTIVES) + f" | {row['minutos']:.1f} min")
        history = pd.concat([history, pd.DataFrame([row])], ignore_index=True)
        history.to_csv(csv_path, index=False)
        done.append(index)
    if history.empty:
        raise RuntimeError("Nenhuma tentativa da busca foi concluída.")
    history = choose(history)
    best = history.loc[history["escolhido"]].iloc[0]
    chosen = replace(base_fit, **{k: (float(best[k]) if k == "nu" else int(best[k])) for k in names})
    return chosen, history
