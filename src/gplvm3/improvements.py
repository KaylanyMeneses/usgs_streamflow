"""Improvements over a finished GPLVM 3 run, kept apart from it.

The official run (``modelo3_gplvm_3/<execucao>``) is only read: model, outputs and calibration. Everything
computed here goes to ``modelo3_gplvm_3_melhorias/<execucao>/``, so the run used in the comparison
between the three models stays unchanged.

1. Detection, per-station threshold: the 99% quantile of each station's scores in ``calibracao`` (one
   threshold per station instead of one for all stations).
2. Forecast, level correction: the anchored window (or the window ending at the origin) also reconstructs
   the last visible day up to the origin; its error (observed - reconstructed) is added to the forecast
   with a weight per horizon chosen on ``validacao``.
3. Forecast h >= W, per-station seasonality: x_{k+1} = A x_k + G_s [1, sin, cos] + eta, with A shared by
   all stations and G_s per station, against the official global dynamics; chosen on ``validacao``.
4. Synthetic anomalies of three kinds with exact labels (one-day spike, level shift over several days,
   stretch replaced by a straight line like the USGS ice estimates), scored by the window score, the
   per-day score and a per-block score (the whole stretch left out).

Plus detection figures of stations chosen by rules stated before looking at them.

The test block was already measured in the official run, so every choice here is made on ``validacao``
and the test is measured once more: declare it as a second look.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import evaluation as ev
from ..config import EXPORT_ROOT
from .config import FitConfig, InferenceConfig
from .data import Grid, Windows, anchored_windows, block_windows, centered_windows, read, training_windows
from .evaluation import _auc
from .forecasting import _decode, fit_dynamics
from .inference import infer_codes, predict
from .model import GPLVM, load_model
from .plots import ALERT, BACKGROUND, HIDDEN, INK, LABEL, MODEL
from .reconstruction import run_windows
from .runs import MODEL_FOLDER, Run

FOLDER = "modelo3_gplvm_3_melhorias"
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
KINDS = {   # name: (kind, days, amplitude in y); days are capped by the window
    "pico de 1 dia (+1)": ("pico", 1, 1.0),
    "pico de 1 dia (+3)": ("pico", 1, 3.0),
    "nível por 7 dias (+0,5)": ("nivel", 7, 0.5),
    "nível por 7 dias (+1)": ("nivel", 7, 1.0),
    "trecho em linha reta, 14 dias": ("reta", 14, 0.0),
}


# ---------------------------------------------------------------- run folder and official run

class ImprovementRun(Run):
    """Folder of the improvements of one official run; the official folder is only read."""

    def __init__(self, base: str, run_id: str) -> None:
        if not isinstance(run_id, str):
            raise TypeError(f"O id da execução precisa estar entre aspas, ex.: EXECUCAO = \"{run_id}\".")
        self.base, self.id = base, run_id
        self.source = EXPORT_ROOT / base / MODEL_FOLDER / run_id
        for name in ("manifesto.json", "hiperparametros.json", "modelo.pt", "resultados.parquet",
                     "calibracao.json", "forecast_bruto.parquet"):
            if not (self.source / name).is_file():
                raise FileNotFoundError(f"A execução oficial {run_id} não tem {name}; rode-a até o fim antes.")
        self.dir = EXPORT_ROOT / base / FOLDER / run_id
        self.figures = self.dir / "figuras"
        self.figures.mkdir(parents=True, exist_ok=True)


@dataclass
class Official:
    model: GPLVM
    train: Windows
    fit: FitConfig
    inference: InferenceConfig
    forecast_samples: int
    out: pd.DataFrame            # resultados.parquet: calibrated output with alerts
    forecast_raw: pd.DataFrame   # forecast_bruto.parquet: before the conformal factors
    calibration: dict


def load_official(run: ImprovementRun, grid: Grid) -> Official:
    """Model, configuration and outputs of the official run (read only)."""
    read_json = lambda name: json.loads((run.source / name).read_text(encoding="utf-8"))
    manifest = read_json("manifesto.json")
    fit = FitConfig(**read_json("hiperparametros.json")["fit"])
    model, _ = load_model(run.source / "modelo.pt")
    train = training_windows(grid, fit.window, fit.max_missing)
    if len(train) != len(model.code_mean):
        raise ValueError("O modelo oficial não corresponde às janelas de treino desta base.")
    return Official(model=model, train=train, fit=fit,
                    inference=InferenceConfig(**manifest["config"]["inference"]),
                    forecast_samples=int(manifest["config"]["forecast_samples"]),
                    out=pd.read_parquet(run.source / "resultados.parquet"),
                    forecast_raw=pd.read_parquet(run.source / "forecast_bruto.parquet"),
                    calibration=read_json("calibracao.json"))


# ---------------------------------------------------------------- 1. per-station threshold

def station_thresholds(serie: pd.DataFrame, out: pd.DataFrame, score: str, quantile: float = 0.99) -> pd.Series:
    """Threshold of each station: quantile of its scores on visible days of ``calibracao``."""
    d = serie.loc[(serie["split"] == "calibracao") & (serie["visivel"] == 1), ["sensor_id", "t"]].merge(
        out[["sensor_id", "t", score]], on=["sensor_id", "t"]).dropna(subset=[score])
    return d.groupby("sensor_id")[score].quantile(quantile).rename("limiar")


def relative_score(out: pd.DataFrame, score: str, thresholds: pd.Series) -> pd.DataFrame:
    """``escore`` = score minus the threshold of its station: above 0 is an alert."""
    return out.assign(escore=out[score] - out["sensor_id"].map(thresholds))


def _alert_table(serie: pd.DataFrame, scored: pd.DataFrame, threshold: float, split: str) -> pd.DataFrame:
    d = serie.loc[(serie["split"] == split) & (serie["visivel"] == 1), ["sensor_id", "t", "anomalia"]].merge(
        scored[["sensor_id", "t", "escore"]], on=["sensor_id", "t"]).dropna(subset=["escore"])
    return d.assign(alerta=d["escore"] > threshold)


def threshold_comparison(serie: pd.DataFrame, out: pd.DataFrame, calibration: dict,
                         splits=("validacao", "teste")) -> pd.DataFrame:
    """Single threshold (official) against one threshold per station, for both scores."""
    rows = []
    for score in ("escore", "escore_dia"):
        if score not in out or score not in calibration["limiares"]:
            continue
        variants = {"único (oficial)": (out.assign(escore=out[score]), calibration["limiares"][score]),
                    "por estação": (relative_score(out, score, station_thresholds(serie, out, score)), 0.0)}
        for variant, (scored, threshold) in variants.items():
            for split in splits:
                d = _alert_table(serie, scored, threshold, split)
                per_station = d.groupby("sensor_id")["alerta"].sum()
                hits = int((d["alerta"] & (d["anomalia"] == 1)).sum())
                alerts, labels = int(d["alerta"].sum()), int(d["anomalia"].sum())
                rows.append({"escore": score, "limiar": variant, "split": split,
                             "auc": _auc(d["anomalia"].to_numpy(), d["escore"].to_numpy()),
                             "alertas": alerts, "acertos": hits,
                             "precisao": hits / alerts if alerts else np.nan,
                             "recall": hits / labels if labels else np.nan,
                             "estacoes_com_alerta": int((per_station > 0).sum()),
                             "alertas_nas_5_estacoes_com_mais": per_station.nlargest(5).sum() / max(alerts, 1)})
    return pd.DataFrame(rows).set_index(["escore", "limiar", "split"])


def plot_alert_concentration(serie: pd.DataFrame, out: pd.DataFrame, calibration: dict,
                             score: str = "escore_dia", split: str = "teste") -> plt.Figure:
    """Alerts per station, stations sorted from most to fewest alerts, for both thresholds."""
    single = _alert_table(serie, out.assign(escore=out[score]), calibration["limiares"][score], split)
    own = _alert_table(serie, relative_score(out, score, station_thresholds(serie, out, score)), 0.0, split)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, d, title in zip(axes, (single, own), ("limiar único (oficial)", "limiar por estação")):
        counts = d.groupby("sensor_id")["alerta"].sum().sort_values(ascending=False)
        ax.bar(np.arange(len(counts)), counts.to_numpy(), color=MODEL, width=1.0)
        ax.set(title=f"{title}: {int(counts.sum())} alertas em {int((counts > 0).sum())} estações",
               xlabel="estações, da que tem mais alertas para a que tem menos", ylabel=f"alertas ({split})")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 2 and 3. forecast

def fit_station_dynamics(model: GPLVM, train: Windows, grid: Grid, min_pairs: int = 10) -> dict:
    """x_{k+1} = A x_k + G_s [1, sin, cos]_{k+1} + eta: A shared, intercept and seasonality per station.

    Exact least squares in two steps (Frisch-Waugh): A from the pairs with each station's intercept and
    seasonality removed, then G_s from what A x_k leaves. Stations with fewer than ``min_pairs`` pairs
    keep the pooled G."""
    means = model.code_mean.detach().numpy().astype(float)
    consecutive = ((train.station[1:] == train.station[:-1])
                   & (train.start[1:] == train.start[:-1] + train.width))
    x, x_next = means[:-1][consecutive], means[1:][consecutive]
    station = train.station[1:][consecutive]
    z = np.column_stack([np.ones(len(x)), grid.seasonal[train.start[1:][consecutive]]])
    stations = np.unique(station)
    x_res, next_res = np.empty_like(x), np.empty_like(x_next)
    for s in stations:
        k = station == s
        for source, target in ((x, x_res), (x_next, next_res)):
            beta, *_ = np.linalg.lstsq(z[k], source[k], rcond=None)
            target[k] = source[k] - z[k] @ beta
    A, *_ = np.linalg.lstsq(x_res, next_res, rcond=None)
    left = x_next - x @ A
    pooled, *_ = np.linalg.lstsq(z, left, rcond=None)
    G = np.repeat(pooled[None], len(grid.sensors), axis=0)
    for s in stations:
        k = station == s
        if k.sum() >= min_pairs:
            G[s], *_ = np.linalg.lstsq(z[k], left[k], rcond=None)
    residuals = left - np.einsum("nk,nkq->nq", z, G[station])
    covariance = np.atleast_2d(np.cov(residuals.T)) + 1e-6 * np.eye(means.shape[1])
    return {"A": A, "G": G, "covariance": covariance, "pairs": int(len(x)),
            "r2": 1 - residuals.var(axis=0) / x_next.var(axis=0)}


def _global_step(dynamics: dict) -> Callable:
    chol = np.linalg.cholesky(dynamics["covariance"])

    def step(current, station, seasonal, rng):
        draws, n, _ = current.shape
        design = np.concatenate([current, np.broadcast_to(seasonal, (draws, n, 2)),
                                 np.ones((draws, n, 1))], axis=-1)
        return design @ dynamics["coefficients"] + rng.standard_normal(current.shape) @ chol.T
    return step


def _station_step(dynamics: dict) -> Callable:
    chol = np.linalg.cholesky(dynamics["covariance"])

    def step(current, station, seasonal, rng):
        z = np.column_stack([np.ones(len(seasonal)), seasonal])
        drift = np.einsum("nk,nkq->nq", z, dynamics["G"][station])
        return current @ dynamics["A"] + drift[None] + rng.standard_normal(current.shape) @ chol.T
    return step


def _last_visible(mask: np.ndarray, upto: np.ndarray) -> np.ndarray:
    """Last visible position <= upto in each window (-1 when there is none)."""
    width = mask.shape[1]
    allowed = (mask > 0) & (np.arange(width)[None, :] <= np.asarray(upto)[:, None])
    last = width - 1 - np.argmax(allowed[:, ::-1], axis=1)
    return np.where(allowed.any(axis=1), last, -1)


def _level_offset(y: np.ndarray, media: np.ndarray, last: np.ndarray) -> np.ndarray:
    """Observed minus reconstructed value on the last visible day (0 when there is none)."""
    rows, pos = np.arange(len(y)), np.maximum(last, 0)
    return np.where(last >= 0, y[rows, pos] - media[rows, pos], 0.0)


def forecast_candidates(model: GPLVM, train: Windows, grid: Grid, targets: pd.DataFrame,
                        config: InferenceConfig, samples: int, seed: int = 0,
                        log: Callable[[str], None] | None = None) -> pd.DataFrame:
    """Raw forecasts (before conformal) of every (sensor_id, origem, h) of ``targets``.

    Same routes as the official forecast, recomputed: ``media``/``q025``/``q975`` (global dynamics for
    h >= W), ``*_estacao`` (per-station dynamics for h >= W, same code draws and same noise) and
    ``ajuste_nivel``: observed minus reconstructed value on the last visible day up to the origin."""
    keys = targets[["sensor_id", "origem", "h"]].drop_duplicates().reset_index(drop=True)
    index = {sensor: i for i, sensor in enumerate(grid.sensors)}
    station = keys["sensor_id"].astype(str).map(index).to_numpy(int)
    origin, h = keys["origem"].to_numpy(int), keys["h"].to_numpy(int)
    width = model.width
    near = h < width
    columns = {c: np.full(len(keys), np.nan) for c in
               ("media", "q025", "q975", "ajuste_nivel", "media_estacao", "q025_estacao", "q975_estacao")}

    if near.any():
        windows, target = anchored_windows(grid, station[near], origin[near], h[near], width)
        y, mask = read(grid, windows, cut_after=origin[near])
        means, scales = infer_codes(model, y, mask, config, log=log, label="forecast (janela ancorada): ")
        pred = predict(model, means, scales, config)
        rows = np.arange(len(windows))
        for c in ("media", "q025", "q975"):
            columns[c][near] = pred[c][rows, target]
        columns["ajuste_nivel"][near] = _level_offset(y, pred["media"], _last_visible(mask, width - 1 - h[near]))

    far = ~near
    if far.any():
        pairs = pd.DataFrame({"estacao": station[far], "origem": origin[far]})
        base = pairs.drop_duplicates().reset_index(drop=True)
        windows = Windows(base["estacao"].to_numpy(), base["origem"].to_numpy() - width + 1, width)
        y, mask = read(grid, windows, cut_after=base["origem"].to_numpy())
        means, scales = infer_codes(model, y, mask, config, log=log, label="forecast (dinâmica): ")
        pred = predict(model, means, scales, config)
        offset = _level_offset(y, pred["media"], _last_visible(mask, np.full(len(base), width - 1)))
        which = pd.MultiIndex.from_frame(base).get_indexer(pd.MultiIndex.from_frame(pairs))
        columns["ajuste_nivel"][far] = offset[which]

        rng = np.random.default_rng(seed)
        mean0, scale0 = means.numpy()[which], scales.numpy()[which]
        codes = mean0 + scale0 * rng.standard_normal((samples, *mean0.shape))
        steps = -(-h[far] // width)
        last_day = grid.shape[1] - 1
        variants = {"": _global_step(fit_dynamics(model, train, grid)),
                    "_estacao": _station_step(fit_station_dynamics(model, train, grid))}
        for suffix, step_fn in variants.items():
            noise = np.random.default_rng(seed + 1)          # the same noise for both dynamics
            current, at_target = codes, np.empty_like(codes)
            for step in range(1, steps.max() + 1):
                next_start = np.minimum(origin[far] + (step - 1) * width + 1, last_day)
                current = step_fn(current, station[far], grid.seasonal[next_start], noise)
                at_target[:, steps == step] = current[:, steps == step]
            values = _decode(model, at_target, (h[far] - 1) % width, config, seed)
            for c in ("media", "q025", "q975"):
                columns[f"{c}{suffix}"][far] = values[c]

    return keys.assign(sensor_id=keys["sensor_id"].astype(str),
                       rota=np.where(near, "janela ancorada", "dinâmica"), **columns)


def forecast_variant(table: pd.DataFrame, weights: dict | None = None, dynamics: str = "global") -> pd.DataFrame:
    """Forecast in the shared format: ``dynamics`` 'global' or 'estacao' for h >= W, and the level
    offset added with ``weights[h]`` (0 when missing). The interval moves with the mean."""
    t = table.copy()
    if dynamics == "estacao":
        far = t["rota"] == "dinâmica"
        for c in ("media", "q025", "q975"):
            t.loc[far, c] = t.loc[far, f"{c}_estacao"]
    shift = t["h"].map(weights or {}).fillna(0.0) * t["ajuste_nivel"].fillna(0.0)
    for c in ("media", "q025", "q975"):
        t[c] = t[c] + shift
    return t[["sensor_id", "origem", "h", "media", "q025", "q975"]]


def choose_forecast(table: pd.DataFrame, targets: pd.DataFrame, weights=WEIGHTS,
                    split: str = "validacao") -> tuple[dict, pd.DataFrame]:
    """Rule stated before: on ``validacao`` only, the dynamics (for the horizons that use it) with the
    lowest RMSE at its best weight, then per horizon the weight with the lowest RMSE."""
    rows = []
    for dynamics in ("global", "estacao"):
        for w in weights:
            prev = forecast_variant(table, {h: w for h in table["h"].unique()}, dynamics)
            for h, m in ev.forecast_metrics(targets, prev, split).iterrows():
                rows.append({"dinamica": dynamics, "peso": w, "h": int(h), "rmse": m["rmse"], "mae": m["mae"]})
    grid_table = pd.DataFrame(rows)
    route = table.groupby("h")["rota"].first()
    far_h = [h for h in route.index if route[h] == "dinâmica"]
    best = lambda dyn, h: grid_table[(grid_table["dinamica"] == dyn) & (grid_table["h"] == h)]["rmse"].min()
    dynamics = (min(("global", "estacao"), key=lambda dyn: sum(best(dyn, h) for h in far_h))
                if far_h else "global")
    chosen = {}
    for h in sorted(grid_table["h"].unique()):
        g = grid_table[(grid_table["dinamica"] == dynamics) & (grid_table["h"] == h)]
        chosen[int(h)] = float(g.loc[g["rmse"].idxmin(), "peso"])
    return {"dinamica": dynamics, "pesos": chosen, "criterio": f"menor RMSE em {split}"}, grid_table


def forecast_report(targets: pd.DataFrame, prevs: dict[str, pd.DataFrame], split: str = "teste",
                    stats: pd.DataFrame | None = None, exclude: list[str] | None = None) -> pd.DataFrame:
    """Each forecast with its own conformal factors per horizon (from calibracao), measured on
    ``split``; ``exclude`` drops stations from the metrics only."""
    goal = targets if not exclude else targets[~targets["sensor_id"].isin(exclude)]
    rows = []
    for name, prev in prevs.items():
        calibrated = ev.apply_forecast_conformal(prev, ev.forecast_conformal_factors(targets, prev))
        rows.append(ev.forecast_metrics(goal, calibrated, split, stats=stats).assign(modelo=name).reset_index())
    columns = ["n", "rmse", "mae", "cobertura_95", "interval_score"]
    return pd.concat(rows).set_index(["h", "modelo"]).sort_index()[columns]


def station_wins(targets: pd.DataFrame, prevs: dict[str, pd.DataFrame], reference: str = "Persistência",
                 split: str = "teste") -> pd.DataFrame:
    """Per horizon: stations where each forecast beats ``reference`` (RMSE per station) and the median gain."""
    goal = targets[(targets["split"] == split) & (targets["avaliar"] == 1)][["sensor_id", "origem", "h", "y"]]

    def rmse(prev):
        d = goal.merge(prev, on=["sensor_id", "origem", "h"]).dropna(subset=["media"])
        return d.assign(e2=(d["y"] - d["media"]) ** 2).groupby(["h", "sensor_id"])["e2"].mean() ** 0.5

    ref = rmse(prevs[reference])
    rows = []
    for name, prev in prevs.items():
        if name == reference:
            continue
        gain = (1 - rmse(prev) / ref).dropna()
        for h, g in gain.groupby(level="h"):
            rows.append({"h": h, "modelo": name, "estacoes": len(g), f"vence_{reference.lower()}": int((g > 0).sum()),
                         "ganho_mediano": float(g.median())})
    return pd.DataFrame(rows).set_index(["h", "modelo"])


# ---------------------------------------------------------------- 4. synthetic anomalies

def synthetic_anomalies(model: GPLVM, grid: Grid, serie: pd.DataFrame, config: InferenceConfig,
                        kinds: dict = KINDS, n_windows: int = 1000, loo_iterations: int = 80,
                        split: str = "teste", min_visible: float = 0.8, seed: int = 42,
                        log: Callable[[str], None] | None = None) -> pd.DataFrame:
    """Exact-label test with several kinds of anomaly, on unlabeled block windows of ``split`` with at
    least ``min_visible`` visible days. Half of the windows get the anomaly on a fully visible stretch;
    the other half are controls with a stretch of the same length left untouched.

    Scores (AUC of modified against controls):
    - window: -L_n / visible cells of the window, as in the official run;
    - day: the middle day of the stretch left out, -log p(value | rest of the window);
    - block: the whole stretch left out, mean of -log p over its days (catches anomalies that last
      several days, whose neighbours are also changed).
    The ``reta`` kind replaces the stretch by the straight line between the days around it, which is how
    the USGS fills values under ice: it tests whether the scores see a stretch that is too regular."""
    width = model.width
    windows, owner = block_windows(grid, split, width)
    labels = serie.pivot(index="sensor_id", columns="t", values="anomalia").loc[grid.sensors].to_numpy()
    y_all, mask_all = read(grid, windows)
    labeled = np.nan_to_num(labels[windows.station[:, None], windows.days()]).max(axis=1) > 0
    pool = np.flatnonzero(owner.all(axis=1) & (mask_all.mean(axis=1) >= min_visible) & ~labeled)
    hidden_cum = np.concatenate([np.zeros((len(pool), 1)), np.cumsum(mask_all[pool] == 0, axis=1)], axis=1)
    rng = np.random.default_rng(seed)
    rows = []
    for name, (kind, days, amplitude) in kinds.items():
        length = min(days, width - 2)
        first, last = (1, width - 1 - length) if kind == "reta" else (0, width - length)
        starts = np.arange(first, last + 1)
        lo = starts - (1 if kind == "reta" else 0)
        hi = starts + length + (1 if kind == "reta" else 0)
        valid = (hidden_cum[:, hi] - hidden_cum[:, lo]) == 0                       # (pool, starts)
        usable = np.flatnonzero(valid.any(axis=1))
        chosen = rng.permutation(usable)[:n_windows]
        start = np.array([rng.choice(starts[valid[i]]) for i in chosen])
        rows_idx = pool[chosen]
        y, mask = y_all[rows_idx].copy(), mask_all[rows_idx]
        n = len(rows_idx)
        modified = np.zeros(n, dtype=int)
        modified[: n // 2] = 1
        r = np.arange(n)
        cells = start[:, None] + np.arange(length)
        stretch = np.zeros_like(mask, dtype=bool)
        stretch[r[:, None], cells] = True
        m = modified == 1
        if kind == "reta":
            left, right = y[r, start - 1], y[r, start + length]
            line = left[:, None] + (right - left)[:, None] * (np.arange(1, length + 1) / (length + 1))[None]
            y[r[m, None], cells[m]] = line[m]
        else:
            y[r[m, None], cells[m]] += amplitude
        middle = start + length // 2
        if log:
            log(f"  {name}: {n} janelas ({int(m.sum())} modificadas)")

        means, scales = infer_codes(model, y, mask, config)
        window_score = predict(model, means, scales, config, y=y, mask=mask, samples=8)["escore"]

        day_mask = mask.copy()
        day_mask[r, middle] = 0.0
        means, scales = infer_codes(model, np.where(day_mask > 0, y, 0.0), day_mask, config, iterations=loo_iterations)
        day_score = -predict(model, means, scales, config, position=middle, y_eval=y[r, middle], samples=32)["logp"]

        block_mask = np.where(stretch, 0.0, mask)
        means, scales = infer_codes(model, np.where(block_mask > 0, y, 0.0), block_mask, config, iterations=loo_iterations)
        logp = predict(model, means, scales, config, y_eval=np.where(stretch, y, np.nan), samples=32)["logp"]
        block_score = -np.nanmean(np.where(stretch, logp, np.nan), axis=1)

        rows.append({"tipo": name, "dias": length, "amplitude": amplitude, "janelas": n, "modificadas": int(m.sum()),
                     "auc_escore_janela": _auc(modified, window_score),
                     "auc_escore_dia": _auc(modified, day_score),
                     "auc_escore_bloco": _auc(modified, block_score)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- detection figures (official run)

def spike_example(model: GPLVM, grid: Grid, serie: pd.DataFrame, config: InferenceConfig, sensor: str,
                  amplitude: float = 1.0, split: str = "teste", half_span: int = 20,
                  iterations: int = 80, samples: int = 32) -> pd.DataFrame:
    """Insert +``amplitude`` (y scale) on one day of ``sensor`` and compute the per-day score of the
    days around it, with and without the spike. The day is fixed by a rule that does not look at any
    score: the visible day closest to the middle of the block with no USGS label within one window on
    each side and at least 80% of those days visible."""
    s = grid.sensors.index(sensor)
    width = model.width
    b0, b1 = grid.blocks[split]
    labels = serie[serie["sensor_id"] == sensor].sort_values("t")["anomalia"].to_numpy()
    middle = (b0 + b1) // 2
    day = next(d for d in sorted(range(b0 + width, b1 - width + 1), key=lambda d: abs(d - middle))
               if grid.mask[s, d] > 0 and labels[d - width:d + width + 1].max() == 0
               and grid.mask[s, d - width:d + width + 1].mean() >= 0.8)
    Y, y_true = grid.Y.copy(), grid.y_true.copy()
    Y[s, day] += amplitude
    y_true[s, day] += amplitude
    spiked = replace(grid, Y=Y, y_true=y_true)
    days = np.arange(day - half_span, day + half_span + 1)
    days = days[grid.mask[s, days] > 0]
    result = {}
    for name, g in (("original", grid), ("com_pico", spiked)):
        windows, position = centered_windows(g, np.full(len(days), s), days, width)
        v = run_windows(model, g, windows, config, position=position, drop=position, evaluate="target",
                        iterations=iterations, samples=samples)
        result[name] = v
    return pd.DataFrame({
        "t": days, "data": grid.dates[days], "y": grid.y_true[s, days], "y_com_pico": y_true[s, days],
        "pico": days == day, "media": result["com_pico"]["media"], "q025": result["com_pico"]["q025"],
        "q975": result["com_pico"]["q975"], "escore_dia_original": -result["original"]["logp"],
        "escore_dia_com_pico": -result["com_pico"]["logp"]})


def plot_spike_example(table: pd.DataFrame, sensor: str, amplitude: float, thresholds: dict) -> plt.Figure:
    """Top: the series with the inserted spike and the model's prediction of each day from its
    neighbours (day left out). Bottom: per-day score with and without the spike and the thresholds."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.6]})
    ax1.fill_between(table["data"], table["q025"], table["q975"], color=MODEL, alpha=0.18, linewidth=0,
                     label="previsão do dia a partir dos vizinhos (95%)")
    ax1.plot(table["data"], table["media"], color=MODEL, linewidth=1.0)
    ax1.plot(table["data"], table["y"], color=INK, linewidth=1.0, marker="o", markersize=3, label="observado")
    spike = table[table["pico"]]
    ax1.scatter(spike["data"], spike["y_com_pico"], s=70, color=HIDDEN, zorder=5,
                label=f"dia com pico inserido (+{amplitude:g} em y)")
    ax1.set(title=f"Pico sintético | {sensor}", ylabel="y (log1p padronizado)")
    ax1.legend(fontsize=8, loc="upper left")
    ax2.plot(table["data"], table["escore_dia_original"], color=BACKGROUND, linewidth=1.4, label="escore por dia, sem o pico")
    ax2.plot(table["data"], table["escore_dia_com_pico"], color=MODEL, linewidth=1.4, label="escore por dia, com o pico")
    for (name, value), style in zip(thresholds.items(), ("--", ":")):
        ax2.axhline(value, color=ALERT, linestyle=style, linewidth=1.2, label=name)
    ax2.set(ylabel="escore por dia")
    ax2.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def flood_station(serie: pd.DataFrame, split: str = "teste") -> tuple[str, pd.Timestamp, pd.Timestamp]:
    """First station (by sensor_id) with a visible FLOOD label in ``split``, and its labeled period.
    The rule looks at the label type, not at any score."""
    d = serie[(serie["split"] == split) & (serie["visivel"] == 1)
              & serie["qualificador"].astype(str).str.upper().str.contains("FLOOD")]
    if d.empty:
        raise ValueError(f"Nenhum dia com rótulo FLOOD visível em {split}.")
    sensor = sorted(d["sensor_id"].unique())[0]
    days = d[d["sensor_id"] == sensor]["data"]
    return sensor, days.min(), days.max()


def most_alerted_station(serie: pd.DataFrame, out: pd.DataFrame, alert: str = "alerta_dia",
                         split: str = "teste") -> pd.Series:
    """Alerts per station in ``split``, most first (rule based on the model output: declare it)."""
    d = serie.loc[serie["split"] == split, ["sensor_id", "t"]].merge(out[["sensor_id", "t", alert]], on=["sensor_id", "t"])
    return d.groupby("sensor_id")[alert].sum().sort_values(ascending=False)


def plot_detection_zoom(serie: pd.DataFrame, out: pd.DataFrame, sensor: str, start, end, threshold: float,
                        score: str = "escore_dia", alert: str = "alerta_dia", title: str = "") -> plt.Figure:
    """One station between two dates: flow, USGS labels and model alerts; the score below."""
    d = serie.loc[(serie["sensor_id"] == sensor) & serie["data"].between(start, end),
                  ["t", "data", "y", "y_bruto", "visivel", "anomalia", "qualificador"]].merge(
        out.loc[out["sensor_id"] == sensor, ["t", score, alert]], on="t", how="left")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.6]})
    ax1.plot(d["data"], d["y"].where(d["visivel"] == 1), color=INK, linewidth=1.0, marker="o", markersize=2.5,
             label="observado")
    labeled = d[d["anomalia"] == 1]
    ax1.scatter(labeled["data"], labeled["y"], s=46, marker="s", facecolor="none", edgecolor=LABEL, linewidth=1.3,
                zorder=3, label=f"rótulo de problema USGS ({len(labeled)})")
    flagged = d[d[alert] == 1]
    ax1.scatter(flagged["data"], flagged["y"], s=40, marker="X", color=ALERT, zorder=4,
                label=f"alerta do modelo ({len(flagged)})")
    ax1.set(title=title or f"Detecção | {sensor}", ylabel="y (log1p padronizado)")
    ax1.legend(fontsize=8, loc="upper right")
    ax2.plot(d["data"], d[score], color=MODEL, linewidth=1.2)
    ax2.axhline(threshold, color=ALERT, linestyle="--", linewidth=1.2, label="limiar (calibração)")
    ax2.set(ylabel=score)
    ax2.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


__all__ = ["FOLDER", "ImprovementRun", "KINDS", "Official", "choose_forecast", "fit_station_dynamics",
           "flood_station", "forecast_candidates", "forecast_report", "forecast_variant", "load_official",
           "most_alerted_station", "plot_alert_concentration", "plot_detection_zoom", "plot_spike_example",
           "relative_score", "spike_example", "station_thresholds", "station_wins", "synthetic_anomalies",
           "threshold_comparison"]
