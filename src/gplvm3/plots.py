"""Static figures of a GPLVM 3 run (matplotlib). Few stations per figure, to stay light.

Fixed colors: observed = near black, model = blue, hidden day = orange, USGS label = violet,
model alert = green, so every role differs by color and not only by marker shape.
"""

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
MODEL, HIDDEN, LABEL, ALERT, BACKGROUND = "#257de0", "#f47230", "#6a4ce2", "#008a17", "#c8c8c8"
SERIES = {"GPLVM 3": MODEL, "Persistência": "#f47230", "Climatologia": "#00b894"}
SPLIT_COLORS = {"treino": "#257de0", "validacao": "#f47230", "calibracao": "#00b894", "teste": "#f2a600"}
SEQUENTIAL = mcolors.LinearSegmentedColormap.from_list("azul", ["#cfe3fb", "#257de0", "#0b2f66"])


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": INK_2,
        "ytick.color": INK_2, "lines.linewidth": 1.6, "legend.frameon": False,
    })


def _station_split(serie: pd.DataFrame, out: pd.DataFrame, sensor: str, split: str) -> pd.DataFrame:
    columns = ["t", "data", "y", "visivel", "escondido_aval", "anomalia"]
    return serie.loc[(serie["sensor_id"] == sensor) & (serie["split"] == split), columns].merge(
        out.loc[out["sensor_id"] == sensor].drop(columns="sensor_id"), on="t", how="left")


# ---------------------------------------------------------------- training

def training(history: list[float], lengthscales: np.ndarray) -> plt.Figure:
    """Stage A loss and ARD lengthscales (a long lengthscale = latent dimension barely used)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.2), gridspec_kw={"width_ratios": [3, 1]})
    loss = pd.Series(history)
    ax1.plot(loss.index, loss, color=MODEL, alpha=0.25, linewidth=0.8)
    ax1.plot(loss.index, loss.rolling(100, min_periods=1).mean(), color=MODEL)
    ax1.set(title="Etapa A: -ELBO por célula visível", xlabel="iteração", ylabel="-ELBO / célula")
    ax2.bar([f"x{i + 1}" for i in range(len(lengthscales))], lengthscales, color=MODEL, width=0.5)
    ax2.set(title="Comprimentos ARD", ylabel="escala")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- one station, three tasks

def station_imputation(serie: pd.DataFrame, out: pd.DataFrame, sensor: str,
                       split: str = "teste") -> plt.Figure:
    """Imputation: true value of each hidden day against the model's prediction and 95% interval."""
    d = _station_split(serie, out, sensor, split)
    hidden = d[d["escondido_aval"] == 1]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(d["data"], d["y"].where(d["visivel"] == 1), color=INK, linewidth=0.9, label="observado (visível)")
    ax.errorbar(hidden["data"], hidden["media"],
                yerr=[hidden["media"] - hidden["q025"], hidden["q975"] - hidden["media"]],
                fmt="o", markersize=4, color=MODEL, ecolor=MODEL, elinewidth=1, capsize=0, alpha=0.8,
                label="previsão do modelo e intervalo de 95%")
    ax.scatter(hidden["data"], hidden["y"], s=22, color=HIDDEN, zorder=4, label="valor real do dia escondido")
    ax.set(title=f"Imputação | {sensor} | {split} ({len(hidden)} dias escondidos)",
           ylabel="y (log1p padronizado)")
    ax.legend(ncol=3, fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def station_detection(serie: pd.DataFrame, out: pd.DataFrame, sensor: str, threshold: float,
                      split: str = "teste", score: str = "escore") -> plt.Figure:
    """Detection: USGS labels and model alerts on the series; the score and its threshold below."""
    d = _station_split(serie, out, sensor, split)
    alert = "alerta" if score == "escore" else "alerta_dia"
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1.4]})
    ax1.plot(d["data"], d["y"].where(d["visivel"] == 1), color=INK, linewidth=0.9, label="observado")
    labeled = d[d["anomalia"] == 1]
    ax1.scatter(labeled["data"], labeled["y"], s=28, marker="s", color=LABEL, alpha=0.7, zorder=3,
                label=f"rótulo de problema USGS ({len(labeled)})")
    flagged = d[d[alert] == 1] if alert in d else d.iloc[:0]
    ax1.scatter(flagged["data"], flagged["y"], s=40, marker="X", color=ALERT, zorder=4,
                label=f"alerta do modelo ({len(flagged)})")
    ax1.set(title=f"Detecção | {sensor} | {split}", ylabel="y (log1p padronizado)")
    ax1.legend(ncol=3, fontsize=8, loc="upper left")
    ax2.plot(d["data"], d[score], color=MODEL, linewidth=1.0)
    ax2.axhline(threshold, color=ALERT, linestyle="--", linewidth=1.2, label="limiar (calibração)")
    ax2.set(ylabel=score)
    ax2.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def station_forecast(serie: pd.DataFrame, targets: pd.DataFrame, forecasts: dict[str, pd.DataFrame],
                     sensor: str, split: str = "teste", models=("GPLVM 3", "Persistência")) -> plt.Figure:
    """Forecast: one panel per horizon; each point is a target day (origin + h)."""
    context = serie[(serie["sensor_id"] == sensor) & (serie["split"] == split)]
    goal = targets[(targets["sensor_id"] == sensor) & (targets["split"] == split)]
    horizons = sorted(goal["h"].unique())
    fig, axes = plt.subplots(len(horizons), 1, figsize=(12, 2.6 * len(horizons)), sharex=True, squeeze=False)
    for ax, h in zip(axes[:, 0], horizons):
        g = goal[goal["h"] == h]
        ax.plot(context["data"], context["y"].where(context["visivel"] == 1), color=BACKGROUND,
                linewidth=0.9, label="observado")
        for offset, name in zip((-1.5, 1.5), models):
            p = g.merge(forecasts[name], on=["sensor_id", "origem", "h"])
            dates = p["data"] + pd.to_timedelta(offset, unit="D")
            ax.errorbar(dates, p["media"], yerr=[p["media"] - p["q025"], p["q975"] - p["media"]],
                        fmt="o", markersize=4, color=SERIES[name], elinewidth=1, capsize=0,
                        alpha=0.85, label=f"{name} (95%)")
        ax.scatter(g["data"], g["y"], s=16, color=INK, zorder=4, label="valor real no alvo")
        ax.set(ylabel=f"h = {h} dias")
    axes[0, 0].set_title(f"Forecast | {sensor} | {split}")
    axes[0, 0].legend(ncol=4, fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- one station, whole period

def _shade_splits(ax, days: pd.DataFrame) -> None:
    """Light band and name of each block (treino, validacao, calibracao, teste)."""
    for split, g in days.groupby("split", sort=False):
        start, end = g["data"].min(), g["data"].max()
        ax.axvspan(start, end, color=SPLIT_COLORS[split], alpha=0.07, linewidth=0)
        ax.text(start + (end - start) / 2, 1.0, split, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=8, color=INK_2)


def timeline_reconstruction(serie: pd.DataFrame, out: pd.DataFrame, sensor: str) -> plt.Figure:
    """Whole period: observed against the model's mean and 95% interval on every day; on hidden
    days (validacao, calibracao, teste) the true value against the imputed one."""
    d = serie.loc[serie["sensor_id"] == sensor, ["t", "data", "split", "y", "visivel", "escondido_aval"]].merge(
        out.loc[out["sensor_id"] == sensor].drop(columns="sensor_id"), on="t", how="left")
    hidden = d[d["escondido_aval"] == 1]
    fig, ax = plt.subplots(figsize=(15, 4.2))
    _shade_splits(ax, d)
    ax.fill_between(d["data"], d["q025"], d["q975"], color=MODEL, alpha=0.18, linewidth=0, label="intervalo de 95%")
    ax.plot(d["data"], d["y"].where(d["visivel"] == 1), color=INK, linewidth=0.7, label="real (visível)")
    ax.plot(d["data"], d["media"], color=MODEL, linewidth=0.7, label="previsto (média)")
    ax.scatter(hidden["data"], hidden["y"], s=9, color=HIDDEN, zorder=4, label="real do dia escondido")
    ax.scatter(hidden["data"], hidden["media"], s=9, color=MODEL, marker="D", zorder=5,
               label="imputado no dia escondido")
    ax.set_title(f"Reconstrução e imputação | {sensor}", pad=16)
    ax.set_ylabel("y (log1p padronizado)")
    ax.legend(ncol=5, fontsize=8, loc="lower left")
    fig.tight_layout()
    return fig


def timeline_detection(serie: pd.DataFrame, out: pd.DataFrame, sensor: str, threshold: float,
                       score: str = "escore") -> plt.Figure:
    """Whole period: USGS labels (real) against model alerts (predicted), and the score with the
    calibration threshold. Labels in treino are in-sample: they never entered the fit."""
    d = serie.loc[serie["sensor_id"] == sensor, ["t", "data", "split", "y", "visivel", "anomalia"]].merge(
        out.loc[out["sensor_id"] == sensor].drop(columns="sensor_id"), on="t", how="left")
    flagged = d[(d[score] > threshold) & (d["visivel"] == 1)]
    labeled = d[d["anomalia"] == 1]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 5.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.4]})
    for ax in (ax1, ax2):
        _shade_splits(ax, d)
    ax1.plot(d["data"], d["y"].where(d["visivel"] == 1), color=INK, linewidth=0.7, label="observado")
    ax1.scatter(labeled["data"], labeled["y"], s=14, marker="s", color=LABEL, alpha=0.7, zorder=3,
                label=f"real: rótulo USGS ({len(labeled)})")
    ax1.scatter(flagged["data"], flagged["y"], s=30, marker="X", color=ALERT, zorder=4,
                label=f"previsto: alerta do modelo ({len(flagged)})")
    ax1.set_title(f"Detecção | {sensor}", pad=16)
    ax1.set_ylabel("y (log1p padronizado)")
    ax1.legend(ncol=3, fontsize=8, loc="lower left")
    ax2.plot(d["data"], d[score], color=MODEL, linewidth=0.7)
    ax2.axhline(threshold, color=ALERT, linestyle="--", linewidth=1.1, label="limiar (calibração)")
    ax2.set_ylabel(score)
    ax2.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def timeline_forecast(serie: pd.DataFrame, targets: pd.DataFrame, forecasts: dict[str, pd.DataFrame],
                      sensor: str, models=("GPLVM 3", "Persistência")) -> plt.Figure:
    """Whole period, one panel per horizon: real value at each target day against the forecasts.
    There are no origins in treino (the model is fitted there)."""
    context = serie[serie["sensor_id"] == sensor]
    goal = targets[targets["sensor_id"] == sensor]
    horizons = sorted(goal["h"].unique())
    fig, axes = plt.subplots(len(horizons), 1, figsize=(15, 2.5 * len(horizons)), sharex=True, squeeze=False)
    for ax, h in zip(axes[:, 0], horizons):
        _shade_splits(ax, context)
        g = goal[goal["h"] == h]
        ax.plot(context["data"], context["y"].where(context["visivel"] == 1), color=BACKGROUND, linewidth=0.7)
        for name in models:
            p = g.merge(forecasts[name], on=["sensor_id", "origem", "h"])
            ax.vlines(p["data"], p["q025"], p["q975"], color=SERIES[name], alpha=0.35, linewidth=1)
            ax.scatter(p["data"], p["media"], s=10, color=SERIES[name], zorder=3, label=f"previsto: {name}")
        ax.scatter(g["data"], g["y"], s=10, color=INK, zorder=4, label="real no dia-alvo")
        ax.set_ylabel(f"h = {h} dias")
    axes[0, 0].set_title(f"Forecast | {sensor} (sem origens no treino)", pad=16)
    axes[0, 0].legend(ncol=3, fontsize=8, loc="lower left")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- latent space

def _sample(table: pd.DataFrame, n: int = 20_000, seed: int = 0) -> pd.DataFrame:
    return table if len(table) <= n else table.sample(n, random_state=seed)


def _limits(ax, table: pd.DataFrame, a: str, b: str) -> None:
    """Axes on the 0.5-99.5% range of the shared codes, so a few extreme windows do not
    squeeze the cloud (points outside stay in the data, just off the frame)."""
    for setter, column in ((ax.set_xlim, a), (ax.set_ylim, b)):
        low, high = table[column].quantile([0.005, 0.995])
        pad = 0.05 * (high - low)
        setter(low - pad, high + pad)


def latent_space(shared: pd.DataFrame, dims: list[int]) -> plt.Figure:
    """The space shared by all stations (training windows), colored three ways."""
    a, b = (f"x{i + 1}" for i in dims)
    d = _sample(shared)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharex=True, sharey=True)
    panels = [("dia_do_ano", "twilight", "dia do ano (início da janela)"),
              ("y_medio", SEQUENTIAL, "vazão média da janela (y)")]
    for ax, (column, cmap, label) in zip(axes, panels):
        points = ax.scatter(d[a], d[b], c=d[column], cmap=cmap, s=3, linewidths=0, rasterized=True)
        fig.colorbar(points, ax=ax, label=label)
    clean, labeled = d[~d["rotulada"]], d[d["rotulada"]]
    axes[2].scatter(clean[a], clean[b], s=3, color=BACKGROUND, linewidths=0, rasterized=True,
                    label="sem rótulo")
    axes[2].scatter(labeled[a], labeled[b], s=6, color=LABEL, linewidths=0, rasterized=True,
                    label="com rótulo de problema")
    axes[2].legend(fontsize=8, markerscale=3, loc="upper left")
    for ax in axes:
        ax.set(xlabel=a, ylabel=b)
    _limits(axes[0], shared, a, b)
    fig.suptitle(f"Espaço latente compartilhado: {len(d):,} janelas de treino de todas as estações",
                 fontweight="bold")
    fig.tight_layout()
    return fig


def latent_station(shared: pd.DataFrame, station: pd.DataFrame, dims: list[int]) -> plt.Figure:
    """One station's windows (every split) on top of the shared space."""
    a, b = (f"x{i + 1}" for i in dims)
    d = _sample(shared)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(d[a], d[b], s=3, color=BACKGROUND, linewidths=0, rasterized=True, label="todas as estações (treino)")
    for split, color in SPLIT_COLORS.items():
        s = station[station["split"] == split]
        ax.scatter(s[a], s[b], s=22, color=color, edgecolor="white", linewidth=0.5, label=split)
    labeled = station[station["rotulada"]]
    ax.scatter(labeled[a], labeled[b], s=60, facecolor="none", edgecolor=LABEL, linewidth=1.3,
               label="janela com rótulo USGS")
    ax.set(title=f"{station['sensor_id'].iloc[0]} no espaço latente compartilhado", xlabel=a, ylabel=b)
    _limits(ax, pd.concat([shared[[a, b]], station[[a, b]]]), a, b)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- summaries

def forecast_by_horizon(table: pd.DataFrame, metric: str = "rmse", scale: str = "y") -> plt.Figure:
    """Forecast metric per horizon for the model and the baselines (from report()['forecast'])."""
    d = table.xs(scale, level="escala")[metric].unstack("modelo")
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for name in d.columns:
        ax.plot(d.index, d[name], marker="o", markersize=6, color=SERIES.get(name, INK_2), label=name)
    ax.set(title=f"Forecast no teste: {metric} por horizonte ({scale})", xlabel="horizonte h (dias)",
           ylabel=metric, xticks=list(d.index))
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def threshold_curve(curve: pd.DataFrame) -> plt.Figure:
    """Precision and recall per calibration quantile (from evaluation.threshold_curve), against
    what random alerts would give; the official cut is marked."""
    colors = {"escore": MODEL, "escore_dia": "#0b2f66"}
    names = {"escore": "escore da janela", "escore_dia": "escore por dia"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharex=True)
    for ax, metric in zip(axes, ("precisao", "recall")):
        for score, d in curve.groupby(level="escore"):
            q = 100 * d.index.get_level_values("quantil")
            ax.plot(q, 100 * d[metric], marker="o", markersize=6, color=colors.get(score, INK_2),
                    label=names.get(score, score))
        chance = curve.xs(curve.index.get_level_values("escore")[0], level="escore")
        ax.plot(100 * chance.index, 100 * chance[f"{metric}_acaso"], color=INK_2, linestyle="--",
                label="alertas ao acaso")
        official = 100 * curve.index.get_level_values("quantil")[curve["oficial"].to_numpy()][0]
        ax.axvline(official, color=BACKGROUND, linewidth=6, alpha=0.5, zorder=0)
        ax.set(title=f"{'Precisão' if metric == 'precisao' else 'Recall'} no teste (%)",
               xlabel="quantil do limiar na calibração (%)", xticks=sorted(set(q)))
    axes[0].legend(fontsize=8)
    axes[1].annotate("limiar oficial", (official, axes[1].get_ylim()[1]), fontsize=8, color=INK_2,
                     ha="right", va="top", xytext=(-4, 0), textcoords="offset points")
    fig.tight_layout()
    return fig


def score_by_flow(profile: dict[str, pd.DataFrame], score: str = "escore") -> plt.Figure:
    """Median score and labeled-day rate per flow decile: where the score is high, and where the
    USGS labels are."""
    d = profile["por_faixa_de_vazao"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.2), sharex=True)
    ax1.bar(d.index.astype(str), d[score], color=MODEL, width=0.6)
    ax1.set(title=f"{score} mediano por decil de vazão", xlabel="decil de y (D1 = menor vazão)")
    ax2.bar(d.index.astype(str), 100 * d["taxa_anomalia"], color=LABEL, width=0.6)
    ax2.set(title="Dias com rótulo de problema (%)", xlabel="decil de y (D1 = menor vazão)")
    fig.tight_layout()
    return fig
