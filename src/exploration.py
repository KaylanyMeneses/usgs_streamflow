"""Exploratory analysis of the shared modeling table (``serie``), tied to the project decisions.

Each function answers one question that justifies a modeling choice or explains a result:
missing data (window size, ``max_missing``), flow distribution (log1p, Student-t), seasonality
(climatology), autocorrelation (persistence), level shift between blocks (stations whose test
level leaves the training range), USGS qualifiers (what detection is measured against) and
correlation between neighbouring stations (multi-station detection). The last part gives
intuition: a map and a picture of every station over time, a few example stations picked by
fixed rules, and labeled stretches (ice, equipment) day by day.

Only the training block informs choices; other blocks are described, never used to tune.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, to_rgb

from .config import EXPORT_ROOT
from .model_data import SPLITS

# Same code groups as src.evaluation.detection_by_group (short USGS code or the spelled-out form).
QUALIFIER_GROUPS = {
    "EQUIP": r"\b(?:eqp|equip\w*)\b", "ICE": r"\bice\b", "BACKWATER": r"\b(?:bkw|backwater)\b",
    "MAINT": r"\b(?:mnt|maint\w*)\b", "FLOOD": r"\b(?:fld|flood\w*)\b",
}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, VIOLET, MISSING = "#257de0", "#6a4ce2", "#d9d9d9"
# Season of the flow peak (checked for color-vision deficiency with the dataviz validator).
SEASONS = {"inverno": "#257de0", "primavera": "#00b894", "verão": "#f2a600", "outono": "#d1495b"}
SPLIT_COLORS = {"treino": "#257de0", "validacao": "#f47230", "calibracao": "#00b894", "teste": "#f2a600"}
GROUP_COLORS = dict(zip(QUALIFIER_GROUPS, ["#257de0", "#00b894", "#f47230", "#6a4ce2", "#f2a600"]))


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": INK_2,
        "ytick.color": INK_2, "lines.linewidth": 1.6, "legend.frameon": False,
    })


# ---------------------------------------------------------------- loading

def load(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The shared table (text columns as categories, to stay light) and its training stats."""
    serie = pd.read_parquet(EXPORT_ROOT / f"{name}.parquet")
    for column in ("sensor_id", "split", "aprovacao", "qualificador"):
        serie[column] = serie[column].astype(str).astype("category")
    stats = pd.read_csv(EXPORT_ROOT / f"{name}_stats.csv", index_col="sensor_id")
    return serie, stats


def station_info(sensors) -> pd.DataFrame:
    """Name, state, coordinates and drainage area of each station (one row per sensor), from the
    current download selection (01_download.ipynb)."""
    from .download import load_selected
    from .main import default_download_config

    columns = ["monitoring_location_id", "monitoring_location_name", "state_name", "lat", "lon",
               "drainage_area"]
    info = (load_selected(default_download_config())[columns].drop_duplicates("monitoring_location_id")
            .rename(columns={"monitoring_location_id": "sensor_id", "monitoring_location_name": "nome",
                             "state_name": "estado", "drainage_area": "area_drenagem_mi2"}))
    info["sensor_id"] = info["sensor_id"].astype(str)
    return info[info["sensor_id"].isin([str(s) for s in sensors])].set_index("sensor_id")


def overview(serie: pd.DataFrame) -> pd.DataFrame:
    """Per block: dates, stations, observed / hidden / labeled days and provisional share."""
    d = serie.assign(provisorio=serie["aprovacao"].astype(str).str.contains("Provisional").astype(int))
    table = d.groupby("split", observed=True).agg(
        inicio=("data", "min"), fim=("data", "max"), estacoes=("sensor_id", "nunique"),
        dias=("t", "size"), observados=("observado", "mean"), escondidos=("escondido_aval", "sum"),
        rotulados=("anomalia", "sum"), provisorios=("provisorio", "mean"))
    return table.reindex(SPLITS)


# ---------------------------------------------------------------- missing data

def gap_lengths(serie: pd.DataFrame) -> pd.DataFrame:
    """Every run of consecutive days without a value: station, block where it starts, length."""
    d = serie[["sensor_id", "t", "split", "observado"]].sort_values(["sensor_id", "t"])
    missing = d["observado"].eq(0).to_numpy()
    new_station = d["sensor_id"].ne(d["sensor_id"].shift()).to_numpy()
    starts = missing & (new_station | ~np.roll(missing, 1))
    run_id = np.cumsum(starts)[missing]
    runs = d[missing].assign(gap=run_id).groupby("gap", observed=True).agg(
        sensor_id=("sensor_id", "first"), split=("split", "first"), inicio_t=("t", "min"),
        dias=("t", "size"))
    return runs.reset_index(drop=True)


def gap_summary(gaps: pd.DataFrame, n_station_days: pd.Series) -> pd.DataFrame:
    """Gaps per length class and block, with the share of missing days each class holds."""
    classes = pd.cut(gaps["dias"], [0, 1, 7, 30, np.inf], labels=["1 dia", "2-7", "8-30", "> 30"])
    table = gaps.assign(classe=classes).groupby(["split", "classe"], observed=True).agg(
        buracos=("dias", "size"), dias_faltantes=("dias", "sum")).reset_index()
    table["fracao_dos_dias_do_bloco"] = table["dias_faltantes"] / table["split"].map(n_station_days)
    return (table.pivot(index="classe", columns="split", values="fracao_dos_dias_do_bloco")
            .reindex(columns=list(SPLITS)).fillna(0.0))


def missing_matrix(serie: pd.DataFrame) -> pd.DataFrame:
    """Share of observed days per station and month (rows sorted by overall completeness)."""
    month = serie["data"].dt.to_period("M")
    matrix = serie.groupby([serie["sensor_id"], month], observed=True)["observado"].mean().unstack()
    return matrix.loc[matrix.mean(axis=1).sort_values().index]


def window_usability(serie: pd.DataFrame, widths=(7, 14, 30), max_missing=0.5) -> pd.DataFrame:
    """Training share of (station, start) windows that keep at most ``max_missing`` missing days,
    for each window width: the cost of a longer window in discarded windows."""
    train = serie[serie["split"] == "treino"].sort_values(["sensor_id", "t"])
    rows = {}
    for width in widths:
        kept = total = 0
        for _, g in train.groupby("sensor_id", observed=True):
            visible = g["visivel"].to_numpy(float)
            if len(visible) < width:
                continue
            share = np.convolve(visible, np.ones(width), "valid") / width
            kept += int((share >= 1 - max_missing).sum())
            total += len(share)
        rows[width] = {"janelas": total, "aproveitadas": kept, "fracao": kept / max(total, 1)}
    return pd.DataFrame(rows).T.rename_axis("janela")


# ---------------------------------------------------------------- flow distribution

def _moments(values: pd.Series) -> pd.Series:
    return pd.Series({"assimetria": values.skew(), "curtose_excesso": values.kurt()})


def distribution(serie: pd.DataFrame) -> pd.DataFrame:
    """Per station (training block): skewness and excess kurtosis of the raw flow and of y, and
    the zero share. log1p should bring skewness near 0; kurtosis > 0 means heavier tails than a
    Gaussian, which is what the Student-t noise is for."""
    train = serie[(serie["split"] == "treino") & (serie["observado"] == 1)]
    by = train.groupby("sensor_id", observed=True)
    raw = by["y_bruto"].apply(_moments).unstack().add_suffix("_bruta")
    log = by["y"].apply(_moments).unstack().add_suffix("_y")
    return raw.join(log).join(by["y_bruto"].apply(lambda v: v.eq(0).mean()).rename("fracao_zeros"))


def zeros_by_split(serie: pd.DataFrame) -> pd.DataFrame:
    """Zero share per station and block (the selection only limited zeros in training)."""
    observed = serie[serie["observado"] == 1]
    return (observed.assign(zero=observed["y_bruto"].eq(0))
            .groupby(["sensor_id", "split"], observed=True)["zero"].mean().unstack()
            .reindex(columns=list(SPLITS)))


# ---------------------------------------------------------------- seasonality and memory

def seasonal_profile(serie: pd.DataFrame) -> pd.DataFrame:
    """Median y per station and week of the year, training block only (stations x 53 weeks)."""
    train = serie[(serie["split"] == "treino") & (serie["observado"] == 1)]
    week = train["data"].dt.isocalendar().week.clip(upper=52).astype(int)
    return train.groupby([train["sensor_id"], week], observed=True)["y"].median().unstack()


def autocorrelation(serie: pd.DataFrame, lags=(1, 7, 30), deseasonalize: bool = False) -> pd.DataFrame:
    """Per station, the correlation between y on day t and on day t + lag (training block, observed
    days only). With ``deseasonalize`` the station's weekly median profile is removed first, so what
    remains is memory beyond the calendar."""
    train = serie[serie["split"] == "treino"].sort_values(["sensor_id", "t"])
    y = train["y"].where(train["observado"] == 1)
    if deseasonalize:
        week = train["data"].dt.isocalendar().week.clip(upper=52).astype(int)
        y = y - y.groupby([train["sensor_id"], week], observed=True).transform("median")
    out = {}
    for sensor, values in y.groupby(train["sensor_id"], observed=True):
        values = values.reset_index(drop=True)
        out[sensor] = {f"lag_{lag}": values.autocorr(lag) for lag in lags}
    return pd.DataFrame(out).T


# ---------------------------------------------------------------- level shift between blocks

def level_shift(serie: pd.DataFrame, limit: float = 6.0) -> pd.DataFrame:
    """Per station: mean, std and max |y| of each block. y is standardized with training stats,
    so the block mean is directly the shift in training standard deviations. ``acima_limite_treino``
    uses the training block only (a selection rule without leakage); the other blocks are
    described only."""
    observed = serie[serie["observado"] == 1]
    g = observed.groupby(["sensor_id", "split"], observed=True)["y"]
    table = pd.concat({"media": g.mean(), "desvio": g.std(), "max_abs": g.apply(lambda v: v.abs().max())},
                      axis=1).unstack("split")
    table = table.reindex(columns=[(stat, split) for stat in ("media", "desvio", "max_abs") for split in SPLITS])
    table.columns = [f"{stat}_{split}" for stat, split in table.columns]
    table["acima_limite_treino"] = table["max_abs_treino"] > limit
    table["acima_limite_teste"] = table["max_abs_teste"] > limit
    return table.sort_values("max_abs_teste", ascending=False)


# ---------------------------------------------------------------- qualifiers and approval

def qualifier_groups(serie: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per problem group, on the rows that carry any qualifier."""
    text = serie["qualificador"].astype(str)
    flagged = serie[text.ne("")]
    return pd.DataFrame({name: flagged["qualificador"].astype(str).str.contains(pattern, case=False, regex=True)
                         for name, pattern in QUALIFIER_GROUPS.items()}, index=flagged.index)


def qualifiers_by_split(serie: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Labeled days and stations per group and block."""
    rows = []
    for name in groups.columns:
        hit = serie.loc[groups.index[groups[name]]]
        for split in SPLITS:
            block = hit[hit["split"] == split]
            rows.append({"grupo": name, "split": split, "dias": len(block),
                         "estacoes": block["sensor_id"].nunique()})
    table = pd.DataFrame(rows).pivot(index="grupo", columns="split", values=["dias", "estacoes"])
    return table.reindex(columns=list(SPLITS), level=1)


def qualifiers_by_month(serie: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Labeled days per group and calendar month (all blocks): seasonal codes such as ICE show up."""
    month = serie.loc[groups.index, "data"].dt.month
    return groups.groupby(month).sum().reindex(range(1, 13), fill_value=0).rename_axis("mes")


def qualifiers_by_year(serie: pd.DataFrame) -> pd.DataFrame:
    """Per calendar year: days with any qualifier, days labeled as problem, and stations with a
    problem label. A year with no qualifier at all means the codes were not kept, not that
    nothing happened."""
    d = serie[serie["observado"] == 1]
    year = d["data"].dt.year
    any_code = d["qualificador"].astype(str).ne("")
    return pd.DataFrame({
        "dias_com_qualificador": any_code.groupby(year).sum(),
        "dias_rotulados": d["anomalia"].groupby(year).sum(),
        "estacoes_rotuladas": d.loc[d["anomalia"] == 1, "sensor_id"].groupby(year[d["anomalia"] == 1]).nunique(),
    }).fillna(0).astype(int).rename_axis("ano")


def all_qualifiers(serie: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    """Most frequent raw qualifier strings and whether they count as anomaly."""
    flagged = serie[serie["qualificador"].astype(str).ne("")]
    return (flagged.groupby("qualificador", observed=True)
            .agg(dias=("t", "size"), estacoes=("sensor_id", "nunique"), vira_anomalia=("anomalia", "max"))
            .sort_values("dias", ascending=False).head(top))


def approval_by_split(serie: pd.DataFrame) -> pd.DataFrame:
    observed = serie[serie["observado"] == 1]
    return (pd.crosstab(observed["split"], observed["aprovacao"].astype(str), normalize="index")
            .reindex(list(SPLITS)))


# ---------------------------------------------------------------- neighbours

def _haversine_km(lat, lon) -> np.ndarray:
    lat, lon = np.radians(lat)[:, None], np.radians(lon)[:, None]
    a = (np.sin((lat - lat.T) / 2) ** 2
         + np.cos(lat) * np.cos(lat.T) * np.sin((lon - lon.T) / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def neighbour_correlation(serie: pd.DataFrame, info: pd.DataFrame, min_days: int = 365) -> pd.DataFrame:
    """Every station pair: distance and correlation on common observed training days, of y and
    of its day-to-day change (the change drops the season every station shares, so what remains
    is whether events reach both). If close stations move together, a value that departs from
    its neighbours is an anomaly signal that a single-station model cannot see."""
    train = serie[(serie["split"] == "treino") & (serie["observado"] == 1)]
    wide = train.pivot_table(index="t", columns="sensor_id", values="y", observed=True)
    wide = wide.reindex(range(int(wide.index.min()), int(wide.index.max()) + 1))  # diff = consecutive days
    sensors = [s for s in wide.columns if s in info.index and info.loc[s, ["lat", "lon"]].notna().all()]
    level = wide[sensors].corr(min_periods=min_days).to_numpy()
    change = wide[sensors].diff().corr(min_periods=min_days).to_numpy()
    distance = _haversine_km(info.loc[sensors, "lat"].to_numpy(float), info.loc[sensors, "lon"].to_numpy(float))
    i, j = np.triu_indices(len(sensors), k=1)
    return pd.DataFrame({"a": np.asarray(sensors)[i], "b": np.asarray(sensors)[j],
                         "distancia_km": distance[i, j], "correlacao": level[i, j],
                         "correlacao_variacao": change[i, j]}).dropna()


def nearest_neighbour(pairs: pd.DataFrame) -> pd.DataFrame:
    """For each station, its closest station, the distance and their correlation."""
    both = pd.concat([pairs, pairs.rename(columns={"a": "b", "b": "a"})], ignore_index=True)
    return both.loc[both.groupby("a")["distancia_km"].idxmin()].set_index("a").rename_axis("sensor_id")


# ---------------------------------------------------------------- figures

def plot_missing(matrix: pd.DataFrame, splits: pd.DataFrame) -> plt.Figure:
    """Stations x months, share of days with a value (white = all missing), block edges marked."""
    fig, ax = plt.subplots(figsize=(11, 5))
    image = ax.imshow(matrix.to_numpy(float), aspect="auto", cmap="Blues", vmin=0, vmax=1,
                      interpolation="nearest")
    months = matrix.columns
    for split, start in splits["inicio"].items():
        position = months.get_indexer([pd.Period(start, "M")])[0]
        if position > 0:
            ax.axvline(position - 0.5, color="white", linewidth=1.5)
            ax.text(position + 1, 0.02, split, fontsize=8, color="white", va="bottom",
                    transform=ax.get_xaxis_transform())
    ticks = [k for k, m in enumerate(months) if m.month == 1]
    ax.set_xticks(ticks, [str(months[k].year) for k in ticks], fontsize=8)
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title("Dias com valor por estação e mês")
    ax.set(xlabel="mês", ylabel=f"{len(matrix)} estações (da menos para a mais completa)")
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.01, label="fração de dias com valor")
    fig.tight_layout()
    return fig


def plot_distribution(serie: pd.DataFrame, sample: int = 200_000, seed: int = 0) -> plt.Figure:
    """Raw flow vs y (log1p standardized) on training days; the y panel is on a log density
    scale, with the Gaussian of the same mean and std, to show the heavy tails."""
    train = serie[(serie["split"] == "treino") & (serie["observado"] == 1)]
    train = train.sample(min(sample, len(train)), random_state=seed)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.6))
    raw = train["y_bruto"][train["y_bruto"] > 0]
    ax1.hist(raw, bins=np.logspace(np.log10(raw.min()), np.log10(raw.max()), 80), color=BLUE)
    ax1.set_xscale("log")
    ax1.set(title="Vazão bruta no treino (eixo x em log, sem zeros)", xlabel="ft³/s", ylabel="dias")
    y = train["y"].dropna()
    ax2.hist(y, bins=120, density=True, color=BLUE, label="y observado")
    grid = np.linspace(y.min(), y.max(), 400)
    gauss = np.exp(-0.5 * ((grid - y.mean()) / y.std()) ** 2) / (y.std() * np.sqrt(2 * np.pi))
    ax2.plot(grid, gauss, color=INK, linestyle="--", label="Gaussiana")
    ax2.set_yscale("log")
    ax2.set_ylim(bottom=1e-5)
    ax2.set(title="y = log1p padronizado (escala log)", xlabel="y", ylabel="densidade")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_seasonal(profile: pd.DataFrame) -> plt.Figure:
    """Left: stations x weeks, sorted by the week of their peak. Right: median and 10-90% band."""
    order = profile.idxmax(axis=1).sort_values().index
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.2, 1]})
    image = ax1.imshow(profile.loc[order].to_numpy(float), aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2,
                       interpolation="nearest",
                       extent=(profile.columns.min() - 0.5, profile.columns.max() + 0.5, len(order), 0))
    ax1.grid(False)
    ax1.set_yticks([])
    ax1.set(title="Perfil sazonal (mediana de y no treino)", xlabel="semana do ano",
            ylabel="estações (ordenadas pela semana do pico)")
    fig.colorbar(image, ax=ax1, fraction=0.04, pad=0.01, label="y")
    weeks = profile.columns
    ax2.fill_between(weeks, profile.quantile(0.1), profile.quantile(0.9), color=BLUE, alpha=0.2,
                     linewidth=0, label="10% a 90% das estações")
    ax2.plot(weeks, profile.median(), color=BLUE, label="mediana das estações")
    ax2.set(title="Sazonalidade comum", xlabel="semana do ano", ylabel="y")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_autocorrelation(acf: pd.DataFrame, acf_anomaly: pd.DataFrame) -> plt.Figure:
    """Distribution over stations of the autocorrelation at each lag, raw and without the season."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    lags = list(acf.columns)
    positions = np.arange(len(lags))
    for shift, table, color, label in ((-0.17, acf, BLUE, "y"), (0.17, acf_anomaly, VIOLET, "y sem a sazonalidade")):
        parts = ax.boxplot([table[c].dropna() for c in lags], positions=positions + shift, widths=0.28,
                           patch_artist=True, showfliers=False, manage_ticks=False)
        for box in parts["boxes"]:
            box.set(facecolor=color, alpha=0.35, edgecolor=color)
        for line in parts["medians"]:
            line.set(color=color, linewidth=2)
        ax.plot([], [], color=color, linewidth=6, alpha=0.5, label=label)
    ax.set_xticks(positions, [c.replace("lag_", "h = ") for c in lags])
    ax.set(title="Autocorrelação por estação (treino)", ylabel="correlação entre y(t) e y(t + h)", ylim=(-0.2, 1.02))
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    return fig


def plot_level_shift(shift: pd.DataFrame, limit: float = 6.0) -> plt.Figure:
    """Each station: max |y| in training vs in test; stations above the line leave the training range."""
    fig, ax = plt.subplots(figsize=(6.2, 5))
    flagged = shift["acima_limite_treino"]
    ax.scatter(shift.loc[~flagged, "max_abs_treino"], shift.loc[~flagged, "max_abs_teste"], s=22,
               color=BLUE, alpha=0.7, label="demais estações", edgecolors="white", linewidths=0.6)
    ax.scatter(shift.loc[flagged, "max_abs_treino"], shift.loc[flagged, "max_abs_teste"], s=34,
               color=VIOLET, label=f"|y| > {limit:g} já no treino", edgecolors="white", linewidths=0.6)
    top = float(np.nanmax(shift[["max_abs_treino", "max_abs_teste"]].to_numpy())) * 1.05
    ax.plot([0, top], [0, top], color=INK_2, linestyle="--", linewidth=1, label="teste = treino")
    ax.axhline(limit, color=GRID, linewidth=2, zorder=0)
    ax.set(title="Maior |y| de cada estação: treino × teste", xlabel="max |y| no treino",
           ylabel="max |y| no teste", xlim=(0, top), ylim=(0, top))
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_qualifiers_by_month(by_month: pd.DataFrame) -> plt.Figure:
    """Small multiples: labeled days per calendar month for each group (own y scale each)."""
    present = [g for g in by_month.columns if by_month[g].sum() > 0]
    fig, axes = plt.subplots(1, len(present), figsize=(2.4 * len(present), 2.8), sharex=True, squeeze=False)
    for ax, group in zip(axes[0], present):
        ax.bar(by_month.index, by_month[group], color=GROUP_COLORS[group], width=0.7)
        ax.set(title=f"{group} ({int(by_month[group].sum()):,} dias)", xticks=[1, 4, 7, 10])
        ax.tick_params(labelsize=8)
    axes[0][0].set_ylabel("dias rotulados")
    fig.supxlabel("mês do ano", fontsize=9)
    fig.tight_layout()
    return fig


def plot_neighbours(pairs: pd.DataFrame, max_km: float = 500.0) -> plt.Figure:
    """Correlation between station pairs against their distance, of y and of its daily change
    (points: pairs; lines: median per 25 km bin)."""
    near = pairs[pairs["distancia_km"] <= max_km]
    bins = pd.cut(near["distancia_km"], np.arange(0, max_km + 25, 25))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, column, title in ((axes[0], "correlacao", "Nível: y"),
                              (axes[1], "correlacao_variacao", "Variação diária: y(t) − y(t−1)")):
        ax.scatter(near["distancia_km"], near[column], s=6, color=BLUE, alpha=0.25, linewidths=0,
                   label="par de estações")
        median = near.groupby(bins, observed=True)[column].median()
        ax.plot([b.mid for b in median.index], median.to_numpy(), color=INK, marker="o", markersize=5,
                label="mediana a cada 25 km")
        ax.set(title=title, xlabel="distância (km)", ylim=(-0.3, 1.02))
    axes[0].set_ylabel("correlação no treino")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Estações próximas variam juntas?", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- intuition: all stations, examples

def _season(week: int) -> str:
    """Season of a calendar week (northern hemisphere: winter = Dec-Feb)."""
    if week >= 49 or week <= 9:
        return "inverno"
    return "primavera" if week <= 22 else "verão" if week <= 35 else "outono"


def station_summary(serie: pd.DataFrame, info: pd.DataFrame, profile: pd.DataFrame,
                    shift: pd.DataFrame) -> pd.DataFrame:
    """One row per station: place, size, completeness, seasonal peak and amplitude (training),
    labeled days (training, and all blocks for description) and the largest |y|."""
    train = serie[serie["split"] == "treino"]
    labels = qualifier_groups(serie).join(serie[["sensor_id", "split"]])
    in_train = (labels[labels["split"] == "treino"]
                .groupby("sensor_id", observed=True)[["ICE", "EQUIP"]].sum())
    summary = pd.DataFrame({
        "completude": serie.groupby("sensor_id", observed=True)["observado"].mean(),
        "vazao_mediana_treino": train.groupby("sensor_id", observed=True)["y_bruto"].median(),
        "semana_pico": profile.idxmax(axis=1),
        "amplitude_sazonal": profile.max(axis=1) - profile.min(axis=1),
        "ice_treino": in_train["ICE"], "equip_treino": in_train["EQUIP"],
        "rotulados_total": serie.groupby("sensor_id", observed=True)["anomalia"].sum(),
        "max_abs_treino": shift["max_abs_treino"], "max_abs_teste": shift["max_abs_teste"],
    })
    summary[["ice_treino", "equip_treino"]] = summary[["ice_treino", "equip_treino"]].fillna(0).astype(int)
    summary["estacao_pico"] = summary["semana_pico"].map(_season)
    return info.join(summary, how="right")


def pick_examples(summary: pd.DataFrame) -> pd.DataFrame:
    """Six stations that show the variety of the data, by fixed rules on training statistics
    (completeness uses all blocks, for description only). No station appears twice."""
    snowmelt = summary["estacao_pico"].isin(["primavera", "verão"])
    rain = summary["estacao_pico"] == "inverno"
    area = summary["area_drenagem_mi2"]
    rules = [   # largest basins: natural rivers rather than canals or regulated outlets
        ("maior bacia com pico de degelo (primavera/verão)", area.where(snowmelt)),
        ("maior bacia com pico de chuva (inverno)", area.where(rain)),
        ("mais dias com ICE no treino", summary["ice_treino"].where(summary["ice_treino"] > 0)),
        ("mais dias com EQUIP no treino", summary["equip_treino"].where(summary["equip_treino"] > 0)),
        ("maior |y| no treino (picos muito acima do usual)", summary["max_abs_treino"]),
        ("menor completude (mais dias sem valor)", -summary["completude"]),
    ]
    chosen: dict[str, str] = {}
    for reason, score in rules:
        for sensor in score.dropna().sort_values(ascending=False).index:
            if sensor not in chosen:
                chosen[sensor] = reason
                break
    picks = pd.Series(chosen, name="motivo").rename_axis("sensor_id").to_frame()
    return picks.join(summary)


def busiest_period(serie: pd.DataFrame, sensor: str, group: str,
                   months_around: int = 3) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Training period centered on the month with the most ``group`` days at the station,
    ``months_around`` months on each side."""
    d = serie[(serie["sensor_id"] == sensor) & (serie["split"] == "treino")]
    hit = d[d["qualificador"].astype(str).str.contains(QUALIFIER_GROUPS[group], case=False, regex=True)]
    if hit.empty:
        raise ValueError(f"{sensor} não tem dias com {group} no treino.")
    peak = hit["data"].dt.to_period("M").value_counts().idxmax()
    return (peak - months_around).start_time, (peak + months_around).end_time.normalize()


def _season_label(name: str) -> str:
    return f"pico {'na' if name == 'primavera' else 'no'} {name}"


def _season_legend(ax, **kwargs) -> None:
    for name, color in SEASONS.items():
        ax.scatter([], [], s=50, color=color, edgecolors="white", label=_season_label(name))
    ax.legend(**kwargs)


def plot_station_map(summary: pd.DataFrame, min_labels: int = 20) -> plt.Figure:
    """Every station at its coordinates: color = season of the flow peak, size = drainage area,
    violet ring = at least ``min_labels`` USGS problem days (all blocks). No base map: each state
    name sits above its stations."""
    d = summary.dropna(subset=["lat", "lon"])
    area = np.log10(d["area_drenagem_mi2"].fillna(d["area_drenagem_mi2"].median()).clip(lower=1))
    size = 12 + 70 * (area - area.min()) / max(np.ptp(area), 1e-9)
    fig, ax = plt.subplots(figsize=(8, 7.5))
    ax.scatter(d["lon"], d["lat"], s=size, c=d["estacao_pico"].map(SEASONS).tolist(),
               edgecolors="white", linewidths=0.6, zorder=3)
    labeled = d["rotulados_total"] >= min_labels
    ax.scatter(d.loc[labeled, "lon"], d.loc[labeled, "lat"], s=size[labeled] + 60, facecolors="none",
               edgecolors=VIOLET, linewidths=1.4, zorder=4)
    for state, g in d.groupby("estado"):
        ax.text(g["lon"].median(), g["lat"].max() + 0.6, f"{state} ({len(g)})", fontsize=9,
                color=INK_2, ha="center", va="bottom", fontweight="bold")
    ax.set_aspect(1 / np.cos(np.radians(d["lat"].mean())))
    ax.set(title=f"As {len(d)} estações", xlabel="longitude", ylabel="latitude")
    ax.scatter([], [], s=80, facecolors="none", edgecolors=VIOLET, linewidths=1.4,
               label=f"≥ {min_labels} dias com rótulo de problema")
    ax.scatter([], [], s=12, color=INK_2, label="bacia pequena")
    ax.scatter([], [], s=82, color=INK_2, label="bacia grande")
    _season_legend(ax, fontsize=8, loc="lower left", ncol=2)
    fig.tight_layout()
    return fig


def plot_all_stations(serie: pd.DataFrame, summary: pd.DataFrame, blocks: pd.DataFrame) -> plt.Figure:
    """Every station over the whole period, one row each, sorted by the week of the flow peak.
    Top: weekly mean of y (red = above the station's training mean, blue = below, gray = no data).
    Bottom: weeks with a USGS problem label. The strip on the left gives the season of the peak."""
    week = serie["data"].dt.to_period("W")
    order = summary.sort_values(["semana_pico", "lat"]).index
    flow = serie.pivot_table(index="sensor_id", columns=week, values="y", aggfunc="mean", observed=True)
    flags = serie.pivot_table(index="sensor_id", columns=week, values="anomalia", aggfunc="max",
                              observed=True)
    flow = flow.reindex(order)
    flags = flags.reindex(index=order, columns=flow.columns)
    weeks = flow.columns
    strip = np.array([[to_rgb(SEASONS[s])] for s in summary.loc[order, "estacao_pico"]])
    diverging = plt.get_cmap("RdBu_r").copy()
    diverging.set_bad(MISSING)
    binary = ListedColormap(["white", VIOLET])
    binary.set_bad(MISSING)

    fig = plt.figure(figsize=(12, 10.5))
    grid = fig.add_gridspec(2, 3, width_ratios=[0.025, 1, 0.015], wspace=0.02, hspace=0.2)
    panels = [(flow, diverging, (-2.5, 2.5), "Vazão semanal de cada estação (y)"),
              (flags, binary, (0, 1), "Semanas com rótulo de problema da USGS (violeta)")]
    for row, (matrix, cmap, (low, high), title) in enumerate(panels):
        side = fig.add_subplot(grid[row, 0])
        side.imshow(strip, aspect="auto", interpolation="nearest")
        side.set(xticks=[], yticks=[], ylabel=f"{len(order)} estações, pela semana do pico")
        side.grid(False)
        ax = fig.add_subplot(grid[row, 1])
        image = ax.imshow(np.ma.masked_invalid(matrix.to_numpy(float)), aspect="auto", cmap=cmap,
                          vmin=low, vmax=high, interpolation="nearest")
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(title, loc="left")
        for split, start in blocks["inicio"].items():
            position = weeks.get_indexer([pd.Period(start, "W")])[0]
            if position > 0:
                ax.axvline(position - 0.5, color=INK, linewidth=1.2)
                ax.text(position + 3, 0.99, split, fontsize=8, color=INK, va="top",
                        transform=ax.get_xaxis_transform(),
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1})
        ticks = [k for k, w in enumerate(weeks) if w.start_time.month == 1 and w.start_time.day <= 7]
        ax.set_xticks(ticks, [str(weeks[k].start_time.year) for k in ticks], fontsize=8)
        if row == 0:
            fig.colorbar(image, cax=fig.add_subplot(grid[row, 2])).set_label("y (desvios do treino)")
    handles = [plt.Line2D([], [], marker="s", linestyle="", markersize=8, color=color,
                          label=_season_label(name)) for name, color in SEASONS.items()]
    handles.append(plt.Line2D([], [], marker="s", linestyle="", markersize=8, color=MISSING, label="sem valor"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.12, 0.955), ncol=5, fontsize=8)
    return fig


def plot_examples(serie: pd.DataFrame, picks: pd.DataFrame) -> plt.Figure:
    """Daily flow (ft³/s, log axis) of each example station over the whole period, with the blocks
    shaded and the USGS problem days in violet. Gaps are days without a value (or zero flow)."""
    fig, axes = plt.subplots(len(picks), 1, figsize=(12, 2.3 * len(picks)), sharex=True, squeeze=False)
    axes = axes[:, 0]
    for ax, (sensor, row) in zip(axes, picks.iterrows()):
        d = serie[serie["sensor_id"] == sensor].sort_values("data")
        value = d["y_bruto"].where(d["y_bruto"] > 0)
        for split, g in d.groupby("split", observed=True):
            ax.axvspan(g["data"].min(), g["data"].max(), color=SPLIT_COLORS[split], alpha=0.08, linewidth=0)
        ax.plot(d["data"], value, color=INK, linewidth=0.6)
        flagged = d["anomalia"] == 1
        ax.scatter(d.loc[flagged, "data"], value[flagged], s=6, color=VIOLET, zorder=3)
        ax.set_yscale("log")
        ax.set_ylabel("ft³/s")
        ax.set_title(f"{row['nome']} ({row['estado']}): {row['motivo']}", loc="left", fontsize=10)
    handles = [plt.Line2D([], [], marker="s", linestyle="", markersize=9, color=color, alpha=0.35,
                          label=split) for split, color in SPLIT_COLORS.items()]
    handles.append(plt.Line2D([], [], marker="o", linestyle="", markersize=5, color=VIOLET,
                              label="dia com rótulo de problema"))
    fig.legend(handles=handles, loc="upper left", ncol=5, fontsize=8, bbox_to_anchor=(0.05, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    return fig


def plot_station_period(serie: pd.DataFrame, sensor: str, start, end, name: str = "") -> plt.Figure:
    """One station day by day over a short period: problem days (violet), days marked only as
    ESTIMATED (gray) and normal days (black): what a labeled stretch looks like in the flow."""
    d = serie[(serie["sensor_id"] == sensor) & serie["data"].between(start, end)].sort_values("data")
    flagged = d["anomalia"] == 1
    estimated = d["qualificador"].astype(str).str.contains("ESTIMATED", case=False) & ~flagged
    normal = ~flagged & ~estimated
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.plot(d["data"], d["y_bruto"], color=INK_2, linewidth=0.8, zorder=2)
    ax.scatter(d.loc[normal, "data"], d.loc[normal, "y_bruto"], s=8, color=INK, label="dia normal", zorder=3)
    ax.scatter(d.loc[estimated, "data"], d.loc[estimated, "y_bruto"], s=14, color="#a6a6a6",
               label="só ESTIMATED (não é anomalia)", zorder=3)
    ax.scatter(d.loc[flagged, "data"], d.loc[flagged, "y_bruto"], s=16, color=VIOLET,
               label="rótulo de problema (ICE, EQUIP...)", zorder=4)
    ax.set(title=f"{name or sensor}: {pd.Timestamp(start):%m/%Y} a {pd.Timestamp(end):%m/%Y}",
           ylabel="vazão (ft³/s)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig
