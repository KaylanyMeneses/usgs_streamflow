"""Figures and the station table for the article (ICML two-column layout), from the shared ``serie``.

Built on the exploratory analysis (``src.exploration``) but drawn at print size: a figure spanning
both columns is 6.9 in wide, with 8 pt text, saved as vector PDF (and PNG for a quick look).

- ``plot_series_by_state``: every station's monthly y, one panel per state, with the median and
  the 25-75% band of the state, and the four chronological blocks.
- ``plot_station_grid``: one small panel per station (200), numbered as in the station table.
- ``station_table`` / ``station_table_latex``: the 200 stations, numbered, for the appendix.

Reads only; writes to ``data/exports/<name>/figuras_artigo/``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import exploration as ex
from .config import EXPORT_ROOT

# States as categorical slots 1-3 of the dataviz palette (validated: CVD and normal-vision pass;
# contrast below 3:1, so each state is always named in text next to its color).
STATES = {"California": "#257de0", "Montana": "#f47230", "Minnesota": "#00b894"}
ABBREV = {"California": "CA", "Montana": "MT", "Minnesota": "MN"}
PT_NAME = {"California": "Califórnia", "Montana": "Montana", "Minnesota": "Minnesota"}
SEASON_PT = {"inverno": "inverno", "primavera": "primavera", "verão": "verão", "outono": "outono"}
INK, INK_2, GRID, LABEL = "#191919", "#666666", "#e6e6e6", "#6a4ce2"
BLOCK_NAMES = {"treino": "treino", "validacao": "validação", "calibracao": "calibração", "teste": "teste"}
FULL_WIDTH = 6.9   # in, \textwidth of ICML (figure*)
COLUMN = 3.3       # in, \columnwidth of ICML (figure)


def style() -> None:
    """Print style: 8 pt text, thin recessive axes, no top/right spines."""
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK_2,
        "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.5, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
        "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42,
    })


def output_dir(name: str) -> Path:
    path = EXPORT_ROOT / name / "figuras_artigo"
    path.mkdir(parents=True, exist_ok=True)
    return path


def save(fig: plt.Figure, folder: Path, stem: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.02)


# ---------------------------------------------------------------- data

def blocks(serie: pd.DataFrame) -> pd.DataFrame:
    """First and last date of each chronological block."""
    b = serie.groupby("split", observed=True)["data"].agg(["min", "max"])
    return b.reindex(list(BLOCK_NAMES))


def station_table(serie: pd.DataFrame) -> pd.DataFrame:
    """One row per station, numbered 1..200: ordered by state (CA, MT, MN) and, inside each state,
    by the week of the seasonal peak (training), so neighbours in the table behave alike."""
    info = ex.station_info(serie["sensor_id"].astype(str).unique())
    profile = ex.seasonal_profile(serie)
    shift = ex.level_shift(serie)
    summary = ex.station_summary(serie, info, profile, shift)
    train = serie[serie["split"] == "treino"]
    summary["completude_treino"] = train.groupby("sensor_id", observed=True)["observado"].mean()
    summary["estado"] = pd.Categorical(summary["estado"], categories=list(STATES), ordered=True)
    summary = summary.sort_values(["estado", "semana_pico", "lat"])
    summary.insert(0, "n", np.arange(1, len(summary) + 1))
    summary["area_km2"] = summary["area_drenagem_mi2"] * 2.58999
    return summary


def monthly(serie: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Monthly mean of y (stations x months) and whether the month has a USGS problem label."""
    month = serie["data"].dt.to_period("M")
    y = serie.pivot_table(index="sensor_id", columns=month, values="y", aggfunc="mean", observed=True)
    flag = serie.pivot_table(index="sensor_id", columns=month, values="anomalia", aggfunc="max",
                             observed=True)
    y.columns = y.columns.to_timestamp() + pd.Timedelta(days=14)
    flag.columns = y.columns
    return y, flag


def _block_lines(ax, b: pd.DataFrame, labels: bool) -> None:
    """Shade the blocks after training and name them on the top panel."""
    ax.axvspan(b.loc["validacao", "min"], b.loc["teste", "max"], color="#f2f2f2", zorder=0, lw=0)
    for split in ("validacao", "calibracao", "teste"):
        ax.axvline(b.loc[split, "min"], color=INK_2, lw=0.6, ls=(0, (2, 2)), zorder=1)
    if labels:
        for split in BLOCK_NAMES:
            start, end = b.loc[split, "min"], b.loc[split, "max"]
            ax.text(start + (end - start) / 2, 1.02, BLOCK_NAMES[split], transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=7, color=INK_2)


# ---------------------------------------------------------------- figure: series by state

def plot_series_by_state(y: pd.DataFrame, table: pd.DataFrame, b: pd.DataFrame,
                         ylim: tuple[float, float] = (-3, 3)) -> plt.Figure:
    """One panel per state: each station's monthly y (thin gray), the 25-75% band and the median of
    the state (color). Shared y scale, so the three regimes can be compared directly."""
    fig, axes = plt.subplots(3, 1, figsize=(FULL_WIDTH, 5.4), sharex=True, sharey=True)
    for i, (ax, (state, color)) in enumerate(zip(axes, STATES.items())):
        ids = table.index[table["estado"] == state]
        m = y.reindex(ids)
        _block_lines(ax, b, labels=i == 0)
        for _, row in m.iterrows():
            ax.plot(m.columns, row.values, color="#9a9a9a", lw=0.35, alpha=0.35, zorder=2)
        q25, q50, q75 = (m.quantile(q) for q in (0.25, 0.5, 0.75))
        ax.fill_between(m.columns, q25, q75, color=color, alpha=0.28, lw=0, zorder=3)
        ax.plot(m.columns, q50, color=color, lw=1.6, zorder=4)
        ax.set_ylim(*ylim)
        ax.set_ylabel("y")
        ax.text(0.005, 0.96, f"{PT_NAME[state]} ({len(ids)} estações)", transform=ax.transAxes, ha="left",
                va="top", fontsize=8, fontweight="bold", color=INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.85), zorder=5)
    handles = [plt.Line2D([], [], color="#9a9a9a", lw=0.8, label="uma estação (média mensal)"),
               plt.Rectangle((0, 0), 1, 1, color="#8c8c8c", alpha=0.35, lw=0, label="25% a 75% das estações do estado"),
               plt.Line2D([], [], color=INK_2, lw=1.6, label="mediana do estado")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    axes[-1].set_xlim(b.loc["treino", "min"], b.loc["teste", "max"])
    fig.tight_layout(rect=(0, 0.035, 1, 1), h_pad=0.6)
    return fig


# ---------------------------------------------------------------- figure: grid of 200 stations

def plot_station_grid(y: pd.DataFrame, flag: pd.DataFrame, table: pd.DataFrame, b: pd.DataFrame,
                      ncols: int = 10, ylim: tuple[float, float] = (-3, 3)) -> plt.Figure:
    """One small panel per station, in table order (number and state above each). Monthly y in the
    state color, months with a USGS problem label as violet ticks at the bottom, gray background
    after training. Shared y scale (values outside are cut at the edge)."""
    n = len(table)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(FULL_WIDTH, 0.43 * nrows + 0.3),
                             sharex=True, sharey=True)
    x = y.columns
    lo, hi = ylim
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, (sensor, row) in zip(axes.flat, table.iterrows()):
        ax.set_axis_on()
        ax.axvspan(b.loc["validacao", "min"], b.loc["teste", "max"], color="#ececec", lw=0, zorder=0)
        ax.axhline(0, color="#cfcfcf", lw=0.4, zorder=1)
        v = y.loc[sensor].clip(lo, hi).values if sensor in y.index else np.full(len(x), np.nan)
        ax.plot(x, v, color=STATES[row["estado"]], lw=0.55, zorder=2)
        if sensor in flag.index:
            hit = x[(flag.loc[sensor] == 1).values]
            ax.plot(hit, np.full(len(hit), lo + 0.15 * (hi - lo) / 6), ls="none", marker="|",
                    ms=2.6, mew=0.6, color=LABEL, zorder=3)
        ax.set_title(f"{row['n']} · {ABBREV[row['estado']]}", fontsize=5.5, fontweight="normal",
                     color=INK, pad=1.2)
        ax.set(xticks=[], yticks=[], ylim=ylim)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.975, bottom=0.035, wspace=0.06, hspace=0.42)
    handles = [plt.Line2D([], [], color=c, lw=1.2, label=PT_NAME[s]) for s, c in STATES.items()]
    handles += [plt.Line2D([], [], ls="none", marker="|", ms=6, mew=1, color=LABEL,
                           label="mês com rótulo de problema"),
                plt.Rectangle((0, 0), 1, 1, color="#ececec", lw=0, label="validação, calibração e teste")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0), fontsize=7)
    return fig


# ---------------------------------------------------------------- appendix table

def _tex(text: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
        text = text.replace(a, b)
    return text


def _short(name: str, limit: int = 44) -> str:
    name = " ".join(str(name).split())
    return name if len(name) <= limit else name[: limit - 1].rstrip() + "…"


def _num(value: float, digits: int = 0) -> str:
    """Brazilian number format for LaTeX: 1\\,234,5 (thin space for thousands, as in the article text)."""
    if pd.isna(value):
        return "--"
    text = f"{value:,.{digits}f}"
    return text.replace(",", "X").replace(".", ",").replace("X", r"\,")


def station_table_latex(table: pd.DataFrame) -> str:
    """Longtable for the one-column appendix (needs \\usepackage{longtable})."""
    head = (r"N\textordmasculine & Estação & Nome & UF & Área (km$^2$) & Vazão mediana (ft$^3$/s) & "
            r"Pico & Completude (\%) & Dias rotulados \\")
    lines = [
        r"% Gerado por src/article_figures.py (notebook 19). Não edite à mão.",
        r"\begingroup\scriptsize\setlength{\tabcolsep}{3.5pt}",
        r"\begin{longtable}{rllcrrlrr}",
        r"\caption{As 200 estações analisadas. Ordem: "
        r"estado e, dentro dele, semana do pico sazonal. Vazão mediana, pico e completude calculados "
        r"no treino; dias rotulados no período inteiro.}\label{tab:estacoes}\\",
        r"\toprule", head, r"\midrule", r"\endfirsthead",
        r"\multicolumn{9}{l}{\emph{(continuação)}}\\", r"\toprule", head, r"\midrule", r"\endhead",
        r"\bottomrule", r"\endlastfoot",
    ]
    for sensor, r in table.iterrows():
        lines.append(" & ".join([
            str(r["n"]), _tex(str(sensor).replace("USGS-", "")), _tex(_short(r["nome"])),
            ABBREV[r["estado"]], _num(r["area_km2"]), _num(r["vazao_mediana_treino"], 1),
            SEASON_PT.get(r["estacao_pico"], "--"), _num(100 * r["completude_treino"], 1),
            _num(r["rotulados_total"]),
        ]) + r" \\")
    lines += [r"\end{longtable}", r"\endgroup"]
    return "\n".join(lines) + "\n"


def build_all(name: str) -> dict:
    """Load the serie, draw both figures and write the table; returns what was made."""
    style()
    serie, _ = ex.load(name)
    folder = output_dir(name)
    table = station_table(serie)
    b = blocks(serie)
    y, flag = monthly(serie)
    fig1 = plot_series_by_state(y, table, b)
    save(fig1, folder, "series_por_estado")
    fig2 = plot_station_grid(y, flag, table, b)
    save(fig2, folder, "grade_estacoes")
    (folder / "tabela_estacoes.tex").write_text(station_table_latex(table), encoding="utf-8")
    table.drop(columns=["lat", "lon"], errors="ignore").to_csv(folder / "tabela_estacoes.csv")
    return {"pasta": folder, "tabela": table, "figuras": (fig1, fig2)}


__all__ = ["build_all", "monthly", "plot_series_by_state", "plot_station_grid", "station_table",
           "station_table_latex", "style"]
