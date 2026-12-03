"""Paper figures and tables of the case study (notebooks 08 and 12).

Only saved data and outputs are read (the base serie and caso_unico/<modelo>/); the one exception
is ``exemplo_picos``, which loads each modelo.pt and redoes the test inference with synthetic peaks
for an illustration (nothing from it is saved). Every figure is 5.5 inches wide, with Portuguese
labels and one color per model; model intervals are the conformal ones (as in the tables).
"""

import json

import matplotlib
import matplotlib.dates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy import stats as st

from . import caso_unico as cu
from .evaluation import apply_forecast_conformal
from .forecast import persistence_forecast

LARGURA = 5.5
MODELOS = ("modelo1_gp", "modelo2_rgp", "modelo3_gplvm")
NOMES = {"modelo1_gp": "M1 GP Student-t", "modelo2_rgp": "M2 RGP-t", "modelo3_gplvm": "M3 GPLVM",
         "persistência": "persistência", "climatologia": "climatologia"}
CORES = {"modelo1_gp": "C0", "modelo2_rgp": "C1", "modelo3_gplvm": "C2",       # as in rmse_horizonte and picos_auc
         "persistência": "C3", "climatologia": "C4"}
BLOCOS = ("treino", "validacao", "calibracao", "teste")
NOME_BLOCO = {"treino": "treino", "validacao": "validação", "calibracao": "calibração", "teste": "teste"}
ESTILO = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
          "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 0.8}
MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]


def _salvar_mostrar(fig, nome):
    cu.salvar_figura(fig, nome, largura=LARGURA)
    plt.show()


def _eixo_meses(ax):
    inicio = pd.date_range("2001-01-01", periods=12, freq="MS").dayofyear
    ax.set_xticks(inicio)
    ax.set_xticklabels(MESES)
    ax.set_xlim(1, 365)


# ================================================================ Part A: descriptive analysis
def descritiva(serie_est) -> pd.DataFrame:
    """Per block, Q (ft3/s) and y on the observed days (hidden and labeled days included): n, mean,
    median, std, min, max, skewness and excess kurtosis (pandas: sample-adjusted estimators)."""
    linhas = []
    for b in BLOCOS:
        g = serie_est[(serie_est["split"] == b) & (serie_est["observado"] == 1)]
        for var, col in (("Q (ft³/s)", "y_bruto"), ("y", "y")):
            x = g[col]
            linhas.append({"bloco": NOME_BLOCO[b], "variavel": var, "n": len(x), "media": x.mean(),
                           "mediana": x.median(), "desvio": x.std(), "minimo": x.min(), "maximo": x.max(),
                           "assimetria": x.skew(), "curtose_excesso": x.kurt()})
    return pd.DataFrame(linhas)


def diferencas_treino(serie_est) -> pd.Series:
    """y[t+1] - y[t] in the training block on the regular grid of t (NaN unless both days are
    observed and visible): the same pairs as cu.sigma_delta."""
    tr = serie_est[serie_est["split"] == "treino"].sort_values("t").set_index("t")
    y = tr["y"].where((tr["observado"] == 1) & (tr["visivel"] == 1))
    return (y.shift(-1) - y).iloc[:-1]


def autocorrelacao(x: pd.Series, lags) -> pd.Series:
    """Sample autocorrelation of a series on a regular grid with missing values: for each lag k,
    mean of (x_t - m)(x_t+k - m) over the pairs with both values, divided by the variance of the
    available values (m = their mean)."""
    v = x.to_numpy(float)
    c = v - np.nanmean(v)
    var = np.nanmean(c ** 2)
    return pd.Series({k: np.nanmean(c[:-k] * c[k:]) / var for k in lags}, name=x.name)


def fig_perfil_sazonal(serie_est):
    """Median and interquartile range of y per day of the year (visible training days), with the
    observed y of each test year as thin lines."""
    tr = serie_est[(serie_est["split"] == "treino") & (serie_est["visivel"] == 1)]
    tr = tr.assign(doy=tr["data"].dt.dayofyear.clip(upper=365))
    q = tr.groupby("doy")["y"].quantile([0.25, 0.5, 0.75]).unstack()
    te = serie_est[(serie_est["split"] == "teste") & (serie_est["observado"] == 1)]
    te = te.assign(doy=te["data"].dt.dayofyear, ano=te["data"].dt.year)
    anos = sorted(te["ano"].unique())
    with plt.rc_context(ESTILO):
        fig, ax = plt.subplots(figsize=(LARGURA, 2.6), layout="constrained")
        ax.fill_between(q.index, q[0.25], q[0.75], color="0.8", lw=0, label="faixa interquartil (treino)")
        ax.plot(q.index, q[0.5], c="k", lw=1.2, label="mediana (treino)")
        for i, a in enumerate(anos):
            g = te[te["ano"] == a].set_index("doy")["y"].reindex(range(1, 367))
            ax.plot(g.index, g, lw=0.7, c=plt.cm.viridis(0.15 + 0.7 * i / max(len(anos) - 1, 1)), label=f"teste {a}")
        _eixo_meses(ax)
        ax.set_ylabel("y"); ax.set_xlabel("dia do ano")
        ax.set_title(f"{cu.ESTACAO}: perfil sazonal de y (treino) e anos do teste")
        fig.legend(loc="outside lower center", ncol=3, frameon=False)
        _salvar_mostrar(fig, "perfil_sazonal")


def fig_diferencas(serie_est) -> dict:
    """Histogram of the daily differences of y (training, consecutive visible days) with the
    Normal of the same mean and std, and their QQ-plot against the Normal."""
    d = diferencas_treino(serie_est).dropna()
    m, s, k = d.mean(), d.std(), d.kurt()
    with plt.rc_context(ESTILO):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(LARGURA, 2.4), layout="constrained")
        a1.hist(d, bins=80, density=True, color="0.6", label="diferenças")
        x = np.linspace(d.min(), d.max(), 400)
        a1.plot(x, st.norm.pdf(x, m, s), c="C3", label="Normal (mesma\nmédia e desvio)")
        a1.set_yscale("log"); a1.set_ylim(1e-3, None)
        a1.set_xlabel("y[t+1] − y[t]"); a1.set_ylabel("densidade (escala log)"); a1.legend(frameon=False, fontsize=6)
        (teo, obs), _ = st.probplot(d, dist="norm")
        a2.plot(teo, obs, ".", ms=2, c="0.3")
        a2.plot(teo, m + s * teo, c="C3", label="Normal (mesma média e desvio)")
        a2.set_xlabel("quantis teóricos da Normal padrão"); a2.set_ylabel("quantis observados")
        fig.suptitle(f"Diferenças diárias de y no treino ({len(d)} pares de dias consecutivos visíveis)\n"
                     f"curtose em excesso = {k:.1f}, σ_Δ = {s:.4f}")
        _salvar_mostrar(fig, "diferencas_diarias")
    return {"pares": len(d), "media": m, "sigma_delta": s, "curtose_excesso": k, "assimetria": d.skew()}


def fig_autocorrelacao(serie_est, max_lag: int = 60) -> pd.DataFrame:
    """Autocorrelation of y and of its daily differences, lags 1..max_lag, training block."""
    tr = serie_est[serie_est["split"] == "treino"].sort_values("t").set_index("t")
    y = tr["y"].where((tr["observado"] == 1) & (tr["visivel"] == 1)).rename("y")
    lags = range(1, max_lag + 1)
    acf = pd.concat([autocorrelacao(y, lags), autocorrelacao(diferencas_treino(serie_est).rename("diferenças diárias"), lags)],
                    axis=1).rename_axis("defasagem")
    with plt.rc_context(ESTILO):
        fig, ax = plt.subplots(figsize=(LARGURA, 2.4), layout="constrained")
        ax.plot(acf.index, acf["y"], "o-", ms=2, c="k", label="y")
        ax.plot(acf.index, acf["diferenças diárias"], "s-", ms=2, c="0.55", label="diferenças diárias de y")
        for h in cu.H_OFICIAIS:
            ax.axvline(h, c="gray", lw=0.6, ls="--")
        ax.axhline(0, c="k", lw=0.5)
        ax.set_xlabel("defasagem (dias)"); ax.set_ylabel("autocorrelação"); ax.set_xlim(0, max_lag + 1)
        ax.set_title("Autocorrelação no treino (linhas verticais em 1, 7 e 30 dias)")
        ax.legend(frameon=False)
        _salvar_mostrar(fig, "autocorrelacao")
    return acf


def contagem_mensal(serie_est) -> dict:
    """Missing days (no value) and labeled days per year and month."""
    s = serie_est.assign(ano=serie_est["data"].dt.year, mes=serie_est["data"].dt.month)
    out = {}
    for nome, col in (("faltantes", s["observado"] == 0), ("rotulados", s["anomalia"] == 1)):
        t = s.assign(v=col.astype(int)).pivot_table(index="ano", columns="mes", values="v", aggfunc="sum", fill_value=0)
        t.columns = [MESES[m - 1] for m in t.columns]
        t["total"] = t.sum(axis=1)
        out[nome] = t
    return out


# ================================================================ Part B: results
def carregar_saidas() -> dict:
    """resultados.parquet (conformal intervals), forecast.parquet (conformal) and config.json."""
    return {m: {"out": pd.read_parquet(cu.PASTA / m / "resultados.parquet"),
                "prev": pd.read_parquet(cu.PASTA / m / "forecast.parquet"),
                "cfg": json.loads((cu.PASTA / m / "config.json").read_text(encoding="utf-8"))} for m in MODELOS}


def janela_mais_escondidos(serie_est, dias: int = 120) -> tuple:
    """First and last t of the window of ``dias`` consecutive test days with the most hidden days
    (the earliest one in a tie)."""
    te = serie_est[serie_est["split"] == "teste"].sort_values("t")
    n = te["escondido_aval"].rolling(dias).sum().to_numpy()
    fim = int(np.nanargmax(n))
    return int(te["t"].iloc[fim - dias + 1]), int(te["t"].iloc[fim]), int(n[fim])


def _escondidos(serie_est, out, t0=None, t1=None):
    d = serie_est.merge(out[["t", "media", "q025", "q975"]], on="t")
    d = d[(d["split"] == "teste") & (d["escondido_aval"] == 1)].dropna(subset=["media"])
    if t0 is not None:
        d = d[d["t"].between(t0, t1)]
    return d


def _rmse_cob(d):
    return float(np.sqrt(((d["y"] - d["media"]) ** 2).mean())), float(d["y"].between(d["q025"], d["q975"]).mean())


def fig_reconstrucao_zoom(serie_est, saidas, janela) -> pd.DataFrame:
    """Three stacked panels (same y axis): observed visible days in the window, and each hidden
    day with its true value (open circle) and the prediction with the conformal 95% interval."""
    t0, t1 = janela[:2]
    w = serie_est[serie_est["t"].between(t0, t1)]
    linhas = {}
    with plt.rc_context(ESTILO):
        fig, axes = plt.subplots(3, 1, figsize=(LARGURA, 6), sharex=True, sharey=True, layout="constrained")
        for ax, m in zip(axes, MODELOS):
            d = _escondidos(serie_est, saidas[m]["out"], t0, t1)
            rmse, cob = _rmse_cob(d)
            linhas[NOMES[m]] = {"dias escondidos": len(d), "RMSE": rmse, "cobertura": cob}
            ax.plot(w["data"], w["y"].where(w["visivel"] == 1), c="k", lw=0.6, label="observado (dias visíveis)")
            ax.errorbar(d["data"], d["media"], yerr=[d["media"] - d["q025"], d["q975"] - d["media"]], fmt="o", ms=3,
                        c=CORES[m], elinewidth=0.8, capsize=1.5, label="previsto, com intervalo de 95% conformal")
            ax.plot(d["data"], d["y"], "o", ms=4, mfc="none", mec="k", mew=0.8, label="valor real do dia escondido")
            ax.set_ylabel("y")
            ax.set_title(f"{NOMES[m]}: RMSE = {rmse:.3f}, cobertura 95% = {cob:.0%} ({len(d)} dias escondidos)")
        axes[-1].xaxis.set_major_locator(matplotlib.dates.MonthLocator())
        axes[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%Y"))
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False)
        fig.suptitle(f"Reconstrução no teste, {w['data'].min():%d/%m/%Y} a {w['data'].max():%d/%m/%Y}\n"
                     f"(janela de {t1 - t0 + 1} dias com mais dias escondidos)")
        _salvar_mostrar(fig, "reconstrucao_zoom")
    return pd.DataFrame(linhas).T


def fig_reconstrucao_dispersao(serie_est, saidas) -> pd.DataFrame:
    """Observed x predicted on the hidden test days, with the conformal 95% interval, y = x and
    the same limits in the three panels."""
    ds = {m: _escondidos(serie_est, saidas[m]["out"]) for m in MODELOS}
    lo = min(min(d["q025"].min(), d["y"].min()) for d in ds.values())
    hi = max(max(d["q975"].max(), d["y"].max()) for d in ds.values())
    pad = 0.03 * (hi - lo)
    lim = (lo - pad, hi + pad)
    linhas = {}
    with plt.rc_context(ESTILO):
        fig, axes = plt.subplots(1, 3, figsize=(LARGURA, 2.4), sharex=True, sharey=True, layout="constrained")
        for ax, m in zip(axes, MODELOS):
            d = ds[m]
            rmse, cob = _rmse_cob(d)
            linhas[NOMES[m]] = {"dias escondidos": len(d), "RMSE": rmse, "cobertura": cob}
            ax.plot(lim, lim, c="k", lw=0.6, ls="--", label="y = x")
            ax.errorbar(d["y"], d["media"], yerr=[d["media"] - d["q025"], d["q975"] - d["media"]], fmt="o", ms=2,
                        c=CORES[m], elinewidth=0.5, alpha=0.8)
            ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
            ax.set_title(f"{NOMES[m]}\nRMSE = {rmse:.3f}\ncobertura 95% = {cob:.1%}")
            ax.set_xlabel("y observado")
        axes[0].set_ylabel("y previsto\n(intervalo de 95% conformal)")
        _salvar_mostrar(fig, "reconstrucao_dispersao")
    return pd.DataFrame(linhas).T


def origens_ilustrativas(serie_est, alvos) -> pd.DataFrame:
    """Three test origins with all 30 horizons, chosen by the observed behaviour (illustration
    only): largest rise and largest fall of y over the next 30 days, and the origin closest to
    the largest y of the test block (observed values)."""
    a = alvos[alvos["split"] == "teste"]
    completas = np.sort(a.groupby("origem")["h"].max().loc[lambda h: h == 30].index.to_numpy())
    y = serie_est.set_index("t")["y"].where(serie_est.set_index("t")["observado"] == 1)
    dif = pd.Series({o: y.get(o + 30) - y.get(o) for o in completas}).dropna()
    te = serie_est[(serie_est["split"] == "teste") & (serie_est["observado"] == 1)]
    t_max = int(te.loc[te["y"].idxmax(), "t"])
    pico = int(completas[np.argmin(np.abs(completas - t_max))])
    datas = serie_est.set_index("t")["data"]
    linhas = [("subida", int(dif.idxmax()), f"maior subida de y em 30 dias ({dif.max():+.2f})"),
              ("pico", pico, f"origem mais próxima do maior y do teste ({datas[t_max]:%d/%m/%Y}, y = {y[t_max]:.2f})"),
              ("recessão", int(dif.idxmin()), f"maior queda de y em 30 dias ({dif.min():+.2f})")]
    return pd.DataFrame([{"tipo": k, "origem": o, "data_origem": datas[o], "criterio": c} for k, o, c in linhas])


def fig_forecast_origens(serie_est, alvos, saidas, origens) -> None:
    """One column per origin, one row per model (and persistence): observed y from 30 days
    before to 30 days after the origin, and the mean and conformal 95% band for h = 1..30."""
    sel = alvos[alvos["origem"].isin(origens["origem"])]
    pers = persistence_forecast(serie_est, sel, cu.ALPHA)
    fp = pd.Series(saidas["modelo1_gp"]["cfg"]["fatores_forecast"]["persistência"]).rename(index=int)
    prevs = {m: saidas[m]["prev"] for m in MODELOS} | {"persistência": apply_forecast_conformal(pers, fp)}
    linhas = list(MODELOS) + ["persistência"]
    y = serie_est.set_index("t")["y"].where(serie_est.set_index("t")["observado"] == 1)
    with plt.rc_context(ESTILO):
        fig, axes = plt.subplots(len(linhas), 3, figsize=(LARGURA, 6.6), sharex=True, sharey="col", layout="constrained")
        for j, r in enumerate(origens.itertuples()):
            o = r.origem
            obs = y.loc[o - 30: o + 30]
            for i, m in enumerate(linhas):
                ax = axes[i, j]
                p = prevs[m]
                p = p[p["origem"] == o].sort_values("h")
                ax.plot(obs.index - o, obs, c="k", lw=0.6, label="observado")
                ax.axvline(0, c="gray", lw=0.6, ls="--")
                ax.fill_between(p["h"], p["q025"], p["q975"], color=CORES[m], alpha=0.25, lw=0, label="intervalo de 95% conformal")
                ax.plot(p["h"], p["media"], c=CORES[m], lw=1.1, label="média prevista")
                if i == 0:
                    ax.set_title(f"{r.tipo}\norigem {r.data_origem:%d/%m/%Y}")
                if j == 0:
                    ax.set_ylabel(f"{NOMES[m]}\ny")
                if i == len(linhas) - 1:
                    ax.set_xlabel("dias após a origem")
        fig.legend([Line2D([], [], c="k", lw=0.6), Line2D([], [], c="0.4", lw=1.1), Patch(color="0.4", alpha=0.25),
                    Line2D([], [], c="gray", lw=0.6, ls="--")],
                   ["observado", "média prevista (h = 1 a 30)", "intervalo de 95% conformal", "origem"],
                   loc="outside upper center", ncol=4, frameon=False)
        fig.get_layout_engine().set(rect=(0, 0.045, 1, 0.955))
        fig.text(0.5, 0.004, "Intervalos de 95% com o fator conformal de cada horizonte. As origens foram escolhidas "
                 "pelo comportamento observado, só para ilustrar.", ha="center", va="bottom", wrap=True, fontsize=6.5)
        _salvar_mostrar(fig, "forecast_origens")


def exemplo_picos(serie_est, semente: int = 0, multiplo: float = 2.0, meia_janela: int = 30) -> dict:
    """Illustration only (nothing is saved): peaks of ``semente`` with amplitude multiplo x sigma_delta,
    inserted in the test block; each saved model (modelo.pt) redoes only the test inference and
    scores the days of a 60-day window around one peak day. To show a peak day and a control day
    together, the window is centered between the peak day and its nearest control day, for the
    closest such pair that fits in the window (the earliest in a tie); without one, it is
    centered on the first peak day whose window fits in the test."""
    from .caso_unico_modelos import MODELOS as ADAPTADORES
    picos = cu.lista_picos(serie_est, semente)
    amp = multiplo * cu.PICOS["sigma_delta"]
    te = serie_est.loc[serie_est["split"] == "teste", "t"]
    n = 2 * meia_janela
    cabe = lambda a: a >= te.min() and a + n - 1 <= te.max()
    pares = []
    for p in picos.loc[picos["pico"] == 1, "t"]:
        c = picos.loc[picos["pico"] == 0, "t"]
        c = int(c.iloc[np.argmin(np.abs(c - p))])
        inicio = (p + c) // 2 - meia_janela
        if abs(p - c) <= n - 10 and cabe(inicio):
            pares.append((abs(p - c), int(p), inicio))
    if pares:
        _, dia, inicio = min(pares)
    else:
        dia = int(next(p for p in picos.loc[picos["pico"] == 1, "t"] if cabe(p - meia_janela)))
        inicio = dia - meia_janela
    dias = np.arange(inicio, inicio + n)
    sp = cu.inserir_picos(serie_est, picos, amp)
    escores = {}
    for m in MODELOS:
        out = ADAPTADORES[m][1](cu.carregar_modelo(m), sp, "teste", dias=dias)
        escores[m] = out.set_index("t")["escore"].reindex(dias)
    return {"dia": dia, "dias": dias, "amplitude": amp, "multiplo": multiplo, "semente": semente,
            "picos": picos[picos["t"].between(dias[0], dias[-1])], "escores": escores}


def _faixas(ts):
    """Runs of consecutive days (first, last)."""
    ts = np.sort(np.asarray(ts))
    if len(ts) == 0:
        return []
    quebras = np.flatnonzero(np.diff(ts) > 1)
    return list(zip(ts[np.r_[0, quebras + 1]], ts[np.r_[quebras, len(ts) - 1]]))


def fig_escore_teste(serie_est, saidas, exemplo) -> None:
    """Three panels with the daily score of each model on the whole test block (threshold λ,
    labeled days shaded, alerts marked) and a fourth with the synthetic-peak example: the score
    of each model as its rank in the calibration scores (λ is the 0.99 rank)."""
    datas = serie_est.set_index("t")["data"]
    te = serie_est[serie_est["split"] == "teste"]
    rot = _faixas(te.loc[te["anomalia"] == 1, "t"])
    um_dia = pd.Timedelta(days=1)
    with plt.rc_context(ESTILO):
        fig = plt.figure(figsize=(LARGURA, 7.6), layout="constrained")
        gs = fig.add_gridspec(4, 1, height_ratios=[1, 1, 1, 1.25])
        ax0 = None
        for i, m in enumerate(MODELOS):
            ax = fig.add_subplot(gs[i], sharex=ax0)
            ax0 = ax0 or ax
            lam = saidas[m]["cfg"]["limiar"]
            d = serie_est.merge(saidas[m]["out"][["t", "escore", "alerta"]], on="t")
            d = d[(d["split"] == "teste") & (d["visivel"] == 1)]
            for a, b in rot:
                ax.axvspan(datas[a] - um_dia / 2, datas[b] + um_dia / 2, color="C3", alpha=0.15, lw=0)
            ax.plot(d["data"], d["escore"], c=CORES[m], lw=0.6)
            ax.axhline(lam, c="k", ls="--", lw=0.7)
            al = d[d["alerta"] == 1]
            ax.plot(al["data"], al["escore"], "v", ms=4, mfc="none", mec="k")
            if m == "modelo3_gplvm":
                ax.set_ylabel("−log p\n(escala linear)")
            else:
                ax.set_yscale("log"); ax.set_ylabel("1/E[τ]\n(escala log)")
            ax.set_title(f"{NOMES[m]}: escore diário no teste (λ = {lam:.4g}, {len(al)} alertas)")
            if i < 2:
                ax.tick_params(labelbottom=False)
            else:
                ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=(1, 4, 7, 10)))
                ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%Y"))
        fig.legend([Patch(color="C3", alpha=0.15), Line2D([], [], c="0.4", lw=0.6), Line2D([], [], c="k", ls="--", lw=0.7),
                    Line2D([], [], ls="", marker="v", ms=4, mfc="none", mec="k")],
                   ["dia rotulado (USGS)", "escore diário", "limiar λ (config.json)", "alerta (escore > λ)"],
                   loc="outside upper center", ncol=4, frameon=False)
        ax = fig.add_subplot(gs[3])
        x = exemplo["dias"] - exemplo["dia"]
        for m in MODELOS:
            o = saidas[m]["out"].merge(serie_est[["t", "split", "visivel"]], on="t")
            cal = np.sort(o.loc[(o["split"] == "calibracao") & (o["visivel"] == 1), "escore"].dropna().to_numpy())
            e = exemplo["escores"][m].to_numpy()
            posto = np.where(np.isnan(e), np.nan, np.searchsorted(cal, e, side="right") / len(cal))
            ax.plot(x, posto, "o-", ms=2, c=CORES[m], label=NOMES[m])
        pk = exemplo["picos"]
        for k, t in enumerate(pk.loc[pk["pico"] == 1, "t"]):
            x0 = t - exemplo["dia"]
            ax.axvspan(x0 - 0.5, x0 + 0.5, color="C3", alpha=0.3, lw=0, label="dia com pico" if k == 0 else None)
        for k, t in enumerate(pk.loc[pk["pico"] == 0, "t"]):
            x0 = t - exemplo["dia"]
            ax.axvspan(x0 - 0.5, x0 + 0.5, color="0.5", alpha=0.3, lw=0, label="dia de controle" if k == 0 else None)
        ax.axhline(0.99, c="k", ls="--", lw=0.7, label="λ (posto 0,99)")
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlabel(f"dias em relação ao dia com pico ({datas[exemplo['dia']]:%d/%m/%Y})")
        ax.set_ylabel("posto do escore\nna calibração")
        ax.set_title(f"Exemplo de pico sintético: semente {exemplo['semente']}, amplitude "
                     f"{exemplo['multiplo']:.0f} σ_Δ = {exemplo['amplitude']:.3f} em y")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3, frameon=False, fontsize=6)
        _salvar_mostrar(fig, "escore_teste")
