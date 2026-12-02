"""Case study on one station: the protocol shared by the three models, written once.

Each model notebook (09, 10, 11) implements three functions with the same signature and calls
the functions below for everything else:

    ajustar(serie_est, hiper, iters)                     -> modelo  (fitted on visible training days)
    reconstruir(modelo, serie_est, bloco, dias=None)     -> out     (sensor_id, t, media, q025, q975, escore, logp)
    prever(modelo, serie_est, alvos)                     -> prev    (sensor_id, origem, h, media, q025, q975)

``dias`` only restricts which days are returned; each model's inference keeps using what it
normally uses. The protocol (fixed before running) is in docs/caso_unico.md.
"""

import json
import time
from dataclasses import asdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import EXPORT_ROOT
from .evaluation import (
    _auc, add_alerts, apply_conformal, apply_forecast_conformal, conformal_factor,
    detection_metrics, forecast_conformal_factors, forecast_metrics, reconstruction_metrics,
    select_hyperparameters, threshold_from_calibration,
)
from .forecast import ForecastConfig, climatology_forecast, forecast_targets, persistence_forecast

# ---------------------------------------------------------------- protocol (fixed before running)
NOME = "serie_2010_2025_200est"
ESTACAO = "USGS-11224000"
SEMENTE = 0
FC = ForecastConfig(horizons=tuple(range(1, 31)), origin_step=7)   # origins every 7 days, h = 1..30
H_OFICIAIS = [1, 7, 30]                                            # horizons of the comparison
ALPHA = 0.05                                                       # 95% intervals
QUANTIL_LIMIAR = 0.99                                              # alert threshold (calibracao)
PICOS = {"sementes": tuple(range(20)), "amplitudes": (1.0, 2.0, 3.0), "espaco": 30}
ITERS_CONVERGENCIA = {"janela": 200, "tol": 0.02}                  # rule of ``iters_por_convergencia``
PASTA = EXPORT_ROOT / NOME / "caso_unico"


def protocolo() -> dict:
    """The fixed settings, saved in every config.json."""
    return {"base": NOME, "estacao": ESTACAO, "semente": SEMENTE, "forecast": asdict(FC),
            "h_oficiais": H_OFICIAIS, "alpha": ALPHA, "quantil_limiar": QUANTIL_LIMIAR,
            "picos": PICOS, "iters_convergencia": ITERS_CONVERGENCIA,
            "regra": "média dos postos (IS em h = 1, 7, 30 e NLPD); desempate pelo IS médio; "
                     "sensibilidade: regra dos 2% (select_hyperparameters)"}


# ---------------------------------------------------------------- data
def carregar(nome: str = NOME, estacao: str = ESTACAO):
    """The shared serie filtered to the station, its normalization stats and the forecast targets."""
    serie = pd.read_parquet(EXPORT_ROOT / f"{nome}.parquet")
    serie_est = serie[serie["sensor_id"] == estacao].sort_values("t").reset_index(drop=True)
    if serie_est.empty:
        raise ValueError(f"Estação {estacao} ausente na base {nome}.")
    stats = pd.read_csv(EXPORT_ROOT / f"{nome}_stats.csv", index_col="sensor_id").loc[[estacao]]
    return serie_est, stats, forecast_targets(serie_est, FC)


def resumo_blocos(serie_est: pd.DataFrame) -> pd.DataFrame:
    """Days, visible, hidden and labeled days per block."""
    return (serie_est.groupby("split", sort=False)
            .agg(dias=("t", "size"), visiveis=("visivel", "sum"),
                 escondidos=("escondido_aval", "sum"), rotulos=("anomalia", "sum")))


def treino_visivel(serie_est: pd.DataFrame) -> pd.DataFrame:
    return serie_est[(serie_est["split"] == "treino") & (serie_est["visivel"] == 1)]


# ---------------------------------------------------------------- iterations
def iters_por_convergencia(history, janela: int = ITERS_CONVERGENCIA["janela"],
                           tol: float = ITERS_CONVERGENCIA["tol"]) -> int:
    """Iterations needed by Stage A, read only from the training loss of a long reference run:
    the first iteration after which the moving average (``janela``) stays within ``tol`` of the
    total drop from its final level. Rounded up to a multiple of 100."""
    m = pd.Series(np.asarray(history, float)).rolling(janela).mean().dropna()
    final, queda = m.iloc[-1], abs(m.iloc[0] - m.iloc[-1])
    fora = np.flatnonzero((m - final).abs().to_numpy() > tol * max(queda, 1e-12))
    pos = 0 if len(fora) == 0 else min(fora[-1] + 1, len(m) - 1)
    return int(np.ceil((m.index[pos] + 1) / 100) * 100)


def plot_loss(history, iters=None, titulo=""):
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(history, lw=0.4, alpha=0.5, label="loss por iteração")
    ax.plot(pd.Series(history).rolling(ITERS_CONVERGENCIA["janela"]).mean(), lw=1.5, label="média móvel")
    if iters is not None:
        ax.axvline(iters, c="C3", ls="--", label=f"ITERS = {iters}")
    ax.set_xlabel("iteração"); ax.set_ylabel("loss do treino"); ax.set_title(titulo); ax.legend()
    plt.tight_layout(); plt.show()


# ---------------------------------------------------------------- hyperparameter selection
def metricas_validacao(serie_est, alvos, out, prev) -> dict:
    """What the selection rule reads: NLPD of the hidden validation days and the forecast
    interval score at each official horizon (before any conformal factor)."""
    rec = reconstruction_metrics(serie_est, out, split="validacao", alpha=ALPHA)
    fc = forecast_metrics(alvos, prev, split="validacao", alpha=ALPHA)
    return {"nlpd": float(rec["nlpd"]),
            **{f"is_h{h}": float(fc.loc[h, "interval_score"]) for h in H_OFICIAIS},
            "is_forecast": float(fc.loc[H_OFICIAIS, "interval_score"].mean()),
            **{f"rmse_h{h}": float(fc.loc[h, "rmse"]) for h in H_OFICIAIS}}


def alvos_selecao(alvos: pd.DataFrame) -> pd.DataFrame:
    """Validation targets at the official horizons only (same origins; enough for the rule)."""
    return alvos[(alvos["split"] == "validacao") & alvos["h"].isin(H_OFICIAIS)]


def ordenar_candidatos(res: pd.DataFrame) -> pd.DataFrame:
    """Selection rule, declared before running (the same for the three models):
    posto_is   = mean of the ranks of the interval score in h = 1, 7 and 30;
    posto_nlpd = rank of the NLPD on the hidden validation days;
    nota       = mean of the two ranks (lower is better); ties broken by the lower is_forecast.
    Sensitivity: ``vencedor_2pct`` marks the winner of the 2% rule (select_hyperparameters).
    Ranks ignore distances, so the table also shows how far each candidate is from the best."""
    res = res.reset_index(drop=True).copy()
    escolhido, elegiveis = select_hyperparameters(res.rename(columns={"is_forecast": "interval_score_forecast"}))
    res["elegivel_2pct"] = elegiveis.to_numpy()
    res["vencedor_2pct"] = res.index == escolhido.name
    res["posto_is"] = pd.concat([res[f"is_h{h}"].rank() for h in H_OFICIAIS], axis=1).mean(axis=1)
    res["posto_nlpd"] = res["nlpd"].rank()
    res["nota"] = res[["posto_is", "posto_nlpd"]].mean(axis=1)
    res["is_vs_melhor_%"] = 100 * (res["is_forecast"] / res["is_forecast"].min() - 1)
    res["nlpd_vs_melhor"] = res["nlpd"] - res["nlpd"].min()
    return res.sort_values(["nota", "is_forecast"], kind="stable").reset_index(drop=True)


def buscar(grade, ajustar, reconstruir, prever, serie_est, alvos, iters, log=print) -> pd.DataFrame:
    """Full grid search on the validation block: every candidate is fitted on the training days
    with the same ``iters`` and scored by ``metricas_validacao``; returns ``ordenar_candidatos``."""
    av = alvos_selecao(alvos)
    linhas = []
    for i, hiper in enumerate(grade, 1):
        t0 = time.time()
        modelo = ajustar(serie_est, hiper, iters)
        m = metricas_validacao(serie_est, alvos, reconstruir(modelo, serie_est, "validacao"),
                               prever(modelo, serie_est, av))
        linhas.append({**hiper, **m, "minutos": (time.time() - t0) / 60})
        log(f"{i}/{len(grade)} {hiper} | nlpd {m['nlpd']:.3f} | is {m['is_forecast']:.3f} "
            f"| {linhas[-1]['minutos']:.1f} min")
    return ordenar_candidatos(pd.DataFrame(linhas))


# ---------------------------------------------------------------- calibration
def linhas_de_base(serie_est, alvos) -> dict:
    return {"persistência": persistence_forecast(serie_est, alvos, ALPHA),
            "climatologia": climatology_forecast(serie_est, alvos, ALPHA)}


def calibrar(serie_est, alvos, out, prev, bases) -> dict:
    """Threshold and conformal factors, all from the calibracao block of the station."""
    return {"limiar": threshold_from_calibration(serie_est, out, QUANTIL_LIMIAR),
            "fator_reconstrucao": conformal_factor(serie_est, out, ALPHA),
            "fatores_forecast": {"modelo": forecast_conformal_factors(alvos, prev, ALPHA),
                                 **{n: forecast_conformal_factors(alvos, b, ALPHA) for n, b in bases.items()}}}


def aplicar_calibracao(calib, out, prev, bases):
    """Returns (out, prev, bases) with the conformal intervals and the alerts."""
    out_c = add_alerts(apply_conformal(out, calib["fator_reconstrucao"]), calib["limiar"])
    prev_c = apply_forecast_conformal(prev, calib["fatores_forecast"]["modelo"])
    bases_c = {n: apply_forecast_conformal(b, calib["fatores_forecast"][n]) for n, b in bases.items()}
    return out_c, prev_c, bases_c


def tabela_fatores(calib) -> pd.DataFrame:
    f = pd.DataFrame(calib["fatores_forecast"]).loc[H_OFICIAIS]
    f.index = [f"forecast h = {h}" for h in f.index]
    return pd.concat([pd.DataFrame({"modelo": [calib["fator_reconstrucao"]]}, index=["reconstrução"]), f])


# ---------------------------------------------------------------- evaluation
def _vence_persistencia(alvos, prev, persistencia, split):
    erro = {}
    for nome, p in (("modelo", prev), ("persistencia", persistencia)):
        d = alvos.merge(p, on=["sensor_id", "origem", "h"], how="inner")
        d = d[(d["split"] == split) & (d["avaliar"] == 1) & d["h"].isin(H_OFICIAIS)]
        erro[nome] = d.set_index(["origem", "h"]).eval("abs(y - media)")
    e = pd.concat(erro, axis=1).dropna()
    g = e.groupby(level="h")
    return pd.DataFrame({"origens": g.size(), "modelo_vence": g.apply(lambda x: int((x["modelo"] < x["persistencia"]).sum()))})


def avaliar(serie_est, alvos, stats, out, out_c, prev, prev_c, bases, bases_c, limiar,
            split="teste", nome_modelo="modelo") -> dict:
    """Tables of one block, in the y scale and in ft3/s (the NLPD is always in the y scale):
    reconstruction and forecast before and after the conformal factor, origins where the model
    beats persistence, and detection against the USGS labels."""
    escalas = (("y", None), ("ft³/s", stats))
    rec = {(esc, iv): reconstruction_metrics(serie_est, o, split, st, ALPHA)
           for esc, st in escalas for iv, o in (("bruto", out), ("conformal", out_c))}
    previsoes = {nome_modelo: (prev, prev_c), **{n: (bases[n], bases_c[n]) for n in bases}}
    fc = {(esc, nome, iv, h): row
          for esc, st in escalas for nome, par in previsoes.items()
          for iv, p in zip(("bruto", "conformal"), par)
          for h, row in forecast_metrics(alvos, p, split, st, ALPHA).loc[H_OFICIAIS].iterrows()}
    return {
        "reconstrucao": pd.DataFrame(rec).T.rename_axis(["escala", "intervalo"]),
        "forecast": pd.DataFrame(fc).T.rename_axis(["escala", "modelo", "intervalo", "h"]),
        "vence_persistencia": _vence_persistencia(alvos, prev, bases["persistência"], split),
        "deteccao": detection_metrics(serie_est, out_c, limiar, split=split).to_frame("valor"),
    }


# ---------------------------------------------------------------- synthetic peaks
def lista_picos(serie_est, semente, espaco: int = PICOS["espaco"]) -> pd.DataFrame:
    """Days of the test block that are visible, unlabeled and not hidden, at least ``espaco``
    days apart (random order fixed by ``semente``); half get a peak (pico = 1), half are controls."""
    s = serie_est
    cand = s.loc[(s["split"] == "teste") & (s["visivel"] == 1) & (s["anomalia"] == 0)
                 & (s["escondido_aval"] == 0), "t"].to_numpy()
    rng = np.random.default_rng(semente)
    dias = []
    for t in rng.permutation(cand):
        if all(abs(t - d) >= espaco for d in dias):
            dias.append(int(t))
    dias = np.sort(dias)
    pico = np.zeros(len(dias), int)
    pico[rng.permutation(len(dias))[: len(dias) // 2]] = 1
    return pd.DataFrame({"t": dias, "pico": pico})


def inserir_picos(serie_est, picos, amplitude) -> pd.DataFrame:
    """The station series with +amplitude (y scale) on the peak days."""
    s = serie_est.copy()
    s.loc[s["t"].isin(picos.loc[picos["pico"] == 1, "t"]), "y"] += amplitude
    return s


def rodar_picos(reconstruir, modelo, serie_est, sementes=PICOS["sementes"],
                amplitudes=PICOS["amplitudes"], log=print) -> pd.DataFrame:
    """For each seed and amplitude: insert the peaks, redo the inference on the test block and
    compare the scores of peak days and control days (AUC)."""
    linhas = []
    for sem in sementes:
        picos = lista_picos(serie_est, sem)
        for a in amplitudes:
            out = reconstruir(modelo, inserir_picos(serie_est, picos, a), "teste", dias=picos["t"].to_numpy())
            d = picos.merge(out[["t", "escore"]], on="t", how="left")
            ok = d["escore"].notna()
            linhas.append({"semente": sem, "amplitude": a, "n_pico": int(d["pico"].sum()),
                           "n_controle": int((d["pico"] == 0).sum()), "sem_escore": int((~ok).sum()),
                           "auc": _auc(d.loc[ok, "pico"], d.loc[ok, "escore"])})
        log(f"picos: semente {sem} pronta")
    return pd.DataFrame(linhas)


def resumo_picos(res: pd.DataFrame) -> pd.DataFrame:
    return res.groupby("amplitude")["auc"].agg(auc_media="mean", auc_min="min", auc_max="max", sementes="size")


# ---------------------------------------------------------------- figures
def alvos_continuos(serie_est, ate="validacao") -> pd.DataFrame:
    """One single origin (last training day) predicting every day of block ``ate``: the
    continuous curve for the figures (never enters the metrics)."""
    origem = int(serie_est.loc[serie_est["split"] == "treino", "t"].max())
    t = serie_est.loc[serie_est["split"] == ate, "t"].to_numpy()
    return pd.DataFrame({"sensor_id": serie_est["sensor_id"].iloc[0], "origem": origem, "h": t - origem, "t": t})


def plot_continuo(serie_est, curva, titulo, corte=None, rotulo_corte="fim do treino"):
    """Observed series (visible days) vs one continuous predicted curve with its 95% band.
    ``curva`` has t, media, q025, q975; ``corte`` is the day t of a dashed vertical line."""
    datas = serie_est.set_index("t")["data"]
    c = curva.sort_values("t").assign(data=lambda d: d["t"].map(datas))
    obs = serie_est[(serie_est["visivel"] == 1) & serie_est["t"].between(c["t"].min(), c["t"].max())]
    fig, ax = plt.subplots(figsize=(15, 5))
    ax.fill_between(c["data"], c["q025"], c["q975"], color="C0", alpha=0.15, lw=0, label="intervalo 95%")
    ax.plot(obs["data"], obs["y"], c="k", lw=0.5, label="observado (visível)")
    ax.plot(c["data"], c["media"], c="C0", lw=1, label="média prevista")
    if corte is not None:
        ax.axvline(datas[corte], c="C3", ls="--", lw=1, label=rotulo_corte)
    ax.set_title(f"{ESTACAO}: {titulo}"); ax.set_ylabel("y"); ax.legend(loc="upper left")
    plt.tight_layout(); plt.show()


def plot_forecast(serie_est, prev, split="validacao", titulo=""):
    """Forecasts in one block: each origin (gray line) with the predicted mean of every horizon
    and its 95% band; dots mark the official horizons."""
    datas = serie_est.set_index("t")["data"]
    s = serie_est[serie_est["split"] == split]
    p = prev.assign(t=lambda d: d["origem"] + d["h"])
    p = p[p["t"].isin(s["t"])].assign(data=lambda d: d["t"].map(datas))
    fig, ax = plt.subplots(figsize=(15, 5))
    vis = s[s["visivel"] == 1]
    ax.plot(vis["data"], vis["y"], c="k", lw=0.6, label="observado (visível)")
    for j, (o, g) in enumerate(p.sort_values("h").groupby("origem")):
        ax.axvline(datas[o], c="gray", lw=0.3, alpha=0.3)
        ax.fill_between(g["data"], g["q025"], g["q975"], color="C0", alpha=0.06, lw=0,
                        label="intervalo 95%" if j == 0 else None)
        ax.plot(g["data"], g["media"], c="C0", lw=0.6, alpha=0.6, label="média prevista" if j == 0 else None)
    for i, h in enumerate(H_OFICIAIS):
        g = p[p["h"] == h]
        ax.scatter(g["data"], g["media"], s=8, c=f"C{i + 1}", zorder=3, label=f"h = {h}")
    ax.set_title(f"{ESTACAO}: forecast em {split} {titulo}"); ax.set_ylabel("y"); ax.legend(loc="upper left")
    plt.tight_layout(); plt.show()


def tabela_rmse(alvos, prev, bases, split="validacao", nome_modelo="modelo") -> pd.DataFrame:
    """RMSE per horizon (y scale): the model next to the baselines."""
    return pd.DataFrame({nome_modelo: forecast_metrics(alvos, prev, split=split)["rmse"],
                         **{n: forecast_metrics(alvos, b, split=split)["rmse"] for n, b in bases.items()}})


def plot_rmse_h(tab, titulo=""):
    ax = tab.plot(figsize=(9, 4), marker=".", ms=5)
    for h in H_OFICIAIS:
        ax.axvline(h, c="gray", lw=0.5, ls="--")
    ax.set_xlabel("h (dias após a origem)"); ax.set_ylabel("RMSE (escala de y)"); ax.set_title(titulo)
    plt.tight_layout(); plt.show()


# ---------------------------------------------------------------- outputs
def _json(x):
    if isinstance(x, (pd.Series, pd.DataFrame)):
        return json.loads(x.to_json())
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        return x.item()
    return str(x)


def salvar(modelo: str, out, prev, picos, config: dict, tabelas: dict) -> "Path":
    """data/exports/<NOME>/caso_unico/<modelo>/: resultados, forecast, picos, config and the test tables."""
    pasta = PASTA / modelo
    pasta.mkdir(parents=True, exist_ok=True)
    out.to_parquet(pasta / "resultados.parquet", index=False)
    prev.to_parquet(pasta / "forecast.parquet", index=False)
    picos.to_csv(pasta / "picos.csv", index=False)
    with (pasta / "config.json").open("w", encoding="utf-8") as f:
        json.dump({**protocolo(), **config}, f, ensure_ascii=False, indent=2, default=_json)
    for nome, tab in tabelas.items():
        tab.to_csv(pasta / f"teste_{nome}.csv")
    return pasta
