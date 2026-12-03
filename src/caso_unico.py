"""Case study on one station: the protocol shared by the three models, written once.

Each model notebook (09, 10, 11) implements three functions with the same signature and calls
the functions below for everything else:

    ajustar(serie_est, hiper, iters)                     -> modelo  (fitted on visible training days)
    reconstruir(modelo, serie_est, bloco, dias=None)     -> out     (sensor_id, t, media, q025, q975, escore, logp)
    prever(modelo, serie_est, alvos)                     -> prev    (sensor_id, origem, h, media, q025, q975)

``dias`` only restricts which days are returned; each model's inference keeps using what it
normally uses. The protocol (fixed before running) is in docs/caso_unico.md.
"""

import itertools
import json
import time
from dataclasses import asdict
from pathlib import Path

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
# Synthetic peaks. The amplitudes were first (1, 2, 3) in y; after the test, since the AUC was
# saturated at 1.0, they became (1, 2, 3) x sigma_delta (std of the daily differences of y in the
# training block, ``sigma_delta``). Same seeds, spacing and drawn days; only the peaks were redone.
SIGMA_DELTA = 0.12688402217449082                                  # sigma_delta(serie_est) of ESTACAO
PICOS = {"sementes": tuple(range(20)), "multiplos_sigma": (1.0, 2.0, 3.0), "sigma_delta": SIGMA_DELTA,
         "amplitudes": tuple(k * SIGMA_DELTA for k in (1.0, 2.0, 3.0)), "espaco": 30,
         "amplitudes_original": (1.0, 2.0, 3.0)}
ITERS_CONVERGENCIA = {"janela": 500, "fracao": 0.95}               # rule of ``iters_por_convergencia``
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
                           fracao: float = ITERS_CONVERGENCIA["fracao"]) -> int:
    """Iterations of Stage A, read only from the training loss of a long reference run: the first
    iteration at which the moving average (last ``janela`` iterations) has made ``fracao`` of the
    total drop, from the mean of the first 50 iterations to the mean of the last ``janela``.
    Robust to minibatch noise; rounded up to a multiple of 100."""
    h = pd.Series(np.asarray(history, float))
    inicio, final = h.iloc[:50].mean(), h.iloc[-janela:].mean()
    m = h.rolling(janela, min_periods=1).mean()
    alvo = inicio - fracao * (inicio - final)
    pos = int(np.flatnonzero((m <= alvo).to_numpy())[0])
    return int(np.ceil((pos + 1) / 100) * 100)


def referencia(modelo: str, ajustar, serie_est, hiper: dict, iters: int, log=print) -> dict:
    """Long reference fit that sets ITERS (training loss only). Saved in
    caso_unico/<modelo>/referencia.json and reused when ``hiper`` and ``iters`` are the same
    (the fit is deterministic: same code, data and seed)."""
    arq = PASTA / modelo / "referencia.json"
    if arq.is_file():
        salvo = json.loads(arq.read_text(encoding="utf-8"))
        if salvo["hiper"] == json.loads(json.dumps(hiper)) and salvo["iters"] == iters:
            log(f"Rodada de referência lida de {arq} ({salvo['segundos'] / 60:.0f} min quando rodou).")
            return salvo
    t0 = time.time()
    history = ajustar(serie_est, hiper, iters)["history"]
    salvo = {"hiper": hiper, "iters": iters, "segundos": time.time() - t0,
             "history": [float(x) for x in history]}
    arq.parent.mkdir(parents=True, exist_ok=True)
    arq.write_text(json.dumps(salvo), encoding="utf-8")
    return salvo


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


def chave(hiper: dict) -> tuple:
    """Key of a candidate (to find its fitted model again)."""
    return tuple(sorted((k, float(v) if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
                         else v) for k, v in hiper.items()))


def avaliar_candidato(hiper, ajustar, reconstruir, prever, serie_est, alvos, iters, modelos=None) -> dict:
    """Fit one candidate on the training days and score it on the validation block."""
    t0 = time.time()
    modelo = ajustar(serie_est, hiper, iters)
    if modelos is not None:
        modelos[chave(hiper)] = modelo
    m = metricas_validacao(serie_est, alvos, reconstruir(modelo, serie_est, "validacao"),
                           prever(modelo, serie_est, alvos_selecao(alvos)))
    return {**hiper, **m, "minutos": (time.time() - t0) / 60}


def _tarefa(args):
    """One candidate in a separate process (one torch thread)."""
    import torch
    hiper, ajustar, reconstruir, prever, serie_est, alvos, iters = args
    torch.set_num_threads(1)
    modelos = {}
    linha = avaliar_candidato(hiper, ajustar, reconstruir, prever, serie_est, alvos, iters, modelos)
    return linha, modelos[chave(hiper)]


def buscar(grade, ajustar, reconstruir, prever, serie_est, alvos, iters, modelos=None, log=print,
           processos: int = 1) -> pd.DataFrame:
    """Full grid search on the validation block: every candidate is fitted on the training days
    with the same ``iters`` and scored by ``metricas_validacao``; returns ``ordenar_candidatos``.
    ``modelos`` (a dict, optional) keeps the fitted models by ``chave(hiper)``: the final fit of
    the winner is the same fit (same seed and iterations), so it does not need to be redone.
    ``processos`` > 1 runs candidates in parallel processes (the functions must be importable,
    as in src/caso_unico_modelos.py); the results are the same, only faster."""
    linhas = []
    if processos > 1:
        import multiprocessing as mp
        import os
        from concurrent.futures import ProcessPoolExecutor, as_completed
        raiz = str(Path(__file__).resolve().parents[1])     # children must import src
        os.environ["PYTHONPATH"] = raiz + os.pathsep + os.environ.get("PYTHONPATH", "")
        with ProcessPoolExecutor(processos, mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(_tarefa, (h, ajustar, reconstruir, prever, serie_est, alvos, iters)) for h in grade]
            for i, f in enumerate(as_completed(futs), 1):
                m, modelo = f.result()
                linhas.append(m)
                if modelos is not None:
                    modelos[chave({k: m[k] for k in grade[0]})] = modelo
                log(f"{i}/{len(grade)} {[m[k] for k in grade[0]]} | nlpd {m['nlpd']:.3f} | "
                    f"is {m['is_forecast']:.3f} | {m['minutos']:.1f} min")
    else:
        for i, hiper in enumerate(grade, 1):
            linhas.append(avaliar_candidato(hiper, ajustar, reconstruir, prever, serie_est, alvos, iters, modelos))
            m = linhas[-1]
            log(f"{i}/{len(grade)} {hiper} | nlpd {m['nlpd']:.3f} | is {m['is_forecast']:.3f} | {m['minutos']:.1f} min")
    return ordenar_candidatos(pd.DataFrame(linhas))


def buscar_bayesiana(espaco: dict, ajustar, reconstruir, prever, serie_est, alvos, iters, tentativas=12,
                     iniciais=4, modelos=None, log=print) -> pd.DataFrame:
    """Bayesian search over the finite grid ``espaco`` (Model 3): the first ``iniciais`` candidates
    are the nearest to Sobol points, the next ones maximize qLogNEHVI on two GP surrogates (NLPD and
    mean interval score), with the acquisition of src/gplvm3/search.py. Each trial is scored as in
    ``buscar``; the choice uses the same rule (``ordenar_candidatos``) on the trials run."""
    import torch
    from .gplvm3.search import _next_candidate
    nomes = list(espaco)
    cand = pd.DataFrame(itertools.product(*[sorted(espaco[k]) for k in nomes]), columns=nomes)
    cubo = np.column_stack([(cand[k] - cand[k].min()) / (cand[k].max() - cand[k].min())
                            if cand[k].nunique() > 1 else np.full(len(cand), 0.5) for k in nomes])
    sobol = torch.quasirandom.SobolEngine(len(nomes), scramble=True, seed=SEMENTE).draw(iniciais).numpy()
    feitos, linhas = [], []
    for k in range(tentativas):
        pend = np.setdiff1d(np.arange(len(cand)), feitos)
        if k < iniciais:
            idx = int(pend[np.argmin(((cubo[pend] - sobol[k]) ** 2).sum(axis=1))])
        else:
            perdas = pd.DataFrame(linhas)[["nlpd", "is_forecast"]].to_numpy(float)
            idx = _next_candidate(cubo, feitos, perdas, SEMENTE + k)
        hiper = {n: cand.loc[idx, n].item() for n in nomes}
        m = avaliar_candidato(hiper, ajustar, reconstruir, prever, serie_est, alvos, iters, modelos)
        linhas.append({"tentativa": k + 1, "origem_tentativa": "Sobol" if k < iniciais else "qLogNEHVI", **m})
        feitos.append(idx)
        log(f"tentativa {k + 1}/{tentativas} {hiper} | nlpd {m['nlpd']:.3f} | is {m['is_forecast']:.3f} "
            f"| {m['minutos']:.1f} min")
    return ordenar_candidatos(pd.DataFrame(linhas))


def vencedor(res: pd.DataFrame, nomes) -> dict:
    """Hyperparameters of the first row of ``ordenar_candidatos`` with their original types."""
    linha = res.iloc[0]
    return {k: linha[k].item() if hasattr(linha[k], "item") else linha[k] for k in nomes}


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
            linhas.append({"semente": sem, "amplitude": a, "multiplo_sigma": a / PICOS["sigma_delta"],
                           "n_pico": int(d["pico"].sum()),
                           "n_controle": int((d["pico"] == 0).sum()), "sem_escore": int((~ok).sum()),
                           "auc": _auc(d.loc[ok, "pico"], d.loc[ok, "escore"])})
        log(f"picos: semente {sem} pronta")
    return pd.DataFrame(linhas)


def resumo_picos(res: pd.DataFrame) -> pd.DataFrame:
    chaves = ["multiplo_sigma", "amplitude"] if "multiplo_sigma" in res else ["amplitude"]
    return res.groupby(chaves)["auc"].agg(auc_media="mean", auc_min="min", auc_max="max", sementes="size")


def sigma_delta(serie_est) -> float:
    """Std of the daily differences y[t+1] - y[t] in the training block, over pairs of consecutive
    days that are both observed and visible (the scale of the synthetic peaks)."""
    tr = serie_est[serie_est["split"] == "treino"].sort_values("t").set_index("t")
    y = tr["y"].where((tr["observado"] == 1) & (tr["visivel"] == 1))
    return float((y.shift(-1) - y).dropna().std())


def refazer_picos(modelo: str, reconstruir, serie_est, log=print) -> pd.DataFrame:
    """Redo only the synthetic peaks with the amplitudes of PICOS, using the saved model
    (modelo.pt; nothing is refitted). The previous picos.csv and teste_picos.csv are renamed to
    *_amplitude_original.csv (never overwritten); the new ones take the original names, and the
    "picos" entry of config.json is updated (nothing else in it changes)."""
    if not np.isclose(sigma_delta(serie_est), PICOS["sigma_delta"]):
        raise ValueError("SIGMA_DELTA não confere com sigma_delta(serie_est).")
    pasta = PASTA / modelo
    for nome in ("picos", "teste_picos"):
        if (pasta / f"{nome}_amplitude_original.csv").exists():
            raise FileExistsError(f"{nome}_amplitude_original.csv já existe em {pasta}; não é sobrescrito.")
    picos = rodar_picos(reconstruir, carregar_modelo(modelo), serie_est, log=log)
    for nome in ("picos", "teste_picos"):
        (pasta / f"{nome}.csv").rename(pasta / f"{nome}_amplitude_original.csv")
    picos.to_csv(pasta / "picos.csv", index=False)
    resumo_picos(picos).to_csv(pasta / "teste_picos.csv")
    arq = pasta / "config.json"
    cfg = json.loads(arq.read_text(encoding="utf-8"))
    cfg["picos"] = PICOS
    with arq.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2, default=_json)
    return picos


# ---------------------------------------------------------------- figures
FIGURAS = Path(__file__).resolve().parents[1] / "docs" / "artigo" / "figuras"


def salvar_figura(fig, nome: str, largura: float | None = None, sobrescrever: bool = False) -> Path:
    """Saves ``fig`` as docs/artigo/figuras/<nome>.pdf (the final figures of the paper). The PDF
    has no creation date, so saving the same figure again gives the same file.
    ``largura`` (inches): the PDF has exactly this width (the height keeps the proportion; no
    tight bounding box, so the figure should use a constrained layout).
    An existing PDF is never replaced by a different one unless ``sobrescrever`` is True; saving
    the same bytes again is not a change."""
    import io
    FIGURAS.mkdir(parents=True, exist_ok=True)
    arq = FIGURAS / f"{nome}.pdf"
    kw = {"metadata": {"CreationDate": None, "ModDate": None}}
    if largura is None:
        kw["bbox_inches"] = "tight"
    else:
        fig.set_size_inches(largura, fig.get_figheight() * largura / fig.get_figwidth())
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", **kw)
    novo = buf.getvalue()
    if arq.exists():
        if arq.read_bytes() == novo:
            return arq
        if not sobrescrever:
            raise FileExistsError(f"{arq} já existe com outro conteúdo; não é sobrescrito.")
    arq.write_bytes(novo)
    return arq


def plot_serie_blocos(serie_est, salvar=None):
    """The station series (visible days) with the four blocks shaded, the hidden evaluation days
    and the USGS labeled days."""
    cores = {"treino": "0.92", "validacao": "C2", "calibracao": "C1", "teste": "C0"}
    nomes = {"treino": "treino", "validacao": "validação", "calibracao": "calibração", "teste": "teste"}
    s = serie_est.sort_values("t")
    fig, ax = plt.subplots(figsize=(15, 4.5))
    for b, g in s.groupby("split", sort=False):
        ax.axvspan(g["data"].min(), g["data"].max(), color=cores[b], alpha=1 if b == "treino" else 0.12, lw=0)
        ax.text(g["data"].min() + (g["data"].max() - g["data"].min()) / 2, 1.01, nomes[b],
                transform=ax.get_xaxis_transform(), ha="center", va="bottom")
    ax.plot(s["data"], s["y"].where(s["visivel"] == 1), c="k", lw=0.5, label="observado (visível)")
    esc = s[s["escondido_aval"] == 1]
    ax.scatter(esc["data"], esc["y"], s=6, c="C4", zorder=3, label="dia escondido (avaliação)")
    rot = s[s["anomalia"] == 1]
    ax.scatter(rot["data"], rot["y"], s=6, c="C3", zorder=3, label="dia rotulado (USGS)")
    ax.set_ylabel("y"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)
    ax.set_title(f"{ESTACAO}: série e blocos", pad=20)
    plt.tight_layout()
    if salvar:
        salvar_figura(fig, salvar)
    plt.show()


def alvos_continuos(serie_est, ate="validacao") -> pd.DataFrame:
    """One single origin (last training day) predicting every day of block ``ate``: the
    continuous curve for the figures (never enters the metrics)."""
    origem = int(serie_est.loc[serie_est["split"] == "treino", "t"].max())
    t = serie_est.loc[serie_est["split"] == ate, "t"].to_numpy()
    return pd.DataFrame({"sensor_id": serie_est["sensor_id"].iloc[0], "origem": origem, "h": t - origem, "t": t})


def plot_continuo(serie_est, curva, titulo, corte=None, rotulo_corte="fim do treino", bruto=None, salvar=None):
    """Observed series (visible days) vs one continuous predicted curve with its 95% band.
    ``curva`` has t, media, q025, q975; ``corte`` is the day t of a dashed vertical line.
    ``bruto`` (optional, same days): the model's own interval before the conformal factor, drawn
    as two dashed lines (q025 and q975) over the shaded conformal band of ``curva``.
    ``salvar`` (optional): name of the PDF in docs/artigo/figuras (``salvar_figura``)."""
    datas = serie_est.set_index("t")["data"]
    c = curva.sort_values("t").assign(data=lambda d: d["t"].map(datas))
    obs = serie_est[(serie_est["visivel"] == 1) & serie_est["t"].between(c["t"].min(), c["t"].max())]
    fig, ax = plt.subplots(figsize=(15, 5))
    ax.fill_between(c["data"], c["q025"], c["q975"], color="C0", alpha=0.15, lw=0,
                    label="intervalo 95%" if bruto is None else "intervalo 95% com o fator conformal")
    if bruto is not None:
        b = bruto.sort_values("t").assign(data=lambda d: d["t"].map(datas))
        ax.plot(b["data"], b["q025"], c="C1", lw=0.8, ls="--", label="intervalo 95% do modelo (q025 e q975)")
        ax.plot(b["data"], b["q975"], c="C1", lw=0.8, ls="--")
    ax.plot(obs["data"], obs["y"], c="k", lw=0.5, label="observado (visível)")
    ax.plot(c["data"], c["media"], c="C0", lw=1, label="média prevista")
    if corte is not None:
        ax.axvline(datas[corte], c="C3", ls="--", lw=1, label=rotulo_corte)
    ax.set_title(f"{ESTACAO}: {titulo}"); ax.set_ylabel("y"); ax.legend(loc="upper left")
    plt.tight_layout()
    if salvar:
        salvar_figura(fig, salvar)
    plt.show()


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


def plot_escore(serie_est, out, limiar, split="teste", titulo=""):
    """Anomaly score of the visible days of one block, the calibration threshold and the USGS
    labeled days (red)."""
    d = serie_est.merge(out[["t", "escore"]], on="t")
    d = d[(d["split"] == split) & (d["visivel"] == 1)]
    fig, ax = plt.subplots(figsize=(15, 3.5))
    ax.plot(d["data"], d["escore"], c="C0", lw=0.6, label="escore")
    rot = d[d["anomalia"] == 1]
    ax.scatter(rot["data"], rot["escore"], s=10, c="C3", zorder=3, label="dia rotulado (USGS)")
    ax.axhline(limiar, c="k", ls="--", lw=0.8, label="limiar (calibração)")
    ax.set_yscale("log"); ax.set_title(f"{ESTACAO}: escore em {split} {titulo}"); ax.legend(loc="upper left")
    plt.tight_layout(); plt.show()


def tabela_rmse(alvos, prev, bases, split="validacao", nome_modelo="modelo") -> pd.DataFrame:
    """RMSE per horizon (y scale): the model next to the baselines."""
    return pd.DataFrame({nome_modelo: forecast_metrics(alvos, prev, split=split)["rmse"],
                         **{n: forecast_metrics(alvos, b, split=split)["rmse"] for n, b in bases.items()}})


def plot_rmse_h(tab, titulo="", salvar=None):
    ax = tab.plot(figsize=(9, 4), marker=".", ms=5)
    for h in H_OFICIAIS:
        ax.axvline(h, c="gray", lw=0.5, ls="--")
    ax.set_xlabel("h (dias após a origem)"); ax.set_ylabel("RMSE (escala de y)"); ax.set_title(titulo)
    plt.tight_layout()
    if salvar:
        salvar_figura(ax.figure, salvar)
    plt.show()


# ---------------------------------------------------------------- saved models
# Threads used by the final fit of each model in notebooks 09-11 (the winner of the search was
# fitted there: Models 1 and 2 in processes with one thread, Model 3 in the notebook with 4).
THREADS_AJUSTE = {"modelo1_gp": 1, "modelo2_rgp": 1, "modelo3_gplvm": 4}


def gravar_modelo(modelo: str, ajustar, serie_est, log=print) -> Path:
    """Refit the chosen model (hiperparametros and iters of caso_unico/<modelo>/config.json, seed
    SEMENTE, same number of threads as in notebooks 09-11) and save it in
    caso_unico/<modelo>/modelo.pt. Never overwrites an existing file."""
    import torch
    arq = PASTA / modelo / "modelo.pt"
    if arq.exists():
        raise FileExistsError(f"{arq} já existe; não é sobrescrito.")
    cfg = json.loads((PASTA / modelo / "config.json").read_text(encoding="utf-8"))
    torch.set_num_threads(THREADS_AJUSTE[modelo])
    t0 = time.time()
    m = ajustar(serie_est, cfg["hiperparametros"], cfg["iters"])
    torch.save({"modelo": modelo, "hiperparametros": cfg["hiperparametros"], "iters": cfg["iters"],
                "semente": SEMENTE, "ajuste": m}, arq)
    log(f"{modelo}: ajuste em {(time.time() - t0) / 60:.1f} min, gravado em {arq}")
    return arq


def carregar_modelo(modelo: str):
    """The fitted model saved by ``gravar_modelo`` (the whole object, so the code in src/ must be
    the same that saved it)."""
    import torch
    return torch.load(PASTA / modelo / "modelo.pt", weights_only=False)["ajuste"]


# ---------------------------------------------------------------- long projection
def alvos_projecao(serie_est, bloco: str) -> pd.DataFrame:
    """One single origin (the last day before ``bloco``) predicting every day of the block, with
    the same columns as forecast_targets (``avaliar`` = 1: day with a value and no label)."""
    s = serie_est[serie_est["split"] == bloco]
    origem = int(s["t"].min()) - 1
    a = s[["sensor_id", "split", "t", "data", "y", "y_bruto", "aprovacao"]].assign(origem=origem)
    a["h"] = a["t"] - origem
    a["avaliar"] = ((s["observado"] == 1) & (s["anomalia"] == 0)).astype(int)
    return a[["sensor_id", "split", "origem", "h", "t", "data", "y", "y_bruto", "aprovacao", "avaliar"]].reset_index(drop=True)


def ate_a_origem(serie_est, origem: int) -> pd.DataFrame:
    """The series with every day after the origin made invisible: whatever a model reads, it only
    has the visible days up to the origin."""
    return serie_est.assign(visivel=serie_est["visivel"].where(serie_est["t"] <= origem, 0))


def projetar(prever, modelo, serie_est, bloco: str) -> pd.DataFrame:
    """Long projection over the whole ``bloco`` from its single origin."""
    alvos = alvos_projecao(serie_est, bloco)
    prev = prever(modelo, ate_a_origem(serie_est, int(alvos["origem"].iloc[0])), alvos)
    return alvos.merge(prev, on=["sensor_id", "origem", "h"], how="left", validate="one_to_one")


def fator_unico(proj: pd.DataFrame, alpha: float = ALPHA) -> float:
    """One conformal factor for every horizon of a projection: the formula of
    evaluation.forecast_conformal_factors (score |y - media| / half-width on the side of y,
    quantile ceil((n + 1)(1 - alpha)) / n), on all evaluated days together instead of per h."""
    d = proj[proj["avaliar"] == 1].dropna(subset=["media"])
    half = np.where(d["y"] >= d["media"], d["q975"] - d["media"], d["media"] - d["q025"])
    s = np.sort(np.abs(d["y"] - d["media"]) / np.maximum(half, 1e-12))
    k = int(np.ceil((len(s) + 1) * (1 - alpha))) - 1
    return float(s[min(k, len(s) - 1)])


def com_fator(proj: pd.DataFrame, fator: float) -> pd.DataFrame:
    """Adds q025_conf and q975_conf: the model interval stretched by ``fator`` around the mean."""
    return proj.assign(q025_conf=proj["media"] - fator * (proj["media"] - proj["q025"]),
                       q975_conf=proj["media"] + fator * (proj["q975"] - proj["media"]))


def metricas_projecao(proj: pd.DataFrame) -> dict:
    """RMSE and coverage of the model band and of the conformal band on the evaluated days."""
    d = proj[proj["avaliar"] == 1].dropna(subset=["media"])
    y = d["y"]
    return {"n": len(d), "rmse": float(np.sqrt(((y - d["media"]) ** 2).mean())),
            "cobertura_modelo": float(y.between(d["q025"], d["q975"]).mean()),
            "cobertura_conformal": float(y.between(d["q025_conf"], d["q975_conf"]).mean())}


def gravar_novo(arq: Path, escrever) -> bool:
    """Calls escrever(arq) only if ``arq`` does not exist yet (files are never overwritten)."""
    if arq.exists():
        print(f"{arq.name} já existe em {arq.parent}; não foi sobrescrito.")
        return False
    escrever(arq)
    return True


# ---------------------------------------------------------------- outputs
def _json(x):
    if isinstance(x, (pd.Series, pd.DataFrame)):
        return json.loads(x.to_json())
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        return x.item()
    return str(x)


def salvar(modelo: str, out, prev, picos, config: dict, tabelas: dict, busca=None) -> "Path":
    """data/exports/<NOME>/caso_unico/<modelo>/: resultados, forecast, picos, busca, config and
    the test tables (teste_<nome>.csv)."""
    pasta = PASTA / modelo
    pasta.mkdir(parents=True, exist_ok=True)
    out.to_parquet(pasta / "resultados.parquet", index=False)
    prev.to_parquet(pasta / "forecast.parquet", index=False)
    picos.to_csv(pasta / "picos.csv", index=False)
    if busca is not None:
        busca.to_csv(pasta / "busca.csv", index=False)
    with (pasta / "config.json").open("w", encoding="utf-8") as f:
        json.dump({**protocolo(), **config}, f, ensure_ascii=False, indent=2, default=_json)
    for nome, tab in tabelas.items():
        tab.to_csv(pasta / f"teste_{nome}.csv")
    return pasta
