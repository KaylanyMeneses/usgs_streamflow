"""Stages of one GPLVM 3 execution, shared by the notebook and the command line.

Each stage reads what it needs from the run folder when it exists and computes it otherwise, so a
run can be stopped and continued (``Run(base, run_id)``). What each stage may read:

    hiperparametros  fixed (FitConfig) or Bayesian search on validacao
    ajuste           training windows only
    reconstrucao     visible days of each window; hidden values only after inference (logp)
    forecast         visible days up to each origin
    calibracao       outputs of calibracao only
    teste            measures once; nothing is fitted
"""

import gc
import json
import platform
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch

from ..config import EXPORT_ROOT
from ..forecast import ForecastConfig, forecast_targets
from . import evaluation, latent
from .config import FitConfig, RunConfig
from .data import Grid, Windows, build_grid, read, training_windows
from .forecasting import fit_dynamics, forecast
from .model import GPLVM, fit, load_model, save_model
from .reconstruction import assemble, day_scores, impute, score_block
from .runs import MODEL_FOLDER, Run
from .search import bayesian_search

SPLITS = ("treino", "validacao", "calibracao", "teste")
EVAL_SPLITS = ("validacao", "calibracao", "teste")


@dataclass
class Data:
    serie: pd.DataFrame
    stats: pd.DataFrame
    grid: Grid
    targets: pd.DataFrame


def load_data(base: str, n_stations: int | None = None) -> Data:
    """The shared serie, its stats and the forecast targets. ``n_stations`` keeps the first
    stations by sensor_id (a choice that does not look at labels)."""
    serie = pd.read_parquet(EXPORT_ROOT / f"{base}.parquet")
    stats = pd.read_csv(EXPORT_ROOT / f"{base}_stats.csv", index_col="sensor_id")
    serie["sensor_id"] = serie["sensor_id"].astype(str)
    stats.index = stats.index.astype(str)
    if n_stations is not None:
        keep = sorted(serie["sensor_id"].unique())[:n_stations]
        serie = serie[serie["sensor_id"].isin(keep)].reset_index(drop=True)
        stats = stats.loc[keep]
    return Data(serie, stats, build_grid(serie), forecast_targets(serie, ForecastConfig()))


def start(base: str, config: RunConfig, data: Data, run_id: str | None = None) -> Run:
    """New run (or continue ``run_id``): fixes threads and seeds and writes the manifest. A
    continued run must have the same configuration and stations."""
    torch.set_num_threads(config.threads)
    run = Run(base, run_id)
    manifest = {"base": base, "execucao": run.id, "config": config.to_dict(),
                "n_estacoes": len(data.grid.sensors), "estacoes": data.grid.sensors,
                "forecast": asdict(ForecastConfig()),
                "versoes": {"python": platform.python_version(), "torch": torch.__version__,
                            "pandas": pd.__version__, "numpy": np.__version__}}
    if run.has("manifesto.json"):
        saved = run.load_json("manifesto.json")
        for key in ("config", "estacoes"):
            if saved[key] != json.loads(json.dumps(manifest[key])):
                raise ValueError(f"A execução {run.id} foi criada com outro valor de {key!r}; "
                                 "use outra execução ou a mesma configuração.")
        run.log(f"Continuando a execução {run.id}")
    else:
        run.save_json("manifesto.json", manifest)
        run.log(f"Nova execução {run.id} | perfil {config.profile} | otimizar={config.optimize} | "
                f"{len(data.grid.sensors)} estações")
    return run


def hyperparameters(run: Run, data: Data, config: RunConfig) -> FitConfig:
    """Fixed hyperparameters, or the winner of the Bayesian search (validacao only, group rule)."""
    if run.has("hiperparametros.json"):
        return FitConfig(**run.load_json("hiperparametros.json")["fit"])
    if config.optimize:
        chosen, history = bayesian_search(data.grid, data.targets, config.fit, config.search,
                                          run.path("busca.csv"), log=run.log)
        history.to_csv(run.path("busca.csv"), index=False)
        origin = "busca Bayesiana na validação (menor NLPD; empate < 2% pelo interval score)"
    else:
        chosen, origin = config.fit, "fixos (FitConfig)"
    run.save_json("hiperparametros.json", {"origem": origin, "fit": asdict(chosen)})
    run.log(f"Hiperparâmetros ({origin}): Q={chosen.latent_dim}, M={chosen.inducing_points}, "
            f"janela={chosen.window}, nu={chosen.nu}")
    return chosen


def fit_model(run: Run, data: Data, fit_config: FitConfig) -> tuple[GPLVM, Windows]:
    """Stage A on training windows (rebuilt deterministically from the grid when reloading)."""
    train = training_windows(data.grid, fit_config.window, fit_config.max_missing)
    if run.has("modelo.pt"):
        model, _ = load_model(run.path("modelo.pt"))
        if len(model.code_mean) != len(train):
            raise ValueError("O modelo salvo não corresponde às janelas de treino desta base.")
        run.log("modelo.pt: reaproveitado do disco")
        return model, train
    run.log(f"Etapa A: {len(train):,} janelas de treino de {fit_config.window} dias")
    model, history = fit(*read(data.grid, train), fit_config, log=run.log)
    save_model(model, run.path("modelo.pt"), {"fit": asdict(fit_config), "historico": history})
    run.log(f"Etapa A concluída | ruído sigma={model.log_noise.exp().sqrt():.3f} | "
            f"comprimentos ARD={np.round(model.lengthscales(), 2).tolist()}")
    return model, train


def reconstruction(run: Run, data: Data, model: GPLVM, train: Windows,
                   config: RunConfig) -> pd.DataFrame:
    """Output before calibration: window scores and reconstruction per block, imputation of days
    without a visible value and, optionally, the per-day score."""
    blocks = pd.concat([
        run.table(f"reconstrucao_{split}.parquet",
                  lambda split=split: score_block(model, data.grid, split, config.inference,
                                                  train=train, log=run.log))
        for split in SPLITS], ignore_index=True)
    imputed = run.table("imputacao.parquet",
                        lambda: impute(model, data.grid, config.inference, log=run.log))
    daily = None
    if config.day_scores:
        daily = run.table("escore_dia.parquet",
                          lambda: day_scores(model, data.grid, config.inference, EVAL_SPLITS,
                                             config.day_score_iterations, config.day_score_samples,
                                             log=run.log))
    out = run.table("saida_bruta.parquet", lambda: assemble(data.grid, blocks, imputed, daily))
    del blocks, imputed, daily
    gc.collect()
    return out


def forecasts(run: Run, data: Data, model: GPLVM, train: Windows,
              config: RunConfig) -> dict[str, pd.DataFrame]:
    """Model forecast at every origin of validacao, calibracao and teste, plus the baselines."""
    dynamics = fit_dynamics(model, train, data.grid)
    run.save_json("dinamica.json", dynamics)
    run.log(f"Dinâmica latente: {dynamics['pairs']:,} pares de treino | "
            f"R² por dimensão {np.round(dynamics['r2'], 3).tolist()}")
    prev = run.table("forecast_bruto.parquet",
                     lambda: forecast(model, dynamics, data.grid, data.targets, config.inference,
                                      config.forecast_samples, log=run.log))
    base = evaluation.baselines(data.serie, data.targets)
    return {"GPLVM 3": prev, **base}


def calibrate(run: Run, data: Data, out: pd.DataFrame, prevs: dict[str, pd.DataFrame],
              config: RunConfig) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict]:
    """Thresholds and conformal factors from calibracao; applied to every split."""
    calibration = evaluation.calibrate(data.serie, out, data.targets, prevs,
                                       config.anomaly_quantile, config.alpha)
    run.save_json("calibracao.json", calibration)
    out, prevs = evaluation.apply_calibration(out, prevs, calibration)
    out.to_parquet(run.path("resultados.parquet"), index=False)
    prevs["GPLVM 3"].to_parquet(run.path("forecast.parquet"), index=False)
    run.log(f"Calibração: limiares {np.round(list(calibration['limiares'].values()), 3).tolist()} | "
            f"fator de reconstrução {calibration['fator_reconstrucao']:.3f}")
    return out, prevs, calibration


def test(run: Run, data: Data, out: pd.DataFrame, prevs: dict[str, pd.DataFrame],
         calibration: dict) -> dict[str, pd.DataFrame]:
    """Final metrics on teste, computed once and saved."""
    tables = evaluation.report(data.serie, out, data.targets, prevs, calibration["limiares"],
                               data.stats, split="teste")
    tables["cobertura"] = evaluation.coverage(data.serie, out)
    for name, table in tables.items():
        table.to_csv(run.path(f"teste_{name}.csv"))
    run.log("Teste: métricas salvas (teste_*.csv)")
    return tables


def synthetic(run: Run, data: Data, model: GPLVM, config: RunConfig) -> pd.DataFrame:
    if run.has("picos_sinteticos.csv"):
        return pd.read_csv(run.path("picos_sinteticos.csv"), index_col=0)
    table = evaluation.synthetic_peaks(model, data.grid, data.serie, config.inference,
                                       config.synthetic_peaks, config.synthetic_windows,
                                       config.day_score_iterations)
    table.to_csv(run.path("picos_sinteticos.csv"))
    return table


def choose_station(data: Data, min_labels: int = 20, min_visible: float = 0.8) -> pd.DataFrame:
    """Candidates for the one-station case, chosen BEFORE looking at any model result (README,
    'Avaliar a detecção numa estação'): at least ``min_labels`` labeled days and ``min_visible``
    visible days in teste. Ranked by labeled days; the first row is the station shown."""
    test = data.serie[data.serie["split"] == "teste"]
    table = test.groupby("sensor_id").agg(rotulos_teste=("anomalia", "sum"),
                                          visivel_teste=("visivel", "mean"),
                                          escondidos_teste=("escondido_aval", "sum"))
    table = table[(table["rotulos_teste"] >= min_labels) & (table["visivel_teste"] >= min_visible)]
    if table.empty:
        raise ValueError("Nenhuma estação passa no critério; reduza min_labels ou min_visible.")
    return table.sort_values(["rotulos_teste", "visivel_teste"], ascending=False)


def latent_tables(run: Run, data: Data, model: GPLVM, train: Windows, sensor: str,
                  config: RunConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Codes of all training windows (shared space) and of one station in every split."""
    labels = data.serie.pivot(index="sensor_id", columns="t", values="anomalia").loc[
        data.grid.sensors].to_numpy()
    shared = run.table("latente_treino.parquet",
                       lambda: latent.training_codes(model, data.grid, train, labels))
    station = run.table(f"latente_{sensor}.parquet",
                        lambda: latent.station_codes(model, data.grid, train, sensor, labels,
                                                     config.inference))
    return shared, station


def training_history(run: Run) -> list[float]:
    return load_model(run.path("modelo.pt"))[1]["historico"]


def block_output(run: Run, data: Data) -> pd.DataFrame:
    """Output with block windows only (no centered imputation), to compare the two on validacao."""
    blocks = pd.concat([pd.read_parquet(run.path(f"reconstrucao_{s}.parquet")) for s in SPLITS],
                       ignore_index=True)
    sensors = np.asarray(data.grid.sensors, dtype=object)
    return blocks.assign(sensor_id=sensors[blocks.pop("estacao").to_numpy()])


def publish(run: Run, overwrite: bool = False) -> None:
    """Copy this run's resultados/forecast to the model folder read by the comparison."""
    folder = run.dir.parent
    for name in ("resultados.parquet", "forecast.parquet"):
        target = folder / name
        if target.exists() and not overwrite:
            raise FileExistsError(f"{target} já existe; use overwrite=True para substituir.")
        target.write_bytes(run.path(name).read_bytes())
    (folder / "publicado.json").write_text(json.dumps({"execucao": run.id}), encoding="utf-8")
    run.log(f"Resultados publicados em {folder}")


def run_all(base: str, config: RunConfig, run_id: str | None = None,
            n_stations: int | None = None) -> Run:
    """Every stage in order (for the command line)."""
    data = load_data(base, n_stations)
    run = start(base, config, data, run_id)
    model, train = fit_model(run, data, hyperparameters(run, data, config))
    out = reconstruction(run, data, model, train, config)
    prevs = forecasts(run, data, model, train, config)
    out, prevs, calibration = calibrate(run, data, out, prevs, config)
    test(run, data, out, prevs, calibration)
    synthetic(run, data, model, config)
    run.log("Execução concluída.")
    return run


__all__ = ["Data", "MODEL_FOLDER", "block_output", "calibrate", "choose_station", "fit_model",
           "forecasts", "hyperparameters", "latent_tables", "load_data", "publish", "reconstruction",
           "run_all", "start", "synthetic", "test", "training_history"]
