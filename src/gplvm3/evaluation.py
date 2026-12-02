"""Calibration, test report and detection diagnostics of the GPLVM 3 outputs.

Metrics come from the shared ``src.evaluation``, so they match the other models. Thresholds and
conformal factors are fitted on ``calibracao`` only and then applied unchanged to ``teste``.
Labels (``anomalia``, ``qualificador``, ``aprovacao``) are read here and never by the model.
"""

import numpy as np
import pandas as pd

from .. import evaluation as ev
from ..forecast import climatology_forecast, persistence_forecast
from .config import InferenceConfig
from .data import Grid, block_windows, read
from .inference import infer_codes, predict
from .model import GPLVM

SCORES = ("escore", "escore_dia")


def _with_score(out: pd.DataFrame, score: str) -> pd.DataFrame:
    return out if score == "escore" else out.assign(escore=out[score])


def available_scores(out: pd.DataFrame) -> list[str]:
    return [s for s in SCORES if s in out and out[s].notna().any()]


# ---------------------------------------------------------------- calibration

def baselines(serie: pd.DataFrame, targets: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {"Persistência": persistence_forecast(serie, targets),
            "Climatologia": climatology_forecast(serie, targets)}


def calibrate(serie, out, targets, forecasts: dict[str, pd.DataFrame], quantile=0.99,
              alpha=0.05) -> dict:
    """Alert thresholds (one per score) and conformal factors, from ``calibracao`` only.
    ``forecasts`` maps a name (model and baselines) to its forecast; each gets its own factors."""
    return {
        "limiares": {s: ev.threshold_from_calibration(serie, _with_score(out, s), quantile)
                     for s in available_scores(out)},
        "fator_reconstrucao": ev.conformal_factor(serie, out, alpha),
        "fatores_forecast": {name: ev.forecast_conformal_factors(targets, prev, alpha)
                             for name, prev in forecasts.items()},
    }


def apply_calibration(out: pd.DataFrame, forecasts: dict[str, pd.DataFrame],
                      calibration: dict) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Conformal intervals and alerts (``alerta`` from ``escore``, ``alerta_dia`` from
    ``escore_dia``); forecast intervals stretched by the factor of each horizon."""
    out = ev.apply_conformal(ev.add_alerts(out, calibration["limiares"]["escore"]),
                             calibration["fator_reconstrucao"])
    if "escore_dia" in calibration["limiares"]:
        out["alerta_dia"] = ev.add_alerts(_with_score(out, "escore_dia"),
                                          calibration["limiares"]["escore_dia"])["alerta"]
    forecasts = {name: ev.apply_forecast_conformal(prev, calibration["fatores_forecast"][name])
                 for name, prev in forecasts.items()}
    return out, forecasts


# ---------------------------------------------------------------- report

def report(serie, out, targets, forecasts: dict[str, pd.DataFrame], thresholds: dict,
           stats: pd.DataFrame, split: str = "teste") -> dict[str, pd.DataFrame]:
    """Reconstruction, detection and forecast metrics of one split (y scale and ft3/s), with
    Approved and Provisional days apart."""
    tables = {}
    rec = {"y": ev.reconstruction_metrics(serie, out, split),
           "ft3/s": ev.reconstruction_metrics(serie, out, split, stats=stats)}
    for status in ("Approved", "Provisional"):
        subset = serie[serie["aprovacao"].astype(str).str.contains(status)]
        try:
            rec[f"y, {status}"] = ev.reconstruction_metrics(subset, out, split)
        except ValueError:          # no hidden day of this status in the split
            pass
    tables["reconstrucao"] = pd.DataFrame(rec).T

    tables["deteccao"] = pd.DataFrame({
        s: ev.detection_metrics(serie, _with_score(out, s), thresholds.get(s, np.inf), split)
        for s in available_scores(out)}).T
    tables["deteccao_grupos"] = pd.concat({
        s: ev.detection_by_group(serie, _with_score(out, s), thresholds.get(s, np.inf), split)
        for s in available_scores(out)}, names=["escore"]).droplevel(1)

    rows = []
    for name, prev in forecasts.items():
        for scale, scale_stats in (("y", None), ("ft3/s", stats)):
            table = ev.forecast_metrics(targets, prev, split, stats=scale_stats)
            rows.append(table.assign(modelo=name, escala=scale).reset_index())
        for status in ("Approved", "Provisional"):
            subset = targets[targets["aprovacao"].astype(str).str.contains(status)]
            try:
                table = ev.forecast_metrics(subset, prev, split)
            except ValueError:
                continue
            rows.append(table.assign(modelo=name, escala=f"y, {status}").reset_index())
    tables["forecast"] = (pd.concat(rows, ignore_index=True)
                          .set_index(["escala", "h", "modelo"]).sort_index())
    return tables


def threshold_curve(serie, out, quantiles=(0.95, 0.975, 0.99, 0.995), split="teste",
                    official=0.99) -> pd.DataFrame:
    """Extra analysis, declared: detection at several cuts, each threshold taken from
    ``calibracao`` as usual. The ranking (AUC) does not depend on the cut; ``*_acaso`` is what
    alerts at random would give (precision = base rate, recall = alert fraction)."""
    rows = []
    for score in available_scores(out):
        scored = _with_score(out, score)
        for q in quantiles:
            threshold = ev.threshold_from_calibration(serie, scored, q)
            m = ev.detection_metrics(serie, scored, threshold, split)
            rows.append({"escore": score, "quantil": q, "oficial": np.isclose(q, official),
                         "limiar": threshold, "alertas": int(m["alertas"]),
                         "fracao_alertas": m["alertas"] / m["dias"], "anomalias": int(m["anomalias"]),
                         "precisao": m["precisao"], "precisao_acaso": m["taxa_base"],
                         "recall": m["recall"], "recall_acaso": m["alertas"] / m["dias"],
                         "f1": m["f1"], "auc": m["auc"]})
    return pd.DataFrame(rows).set_index(["escore", "quantil"])


def coverage(serie: pd.DataFrame, out: pd.DataFrame) -> pd.DataFrame:
    """Per split: days, hidden days and labeled days that received a prediction or a score."""
    d = serie[["sensor_id", "t", "split", "visivel", "escondido_aval", "anomalia"]].merge(
        out[["sensor_id", "t", "media", "escore"]], on=["sensor_id", "t"], how="left")
    visible = d["visivel"] == 1
    return d.assign(
        com_media=d["media"].notna(),
        escondido=d["escondido_aval"] == 1,
        escondido_com_media=(d["escondido_aval"] == 1) & d["media"].notna(),
        visivel=visible,
        visivel_com_escore=visible & d["escore"].notna(),
        anomalia_visivel=visible & (d["anomalia"] == 1),
        anomalia_com_escore=visible & (d["anomalia"] == 1) & d["escore"].notna(),
    ).groupby("split", sort=False)[[
        "com_media", "escondido", "escondido_com_media", "visivel", "visivel_com_escore",
        "anomalia_visivel", "anomalia_com_escore"]].sum()


def score_profile(serie: pd.DataFrame, out: pd.DataFrame, split: str) -> dict[str, pd.DataFrame]:
    """Median scores by label group and by flow level (station-standardized y deciles): shows
    what kind of day the score ranks high, which explains an AUC below 0.5."""
    cols = ["sensor_id", "t", "split", "visivel", "anomalia", "qualificador", "y"]
    d = serie.loc[(serie["split"] == split) & (serie["visivel"] == 1), cols].merge(
        out[["sensor_id", "t", *available_scores(out)]], on=["sensor_id", "t"])
    qualifier = d["qualificador"].fillna("").astype(str).str.upper()
    d["grupo"] = np.select(
        [d["anomalia"] == 0, qualifier.str.contains(r"\bICE\b"), qualifier.str.contains("EQ")],
        ["sem rótulo", "ICE", "EQUIP"], default="outro rótulo")
    d["faixa_vazao"] = pd.qcut(d["y"], 10, labels=[f"D{i}" for i in range(1, 11)])
    scores = available_scores(out)
    return {
        "por_grupo": d.groupby("grupo")[scores].agg(["count", "median"]),
        "por_faixa_de_vazao": d.groupby("faixa_vazao", observed=True)[scores].median()
                              .assign(taxa_anomalia=d.groupby("faixa_vazao", observed=True)["anomalia"].mean()),
    }


# ---------------------------------------------------------------- per station

def _interval_columns(y, mean, low, high, alpha=0.05) -> pd.DataFrame:
    """Per-row pieces of the shared interval metrics (src.evaluation._interval_metrics)."""
    penalty = (2 / alpha) * ((low - y).clip(lower=0) + (y - high).clip(lower=0))
    return pd.DataFrame({"erro2": (y - mean) ** 2, "erro_abs": (y - mean).abs(),
                         "cobre": (y >= low) & (y <= high), "is": (high - low) + penalty})


def _summarize(table: pd.DataFrame, prefix: str) -> pd.DataFrame:
    g = table.groupby("sensor_id")
    return pd.DataFrame({f"{prefix}n": g.size(), f"{prefix}rmse": np.sqrt(g["erro2"].mean()),
                         f"{prefix}mae": g["erro_abs"].mean(), f"{prefix}cobertura_95": g["cobre"].mean(),
                         f"{prefix}interval_score": g["is"].mean()})


def per_station(serie, out, targets, forecasts: dict[str, pd.DataFrame], thresholds: dict,
                split: str = "teste", reference: str = "Persistência") -> pd.DataFrame:
    """One row per station with the shared metrics of one split (y scale): reconstruction on the
    hidden days, detection against the USGS labels, and forecast per horizon for the model and
    ``reference``. ``ganho_h*`` = 1 - RMSE model / RMSE reference (positive: model better).
    ``y_max_abs`` flags stations whose standardized values leave the training range."""
    days = serie.loc[serie["split"] == split,
                     ["sensor_id", "t", "y", "visivel", "escondido_aval", "anomalia"]].merge(
        out, on=["sensor_id", "t"], how="left")
    parts = [days.groupby("sensor_id")["y"].agg(lambda v: v.abs().max()).rename("y_max_abs")]

    hidden = days[days["escondido_aval"] == 1].dropna(subset=["media"])
    rec = _summarize(pd.concat([hidden[["sensor_id"]], _interval_columns(
        hidden["y"], hidden["media"], hidden["q025"], hidden["q975"])], axis=1), "rec_")
    if "logp" in hidden:
        rec["rec_nlpd"] = -hidden.groupby("sensor_id")["logp"].mean()
    parts.append(rec)

    visible = days[days["visivel"] == 1]
    detection = visible.groupby("sensor_id").agg(det_dias=("anomalia", "size"),
                                                 det_rotulos=("anomalia", "sum"))
    for score in available_scores(out):
        name = "janela" if score == "escore" else "dia"
        valid = visible.dropna(subset=[score])
        detection[f"det_auc_{name}"] = valid.groupby("sensor_id").apply(
            lambda g: _auc(g["anomalia"].to_numpy(), g[score].to_numpy())
            if 0 < g["anomalia"].sum() < len(g) else np.nan)
        alert = valid[score] > thresholds.get(score, np.inf)
        detection[f"det_alertas_{name}"] = alert.groupby(valid["sensor_id"]).sum()
        detection[f"det_acertos_{name}"] = (alert & (valid["anomalia"] == 1)).groupby(valid["sensor_id"]).sum()
    parts.append(detection)

    goal = targets[(targets["split"] == split) & (targets["avaliar"] == 1)]
    for name, prefix in ((list(forecasts)[0], "gplvm"), (reference, "ref")):
        d = goal.merge(forecasts[name], on=["sensor_id", "origem", "h"]).dropna(subset=["media"])
        for h, g in d.groupby("h"):
            pieces = _interval_columns(g["y"], g["media"], g["q025"], g["q975"])
            summary = _summarize(pd.concat([g[["sensor_id"]], pieces], axis=1), f"fc{h}_{prefix}_")
            parts.append(summary.drop(columns=[f"fc{h}_{prefix}_n"]))
    table = pd.concat(parts, axis=1)
    for h in sorted(goal["h"].unique()):
        table[f"ganho_h{h}"] = 1 - table[f"fc{h}_gplvm_rmse"] / table[f"fc{h}_ref_rmse"]
    return table.rename_axis("sensor_id")


def pooled_without(serie, out, targets, forecasts: dict[str, pd.DataFrame], exclude: list[str],
                   split: str = "teste") -> dict[str, pd.DataFrame]:
    """Pooled reconstruction and forecast metrics without some stations (diagnostic: declare the
    criterion used to pick them)."""
    keep_serie = serie[~serie["sensor_id"].isin(exclude)]
    keep_targets = targets[~targets["sensor_id"].isin(exclude)]
    return {
        "reconstrucao": ev.reconstruction_metrics(keep_serie, out, split).to_frame("valor").T,
        "forecast": pd.concat({name: ev.forecast_metrics(keep_targets, prev, split)[["n", "rmse", "mae", "cobertura_95", "interval_score"]]
                               for name, prev in forecasts.items()}, names=["modelo"]).swaplevel().sort_index(),
    }


# ---------------------------------------------------------------- synthetic peaks

def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    ranks = pd.Series(scores).rank().to_numpy()
    positive = labels == 1
    n_pos, n_neg = positive.sum(), (~positive).sum()
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def synthetic_peaks(model: GPLVM, grid: Grid, serie: pd.DataFrame, config: InferenceConfig,
                    amplitudes=(3.0, 5.0), n_windows: int = 2000, day_iterations: int = 80,
                    split: str = "teste", seed: int = 42) -> pd.DataFrame:
    """Exact-label detection test: add +A (y scale, i.e. A station standard deviations of log
    flow) to one random day of half of the clean windows of a split and measure AUC of the window
    score and of the per-day score against the untouched half. Valid only for this kind of spike."""
    windows, owner = block_windows(grid, split, model.width)
    labels = serie.pivot(index="sensor_id", columns="t", values="anomalia").loc[grid.sensors].to_numpy()
    y, mask = read(grid, windows)
    clean = owner.all(axis=1) & (mask.min(axis=1) > 0) & (labels[windows.station[:, None], windows.days()].max(axis=1) == 0)
    rng = np.random.default_rng(seed)
    chosen = rng.permutation(np.flatnonzero(clean))[:n_windows]
    if len(chosen) < 20:
        raise ValueError("Poucas janelas limpas para o teste de picos sintéticos.")
    y, mask = y[chosen], mask[chosen]
    peak = np.zeros(len(chosen), dtype=int)
    peak[: len(chosen) // 2] = 1
    position = rng.integers(model.width, size=len(chosen))
    rows = np.arange(len(chosen))
    results = []
    for amplitude in amplitudes:
        y_mod = y.copy()
        y_mod[rows[peak == 1], position[peak == 1]] += amplitude
        means, scales = infer_codes(model, y_mod, mask, config)
        window_score = predict(model, means, scales, config, y=y_mod, mask=mask, samples=8)["escore"]
        loo_mask = mask.copy()
        loo_mask[rows, position] = 0.0
        loo_y = np.where(loo_mask > 0, y_mod, 0.0)
        means, scales = infer_codes(model, loo_y, loo_mask, config, iterations=day_iterations)
        day_score = -predict(model, means, scales, config, position=position,
                             y_eval=y_mod[rows, position])["logp"]
        results.append({"amplitude": amplitude, "janelas": len(chosen), "com_pico": int(peak.sum()),
                        "auc_escore_janela": _auc(peak, window_score),
                        "auc_escore_dia": _auc(peak, day_score),
                        "aumento_mediano_escore_janela": float(np.median(window_score[peak == 1])
                                                               - np.median(window_score[peak == 0]))})
    return pd.DataFrame(results).set_index("amplitude")
