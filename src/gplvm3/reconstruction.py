"""Reconstruction, imputation and anomaly scores, one row per (station, day).

- ``score_block``: block windows of one split. Each day gets its window's predictive summaries and
  the window score -L_n / visible cells (on visible days). Training windows reuse their Stage A codes.
- ``impute``: every day without a visible value (hidden or truly missing) is predicted from a
  window centered on it, so both sides of the gap are used (Titsias & Lawrence, 2010, Eq. 21).
- ``day_scores``: leave-one-out score of each visible day, -log p(y_t | other days of its centered
  window), a per-day alternative to the window score, which marks the whole window.

Only ``Y`` and ``mask`` reach the model; ``y_true`` is read after inference, for ``logp``.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
import torch

from .config import InferenceConfig
from .data import Grid, Windows, block_windows, centered_windows, owned_cells, read
from .inference import infer_codes, predict
from .model import GPLVM

PART_SIZE = 60_000   # windows read, inferred and predicted at a time (bounds memory)


def _evaluation_values(grid: Grid, windows: Windows, position: np.ndarray | None,
                       evaluate: str) -> np.ndarray:
    """True values where logp is wanted: hidden cells, or the target cell (leave-one-out)."""
    rows, days = windows.station[:, None], windows.days()
    truth = grid.y_true[rows, days]
    if evaluate == "hidden":
        truth = np.where(grid.hidden[rows, days], truth, np.nan)
    elif evaluate != "target":
        raise ValueError("evaluate deve ser 'hidden' ou 'target'.")
    return truth if position is None else truth[np.arange(len(windows)), position]


def run_windows(model: GPLVM, grid: Grid, windows: Windows, config: InferenceConfig, *,
                position: np.ndarray | None = None, cut_after: np.ndarray | None = None,
                drop: np.ndarray | None = None, evaluate: str | None = None, score: bool = False,
                codes: tuple[torch.Tensor, torch.Tensor] | None = None, iterations: int | None = None,
                samples: int | None = None, log: Callable[[str], None] | None = None,
                label: str = "") -> dict[str, np.ndarray]:
    """Infer q(x) of the windows (unless ``codes`` are given) and return predictive summaries.

    ``position`` picks one cell per window; ``cut_after``/``drop`` mask extra cells before
    inference (forecast origin, leave-one-out); ``evaluate`` adds logp ('hidden' or 'target');
    ``score`` adds the window score; ``iterations``/``samples`` override the inference budget.
    Works in parts of PART_SIZE windows.
    """
    if len(windows) == 0:
        raise ValueError("Nenhuma janela para processar.")
    parts = []
    n_parts = -(-len(windows) // PART_SIZE)
    for part, start in enumerate(range(0, len(windows), PART_SIZE), start=1):
        sl = slice(start, start + PART_SIZE)
        current = windows.subset(sl)
        pos = None if position is None else position[sl]
        y, mask = read(grid, current, cut_after=None if cut_after is None else cut_after[sl],
                       drop=None if drop is None else drop[sl])
        if codes is None:
            tag = f"{label}parte {part}/{n_parts} | " if n_parts > 1 else label
            means, scales = infer_codes(model, y, mask, config, iterations, log, tag)
        else:
            means, scales = codes[0][sl], codes[1][sl]
        y_eval = None if evaluate is None else _evaluation_values(grid, current, pos, evaluate)
        parts.append(predict(model, means, scales, config, position=pos, y_eval=y_eval,
                             y=y if score else None, mask=mask if score else None,
                             samples=samples))
    return {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}


def score_block(model: GPLVM, grid: Grid, split: str, config: InferenceConfig,
                train: Windows | None = None, log: Callable[[str], None] | None = None) -> pd.DataFrame:
    """Window reconstruction and window score for every day of one split."""
    windows, owner = block_windows(grid, split, model.width)
    train_index = np.full(len(windows), -1)
    if split == "treino" and train is not None:
        key = lambda w: w.station.astype(np.int64) * 1_000_000 + w.start
        train_index = pd.Index(key(train)).get_indexer(key(windows))
    reuse = train_index >= 0
    kwargs = dict(evaluate="hidden", score=True)
    groups = []
    if reuse.any():
        q_x = model.train_codes(torch.as_tensor(train_index[reuse]))
        groups.append((reuse, run_windows(model, grid, windows.subset(reuse), config,
                                          codes=(q_x.loc, q_x.scale), **kwargs)))
    if (~reuse).any():
        groups.append((~reuse, run_windows(model, grid, windows.subset(~reuse), config,
                                           log=log, label=f"{split}: ", **kwargs)))
    values = {}
    for name, first in groups[0][1].items():
        merged = np.empty((len(windows),) + first.shape[1:], dtype=first.dtype)
        for rows, result in groups:
            merged[rows] = result[name]
        values[name] = merged
    _, mask = read(grid, windows)
    values["escore"] = np.where(mask > 0, values["escore"][:, None], np.nan)
    return owned_cells(windows, owner, values)


def impute(model: GPLVM, grid: Grid, config: InferenceConfig, splits=None,
           log: Callable[[str], None] | None = None) -> pd.DataFrame:
    """Prediction of every day without a visible value, from a window centered on it."""
    target = grid.mask == 0
    if splits is not None:
        target &= np.isin(grid.split, list(splits))[None, :]
    station, day = np.nonzero(target)
    windows, position = centered_windows(grid, station, day, model.width)
    values = run_windows(model, grid, windows, config, position=position, evaluate="hidden",
                         log=log, label="imputação: ")
    return pd.DataFrame({"estacao": station, "t": day, **values})


def day_scores(model: GPLVM, grid: Grid, config: InferenceConfig, splits, iterations: int,
               samples: int, log: Callable[[str], None] | None = None) -> pd.DataFrame:
    """escore_dia = -log p(y_t | visible days of its centered window, day t removed)."""
    target = (grid.mask > 0) & np.isin(grid.split, list(splits))[None, :]
    station, day = np.nonzero(target)
    windows, position = centered_windows(grid, station, day, model.width)
    values = run_windows(model, grid, windows, config, position=position, drop=position,
                         evaluate="target", iterations=iterations, samples=samples, log=log,
                         label="escore por dia: ")
    return pd.DataFrame({"estacao": station, "t": day, "escore_dia": -values["logp"]})


def assemble(grid: Grid, blocks: pd.DataFrame, imputed: pd.DataFrame,
             daily: pd.DataFrame | None = None) -> pd.DataFrame:
    """Model output, one row per station and day: block reconstruction, replaced by the centered
    window imputation on days without a visible value, plus the per-day score when available."""
    S, T = grid.shape
    out = blocks.sort_values(["estacao", "t"]).reset_index(drop=True)
    if len(out) != S * T or not (out["estacao"].to_numpy() * T + out["t"].to_numpy()
                                 == np.arange(S * T)).all():
        raise ValueError("A reconstrução por blocos precisa cobrir cada estação e dia uma vez.")
    columns = ["media", "q025", "q975", "logp"]
    rows = imputed["estacao"].to_numpy() * T + imputed["t"].to_numpy()
    out.loc[rows, columns] = imputed[columns].to_numpy()
    if daily is not None:
        out["escore_dia"] = np.nan
        out.loc[daily["estacao"].to_numpy() * T + daily["t"].to_numpy(), "escore_dia"] = (
            daily["escore_dia"].to_numpy())
    out.insert(0, "sensor_id", np.asarray(grid.sensors, dtype=object)[out.pop("estacao").to_numpy()])
    return out
