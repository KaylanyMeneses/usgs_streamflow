"""Tables of latent codes: the space shared by every station, and one station inside it.

There is one latent space for all stations: each window of each station is a point x_n in R^Q and
the decoder is the same for all. Training windows use their Stage A codes; windows of other blocks
are inferred with the decoder frozen (Stage B). Labels are attached only to color the figures.
"""

import numpy as np
import pandas as pd
import torch

from .config import InferenceConfig
from .data import SPLITS, Grid, Windows, block_windows, read
from .inference import infer_codes
from .model import GPLVM


def leading_dimensions(model: GPLVM, k: int = 2) -> list[int]:
    """The k latent dimensions with the shortest ARD lengthscales (the ones the decoder uses most)."""
    return np.argsort(model.lengthscales())[:k].tolist()


def _describe(grid: Grid, windows: Windows, codes: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """One row per window: station, first day, split, codes and what colors the figures."""
    y, mask = read(grid, windows)
    days, rows = windows.days(), windows.station[:, None]
    table = pd.DataFrame(codes, columns=[f"x{i + 1}" for i in range(codes.shape[1])])
    return table.assign(
        sensor_id=np.asarray(grid.sensors, dtype=object)[windows.station],
        inicio=windows.start,
        data=grid.dates[windows.start],
        split=grid.split[windows.start],
        dia_do_ano=grid.dates[windows.start].dayofyear,
        y_medio=(y * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1),
        rotulada=labels[rows, days].max(axis=1) > 0,
    )


def training_codes(model: GPLVM, grid: Grid, train: Windows, labels: np.ndarray) -> pd.DataFrame:
    """Stage A codes of every training window (all stations)."""
    return _describe(grid, train, model.code_mean.detach().numpy(), labels)


def station_codes(model: GPLVM, grid: Grid, train: Windows, sensor: str, labels: np.ndarray,
                  config: InferenceConfig) -> pd.DataFrame:
    """Codes of the block windows of one station in every split, in time order."""
    station = grid.sensors.index(sensor)
    parts = []
    for split in SPLITS:
        windows, owner = block_windows(grid, split, model.width)
        parts.append(windows.subset((windows.station == station) & owner.all(axis=1)))
    windows = Windows(np.concatenate([w.station for w in parts]),
                      np.concatenate([w.start for w in parts]), model.width)
    key = lambda w: w.station.astype(np.int64) * 1_000_000 + w.start
    train_index = pd.Index(key(train)).get_indexer(key(windows))
    codes = np.zeros((len(windows), model.latent_dim), dtype=np.float32)
    reuse = train_index >= 0
    codes[reuse] = model.code_mean.detach()[torch.as_tensor(train_index[reuse])].numpy()
    if (~reuse).any():
        means, _ = infer_codes(model, *read(grid, windows.subset(~reuse)), config)
        codes[~reuse] = means.numpy()
    return _describe(grid, windows, codes, labels)
