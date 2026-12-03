"""Station x day grid built from the shared ``serie`` and the three kinds of GPLVM windows.

A window is identified by (station index, first day) and the window length W. Values are read from
the grid only when needed, so millions of windows cost two integer arrays, not a (N, W) copy.

- block windows: non-overlapping, inside one split, as ``src.model_inputs.gplvm_inputs``; a final
  ``tail`` window aligned to the end of the block covers the leftover days. Fit, score, reconstruct.
- centered windows: one per target day, centered on it and kept inside the day's split. Impute a
  day from the visible days on both sides; per-day leave-one-out score.
- anchored windows: end at ``origem + h`` (h < W) with every cell after the origin masked; forecast.

The model only ever reads ``Y`` and ``mask`` (``Y`` is 0 where ``mask`` is 0). ``y_true`` and
``hidden`` are for evaluation.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..model_inputs import seasonal_features

SPLITS = ("treino", "validacao", "calibracao", "teste")


@dataclass(frozen=True)
class Grid:
    sensors: list[str]
    Y: np.ndarray          # (S, T) float32, visible values, 0 elsewhere
    mask: np.ndarray       # (S, T) float32, 1 where visible
    y_true: np.ndarray     # (S, T) float32, true value, NaN where there is none (evaluation)
    hidden: np.ndarray     # (S, T) bool, hidden evaluation days (evaluation)
    split: np.ndarray      # (T,) split of each day
    blocks: dict           # split -> (first day, last day)
    dates: pd.DatetimeIndex
    seasonal: np.ndarray   # (T, 2) [sin, cos] of the day of the year

    @property
    def shape(self) -> tuple[int, int]:
        return self.Y.shape


@dataclass(frozen=True)
class Windows:
    station: np.ndarray    # (N,) int
    start: np.ndarray      # (N,) int, first day
    width: int

    def __len__(self) -> int:
        return len(self.station)

    def days(self) -> np.ndarray:
        return self.start[:, None] + np.arange(self.width)

    def subset(self, keep) -> "Windows":
        return Windows(self.station[keep], self.start[keep], self.width)


def build_grid(serie: pd.DataFrame) -> Grid:
    """Pivot the long ``serie`` (one row per station and day, full calendar) into (S, T) arrays."""
    s = serie.sort_values(["sensor_id", "t"], kind="stable")
    sensors = sorted(s["sensor_id"].astype(str).unique())
    S, T = len(sensors), int(s["t"].max()) + 1
    if len(s) != S * T:
        raise ValueError("A serie precisa ter o calendário completo (um dia por estação e t).")
    if not (s["t"].to_numpy().reshape(S, T) == np.arange(T)).all():
        raise ValueError("Os dias de cada estação precisam ser t = 0, 1, ..., T-1.")

    shape = (S, T)
    mask = s["visivel"].to_numpy().reshape(shape).astype(np.float32)
    y_true = s["y"].to_numpy(float).reshape(shape).astype(np.float32)
    first = s.iloc[:T]
    split = first["split"].astype(str).to_numpy()
    blocks = {}
    for name in SPLITS:
        days = np.flatnonzero(split == name)
        if len(days) == 0 or days[-1] - days[0] + 1 != len(days):
            raise ValueError(f"O bloco {name!r} precisa existir e ser contínuo.")
        blocks[name] = (int(days[0]), int(days[-1]))
    dates = pd.DatetimeIndex(first["data"])
    return Grid(
        sensors=sensors,
        Y=np.where(mask > 0, y_true, 0.0).astype(np.float32),
        mask=mask,
        y_true=y_true,
        hidden=s["escondido_aval"].to_numpy().reshape(shape).astype(bool),
        split=split,
        blocks=blocks,
        dates=dates,
        seasonal=seasonal_features(dates).astype(np.float32),
    )


def read(grid: Grid, windows: Windows, cut_after: np.ndarray | None = None,
         drop: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(Y, mask) of the windows, each (N, W). Optional extra masking:

    - ``cut_after``: (N,) day; cells after it are masked (forecast origin);
    - ``drop``: (N,) position inside the window to mask (leave-one-out).
    """
    days = windows.days()
    rows = windows.station[:, None]
    Y, mask = grid.Y[rows, days].copy(), grid.mask[rows, days].copy()
    if cut_after is not None:
        mask[days > np.asarray(cut_after)[:, None]] = 0.0
    if drop is not None:
        mask[np.arange(len(windows)), drop] = 0.0
    Y[mask == 0] = 0.0
    return Y, mask


def block_windows(grid: Grid, split: str, width: int) -> tuple[Windows, np.ndarray]:
    """Non-overlapping windows of every station inside one block, plus a tail window.

    Returns the windows and an ``owner`` (N, W) bool array: the cells each window answers for.
    Regular windows own all their cells; the tail window owns only the days no regular window
    covers, so every day of the block belongs to exactly one window.
    """
    first, last = grid.blocks[split]
    length = last - first + 1
    if length < width:
        raise ValueError(f"O bloco {split!r} tem {length} dias, menos que a janela de {width}.")
    n_regular = length // width
    starts = first + width * np.arange(n_regular)
    tail = length % width != 0
    if tail:
        starts = np.append(starts, last - width + 1)
    owner = np.ones((len(starts), width), dtype=bool)
    if tail:
        owner[-1] = starts[-1] + np.arange(width) >= first + n_regular * width
    S = len(grid.sensors)
    windows = Windows(np.repeat(np.arange(S), len(starts)), np.tile(starts, S), width)
    return windows, np.tile(owner, (S, 1))


def training_windows(grid: Grid, width: int, max_missing: float) -> Windows:
    """Regular training windows with at most ``max_missing`` invisible cells (same rule and order
    as ``gplvm_inputs`` on the training block)."""
    windows, owner = block_windows(grid, "treino", width)
    _, mask = read(grid, windows)
    visible = mask.mean(axis=1)
    keep = owner.all(axis=1) & (visible >= 1 - max_missing) & (visible > 0)
    if not keep.any():
        raise ValueError("Não há janelas de treino com dias visíveis suficientes.")
    return windows.subset(keep)


def centered_windows(grid: Grid, station: np.ndarray, day: np.ndarray,
                     width: int) -> tuple[Windows, np.ndarray]:
    """One window per (station, day), centered on the day and kept inside the day's block.

    Returns the windows and the position of the target day in each window.
    """
    station, day = np.asarray(station, int), np.asarray(day, int)
    first = np.empty_like(day)
    last = np.empty_like(day)
    for name, (b0, b1) in grid.blocks.items():
        inside = grid.split[day] == name
        first[inside], last[inside] = b0, b1
    start = np.clip(day - width // 2, first, last - width + 1)
    return Windows(station, start, width), day - start


def anchored_windows(grid: Grid, station: np.ndarray, origin: np.ndarray, h: np.ndarray,
                     width: int) -> tuple[Windows, np.ndarray]:
    """Windows that end on the target day ``origin + h`` (requires h < width). Read them with
    ``cut_after=origin``: the model sees the visible days up to the origin and predicts the last
    cell. Returns the windows and the target position (width - 1)."""
    h = np.asarray(h, int)
    if (h >= width).any() or (h < 1).any():
        raise ValueError("Janelas ancoradas exigem 1 <= h < janela.")
    start = np.asarray(origin, int) + h - width + 1
    if (start < 0).any():
        raise ValueError("Há origens antes do início da série.")
    return Windows(np.asarray(station, int), start, width), np.full(len(h), width - 1)


def owned_cells(windows: Windows, owner: np.ndarray, values: dict[str, np.ndarray]) -> pd.DataFrame:
    """Long table (station, t, *values) with the cells each window owns."""
    keep = owner.ravel()
    table = {
        "estacao": np.repeat(windows.station, windows.width)[keep],
        "t": windows.days().ravel()[keep],
    }
    for name, array in values.items():
        array = np.asarray(array)
        table[name] = (np.repeat(array, windows.width) if array.ndim == 1 else array.ravel())[keep]
    return pd.DataFrame(table)
