"""Run folder: every stage saves its result, so a crashed kernel resumes where it stopped.

    data/exports/<base>/modelo3_gplvm_3/<execucao>/
        manifesto.json, log.txt, hiperparametros.json, busca.csv, modelo.pt,
        reconstrucao_<split>.parquet, imputacao.parquet, escore_dia.parquet, saida_bruta.parquet,
        forecast_bruto.parquet, ..., calibracao.json, teste_*.csv, figuras/
"""

import json
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import EXPORT_ROOT

MODEL_FOLDER = "modelo3_gplvm_3"


def _plain(value):
    """JSON-friendly copy of numpy / pandas values."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, pd.Series):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


class Run:
    def __init__(self, base: str, run_id: str | None = None) -> None:
        if run_id is not None and not isinstance(run_id, str):
            # 20261126_145621 without quotes is a Python int and loses the underscore.
            raise TypeError(f"O id da execução precisa estar entre aspas, ex.: EXECUCAO = \"{run_id}\" "
                            "(confira o id em list_runs).")
        self.base = base
        self.id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir = EXPORT_ROOT / base / MODEL_FOLDER / self.id
        self.figures = self.dir / "figuras"
        self.figures.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.dir / name

    def has(self, name: str) -> bool:
        return self.path(name).is_file()

    def log(self, message: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {message}"
        print(line, flush=True)
        with open(self.path("log.txt"), "a", encoding="utf-8") as file:
            file.write(line + "\n")

    def save_json(self, name: str, value) -> None:
        self.path(name).write_text(json.dumps(_plain(value), indent=2, ensure_ascii=False),
                                   encoding="utf-8")

    def load_json(self, name: str):
        return json.loads(self.path(name).read_text(encoding="utf-8"))

    def table(self, name: str, compute: Callable[[], pd.DataFrame]) -> pd.DataFrame:
        """Load ``name`` if this run already saved it; otherwise compute, save and log the time."""
        if self.has(name):
            self.log(f"{name}: reaproveitado do disco")
            return pd.read_parquet(self.path(name))
        start = time.time()
        result = compute()
        result.to_parquet(self.path(name), index=False)
        self.log(f"{name}: salvo ({len(result):,} linhas, {(time.time() - start) / 60:.1f} min)")
        return result


def list_runs(base: str) -> pd.DataFrame:
    """Saved runs of the base, newest last, with their stage progress."""
    folder = EXPORT_ROOT / base / MODEL_FOLDER
    rows = []
    for manifest in sorted(folder.glob("*/manifesto.json")):
        info = json.loads(manifest.read_text(encoding="utf-8"))
        rows.append({"execucao": manifest.parent.name, "perfil": info["config"]["profile"],
                     "otimizar": info["config"]["optimize"], "estacoes": info["n_estacoes"],
                     "modelo": (manifest.parent / "modelo.pt").is_file(),
                     "teste": (manifest.parent / "teste_reconstrucao.csv").is_file()})
    return pd.DataFrame(rows)
