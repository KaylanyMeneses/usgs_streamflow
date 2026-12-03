"""Model 3, Bayesian GPLVM with a Student-t likelihood, over windows of the shared ``serie``.

Three tasks, one model:
- anomaly detection: window score -L_n / visible cells (and an optional per-day score);
- imputation: days without a visible value, predicted from a window centered on them;
- forecast: anchored windows for h < W, latent dynamics over the codes for h >= W.

Modules: ``config`` (settings and profiles), ``data`` (grid and windows), ``model`` (Stage A),
``inference`` (Stage B), ``reconstruction``, ``forecasting``, ``search`` (optional Bayesian
search), ``evaluation``, ``runs`` (run folder) and ``pipeline`` (stages). Command line:
``python -m src.gplvm3 --perfil completo``.
"""

from .config import FitConfig, InferenceConfig, RunConfig, SearchConfig, profile
from .runs import Run, list_runs

__all__ = ["FitConfig", "InferenceConfig", "Run", "RunConfig", "SearchConfig", "list_runs", "profile"]
