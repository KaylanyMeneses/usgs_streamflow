"""Settings of the GPLVM 3 workflow.

Every setting that changes a result is a frozen dataclass, saved in the run manifest. Profiles bundle
compute budgets for a laptop CPU (2 cores, 4 GB of RAM): ``fumaca`` checks that every stage runs,
``rapido`` gives a first result and ``completo`` is the run to report.
"""

from dataclasses import asdict, dataclass, field, replace


@dataclass(frozen=True)
class FitConfig:
    """Stage A: decoder, noise and training codes, fitted on training windows only.

    Default hyperparameters (used when the Bayesian search is off): Q = 3, M = 96, window = 14,
    nu = 5. They come from the best validation NLPD of an earlier search; calibration and test were
    not used to choose them.
    """

    latent_dim: int = 3
    inducing_points: int = 96
    window: int = 14
    nu: float = 5.0
    iterations: int = 3000
    batch_size: int = 1024
    learning_rate: float = 0.02        # decoder, noise and q(u)
    code_learning_rate: float = 0.05   # training codes q(x_n)
    initial_noise_variance: float = 0.1
    max_missing: float = 0.5           # training windows with more invisible cells are dropped
    seed: int = 42

    def __post_init__(self) -> None:
        if min(self.latent_dim, self.inducing_points, self.iterations, self.batch_size) < 1:
            raise ValueError("latent_dim, inducing_points, iterations e batch_size precisam ser positivos.")
        if self.window < 2:
            raise ValueError("A janela precisa ter pelo menos 2 dias.")
        if self.nu <= 2:
            raise ValueError("nu deve ser maior que 2 (variância Student-t finita).")
        if not 0 <= self.max_missing < 1:
            raise ValueError("max_missing deve estar em [0, 1).")


@dataclass(frozen=True)
class InferenceConfig:
    """Stage B: codes of new windows with the decoder frozen, then predictive sampling.

    ``chunk_size`` bounds the memory of each optimization step and ``predict_chunk`` the array of
    predictive draws (samples x windows x window). Each new window starts from the code of the
    closest of ``init_pool`` training windows, compared on the cells visible in both.
    """

    iterations: int = 200
    learning_rate: float = 0.05
    chunk_size: int = 4096
    predict_chunk: int = 1024
    init_pool: int = 8192
    samples: int = 100        # predictive draws: media, q025, q975, logp
    score_samples: int = 16   # Monte Carlo draws of x in the window ELBO (escore)
    seed: int = 0

    def __post_init__(self) -> None:
        if min(self.iterations, self.chunk_size, self.predict_chunk, self.init_pool,
               self.samples, self.score_samples) < 1:
            raise ValueError("Todos os orçamentos de inferência precisam ser positivos.")


@dataclass(frozen=True)
class SearchConfig:
    """Multiobjective Bayesian search (BoTorch) on the validation block only.

    Objectives, both minimized: NLPD of the hidden validation days and the mean interval score of
    the validation forecast over the horizons; the acquisition explores both. The chosen trial
    follows the group rule, the same for the three models: lowest NLPD, and trials within 2% of it
    are tied and decided by the smaller interval score.
    """

    trials: int = 8
    initial_trials: int = 4
    latent_dims: tuple[int, ...] = (2, 3, 5)
    inducing_points: tuple[int, ...] = (32, 64, 128)
    windows: tuple[int, ...] = (7, 14, 30)
    nus: tuple[float, ...] = (3.0, 5.0, 10.0, 20.0)
    fit_iterations: int = 1500
    inference: InferenceConfig = field(
        default_factory=lambda: InferenceConfig(iterations=120, samples=48, score_samples=4))
    forecast_samples: int = 48
    max_minutes: float | None = None   # no new trial starts after this budget
    seed: int = 42

    def __post_init__(self) -> None:
        if self.trials < 1 or not 1 <= self.initial_trials <= self.trials:
            raise ValueError("Use trials >= 1 e 1 <= initial_trials <= trials.")
        if min(self.latent_dims) < 1 or min(self.inducing_points) < 1 or min(self.windows) < 2:
            raise ValueError("Q e M precisam ser positivos e a janela >= 2.")
        if min(self.nus) <= 2:
            raise ValueError("Todos os valores de nu precisam ser maiores que 2.")


@dataclass(frozen=True)
class RunConfig:
    """Everything one execution needs; saved in the run manifest."""

    profile: str = "completo"
    optimize: bool = False           # True: Bayesian search; False: hyperparameters of ``fit``
    search: SearchConfig = field(default_factory=SearchConfig)
    fit: FitConfig = field(default_factory=FitConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    forecast_samples: int = 100
    day_scores: bool = True          # per-day leave-one-out score on validacao/calibracao/teste
    day_score_iterations: int = 80
    day_score_samples: int = 32      # draws for logp of the left-out day (one cell per window)
    synthetic_peaks: tuple[float, ...] = (3.0, 5.0)
    synthetic_windows: int = 2000
    anomaly_quantile: float = 0.99
    alpha: float = 0.05
    threads: int = 2

    def to_dict(self) -> dict:
        return asdict(self)


def profile(name: str, optimize: bool = False) -> RunConfig:
    """Compute budgets; times are rough estimates for 200 stations on a 2-core CPU."""
    if name == "fumaca":          # minutes: every stage runs end to end, results are meaningless
        inference = InferenceConfig(iterations=15, samples=16, score_samples=2, init_pool=1024)
        search = SearchConfig(trials=2, initial_trials=2, latent_dims=(2, 3), inducing_points=(16, 32),
                              windows=(7, 14), fit_iterations=60, forecast_samples=8,
                              inference=replace(inference, samples=8))
        return RunConfig(profile=name, optimize=optimize, search=search,
                         fit=FitConfig(iterations=100), inference=inference, forecast_samples=16,
                         day_score_iterations=10, day_score_samples=8, synthetic_windows=200)
    if name == "rapido":          # about 40 minutes without search
        search = SearchConfig(trials=4, initial_trials=3, fit_iterations=800, forecast_samples=32,
                              inference=InferenceConfig(iterations=80, samples=32, score_samples=4))
        return RunConfig(profile=name, optimize=optimize, search=search,
                         fit=FitConfig(iterations=2000),
                         inference=InferenceConfig(iterations=100, samples=48, score_samples=8),
                         forecast_samples=48, day_scores=False)
    if name == "completo":        # about 1.5 to 2 hours without search; the search adds 1 to 2 hours
        return RunConfig(profile=name, optimize=optimize)
    raise ValueError("Perfis disponíveis: 'fumaca', 'rapido', 'completo'.")
