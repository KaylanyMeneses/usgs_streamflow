import unittest

import numpy as np
import pandas as pd

from src.evaluation import select_hyperparameters
from src.model2_rgp import fit_stage_a


class HyperparameterSelectionTests(unittest.TestCase):
    def test_selects_lowest_interval_score_within_inclusive_margin(self):
        for nlpd in ([100.0, 102.0, 102.1], [-100.0, -98.0, -97.9]):
            with self.subTest(nlpd=nlpd):
                results = pd.DataFrame({
                    "nlpd": nlpd,
                    "interval_score_forecast": [4.0, 3.0, 1.0],
                })
                selected, eligible = select_hyperparameters(results)
                self.assertEqual(selected.name, 1)
                self.assertEqual(eligible.tolist(), [True, True, False])

    def test_tied_interval_scores_prefer_lower_nlpd(self):
        results = pd.DataFrame({
            "nlpd": [101.0, 100.0],
            "interval_score_forecast": [3.0, 3.0],
        })
        selected, _ = select_hyperparameters(results)
        self.assertEqual(selected.name, 1)

    def test_previous_search_still_selects_first_candidate(self):
        results = pd.DataFrame({
            "nlpd": [0.0818444477, 0.1203001447],
            "interval_score_forecast": [3.7453899158, 3.6875807274],
        })
        selected, eligible = select_hyperparameters(results)
        self.assertEqual(selected.name, 0)
        self.assertEqual(eligible.tolist(), [True, False])

    def test_rejects_invalid_results(self):
        cases = [
            pd.DataFrame(columns=["nlpd", "interval_score_forecast"]),
            pd.DataFrame({"nlpd": [np.nan], "interval_score_forecast": [1.0]}),
            pd.DataFrame({"nlpd": [1.0]}),
            pd.DataFrame(
                {"nlpd": [1.0, 2.0], "interval_score_forecast": [1.0, 2.0]},
                index=[0, 0],
            ),
        ]
        for results in cases:
            with self.subTest(results=results):
                with self.assertRaises(ValueError):
                    select_hyperparameters(results)


class FitStageASplitTests(unittest.TestCase):
    def test_requires_exact_training_split_within_prefix(self):
        rgp = {
            "rnn_in": np.zeros((1, 4, 4)),
            "y": np.zeros((1, 4)),
            "fit_mask": np.ones((1, 4)),
            "sazonal": np.zeros((4, 2)),
            "split": np.array(["treino", "treino", "validacao", "teste"], dtype=object),
        }
        options = {"lags": 1, "n_inducing": 2, "hidden": 2, "iters": 1, "batch": 1}

        _, history = fit_stage_a(rgp, 1, **options)
        self.assertEqual(len(history), 1)
        self.assertTrue(np.isfinite(history[0]))

        for invalid_split in ("treino_extra", "validacao"):
            with self.subTest(split=invalid_split):
                rgp["split"][1] = invalid_split
                with self.assertRaisesRegex(ValueError, "fora do split treino"):
                    fit_stage_a(rgp, 1, **options)
