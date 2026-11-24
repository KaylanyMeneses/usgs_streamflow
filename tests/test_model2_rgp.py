import unittest

import numpy as np

from src.model2_rgp import fit_stage_a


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
