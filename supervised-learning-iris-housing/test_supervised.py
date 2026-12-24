"""Unit tests for Iris classification and California Housing regression."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from housing_regression import run_housing_pipeline
from iris_classification import run_iris_pipeline


class TestSupervisedLearning(unittest.TestCase):
    def test_iris_pipeline_beats_baseline(self) -> None:
        res = run_iris_pipeline()
        self.assertAlmostEqual(res.baseline_accuracy, 1 / 3, places=2)
        self.assertGreater(res.knn_accuracy, res.baseline_accuracy)
        self.assertEqual(res.confusion_mat.shape, (3, 3))
        self.assertEqual(int(res.confusion_mat.sum()), 45)
        self.assertEqual(float(res.k_sweep.iloc[0]["train_accuracy"]), 1.0)

    def test_housing_ols_matches_closed_form(self) -> None:
        res = run_housing_pipeline()
        self.assertEqual(res.best_feature, "MedInc")
        self.assertTrue(np.isclose(res.slope, res.manual_slope))
        self.assertTrue(np.isclose(res.intercept, res.manual_intercept))
        self.assertLess(res.rmse, res.baseline_rmse)
        self.assertGreater(res.r2, 0.40)


if __name__ == "__main__":
    unittest.main()
