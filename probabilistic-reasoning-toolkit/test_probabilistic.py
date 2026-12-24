"""Unit tests for Naive Bayes and Markov Chain modules."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))

from markov_chain import WeatherMarkovChain
from naive_bayes import compute_probability, load_play_tennis_dataset, naive_bayes_classify


class TestProbabilisticReasoning(unittest.TestCase):
    def setUp(self) -> None:
        self.df = load_play_tennis_dataset()

    def test_priors_and_conditionals(self) -> None:
        self.assertAlmostEqual(compute_probability(self.df, "Play", "Yes"), 9 / 14)
        self.assertAlmostEqual(compute_probability(self.df, "Play", "No"), 5 / 14)
        self.assertAlmostEqual(
            compute_probability(self.df, "Outlook", "Sunny", "Play", "No"), 3 / 5
        )

    def test_naive_bayes_prediction(self) -> None:
        query = {"Outlook": "Sunny", "Temperature": "Cool", "Humidity": "High", "Wind": "Strong"}
        probs, pred = naive_bayes_classify(self.df, query)
        self.assertEqual(pred, "No")
        self.assertAlmostEqual(probs["Yes"] + probs["No"], 1.0)

    def test_laplace_smoothing_handles_unseen_value(self) -> None:
        query = {"Outlook": "Foggy", "Temperature": "Cool", "Humidity": "High", "Wind": "Strong"}
        probs, pred = naive_bayes_classify(self.df, query, laplace_alpha=1.0)
        self.assertIn(pred, ("Yes", "No"))
        self.assertAlmostEqual(probs["Yes"] + probs["No"], 1.0)

    def test_markov_chain_distributions_and_simulation(self) -> None:
        mc = WeatherMarkovChain()
        dist_1 = mc.predict_distribution("Sunny", steps=1)
        self.assertAlmostEqual(sum(dist_1.values()), 1.0)
        self.assertAlmostEqual(dist_1["Sunny"], 0.6)

        dist_10 = mc.predict_distribution("Rainy", steps=10)
        self.assertAlmostEqual(sum(dist_10.values()), 1.0)

        path, counts = mc.simulate("Cloudy", days=10, seed=42)
        self.assertEqual(len(path), 11)
        self.assertEqual(sum(counts.values()), 11)


if __name__ == "__main__":
    unittest.main()
