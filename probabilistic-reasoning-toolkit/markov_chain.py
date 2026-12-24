"""Discrete-time Markov Chain model for multi-step weather forecasting and simulation."""

from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np

DEFAULT_STATES: List[str] = ["Sunny", "Rainy", "Cloudy"]
DEFAULT_TRANSITION_MATRIX: np.ndarray = np.array(
    [
        [0.6, 0.1, 0.3],  # From Sunny
        [0.3, 0.4, 0.3],  # From Rainy
        [0.3, 0.3, 0.4],  # From Cloudy
    ],
    dtype=float,
)


class WeatherMarkovChain:
    """Discrete-time Markov Chain over weather states."""

    def __init__(
        self,
        states: Optional[List[str]] = None,
        transition_matrix: Optional[np.ndarray] = None,
    ):
        self.states = list(states) if states is not None else list(DEFAULT_STATES)
        self.transition_matrix = (
            np.array(transition_matrix, dtype=float)
            if transition_matrix is not None
            else DEFAULT_TRANSITION_MATRIX.copy()
        )
        if not np.allclose(self.transition_matrix.sum(axis=1), 1.0):
            raise ValueError("Each row of the transition matrix must sum to 1.0.")

    def predict_distribution(self, start_state: str, steps: int = 1) -> Dict[str, float]:
        """Return the state probability distribution after `steps` transitions from `start_state`."""
        idx = self.states.index(start_state)
        powered = np.linalg.matrix_power(self.transition_matrix, steps)
        return {state: float(prob) for state, prob in zip(self.states, powered[idx])}

    def simulate(
        self,
        start_state: str,
        days: int = 10,
        seed: Optional[int] = 42,
    ) -> Tuple[List[str], Dict[str, int]]:
        """Simulate a random walk of `days` transitions and return `(trajectory, state_counts)`."""
        rng = np.random.default_rng(seed)
        current = start_state
        trajectory = [current]

        for _ in range(days):
            idx = self.states.index(current)
            current = str(rng.choice(self.states, p=self.transition_matrix[idx]))
            trajectory.append(current)

        return trajectory, dict(Counter(trajectory))
