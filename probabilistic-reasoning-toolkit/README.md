# Probabilistic Reasoning Toolkit

A Python toolkit for reasoning under uncertainty, combining empirical conditional probability estimation, a Naive Bayes classifier with optional Laplace smoothing, and a discrete-time Markov Chain weather simulator.

## Modules

- **`naive_bayes.py`**:
  - `compute_probability`: Computes prior $P(X=x)$ and conditional $P(X=x \mid Y=y)$ probabilities from tabular data, with optional `laplace_alpha` smoothing for unseen feature values.
  - `naive_bayes_classify`: Computes normalized posterior class probabilities and MAP predictions on the 14-day Play-Tennis dataset.
- **`markov_chain.py`**:
  - `WeatherMarkovChain`: Matrix-power $n$-step state distribution forecasting (`T^n`) and seeded Monte Carlo trajectory simulation.

## Usage

```bash
python main.py
```

## Running Tests

```bash
python -m unittest test_probabilistic.py -v
```
