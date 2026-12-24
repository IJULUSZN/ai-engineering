"""Empirical probability estimation and Naive Bayes classification with optional Laplace smoothing."""

from typing import Dict, Optional, Tuple

import pandas as pd


def load_play_tennis_dataset() -> pd.DataFrame:
    """Return the classic 14-day Play-Tennis tabular dataset."""
    return pd.DataFrame(
        {
            "Day": list(range(1, 15)),
            "Outlook": [
                "Sunny", "Sunny", "Overcast", "Rain", "Rain", "Rain", "Overcast",
                "Sunny", "Sunny", "Rain", "Sunny", "Overcast", "Overcast", "Rain",
            ],
            "Temperature": [
                "Hot", "Hot", "Hot", "Mild", "Cool", "Cool", "Cool",
                "Mild", "Cool", "Mild", "Mild", "Mild", "Hot", "Mild",
            ],
            "Humidity": [
                "High", "High", "High", "High", "Normal", "Normal", "Normal",
                "High", "Normal", "Normal", "Normal", "High", "Normal", "High",
            ],
            "Wind": [
                "Weak", "Strong", "Weak", "Weak", "Weak", "Strong", "Strong",
                "Weak", "Weak", "Weak", "Strong", "Strong", "Weak", "Strong",
            ],
            "Play": [
                "No", "No", "Yes", "Yes", "Yes", "No", "Yes",
                "No", "Yes", "Yes", "Yes", "Yes", "Yes", "No",
            ],
        }
    )


def compute_probability(
    df: pd.DataFrame,
    column: str,
    value: str,
    given_column: Optional[str] = None,
    given_value: Optional[str] = None,
    laplace_alpha: float = 0.0,
) -> float:
    """Compute P(column=value) or P(column=value | given_column=given_value).

    When `laplace_alpha > 0`, applies additive Laplace smoothing over the distinct
    categories observed in `df[column]` (plus 1 if `value` is unseen).
    """
    filtered = df[df[given_column] == given_value] if given_column is not None else df
    count = int((filtered[column] == value).sum())
    total = len(filtered)

    if laplace_alpha > 0.0:
        vocab = set(df[column].unique())
        vocab.add(value)
        return (count + laplace_alpha) / (total + laplace_alpha * len(vocab))

    return count / total


def naive_bayes_classify(
    df: pd.DataFrame,
    features: Dict[str, str],
    target_column: str = "Play",
    laplace_alpha: float = 0.0,
) -> Tuple[Dict[str, float], str]:
    """Classify a feature dictionary using Naive Bayes and return `(probabilities, prediction)`."""
    classes = list(df[target_column].unique())
    scores: Dict[str, float] = {}

    for cls in classes:
        score = compute_probability(df, target_column, cls)
        for col, val in features.items():
            score *= compute_probability(
                df,
                col,
                val,
                given_column=target_column,
                given_value=cls,
                laplace_alpha=laplace_alpha,
            )
        scores[cls] = score

    total = sum(scores.values())
    if total == 0.0:
        uniform = 1.0 / len(classes)
        probs = {c: uniform for c in classes}
    else:
        probs = {c: s / total for c, s in scores.items()}

    predicted = max(probs, key=probs.get)
    return probs, predicted
