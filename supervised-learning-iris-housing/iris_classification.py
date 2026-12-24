"""Iris species classification pipeline using k-Nearest Neighbors and baseline comparison."""

from dataclasses import dataclass
import os
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


@dataclass
class IrisResults:
    """Evaluation metrics and sweep results for Iris k-NN classification."""

    species_means: pd.DataFrame
    baseline_accuracy: float
    knn_accuracy: float
    confusion_mat: np.ndarray
    target_names: List[str]
    k_sweep: pd.DataFrame


def run_iris_pipeline(
    n_neighbors: int = 5,
    k_values: Optional[List[int]] = None,
    output_dir: Optional[str] = None,
) -> IrisResults:
    """Train, evaluate, and benchmark k-NN against a most-frequent baseline on Iris."""
    if k_values is None:
        k_values = [1, 3, 5, 9, 15, 25, 45, 75]

    iris = load_iris(as_frame=True)
    features = iris.data.copy()
    features.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    target = pd.Series(iris.target_names[iris.target], name="species")
    species_means = features.groupby(target).mean()

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.30,
        stratify=target,
        random_state=42,
    )

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(x_train, y_train)
    baseline_acc = float(baseline.score(x_test, y_test))

    knn = KNeighborsClassifier(n_neighbors=n_neighbors)
    knn.fit(x_train, y_train)
    y_pred = knn.predict(x_test)
    knn_acc = float(accuracy_score(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred, labels=iris.target_names)

    train_scores: List[float] = []
    test_scores: List[float] = []
    for k in k_values:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(x_train, y_train)
        train_scores.append(float(model.score(x_train, y_train)))
        test_scores.append(float(model.score(x_test, y_test)))

    k_sweep = pd.DataFrame(
        {"k": k_values, "train_accuracy": train_scores, "test_accuracy": test_scores}
    )

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        _save_iris_plots(features, target, list(iris.target_names), k_sweep, output_dir)

    return IrisResults(
        species_means=species_means,
        baseline_accuracy=baseline_acc,
        knn_accuracy=knn_acc,
        confusion_mat=cm,
        target_names=list(iris.target_names),
        k_sweep=k_sweep,
    )


def _save_iris_plots(
    features: pd.DataFrame,
    target: pd.Series,
    target_names: List[str],
    k_sweep: pd.DataFrame,
    output_dir: str,
) -> None:
    plt.figure(figsize=(6, 4))
    for species in target_names:
        mask = target == species
        plt.scatter(
            features.loc[mask, "petal_length"],
            features.loc[mask, "petal_width"],
            label=species,
            alpha=0.75,
        )
    plt.xlabel("Petal length (cm)")
    plt.ylabel("Petal width (cm)")
    plt.title("Iris Petal Measurements by Species")
    plt.legend(title="Species")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "iris_petal_scatter.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(k_sweep["k"], k_sweep["train_accuracy"], marker="o", label="Training accuracy")
    plt.plot(k_sweep["k"], k_sweep["test_accuracy"], marker="s", label="Test accuracy")
    plt.xlabel("Number of neighbours, k")
    plt.ylabel("Accuracy")
    plt.title("Effect of k on k-NN Accuracy")
    plt.xticks(k_sweep["k"])
    plt.ylim(0.60, 1.02)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "iris_k_sweep.png"), dpi=150)
    plt.close()
