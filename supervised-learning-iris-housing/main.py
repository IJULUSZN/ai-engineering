"""CLI entry point for Iris classification and California Housing regression pipelines."""

import os

import pandas as pd

from housing_regression import run_housing_pipeline
from iris_classification import run_iris_pipeline


def main() -> None:
    outputs_dir = os.path.join(os.path.dirname(__file__), "outputs")

    print("=== 1. Iris k-NN Classification ===")
    iris_res = run_iris_pipeline(output_dir=outputs_dir)
    print(f"  Baseline accuracy : {iris_res.baseline_accuracy:.3f}")
    print(f"  k-NN (k=5) accuracy: {iris_res.knn_accuracy:.3f}")
    print("\n  Confusion Matrix:")
    print(
        pd.DataFrame(
            iris_res.confusion_mat,
            index=[f"true {n}" for n in iris_res.target_names],
            columns=[f"pred {n}" for n in iris_res.target_names],
        )
    )
    print("\n  k-Value Sweep:")
    print(iris_res.k_sweep.round(3).to_string(index=False))

    print("\n=== 2. California Housing Simple Linear Regression ===")
    house_res = run_housing_pipeline(output_dir=outputs_dir)
    print(f"  Best single feature : {house_res.best_feature}")
    print(f"  sklearn OLS         : y_hat = {house_res.slope:.4f} * {house_res.best_feature} + {house_res.intercept:.4f}")
    print(f"  Closed-form OLS     : y_hat = {house_res.manual_slope:.4f} * {house_res.best_feature} + {house_res.manual_intercept:.4f}")
    print(f"  Test RMSE           : {house_res.rmse:.3f} (~${house_res.rmse * 100000:,.0f})")
    print(f"  Test R^2            : {house_res.r2:.3f}")
    print(f"  Baseline RMSE       : {house_res.baseline_rmse:.3f}")
    print(f"\nSaved diagnostic plots to {outputs_dir}")


if __name__ == "__main__":
    main()
