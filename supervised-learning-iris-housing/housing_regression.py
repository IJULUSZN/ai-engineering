"""Simple linear regression on California Housing prices with closed-form OLS verification."""

from dataclasses import dataclass
import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split


@dataclass
class HousingResults:
    """Correlation, OLS coefficients, and test metrics for California Housing."""

    correlations: pd.Series
    best_feature: str
    slope: float
    intercept: float
    manual_slope: float
    manual_intercept: float
    rmse: float
    r2: float
    baseline_rmse: float


def run_housing_pipeline(output_dir: Optional[str] = None) -> HousingResults:
    """Fit simple linear regression on MedInc -> MedHouseVal and verify closed-form OLS."""
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame

    correlations = df.corr(numeric_only=True)["MedHouseVal"].sort_values(ascending=False)
    best_feature = str(correlations.drop("MedHouseVal").idxmax())

    x_house = df[[best_feature]]
    y_house = df["MedHouseVal"]

    xh_train, xh_test, yh_train, yh_test = train_test_split(
        x_house,
        y_house,
        test_size=0.20,
        random_state=42,
    )

    lin_reg = LinearRegression()
    lin_reg.fit(xh_train, yh_train)
    slope = float(lin_reg.coef_[0])
    intercept = float(lin_reg.intercept_)
    yh_pred = lin_reg.predict(xh_test)

    # Closed-form OLS verification
    x_arr = xh_train[best_feature].to_numpy()
    t_arr = yh_train.to_numpy()
    x_mean = float(np.mean(x_arr))
    t_mean = float(np.mean(t_arr))
    manual_slope = float(np.sum((x_arr - x_mean) * (t_arr - t_mean)) / np.sum((x_arr - x_mean) ** 2))
    manual_intercept = float(t_mean - manual_slope * x_mean)

    rmse = float(np.sqrt(np.mean((yh_test.to_numpy() - yh_pred) ** 2)))
    r2 = float(r2_score(yh_test, yh_pred))
    baseline_pred = np.full(len(yh_test), float(yh_train.mean()))
    baseline_rmse = float(np.sqrt(np.mean((yh_test.to_numpy() - baseline_pred) ** 2)))

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        _save_housing_plots(xh_test, yh_test, yh_pred, lin_reg, best_feature, output_dir)

    return HousingResults(
        correlations=correlations,
        best_feature=best_feature,
        slope=slope,
        intercept=intercept,
        manual_slope=manual_slope,
        manual_intercept=manual_intercept,
        rmse=rmse,
        r2=r2,
        baseline_rmse=baseline_rmse,
    )


def _save_housing_plots(
    xh_test: pd.DataFrame,
    yh_test: pd.Series,
    yh_pred: np.ndarray,
    lin_reg: LinearRegression,
    feature_name: str,
    output_dir: str,
) -> None:
    residuals = yh_test - yh_pred
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].scatter(xh_test[feature_name], yh_test, s=4, alpha=0.3, label="test data")
    line_x = pd.DataFrame({feature_name: np.linspace(0, 15, 100)})
    axes[0].plot(line_x[feature_name], lin_reg.predict(line_x), color="red", label="fitted line")
    axes[0].set_xlabel(f"{feature_name} ($10,000s)")
    axes[0].set_ylabel("MedHouseVal ($100,000s)")
    axes[0].set_title("Fitted Line")
    axes[0].legend()

    axes[1].scatter(yh_pred, residuals, s=4, alpha=0.3)
    axes[1].axhline(0, color="red")
    axes[1].set_xlabel("Predicted value ($100,000s)")
    axes[1].set_ylabel("Residual = true - predicted")
    axes[1].set_title("Residuals")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "housing_regression_diagnostics.png"), dpi=150)
    plt.close()
