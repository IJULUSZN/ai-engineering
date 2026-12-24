# Supervised Learning: Iris Classification & Housing Regression

End-to-end supervised machine learning pipelines covering multi-class classification (Iris dataset) and simple linear regression (California Housing dataset) with baseline benchmarking, hyperparameter analysis, closed-form OLS verification, and diagnostic visualizations.

## Modules

- **`iris_classification.py`**:
  - Stratified 70/30 train/test split (`random_state=42`).
  - `DummyClassifier` most-frequent baseline vs `KNeighborsClassifier` ($k=5$).
  - Confusion matrix evaluation and $k$-value sweep ($k \in \{1, 3, 5, 9, 15, 25, 45, 75\}$) illustrating overfitting vs underfitting.
- **`housing_regression.py`**:
  - Feature correlation ranking against `MedHouseVal` (selecting `MedInc`).
  - 80/20 train/test split (`random_state=42`) with `LinearRegression`.
  - Exact numerical verification against closed-form Ordinary Least Squares (OLS) formulas.
  - Test RMSE, $R^2$, mean-predictor baseline RMSE, and residual diagnostics.

## Usage

```bash
python main.py
```

## Running Tests

```bash
python -m unittest test_supervised.py -v
```
